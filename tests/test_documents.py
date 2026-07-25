"""Document intake: the guards that run before any model call, and the chain
that is the whole point of the module --

    medical bill -> billed_total -> medical_specials_to_date
                 -> settlement.estimate() moves

The extraction write path is exercised against the real database with no API
key: `extract_fields` (the model call) and `apply_extraction` (the fact write)
are separate functions precisely so this test can exist.
"""

from __future__ import annotations

from datetime import date

from app.agent.loop import _new_case
from app.db.models import DocType, FactSource
from app.db.session import tenant_session
from app.documents.classify import (
    MIN_BYTES,
    ClassifyResult,
    classify,
    content_block,
    precheck,
)
from app.documents.extract import apply_extraction
from app.documents.intake import guess_media_type, safe_name
from app.domain.settlement import estimate
from app.domain.triage import settlement_input, triage
from app.facts.keys import FactKey
from app.facts.resolver import resolve
from app.facts.store import write_fact

PNG = "image/png"
PDF = "application/pdf"

# What the caller said on the phone, and what the bill actually says. The gap
# is the demo.
CALLER_SAID_SPECIALS = 4_000
BILL_TOTAL = 18_400


# --- rejection path ----------------------------------------------------


def test_unsupported_type_is_rejected_without_a_model_call() -> None:
    assert precheck(b"x" * 1024, "application/msword") is not None
    result = classify(b"x" * 1024, "application/msword")
    assert result.rejected
    assert not result.extractable
    assert result.doc_type is DocType.UNKNOWN


def test_empty_file_is_rejected() -> None:
    assert precheck(b"", PNG) is not None
    assert precheck(b"x" * (MIN_BYTES - 1), PNG) is not None
    assert precheck(b"x" * (MIN_BYTES + 1), PNG) is None


def test_oversized_file_is_rejected() -> None:
    assert precheck(b"x" * (11 * 1024 * 1024), PDF) is not None


def test_low_confidence_classification_is_not_extracted_from() -> None:
    shaky = ClassifyResult(DocType.MEDICAL_BILL, 0.3, False, "could be a bill")
    assert not shaky.extractable
    sure = ClassifyResult(DocType.MEDICAL_BILL, 0.92, False, "itemised bill")
    assert sure.extractable


def test_pdf_and_image_take_different_content_blocks() -> None:
    assert content_block(b"pretend-pdf", PDF)["type"] == "document"
    assert content_block(b"pretend-png", PNG)["type"] == "image"


def test_filenames_from_the_wire_are_scrubbed() -> None:
    assert safe_name("../../etc/passwd") == "passwd"
    assert safe_name(None) == "upload"
    assert safe_name("bill (2).pdf") == "bill_2_.pdf"
    assert len(safe_name("a" * 500)) <= 80


def test_media_type_falls_back_to_the_extension() -> None:
    assert guess_media_type("bill.pdf", None) == PDF
    assert guess_media_type("scan.PNG", None) == PNG
    assert guess_media_type("bill.pdf", "application/pdf; charset=binary") == PDF
    assert guess_media_type("mystery", None) == "application/octet-stream"


# --- the chain ---------------------------------------------------------


def _seed_call_facts(session, case_id) -> None:
    """What the intake call captured, including a guessed specials figure."""
    for key, value in (
        (FactKey.BODY_PARTS_INJURED, ["neck", "lower back"]),
        (FactKey.IMAGING_DONE, True),
        (FactKey.CURRENTLY_TREATING, True),
        (FactKey.LIABILITY_CLARITY, "CLEAR"),
        (FactKey.DEFENDANT_POLICY_LIMITS, 250_000),
        (FactKey.MEDICAL_SPECIALS_TO_DATE, CALLER_SAID_SPECIALS),
    ):
        write_fact(session, case_id, key, value, 0.8, FactSource.VOICE_TOOL_CALL)
    session.commit()


def _facts(session, case_id) -> dict:
    return {k.value: f.value for k, f in resolve(session, case_id).items()}


def test_medical_bill_extraction_moves_the_settlement_estimate() -> None:
    with tenant_session() as session:
        case_id = _new_case(session)
        _seed_call_facts(session, case_id)

        before = estimate(settlement_input(_facts(session, case_id)))

        written = apply_extraction(
            session,
            case_id,
            DocType.MEDICAL_BILL,
            {
                "billed_total": BILL_TOTAL,
                "provider_name": "Cedar Park Physical Medicine",
                "confidence": 0.93,
            },
            source_ref="document:test",
        )
        session.commit()

        assert FactKey.MEDICAL_SPECIALS_TO_DATE in written
        resolved = resolve(session, case_id)
        specials = resolved[FactKey.MEDICAL_SPECIALS_TO_DATE]

        # The document wins on precedence, and the caller's guess is kept and
        # flagged rather than overwritten.
        assert specials.value == BILL_TOTAL
        assert specials.source is FactSource.DOCUMENT_EXTRACTION
        assert [c.value for c in specials.conflicting] == [CALLER_SAID_SPECIALS]

        after = estimate(settlement_input(_facts(session, case_id)))

    assert before.economic_damages == CALLER_SAID_SPECIALS
    assert after.economic_damages == BILL_TOTAL
    assert after.p50 > before.p50
    assert "medical_specials_18400" in after.drivers


def test_extraction_confidence_is_capped_below_certainty() -> None:
    with tenant_session() as session:
        case_id = _new_case(session)
        apply_extraction(
            session,
            case_id,
            DocType.MEDICAL_BILL,
            {"billed_total": 9_100, "confidence": 1.0},
            source_ref="document:test",
        )
        session.commit()
        fact = resolve(session, case_id)[FactKey.MEDICAL_SPECIALS_TO_DATE]
    assert fact.confidence <= 0.95


def test_dates_from_a_bill_land_as_treatment_dates() -> None:
    with tenant_session() as session:
        case_id = _new_case(session)
        apply_extraction(
            session,
            case_id,
            DocType.MEDICAL_BILL,
            {
                "billed_total": 5_000,
                "first_service_date": date(2026, 3, 14),
                "last_service_date": date(2026, 6, 2),
                "confidence": 0.9,
            },
            source_ref="document:test",
        )
        session.commit()
        resolved = resolve(session, case_id)
    assert resolved[FactKey.FIRST_TREATMENT_DATE].value == "2026-03-14"
    assert resolved[FactKey.LAST_TREATMENT_DATE].value == "2026-06-02"


def test_an_insurance_card_of_unknown_ownership_writes_nothing() -> None:
    """Policy limits cap the whole case. A card that does not say whose policy
    it is must not become the defendant's limits."""
    with tenant_session() as session:
        case_id = _new_case(session)
        written = apply_extraction(
            session,
            case_id,
            DocType.INSURANCE_CARD,
            {
                "insurer_name": "Statewide Mutual",
                "bodily_injury_limit_per_person": 25_000,
                "confidence": 0.9,
            },
            source_ref="document:test",
        )
        session.commit()
        assert written == []

        written = apply_extraction(
            session,
            case_id,
            DocType.INSURANCE_CARD,
            {
                "insurer_name": "Statewide Mutual",
                "belongs_to_at_fault_party": True,
                "bodily_injury_limit_per_person": 25_000,
                "confidence": 0.9,
            },
            source_ref="document:test",
        )
        session.commit()
    assert FactKey.DEFENDANT_POLICY_LIMITS in written


def test_a_type_with_no_extractor_writes_nothing() -> None:
    with tenant_session() as session:
        case_id = _new_case(session)
        assert (
            apply_extraction(
                session, case_id, DocType.PAYSTUB, {"confidence": 0.9}, "document:test"
            )
            == []
        )


def test_thin_policy_limits_from_a_card_cap_the_estimate() -> None:
    """The bill raises the estimate; the card then caps it. Both directions of
    the chain, one case."""
    with tenant_session() as session:
        case_id = _new_case(session)
        for key, value in (
            (FactKey.BODY_PARTS_INJURED, ["neck"]),
            (FactKey.SURGERY_RECOMMENDED, True),
            (FactKey.LIABILITY_CLARITY, "CLEAR"),
        ):
            write_fact(session, case_id, key, value, 0.9, FactSource.VOICE_TOOL_CALL)
        apply_extraction(
            session,
            case_id,
            DocType.MEDICAL_BILL,
            {"billed_total": 60_000, "confidence": 0.9},
            "document:test",
        )
        apply_extraction(
            session,
            case_id,
            DocType.INSURANCE_CARD,
            {
                "insurer_name": "Statewide Mutual",
                "belongs_to_at_fault_party": True,
                "bodily_injury_limit_per_person": 30_000,
                "confidence": 0.9,
            },
            "document:test",
        )
        session.commit()
        t = triage(_facts(session, case_id), date(2026, 7, 25))

    assert t.estimate.capped_by_policy_limits
    assert t.estimate.p75 == 30_000
