"""The letter, and the two ways it refuses to exist.

The gate test is the one that matters: `generate_lor` is called directly, with
no HTTP layer and no UI, and it still refuses without a granted SEND_LOR. That
is what makes the gate an invariant rather than a button that happens to be
hidden.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from datetime import UTC, date, datetime
from html import unescape

import pytest
from pypdf import PdfReader
from sqlalchemy import delete, select
from starlette.testclient import TestClient

from app.config import settings
from app.db.models import (
    Approval,
    ApprovalAction,
    Case,
    CaseEvent,
    CaseStatus,
    CaseType,
    EventKind,
    FactSource,
    Tenant,
)
from app.db.session import SessionLocal, tenant_session
from app.facts.keys import FactKey
from app.facts.store import write_fact
from app.lor.generate import (
    LOR_GENERATED,
    CLIENT_NAME,
    MissingFacts,
    NotApproved,
    generate_lor,
    latest_lor,
    letter_context,
    missing_for_lor,
    render_html,
)
from app.main import app

TENANT = uuid.UUID(settings.DEFAULT_TENANT_ID)
VOICE = FactSource.VOICE_TOOL_CALL

COMPLETE = {
    "date_of_loss": "2025-03-14",
    "incident_state": "CA",
    "incident_city": "Los Angeles",
    "defendant_insurer": "State Farm",
}


# --- pure: what the letter refuses to be written without ----------------


def test_a_complete_case_is_missing_nothing() -> None:
    assert missing_for_lor(COMPLETE, "Maria Delgado") == []


def test_the_claim_number_is_not_required() -> None:
    """An LOR is often the first contact with the insurer -- the adjuster
    assigns the number on receipt. Requiring it would block the common case."""
    assert FactKey.DEFENDANT_CLAIM_NUMBER.value not in missing_for_lor(
        COMPLETE, "Maria Delgado"
    )
    context = letter_context(COMPLETE, "Maria Delgado", date(2026, 7, 25))
    assert context["claim_number"] is None
    assert "To be assigned upon receipt" in render_html(context)


def test_every_missing_field_is_named_not_just_the_first() -> None:
    missing = missing_for_lor({"incident_state": "CA"}, "")
    assert missing == [CLIENT_NAME, "date_of_loss", "defendant_insurer"]


def test_a_blank_string_counts_as_missing() -> None:
    """An insurer of "" would render an empty addressee, which is exactly the
    letter-with-blanks this refusal exists to prevent."""
    assert "defendant_insurer" in missing_for_lor({**COMPLETE, "defendant_insurer": "  "}, "M")
    assert CLIENT_NAME in missing_for_lor(COMPLETE, "   ")


# --- pure: what the letter says -----------------------------------------


def test_the_letter_carries_the_five_things_an_lor_must_say() -> None:
    # Collapsed, because the template wraps its source lines and the rendered
    # sentence does not care where they broke.
    html = " ".join(
        unescape(
            render_html(
                letter_context(
                    {**COMPLETE, "defendant_claim_number": "72-4Q19-88K"},
                    "Maria Delgado",
                    date(2026, 7, 25),
                )
            )
        ).split()
    )
    assert settings.FIRM_NAME in html                      # letterhead
    assert "State Farm" in html                            # addressed to insurer
    assert "72-4Q19-88K" in html                           # with the claim number
    assert "Maria Delgado" in html                         # identifies the client
    assert "March 14, 2025" in html                        # and the date of loss
    assert "retained to represent" in html                 # asserts representation
    assert "preserve" in html and "litigation hold" in html  # preservation demand
    assert "limits of" in html                             # policy limits demand
    assert "is to contact Maria Delgado directly" in html  # bars direct contact


def test_the_letter_never_carries_internal_triage() -> None:
    """Settlement estimates and lead scores are internal-only by rule, and this
    is the one document in the build that leaves the building.

    Note what is *not* banned: "settlement discussions" is ordinary LOR
    language. What must never appear is a number or a grade.
    """
    html = render_html(
        letter_context(
            {**COMPLETE, "medical_specials_to_date": 42000}, "Maria Delgado", date(2026, 7, 25)
        )
    ).lower()
    for leak in ("42,000", "42000", "$", "settlement range", "lead score", "tier"):
        assert leak not in html, f"internal value {leak!r} reached the letter"


def test_the_date_reads_like_a_letter_not_a_database() -> None:
    context = letter_context(COMPLETE, "Maria Delgado", date(2026, 7, 5))
    assert context["date_of_loss"] == "March 14, 2025"
    assert context["letter_date"] == "July 5, 2026"  # no zero padding


# --- the gate, against a real case --------------------------------------


def _new_case(session, **facts_present: bool) -> Case:
    case = Case(
        tenant_id=TENANT,
        status=CaseStatus.QUALIFIED,
        case_type=CaseType.MVA,
        caller_name="Maria Delgado",
    )
    session.add(case)
    session.flush()
    if facts_present.get("complete", True):
        for key, value in COMPLETE.items():
            write_fact(session, case.id, FactKey(key), value, 0.9, VOICE)
    else:
        write_fact(session, case.id, FactKey.INCIDENT_STATE, "CA", 0.9, VOICE)
    session.commit()
    return case


def _grant(session, case: Case) -> None:
    session.add(
        Approval(
            tenant_id=TENANT,
            case_id=case.id,
            action=ApprovalAction.SEND_LOR,
            granted=True,
            decided_at=datetime.now(UTC),
            decided_by="operator",
        )
    )
    session.commit()


@pytest.fixture()
def case_ids() -> Iterator[list[uuid.UUID]]:
    with SessionLocal() as plain:
        if plain.get(Tenant, TENANT) is None:
            plain.add(Tenant(id=TENANT, name="Test Firm"))
            plain.commit()
    created: list[uuid.UUID] = []
    yield created
    with tenant_session() as session:
        for case_id in created:
            session.execute(delete(Case).where(Case.id == case_id))
        session.commit()


def test_generation_without_an_approval_is_refused(case_ids: list[uuid.UUID]) -> None:
    """The gate is in the domain call, not the button. No granted SEND_LOR, no
    letter -- even when every fact is present and the caller is Python."""
    with tenant_session() as session:
        case = _new_case(session)
        case_ids.append(case.id)

        with pytest.raises(NotApproved):
            generate_lor(session, case)

        assert latest_lor(session, case.id) is None
        assert session.get(Case, case.id).status is CaseStatus.QUALIFIED


def test_a_requested_but_undecided_approval_is_still_no(
    case_ids: list[uuid.UUID],
) -> None:
    """Asking is not being told yes."""
    with tenant_session() as session:
        case = _new_case(session)
        case_ids.append(case.id)
        session.add(
            Approval(tenant_id=TENANT, case_id=case.id, action=ApprovalAction.SEND_LOR)
        )
        session.commit()

        with pytest.raises(NotApproved):
            generate_lor(session, case)


def test_a_granted_approval_produces_a_real_pdf(case_ids: list[uuid.UUID]) -> None:
    with tenant_session() as session:
        case = _new_case(session)
        case_ids.append(case.id)
        _grant(session, case)

        result = generate_lor(session, case, today=date(2026, 7, 25))

        assert result.path.exists()
        assert result.path.read_bytes()[:5] == b"%PDF-"
        text = "\n".join(p.extract_text() for p in PdfReader(str(result.path)).pages)
        assert "Maria Delgado" in text
        assert "State Farm" in text
        assert "March 14, 2025" in text
        assert "To be assigned upon receipt" in text

        # ...and the case moved, with the timeline to prove it.
        assert session.get(Case, case.id).status is CaseStatus.LOR_SENT
        kinds = [
            (e.kind, (e.payload_json or {}).get("action") or (e.payload_json or {}).get("to"))
            for e in session.scalars(
                select(CaseEvent).where(CaseEvent.case_id == case.id)
            )
        ]
        assert (EventKind.HUMAN_ACTION, LOR_GENERATED) in kinds
        assert (EventKind.STATUS_CHANGED, CaseStatus.LOR_SENT.value) in kinds
        assert latest_lor(session, case.id) == result.path


def test_missing_facts_refuse_rather_than_print_blanks(
    case_ids: list[uuid.UUID],
) -> None:
    """A granted approval is not enough. An incomplete case gets a named list
    back and stays where it is -- no half-letter, no status move."""
    with tenant_session() as session:
        case = _new_case(session, complete=False)
        case_ids.append(case.id)
        _grant(session, case)

        with pytest.raises(MissingFacts) as caught:
            generate_lor(session, case)

        assert caught.value.missing == ["date_of_loss", "defendant_insurer"]
        assert latest_lor(session, case.id) is None
        assert session.get(Case, case.id).status is CaseStatus.QUALIFIED


# --- through the web surface --------------------------------------------


def test_the_download_route_serves_the_pdf_only_after_approval(
    case_ids: list[uuid.UUID],
) -> None:
    with tenant_session() as session:
        case = _new_case(session)
        case_ids.append(case.id)
        case_id = case.id

    with TestClient(app) as client:
        assert client.get(f"/cases/{case_id}/lor.pdf").status_code == 404
        # The POST refuses too: the gate is checked in the domain call.
        assert client.post(f"/cases/{case_id}/lor").status_code == 403

        # Two clicks, as every gate needs.
        client.post(f"/cases/{case_id}/approvals/SEND_LOR")
        with tenant_session() as session:
            approval_id = session.scalars(
                select(Approval).where(Approval.case_id == case_id)
            ).one().id
        client.post(f"/approvals/{approval_id}/grant")

        response = client.get(f"/cases/{case_id}/lor.pdf")
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/pdf"
        assert response.content[:5] == b"%PDF-"

        # And the case page links to it.
        assert f"/cases/{case_id}/lor.pdf" in client.get(f"/cases/{case_id}").text

    with tenant_session() as session:
        assert session.get(Case, case_id).status is CaseStatus.LOR_SENT


def test_an_incomplete_case_says_what_is_missing_instead_of_linking_a_letter(
    case_ids: list[uuid.UUID],
) -> None:
    with tenant_session() as session:
        case = _new_case(session, complete=False)
        case_ids.append(case.id)
        case_id = case.id

    with TestClient(app) as client:
        client.post(f"/cases/{case_id}/approvals/SEND_LOR")
        with tenant_session() as session:
            approval_id = session.scalars(
                select(Approval).where(Approval.case_id == case_id)
            ).one().id
        granted = client.post(f"/approvals/{approval_id}/grant")

        assert granted.status_code == 200
        assert "defendant_insurer" in granted.text
        assert "lor.pdf" not in granted.text
        assert client.get(f"/cases/{case_id}/lor.pdf").status_code == 404

    with tenant_session() as session:
        # Granted, but nothing was sent, so the status did not move.
        assert session.get(Approval, approval_id).granted is True
        assert session.get(Case, case_id).status is CaseStatus.QUALIFIED
