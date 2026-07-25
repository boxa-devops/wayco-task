"""Tool-call -> fact-write mapping. No database: the handlers are exercised
with write_fact patched out, which is where the logic actually lives.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.agent import tools
from app.agent.tools import (
    TOOLS,
    FactTool,
    RecordIncident,
    RecordInjury,
    UnknownTool,
    dispatch,
    normalize_phone,
    tool_schemas,
)
from app.db.models import FactSource
from app.facts.keys import FactKey

CASE = SimpleNamespace(id=uuid.UUID("44444444-4444-4444-4444-444444444444"))


@pytest.fixture()
def written(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """Capture write_fact calls instead of hitting Postgres."""
    calls: list[tuple] = []

    def _capture(session, case_id, key, value, confidence, source, source_ref=None):
        calls.append((key, value, confidence, source, source_ref))

    monkeypatch.setattr(tools, "write_fact", _capture)
    return calls


def test_unanswered_fields_are_not_written() -> None:
    tool = RecordInjury(confidence=0.9, body_parts=["neck"], er_visited=True)
    assert dict(tool.facts()) == {
        FactKey.BODY_PARTS_INJURED: ["neck"],
        FactKey.ER_VISITED: True,
    }


def test_false_is_a_fact_not_a_blank() -> None:
    """"No, no ambulance" is real signal. A truthiness check would drop it."""
    tool = RecordInjury(confidence=0.9, ambulance_taken=False, surgery_recommended=False)
    assert dict(tool.facts()) == {
        FactKey.AMBULANCE_TAKEN: False,
        FactKey.SURGERY_RECOMMENDED: False,
    }


def test_every_mapped_field_exists_on_its_tool() -> None:
    for tool in TOOLS:
        if not issubclass(tool, FactTool):
            continue
        for field in tool.fact_keys:
            assert field in tool.model_fields, f"{tool.name}.{field}"


def test_schemas_cover_every_tool_and_carry_a_description() -> None:
    schemas = tool_schemas()
    assert {s["name"] for s in schemas} == {t.name for t in TOOLS}
    assert all(s["description"] for s in schemas)


@pytest.mark.parametrize("confidence", [-0.1, 1.1])
def test_confidence_is_bounded(confidence: float) -> None:
    with pytest.raises(ValidationError):
        RecordIncident(confidence=confidence, city="Austin")


def test_unknown_field_is_rejected() -> None:
    """extra='forbid' -- a hallucinated field must fail loudly, not vanish."""
    with pytest.raises(ValidationError):
        RecordIncident(confidence=0.9, favourite_colour="blue")


def test_dispatch_writes_facts_as_voice_tool_call(written: list[tuple]) -> None:
    outcome = dispatch(
        None,
        CASE,
        "record_treatment",
        {
            "confidence": 0.8,
            "currently_treating": True,
            "provider_name": "Austin Spine",
        },
    )
    assert written == [
        (FactKey.CURRENTLY_TREATING, True, 0.8, FactSource.VOICE_TOOL_CALL, "record_treatment"),
        (FactKey.TREATING_PROVIDER, "Austin Spine", 0.8, FactSource.VOICE_TOOL_CALL, "record_treatment"),
    ]
    assert not outcome.is_error


def test_representation_disqualifier_writes_its_fact(written: list[tuple]) -> None:
    outcome = dispatch(
        None,
        CASE,
        "flag_disqualifier",
        {
            "confidence": 1.0,
            "reason": "ALREADY_REPRESENTED",
            "evidence_quote": "I already have a lawyer on this.",
        },
    )
    assert outcome.disqualifier == "ALREADY_REPRESENTED"
    assert written == [
        (FactKey.ALREADY_REPRESENTED, True, 1.0, FactSource.VOICE_TOOL_CALL, "flag_disqualifier")
    ]


def test_other_disqualifiers_flag_without_inventing_a_fact(written: list[tuple]) -> None:
    outcome = dispatch(
        None,
        CASE,
        "flag_disqualifier",
        {
            "confidence": 0.9,
            "reason": "CALLER_AT_FAULT",
            "evidence_quote": "I rear-ended him.",
        },
    )
    assert outcome.disqualifier == "CALLER_AT_FAULT"
    assert written == []


def test_transfer_requests_nothing_and_flags(written: list[tuple]) -> None:
    outcome = dispatch(
        None, CASE, "request_human_transfer", {"reason": "Caller is distressed."}
    )
    assert outcome.transfer_requested
    assert written == []


def test_unknown_tool_raises() -> None:
    with pytest.raises(UnknownTool):
        dispatch(None, CASE, "extract_everything", {})


# --- contact ------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("512-555-0134", "+15125550134"),
        ("(512) 555 0134", "+15125550134"),
        ("1 512 555 0134", "+15125550134"),
        ("+1 512 555 0134", "+15125550134"),
        ("555-0134", None),
        ("00 44 20 7946 0958", None),
    ],
)
def test_phone_normalisation(raw: str, expected: str | None) -> None:
    assert normalize_phone(raw) == expected


def test_contact_writes_facts_and_projects_onto_the_case(written: list[tuple]) -> None:
    case = SimpleNamespace(id=CASE.id, caller_name=None, caller_phone=None)
    outcome = dispatch(
        None,
        case,
        "record_contact",
        {"confidence": 0.9, "full_name": "  Marcus Bell ", "phone": "(512) 555-0134"},
    )
    assert not outcome.is_error
    assert dict((k, v) for k, v, *_ in written) == {
        FactKey.CLAIMANT_NAME: "  Marcus Bell ",
        FactKey.CLAIMANT_PHONE: "+15125550134",
    }
    # request_documents and the LOR read the columns, not the facts.
    assert case.caller_name == "Marcus Bell"
    assert case.caller_phone == "+15125550134"


def test_unusable_phone_is_rejected_and_nothing_is_written(
    written: list[tuple],
) -> None:
    case = SimpleNamespace(id=CASE.id, caller_name=None, caller_phone=None)
    outcome = dispatch(
        None, case, "record_contact", {"confidence": 0.9, "phone": "five five five"}
    )
    assert outcome.is_error
    assert written == []
    assert case.caller_phone is None
