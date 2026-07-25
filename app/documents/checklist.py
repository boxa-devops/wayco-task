"""What is still missing from the file, and why intake should chase it.

A flat "upload everything" list gets ignored. Each rule fires only when the
facts say the document exists and would move the case -- a paystub matters when
wages are being claimed, not otherwise -- and each carries the reason, because
the reason is what goes in the SMS.

Not pure in the domain sense: it names `DocType`, which lives with the models.
It still does no I/O -- the caller passes in what has already been received.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app.db.models import DocType


@dataclass(frozen=True, slots=True)
class DocumentRequest:
    doc_type: DocType
    why: str


# (doc type, why, does this case need it). Order is chase order.
_RULES: tuple[tuple[DocType, str, Callable[[dict[str, Any]], bool]], ...] = (
    (
        DocType.MEDICAL_BILL,
        "Specials are the dominant input to case value and nothing else proves them.",
        lambda f: f.get("medical_specials_to_date") is None
        or f.get("currently_treating") is True,
    ),
    (
        DocType.MEDICAL_RECORD,
        "Records tie the injuries to the accident and show treatment continuity.",
        lambda f: bool(f.get("body_parts_injured")),
    ),
    (
        DocType.POLICE_REPORT,
        "Carries the officer's liability call and the defendant's carrier details.",
        lambda f: f.get("police_report_filed") is True,
    ),
    (
        DocType.INSURANCE_CARD,
        "Policy limits cap the case; until they are known the estimate is a guess.",
        lambda f: f.get("defendant_policy_limits") is None,
    ),
    (
        DocType.PHOTO_SCENE,
        "Liability is not clear -- scene photos are what argues it.",
        lambda f: (f.get("liability_clarity") or "").upper() != "CLEAR",
    ),
    (
        DocType.PHOTO_INJURY,
        "Visible injury documented early is worth more than the same injury described later.",
        lambda f: bool(f.get("body_parts_injured")),
    ),
    (
        DocType.PAYSTUB,
        "Wage loss is being claimed and has to be evidenced.",
        lambda f: bool(f.get("lost_wages")),
    ),
    (
        DocType.DL,
        "Identity for the retainer and the LOR.",
        lambda f: True,
    ),
)


def missing_documents(
    facts: dict[str, Any], received: set[DocType]
) -> list[DocumentRequest]:
    """The chase list: rules that fire, minus what has already come in."""
    return [
        DocumentRequest(doc_type=doc_type, why=why)
        for doc_type, why, needed in _RULES
        if doc_type not in received and needed(facts)
    ]
