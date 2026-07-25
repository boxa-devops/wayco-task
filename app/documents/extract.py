"""Per-type field extraction, and the write into `case_facts`.

Each document type gets its own small Pydantic schema and its own map from
field name to FactKey. That is the same discipline as `agent/tools.py`: the
model fills in a narrow, validated shape, and the mapping to the fact
vocabulary is Python. There is no "read the document and tell me everything"
call.

The one that pays for the whole module is MEDICAL_BILL -> `billed_total` ->
`medical_specials_to_date` at source=DOCUMENT_EXTRACTION. Medical specials are
the dominant input to `domain.settlement.estimate`, and DOCUMENT_EXTRACTION
outranks VOICE_TOOL_CALL in the resolver -- so a bill that contradicts what the
caller guessed on the phone wins, the guess is kept and flagged as a conflict,
and the settlement range moves. That chain is the product.

`extract_fields` is the model call; `apply_extraction` is the fact write. They
are separate so the write path can be tested without an API key.
"""

from __future__ import annotations

import logging
import uuid
from datetime import date
from typing import Any

import anthropic
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.agent.loop import _client
from app.config import settings
from app.db.models import DocType, FactSource
from app.documents.classify import content_block
from app.facts.keys import FactKey
from app.facts.store import write_fact

log = logging.getLogger(__name__)

MODEL = "claude-opus-5"
MAX_TOKENS = 4096
EFFORT = "low"

MAX_CONFIDENCE = 0.95
"""A document read by a model is strong evidence, not certainty. Only
HUMAN_VERIFIED gets to be sure."""

DEFAULT_CONFIDENCE = 0.85


class _Extracted(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confidence: float = Field(
        description=(
            "0.0-1.0. How legible and unambiguous the fields you filled in "
            "were. Drop it when you inferred rather than read."
        )
    )


class MedicalBillFields(_Extracted):
    """The bill. `billed_total` is the number that moves case value."""

    billed_total: int | None = Field(
        None,
        description=(
            "Total amount CHARGED in whole dollars, before insurance "
            "adjustments or payments. This is the billed total, not the "
            "patient balance and not the insurer-allowed amount. Omit if the "
            "document does not state a total."
        ),
    )
    provider_name: str | None = Field(
        None, description="The clinic, hospital, or practice that billed."
    )
    first_service_date: date | None = Field(
        None, description="Earliest date of service on the bill, YYYY-MM-DD."
    )
    last_service_date: date | None = Field(
        None, description="Latest date of service on the bill, YYYY-MM-DD."
    )


class MedicalRecordFields(_Extracted):
    body_parts_injured: list[str] | None = Field(
        None, description="Body parts named as injured, e.g. ['neck', 'lower back']."
    )
    imaging_done: bool | None = Field(
        None, description="Does the record mention an X-ray, MRI, or CT?"
    )
    surgery_recommended: bool | None = Field(
        None,
        description="Does a provider recommend surgery? Not whether it happened.",
    )
    last_treatment_date: date | None = Field(
        None, description="Most recent visit date in the record, YYYY-MM-DD."
    )
    provider_name: str | None = Field(None, description="Treating provider or facility.")


class PoliceReportFields(_Extracted):
    report_number: str | None = Field(None, description="The report or case number.")
    date_of_loss: date | None = Field(
        None, description="Date of the crash or incident, YYYY-MM-DD."
    )
    incident_state: str | None = Field(
        None, description="Two-letter state code where it happened."
    )
    incident_city: str | None = Field(None, description="City where it happened.")
    cited_by_police: bool | None = Field(
        None,
        description=(
            "True only if the report shows a citation issued to OUR claimant. "
            "A citation issued to the other driver is not this field."
        ),
    )
    independent_witnesses: bool | None = Field(
        None, description="Does the report list any witness who is not an occupant?"
    )


class InsuranceCardFields(_Extracted):
    """A card is ambiguous about whose it is, so the prompt makes the model say
    so and only the defendant reading is mapped to a fact."""

    insurer_name: str | None = Field(None, description="The insurance company name.")
    belongs_to_at_fault_party: bool | None = Field(
        None,
        description=(
            "True if the document itself indicates this is the AT-FAULT "
            "driver's policy. Leave unset if you cannot tell from the document."
        ),
    )
    bodily_injury_limit_per_person: int | None = Field(
        None,
        description=(
            "Per-person bodily injury limit in whole dollars, if printed. "
            "Cards often omit it -- omit the field rather than guessing."
        ),
    )


# The reader per type. A type absent here is stored and shown but not read:
# PAYSTUB states gross pay, which is not lost wages, and turning one into the
# other is a calculation a human does. PHOTO_* and DL carry no extractable
# facts in this build.
EXTRACTORS: dict[DocType, type[_Extracted]] = {
    DocType.MEDICAL_BILL: MedicalBillFields,
    DocType.MEDICAL_RECORD: MedicalRecordFields,
    DocType.POLICE_REPORT: PoliceReportFields,
    DocType.INSURANCE_CARD: InsuranceCardFields,
}

FACT_KEYS: dict[DocType, dict[str, FactKey]] = {
    DocType.MEDICAL_BILL: {
        "billed_total": FactKey.MEDICAL_SPECIALS_TO_DATE,
        "provider_name": FactKey.TREATING_PROVIDER,
        "first_service_date": FactKey.FIRST_TREATMENT_DATE,
        "last_service_date": FactKey.LAST_TREATMENT_DATE,
    },
    DocType.MEDICAL_RECORD: {
        "body_parts_injured": FactKey.BODY_PARTS_INJURED,
        "imaging_done": FactKey.IMAGING_DONE,
        "surgery_recommended": FactKey.SURGERY_RECOMMENDED,
        "last_treatment_date": FactKey.LAST_TREATMENT_DATE,
        "provider_name": FactKey.TREATING_PROVIDER,
    },
    DocType.POLICE_REPORT: {
        "report_number": FactKey.POLICE_REPORT_NUMBER,
        "date_of_loss": FactKey.DATE_OF_LOSS,
        "incident_state": FactKey.INCIDENT_STATE,
        "incident_city": FactKey.INCIDENT_CITY,
        "cited_by_police": FactKey.CITED_BY_POLICE,
        "independent_witnesses": FactKey.INDEPENDENT_WITNESSES,
    },
    DocType.INSURANCE_CARD: {
        "insurer_name": FactKey.DEFENDANT_INSURER,
        "bodily_injury_limit_per_person": FactKey.DEFENDANT_POLICY_LIMITS,
    },
}

_SYSTEM = """\
You are reading a {doc_type} uploaded to a personal injury law firm.

Extract only what the document actually states. Rules:
- If a field is not on the document, leave it out. Never infer, never estimate,
  never fill a field from what is typical.
- Dollar amounts are whole dollars, no cents, no separators.
- Dates are YYYY-MM-DD.
- Set confidence honestly; it is capped when stored either way."""


def extract_fields(
    doc_type: DocType, content: bytes, media_type: str
) -> dict[str, Any]:
    """Read one document. Returns the fields the model could fill in, or {}.

    Never raises: an API failure means the document is stored and classified
    with nothing extracted, which is strictly better than no document.
    """
    schema = EXTRACTORS.get(doc_type)
    if schema is None:
        return {}
    if not settings.ANTHROPIC_API_KEY:
        log.warning("no ANTHROPIC_API_KEY; skipping extraction for %s", doc_type)
        return {}

    try:
        response = _client().messages.parse(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=_SYSTEM.format(doc_type=doc_type.value),
            output_config={"effort": EFFORT},
            output_format=schema,
            messages=[
                {
                    "role": "user",
                    "content": [
                        content_block(content, media_type),
                        {
                            "type": "text",
                            "text": "Extract the fields from this document.",
                        },
                    ],
                }
            ],
        )
    except anthropic.APIError as exc:
        log.error("extraction failed for %s: %s", doc_type, exc)
        return {}

    parsed = response.parsed_output
    if parsed is None:
        log.warning("extraction returned no structured output for %s", doc_type)
        return {}
    return parsed.model_dump(exclude_none=True)


def apply_extraction(
    session: Session,
    case_id: uuid.UUID,
    doc_type: DocType,
    fields: dict[str, Any],
    source_ref: str,
) -> list[FactKey]:
    """Append every extracted field that maps to a FactKey.

    Append-only, source=DOCUMENT_EXTRACTION. Nothing is overwritten and no
    conflict is resolved here -- `facts.resolver` does that, and a document
    disagreeing with the caller is exactly the signal we want to keep.

    The caller commits.
    """
    mapping = FACT_KEYS.get(doc_type, {})
    if not mapping:
        return []

    confidence = min(
        float(fields.get("confidence", DEFAULT_CONFIDENCE)), MAX_CONFIDENCE
    )
    confidence = max(confidence, 0.0)

    # An insurance card that does not say whose policy it is must not be
    # written as the defendant's -- policy limits cap the whole case.
    if doc_type is DocType.INSURANCE_CARD and not fields.get(
        "belongs_to_at_fault_party"
    ):
        log.info("insurance card not identified as the at-fault party's; no facts")
        return []

    written: list[FactKey] = []
    for field, key in mapping.items():
        value = fields.get(field)
        if value is None or value == [] or value == "":
            continue
        write_fact(
            session,
            case_id,
            key,
            value,
            confidence,
            FactSource.DOCUMENT_EXTRACTION,
            source_ref=source_ref,
        )
        written.append(key)
    return written
