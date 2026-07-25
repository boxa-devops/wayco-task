"""What is this file? One vision call, one DocType, one confidence.

Classification is deliberately separate from extraction: a police report and a
medical bill are read for completely different fields, and picking the wrong
reader silently produces wrong facts. Getting the type right first, with a
confidence attached, means a low-confidence classification can be shown to a
human instead of quietly writing rubbish into `case_facts`.

The REJECT path matters as much as the happy path. A blurry photo, a 4-byte
"file", a .docx, or a model outage all end the same way: `rejected=True`, a
reason a human can read, and no facts written. An unreadable upload is a
normal event in intake, not an exception.
"""

from __future__ import annotations

import base64
import logging
from dataclasses import dataclass

import anthropic
from pydantic import BaseModel, ConfigDict, Field

from app.agent.loop import _client
from app.config import settings
from app.db.models import DocType

log = logging.getLogger(__name__)

MODEL = "claude-opus-5"
MAX_TOKENS = 2048  # thinking shares this budget; 512 truncates mid-answer
EFFORT = "low"

# What the vision API accepts. Anything else is rejected before we spend a call.
IMAGE_TYPES = frozenset(
    {"image/png", "image/jpeg", "image/gif", "image/webp"}
)
PDF_TYPE = "application/pdf"

MAX_BYTES = 10 * 1024 * 1024
"""Trust boundary. The API cap is higher; this keeps a stray 200MB scan from
becoming a memory problem before it becomes an API error."""

MIN_BYTES = 64
"""Below this it is not a document, whatever the extension claims."""

# A classification we would not act on. Below this the document is stored and
# flagged rather than extracted from.
MIN_CONFIDENCE = 0.5

_SYSTEM = """\
You are classifying a document uploaded to a personal injury law firm's intake \
system. Identify what kind of document it is.

Types:
- POLICE_REPORT: a crash or incident report from a police or sheriff's department
- INSURANCE_CARD: an auto or health insurance card
- MEDICAL_BILL: an itemised bill, statement, or explanation of benefits showing \
amounts charged
- MEDICAL_RECORD: clinical notes, discharge paperwork, imaging or visit summary \
with no billed amounts
- PHOTO_SCENE: a photograph of vehicles, property damage, or the place it happened
- PHOTO_INJURY: a photograph of an injury to a person
- PAYSTUB: a wage or earnings statement from an employer
- DL: a driver's licence or state ID
- UNKNOWN: anything else

Rules:
- A document showing dollar amounts charged for treatment is MEDICAL_BILL even \
if it also contains clinical detail.
- Set readable=false if the file is blank, too blurry to read, or not a \
document at all. Say why in one short sentence.
- Set confidence honestly. Use 0.9+ only when the document type is unmistakable."""


class Classification(BaseModel):
    """Structured output schema for the vision call."""

    model_config = ConfigDict(extra="forbid")

    doc_type: DocType = Field(description="The document type. UNKNOWN if unsure.")
    confidence: float = Field(
        description="0.0-1.0. How sure you are of the type.",
    )
    readable: bool = Field(
        description="False if the file is blank, illegible, or not a document."
    )
    note: str = Field(
        description="One short sentence: what you see, or why it is unreadable."
    )


@dataclass(frozen=True, slots=True)
class ClassifyResult:
    doc_type: DocType
    confidence: float
    rejected: bool
    reason: str

    @property
    def extractable(self) -> bool:
        return (
            not self.rejected
            and self.doc_type is not DocType.UNKNOWN
            and self.confidence >= MIN_CONFIDENCE
        )


def _reject(reason: str) -> ClassifyResult:
    return ClassifyResult(DocType.UNKNOWN, 0.0, True, reason)


def content_block(content: bytes, media_type: str) -> dict:
    """The API content block for this file. Images and PDFs take different
    shapes; everything else has already been rejected."""
    data = base64.standard_b64encode(content).decode()
    if media_type == PDF_TYPE:
        return {
            "type": "document",
            "source": {"type": "base64", "media_type": PDF_TYPE, "data": data},
        }
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": media_type, "data": data},
    }


def precheck(content: bytes, media_type: str) -> str | None:
    """Pure. The reason to reject without calling the model, or None."""
    if media_type not in IMAGE_TYPES and media_type != PDF_TYPE:
        return f"unsupported file type: {media_type}"
    if len(content) < MIN_BYTES:
        return "file is empty or truncated"
    if len(content) > MAX_BYTES:
        return f"file is larger than {MAX_BYTES // (1024 * 1024)}MB"
    return None


def classify(content: bytes, media_type: str) -> ClassifyResult:
    """Classify one upload. Never raises: an unreadable document, a bad file
    type and an API outage are all rejections with a reason attached."""
    if (bad := precheck(content, media_type)) is not None:
        return _reject(bad)

    if not settings.ANTHROPIC_API_KEY:
        return _reject("classification unavailable: no ANTHROPIC_API_KEY")

    try:
        response = _client().messages.parse(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=_SYSTEM,
            output_config={"effort": EFFORT},
            output_format=Classification,
            messages=[
                {
                    "role": "user",
                    "content": [
                        content_block(content, media_type),
                        {"type": "text", "text": "Classify this document."},
                    ],
                }
            ],
        )
    except anthropic.APIError as exc:
        # Fallback path: the document is still stored and still visible to a
        # human, it just has no type yet.
        log.error("classification failed: %s", exc)
        return _reject(f"classification failed: {exc}")

    result = response.parsed_output
    if result is None:
        return _reject("classification returned no structured output")
    if not result.readable:
        return _reject(result.note or "document is not readable")

    confidence = min(max(result.confidence, 0.0), 1.0)
    return ClassifyResult(result.doc_type, confidence, False, result.note)
