"""One entry point for a document arriving, whoever sent it.

The upload form on the case page and the inbound-SMS webhook both land here, so
there is exactly one path from bytes to facts: store -> classify -> extract ->
write facts -> DOC_RECEIVED. That last event is what closes the loop: the
follow-up state machine reads it and stops nudging.

Rejected documents still get a `documents` row and still get the event. A
firm needs to see that the claimant sent *something* blurry, otherwise the
nudges look unanswered and the claimant gets chased for a file they already
tried to send.
"""

from __future__ import annotations

import logging
import mimetypes
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy.orm import Session

from app.config import settings
from app.db.models import Case, Document, DocType, EventKind
from app.documents.classify import ClassifyResult, classify
from app.documents.extract import apply_extraction, extract_fields
from app.facts.keys import FactKey
from app.facts.store import append_event

log = logging.getLogger(__name__)

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")
MAX_NAME_LEN = 80


@dataclass(frozen=True, slots=True)
class DocumentOutcome:
    document_id: uuid.UUID
    doc_type: DocType
    confidence: float
    rejected: bool
    reason: str
    facts_written: list[FactKey] = field(default_factory=list)


def safe_name(filename: str | None) -> str:
    """Pure. A filename we are willing to put on disk."""
    stem = Path(filename or "upload").name
    cleaned = _SAFE.sub("_", stem).strip("._") or "upload"
    return cleaned[:MAX_NAME_LEN]


def guess_media_type(filename: str | None, given: str | None) -> str:
    if given:
        return given.split(";")[0].strip().lower()
    guessed, _ = mimetypes.guess_type(filename or "")
    return (guessed or "application/octet-stream").lower()


def _store(case_id: uuid.UUID, document_id: uuid.UUID, name: str, content: bytes) -> Path:
    """Write the bytes under DOCUMENTS_DIR/<case>/<doc-id>-<name>.

    ponytail: local filesystem, no object store. The path is built from a UUID
    and a scrubbed name, and the result is checked to still be inside the case
    directory -- a filename is attacker-controlled input.
    """
    base = (Path(settings.DOCUMENTS_DIR) / str(case_id)).resolve()
    base.mkdir(parents=True, exist_ok=True)
    path = (base / f"{document_id}-{name}").resolve()
    if not path.is_relative_to(base):
        raise ValueError(f"refusing to write outside {base}: {name!r}")
    path.write_bytes(content)
    return path


def receive_document(
    session: Session,
    case: Case,
    content: bytes,
    filename: str | None = None,
    media_type: str | None = None,
    received_via: str = "upload",
) -> DocumentOutcome:
    """Store, classify, extract, write facts, and record the event.

    Commits.
    """
    document_id = uuid.uuid4()
    name = safe_name(filename)
    resolved_type = guess_media_type(filename, media_type)

    # Store first. A document we could not classify is still evidence, and the
    # bytes are the one thing that cannot be recomputed later.
    path = _store(case.id, document_id, name, content)
    result: ClassifyResult = classify(content, resolved_type)

    fields: dict = {}
    written: list[FactKey] = []
    if result.extractable:
        fields = extract_fields(result.doc_type, content, resolved_type)
        written = apply_extraction(
            session,
            case.id,
            result.doc_type,
            fields,
            source_ref=f"document:{document_id}",
        )

    session.add(
        Document(
            id=document_id,
            tenant_id=case.tenant_id,
            case_id=case.id,
            doc_type=result.doc_type,
            storage_path=str(path),
            received_via=received_via,
            classified_confidence=result.confidence,
            extracted_json=fields or None,
        )
    )
    append_event(
        session,
        case,
        EventKind.DOC_RECEIVED,
        {
            # doc_type drives the follow-up state machine. A rejected document
            # stays UNKNOWN, so it does not mark anything as received.
            "doc_type": result.doc_type.value,
            "document_id": str(document_id),
            "filename": name,
            "media_type": resolved_type,
            "received_via": received_via,
            "confidence": result.confidence,
            "rejected": result.rejected,
            "reason": result.reason,
            "facts_written": [k.value for k in written],
        },
    )
    session.commit()

    log.info(
        "document %s on case %s: %s (%.2f), %d fact(s)",
        document_id,
        case.id,
        result.doc_type.value,
        result.confidence,
        len(written),
    )
    return DocumentOutcome(
        document_id=document_id,
        doc_type=result.doc_type,
        confidence=result.confidence,
        rejected=result.rejected,
        reason=result.reason,
        facts_written=written,
    )
