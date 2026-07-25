from __future__ import annotations

import enum
import uuid
from datetime import datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Declarative base. Alembic autogenerate targets Base.metadata."""


# --- enums -------------------------------------------------------------
# Member name == value so SQLAlchemy's default (store .name) matches what
# Python code passes around.


class CaseStatus(enum.StrEnum):
    NEW = "NEW"
    SCREENING = "SCREENING"
    QUALIFIED = "QUALIFIED"
    DISQUALIFIED = "DISQUALIFIED"
    REFER_OUT = "REFER_OUT"
    TREATING = "TREATING"
    RETAINER_SENT = "RETAINER_SENT"
    SIGNED = "SIGNED"
    LOR_SENT = "LOR_SENT"


class CaseType(enum.StrEnum):
    MVA = "MVA"
    SLIP_AND_FALL = "SLIP_AND_FALL"
    PREMISES = "PREMISES"
    DOG_BITE = "DOG_BITE"
    OTHER = "OTHER"
    UNKNOWN = "UNKNOWN"


class EventKind(enum.StrEnum):
    CALL_STARTED = "CALL_STARTED"
    CALL_ENDED = "CALL_ENDED"
    TURN = "TURN"
    TOOL_CALL = "TOOL_CALL"
    FACT_WRITTEN = "FACT_WRITTEN"
    SMS_SENT = "SMS_SENT"
    SMS_RECEIVED = "SMS_RECEIVED"
    DOC_RECEIVED = "DOC_RECEIVED"
    STATUS_CHANGED = "STATUS_CHANGED"
    HUMAN_ACTION = "HUMAN_ACTION"
    APPROVAL_REQUESTED = "APPROVAL_REQUESTED"
    APPROVAL_GRANTED = "APPROVAL_GRANTED"


class FactSource(enum.StrEnum):
    """Declaration order IS the precedence order, highest first."""

    HUMAN_VERIFIED = "HUMAN_VERIFIED"
    DOCUMENT_EXTRACTION = "DOCUMENT_EXTRACTION"
    VOICE_TOOL_CALL = "VOICE_TOOL_CALL"
    TRANSCRIPT_BACKFILL = "TRANSCRIPT_BACKFILL"
    INFERRED = "INFERRED"


SOURCE_PRECEDENCE: dict[FactSource, int] = {
    s: i for i, s in enumerate(FactSource)
}
"""Lower number wins. Used by facts.resolver."""


class DocType(enum.StrEnum):
    POLICE_REPORT = "POLICE_REPORT"
    INSURANCE_CARD = "INSURANCE_CARD"
    MEDICAL_BILL = "MEDICAL_BILL"
    MEDICAL_RECORD = "MEDICAL_RECORD"
    PHOTO_SCENE = "PHOTO_SCENE"
    PHOTO_INJURY = "PHOTO_INJURY"
    DL = "DL"
    PAYSTUB = "PAYSTUB"
    UNKNOWN = "UNKNOWN"


class ApprovalAction(enum.StrEnum):
    REJECT_CASE = "REJECT_CASE"
    SEND_RETAINER = "SEND_RETAINER"
    SEND_LOR = "SEND_LOR"


class OutboxStatus(enum.StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    DONE = "DONE"
    FAILED = "FAILED"


# --- column helpers ----------------------------------------------------

_uuid_pk = lambda: mapped_column(  # noqa: E731
    UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
)


def _pg_enum(py_enum: type[enum.Enum], name: str) -> Enum:
    return Enum(py_enum, name=name, native_enum=True, validate_strings=True)


def _created_at() -> Mapped[datetime]:
    return mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


# --- tables ------------------------------------------------------------

# Tables carrying tenant_id that get an RLS policy. The migration reads this
# list so adding a tenant table can't silently skip its policy.
RLS_TABLES = ("cases", "case_events", "case_facts", "documents", "approvals")


class Tenant(Base):
    __tablename__ = "tenants"

    id: Mapped[uuid.UUID] = _uuid_pk()
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    created_at: Mapped[datetime] = _created_at()


class Case(Base):
    __tablename__ = "cases"

    id: Mapped[uuid.UUID] = _uuid_pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False
    )
    status: Mapped[CaseStatus] = mapped_column(
        _pg_enum(CaseStatus, "case_status"), nullable=False, default=CaseStatus.NEW
    )
    case_type: Mapped[CaseType] = mapped_column(
        _pg_enum(CaseType, "case_type"), nullable=False, default=CaseType.UNKNOWN
    )
    created_at: Mapped[datetime] = _created_at()
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )
    caller_phone: Mapped[str | None] = mapped_column(String(32))
    caller_name: Mapped[str | None] = mapped_column(String(200))

    __table_args__ = (Index("ix_cases_tenant_status", "tenant_id", "status"),)


class CaseEvent(Base):
    """Append-only call/case timeline. Never UPDATE, never DELETE."""

    __tablename__ = "case_events"

    id: Mapped[uuid.UUID] = _uuid_pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False
    )
    case_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("cases.id", ondelete="CASCADE"), nullable=False
    )
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    kind: Mapped[EventKind] = mapped_column(
        _pg_enum(EventKind, "event_kind"), nullable=False
    )
    payload_json: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    created_at: Mapped[datetime] = _created_at()

    __table_args__ = (
        UniqueConstraint("case_id", "seq", name="uq_case_events_case_seq"),
    )


class CaseFact(Base):
    """Append-only. Multiple rows per (case_id, key) is the point --
    the resolver picks a winner by source precedence and flags conflicts."""

    __tablename__ = "case_facts"

    id: Mapped[uuid.UUID] = _uuid_pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False
    )
    case_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("cases.id", ondelete="CASCADE"), nullable=False
    )
    key: Mapped[str] = mapped_column(String(100), nullable=False)
    value_json: Mapped[dict] = mapped_column(JSONB, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    source: Mapped[FactSource] = mapped_column(
        _pg_enum(FactSource, "fact_source"), nullable=False
    )
    source_ref: Mapped[str | None] = mapped_column(String(200))
    observed_at: Mapped[datetime] = _created_at()

    __table_args__ = (Index("ix_case_facts_case_key", "case_id", "key"),)


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[uuid.UUID] = _uuid_pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False
    )
    case_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("cases.id", ondelete="CASCADE"), nullable=False
    )
    doc_type: Mapped[DocType] = mapped_column(
        _pg_enum(DocType, "doc_type"), nullable=False, default=DocType.UNKNOWN
    )
    storage_path: Mapped[str] = mapped_column(String(500), nullable=False)
    received_via: Mapped[str | None] = mapped_column(String(50))
    classified_confidence: Mapped[float | None] = mapped_column(Float)
    extracted_json: Mapped[dict | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = _created_at()

    __table_args__ = (Index("ix_documents_case", "case_id"),)


class Approval(Base):
    """Human gate for REJECT_CASE / SEND_RETAINER / SEND_LOR.
    granted is NULL until a human decides."""

    __tablename__ = "approvals"

    id: Mapped[uuid.UUID] = _uuid_pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False
    )
    case_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("cases.id", ondelete="CASCADE"), nullable=False
    )
    action: Mapped[ApprovalAction] = mapped_column(
        _pg_enum(ApprovalAction, "approval_action"), nullable=False
    )
    requested_at: Mapped[datetime] = _created_at()
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    decided_by: Mapped[str | None] = mapped_column(String(200))
    granted: Mapped[bool | None] = mapped_column(Boolean)
    note: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (Index("ix_approvals_case", "case_id"),)


class Outbox(Base):
    """Async work queue. A table plus a worker function -- no Celery, no Redis."""

    __tablename__ = "outbox"

    id: Mapped[uuid.UUID] = _uuid_pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False
    )
    task_type: Mapped[str] = mapped_column(String(100), nullable=False)
    payload_json: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    run_after: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    status: Mapped[OutboxStatus] = mapped_column(
        _pg_enum(OutboxStatus, "outbox_status"),
        nullable=False,
        default=OutboxStatus.PENDING,
    )
    last_error: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (Index("ix_outbox_claim", "status", "run_after"),)


class Provider(Base):
    """Seeded fake provider network. Global, not tenant-scoped."""

    __tablename__ = "providers"

    id: Mapped[uuid.UUID] = _uuid_pk()
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    specialty: Mapped[str] = mapped_column(String(100), nullable=False)
    city: Mapped[str] = mapped_column(String(100), nullable=False)
    state: Mapped[str] = mapped_column(String(2), nullable=False)
    lat: Mapped[float] = mapped_column(Float, nullable=False)
    lng: Mapped[float] = mapped_column(Float, nullable=False)
    accepts_lop: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
