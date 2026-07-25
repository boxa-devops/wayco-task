"""initial schema + tenant RLS

Revision ID: 0001
Revises:
Create Date: 2026-07-25

"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op
from app.db.models import RLS_TABLES
from app.db.session import APP_ROLE

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

# Reads the GUC set by tenant_session(). `true` => missing_ok, so an
# unscoped session sees zero rows instead of erroring.
_TENANT_PREDICATE = "tenant_id = nullif(current_setting('app.tenant_id', true), '')::uuid"


def _enum(name: str, *values: str) -> postgresql.ENUM:
    # create_type=False: the enums are created once, up front, in upgrade().
    return postgresql.ENUM(*values, name=name, create_type=False)


def upgrade() -> None:
    for name, values in _ENUMS.items():
        postgresql.ENUM(*values, name=name).create(op.get_bind(), checkfirst=True)

    op.create_table(
        "tenants",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )

    op.create_table(
        "cases",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False),
        sa.Column("status", _enum("case_status"), nullable=False),
        sa.Column("case_type", _enum("case_type"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("caller_phone", sa.String(32)),
        sa.Column("caller_name", sa.String(200)),
    )
    op.create_index("ix_cases_tenant_status", "cases", ["tenant_id", "status"])

    op.create_table(
        "case_events",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False),
        sa.Column("case_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("cases.id", ondelete="CASCADE"), nullable=False),
        sa.Column("seq", sa.Integer, nullable=False),
        sa.Column("kind", _enum("event_kind"), nullable=False),
        sa.Column("payload_json", postgresql.JSONB, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint("case_id", "seq", name="uq_case_events_case_seq"),
    )

    op.create_table(
        "case_facts",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False),
        sa.Column("case_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("cases.id", ondelete="CASCADE"), nullable=False),
        sa.Column("key", sa.String(100), nullable=False),
        sa.Column("value_json", postgresql.JSONB, nullable=False),
        sa.Column("confidence", sa.Float, nullable=False),
        sa.Column("source", _enum("fact_source"), nullable=False),
        sa.Column("source_ref", sa.String(200)),
        sa.Column("observed_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    # No unique constraint on (case_id, key) -- append-only, many rows per key.
    op.create_index("ix_case_facts_case_key", "case_facts", ["case_id", "key"])

    op.create_table(
        "documents",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False),
        sa.Column("case_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("cases.id", ondelete="CASCADE"), nullable=False),
        sa.Column("doc_type", _enum("doc_type"), nullable=False),
        sa.Column("storage_path", sa.String(500), nullable=False),
        sa.Column("received_via", sa.String(50)),
        sa.Column("classified_confidence", sa.Float),
        sa.Column("extracted_json", postgresql.JSONB),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_documents_case", "documents", ["case_id"])

    op.create_table(
        "approvals",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False),
        sa.Column("case_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("cases.id", ondelete="CASCADE"), nullable=False),
        sa.Column("action", _enum("approval_action"), nullable=False),
        sa.Column("requested_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("decided_at", sa.DateTime(timezone=True)),
        sa.Column("decided_by", sa.String(200)),
        sa.Column("granted", sa.Boolean),
        sa.Column("note", sa.Text),
    )
    op.create_index("ix_approvals_case", "approvals", ["case_id"])

    op.create_table(
        "outbox",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False),
        sa.Column("task_type", sa.String(100), nullable=False),
        sa.Column("payload_json", postgresql.JSONB, nullable=False),
        sa.Column("run_after", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("attempts", sa.Integer, nullable=False),
        sa.Column("status", _enum("outbox_status"), nullable=False),
        sa.Column("last_error", sa.Text),
    )
    op.create_index("ix_outbox_claim", "outbox", ["status", "run_after"])

    op.create_table(
        "providers",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("specialty", sa.String(100), nullable=False),
        sa.Column("city", sa.String(100), nullable=False),
        sa.Column("state", sa.String(2), nullable=False),
        sa.Column("lat", sa.Float, nullable=False),
        sa.Column("lng", sa.Float, nullable=False),
        sa.Column("accepts_lop", sa.Boolean, nullable=False),
    )

    for table in RLS_TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        # FORCE matters: without it the table owner bypasses RLS entirely
        # and the isolation is theatre.
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
        op.execute(
            f"CREATE POLICY tenant_isolation ON {table} "
            f"USING ({_TENANT_PREDICATE}) WITH CHECK ({_TENANT_PREDICATE})"
        )

    # The connection role is the bootstrap superuser, and superusers bypass
    # RLS unconditionally -- FORCE does not help. So queries run as this
    # unprivileged role instead (SET LOCAL ROLE, see db/session.py).
    # NOLOGIN: it is never connected to directly, only switched into.
    op.execute(
        f"DO $$ BEGIN "
        f"  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = '{APP_ROLE}') THEN "
        f"    CREATE ROLE {APP_ROLE} NOLOGIN; "
        f"  END IF; "
        f"END $$;"
    )
    op.execute(f"GRANT USAGE ON SCHEMA public TO {APP_ROLE}")
    op.execute(
        f"GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO {APP_ROLE}"
    )


def downgrade() -> None:
    op.execute(
        f"DO $$ BEGIN "
        f"  IF EXISTS (SELECT FROM pg_roles WHERE rolname = '{APP_ROLE}') THEN "
        f"    REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {APP_ROLE}; "
        f"    REVOKE USAGE ON SCHEMA public FROM {APP_ROLE}; "
        f"  END IF; "
        f"END $$;"
    )
    for table in RLS_TABLES:
        op.execute(f"DROP POLICY IF EXISTS tenant_isolation ON {table}")
    for table in ("providers", "outbox", "approvals", "documents", "case_facts", "case_events", "cases", "tenants"):
        op.drop_table(table)
    for name in _ENUMS:
        postgresql.ENUM(name=name).drop(op.get_bind(), checkfirst=True)
    op.execute(f"DROP ROLE IF EXISTS {APP_ROLE}")


_ENUMS: dict[str, tuple[str, ...]] = {
    "case_status": (
        "NEW", "SCREENING", "QUALIFIED", "DISQUALIFIED", "REFER_OUT",
        "TREATING", "RETAINER_SENT", "SIGNED", "LOR_SENT",
    ),
    "case_type": ("MVA", "SLIP_AND_FALL", "PREMISES", "DOG_BITE", "OTHER", "UNKNOWN"),
    "event_kind": (
        "CALL_STARTED", "CALL_ENDED", "TURN", "TOOL_CALL", "FACT_WRITTEN",
        "SMS_SENT", "SMS_RECEIVED", "DOC_RECEIVED", "STATUS_CHANGED",
        "HUMAN_ACTION", "APPROVAL_REQUESTED", "APPROVAL_GRANTED",
    ),
    "fact_source": (
        "HUMAN_VERIFIED", "DOCUMENT_EXTRACTION", "VOICE_TOOL_CALL",
        "TRANSCRIPT_BACKFILL", "INFERRED",
    ),
    "doc_type": (
        "POLICE_REPORT", "INSURANCE_CARD", "MEDICAL_BILL", "MEDICAL_RECORD",
        "PHOTO_SCENE", "PHOTO_INJURY", "DL", "PAYSTUB", "UNKNOWN",
    ),
    "approval_action": ("REJECT_CASE", "SEND_RETAINER", "SEND_LOR"),
    "outbox_status": ("PENDING", "RUNNING", "DONE", "FAILED"),
}
