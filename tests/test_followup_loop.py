"""The follow-up loop against the real database and the real outbox.

What has to hold, and would be a compliance problem if it did not:
  * never more than two nudges per document,
  * nothing at all after the claimant texts STOP,
  * a document that arrives cancels the rest of its own chase.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select

from app.comms.followup import (
    ESCALATE_AFTER,
    MAX_NUDGES,
    NUDGE_1_AFTER,
    NUDGE_2_AFTER,
    DocState,
    document_states,
    request_documents,
    run_due_followups,
)
from app.comms.sms import FakeSmsClient, SmsOptedOut, record_inbound
from app.db.models import (
    Case,
    CaseEvent,
    CaseStatus,
    CaseType,
    DocType,
    EventKind,
    FactSource,
    Tenant,
)
from app.db.session import tenant_session
from app.config import settings
from app.facts.keys import FactKey
from app.facts.store import append_event, write_fact

T0 = datetime(2026, 7, 25, 9, 0, tzinfo=UTC)


@pytest.fixture()
def case() -> Case:
    """A treating MVA claimant with a phone number, so documents are owed."""
    tenant_id = uuid.UUID(settings.DEFAULT_TENANT_ID)
    with tenant_session() as session:
        if session.get(Tenant, tenant_id) is None:
            session.add(Tenant(id=tenant_id, name="Demo Firm"))
            session.flush()
        row = Case(
            tenant_id=tenant_id,
            status=CaseStatus.SCREENING,
            case_type=CaseType.MVA,
            caller_name="Follow-up Test",
            caller_phone="+13105550000",
        )
        session.add(row)
        session.commit()
        for key, value in (
            (FactKey.POLICE_REPORT_FILED, True),
            (FactKey.BODY_PARTS_INJURED, ["neck"]),
            (FactKey.CURRENTLY_TREATING, True),
        ):
            write_fact(session, row.id, key, value, 0.9, FactSource.VOICE_TOOL_CALL)
        session.commit()
        yield row


def _sms(session, case_id: uuid.UUID) -> list[dict]:
    return [
        e.payload_json
        for e in session.scalars(
            select(CaseEvent)
            .where(CaseEvent.case_id == case_id, CaseEvent.kind == EventKind.SMS_SENT)
            .order_by(CaseEvent.seq)
        )
    ]


def _nudges(session, case_id: uuid.UUID, doc: DocType) -> list[str]:
    return [
        p["stage"]
        for p in _sms(session, case_id)
        if p.get("doc_type") == doc.value and p["stage"].startswith("NUDGED")
    ]


def test_the_whole_chase_runs_and_then_stops(case: Case) -> None:
    with tenant_session() as session:
        row = session.get(Case, case.id)

        outcome = request_documents(session, row, now=T0)
        assert DocType.POLICE_REPORT in outcome.requested
        assert len(_sms(session, case.id)) == len(outcome.requested)

        states = document_states(session, row)
        assert all(s is DocState.REQUESTED for s in states.values())

        # One text per document, and only the initial ask so far.
        assert _nudges(session, case.id, DocType.POLICE_REPORT) == []

        run_due_followups(session, now=T0 + NUDGE_1_AFTER + timedelta(minutes=1))
        assert _nudges(session, case.id, DocType.POLICE_REPORT) == ["NUDGED_1"]
        assert (
            document_states(session, row)[DocType.POLICE_REPORT] is DocState.NUDGED_1
        )

        run_due_followups(session, now=T0 + NUDGE_2_AFTER + timedelta(minutes=1))
        assert _nudges(session, case.id, DocType.POLICE_REPORT) == [
            "NUDGED_1",
            "NUDGED_2",
        ]

        run_due_followups(session, now=T0 + ESCALATE_AFTER + timedelta(minutes=1))
        assert (
            document_states(session, row)[DocType.POLICE_REPORT]
            is DocState.ESCALATED_TO_HUMAN
        )

        # The cap: two nudges, whatever else happens.
        for doc in document_states(session, row):
            assert len(_nudges(session, case.id, doc)) <= MAX_NUDGES

        # And nothing further, however many times the worker runs.
        before = len(_sms(session, case.id))
        run_due_followups(session, now=T0 + timedelta(days=30))
        assert len(_sms(session, case.id)) == before


def test_a_received_document_cancels_its_own_nudges(case: Case) -> None:
    with tenant_session() as session:
        row = session.get(Case, case.id)
        request_documents(session, row, now=T0)

        append_event(
            session,
            row,
            EventKind.DOC_RECEIVED,
            {"doc_type": DocType.POLICE_REPORT.value, "document_id": "test"},
        )
        session.commit()

        run_due_followups(session, now=T0 + ESCALATE_AFTER + timedelta(minutes=1))

        assert _nudges(session, case.id, DocType.POLICE_REPORT) == []
        assert (
            document_states(session, row)[DocType.POLICE_REPORT] is DocState.RECEIVED
        )
        # Its neighbours were still chased -- one arrival is not a free pass.
        assert _nudges(session, case.id, DocType.MEDICAL_BILL)


def test_stop_ends_every_send_for_that_case(case: Case) -> None:
    with tenant_session() as session:
        row = session.get(Case, case.id)
        request_documents(session, row, now=T0)
        sent_before_stop = len(_sms(session, case.id))

        record_inbound(session, row, "+13105550000", "STOP")
        session.commit()

        # The scheduled nudges become no-ops...
        run_due_followups(session, now=T0 + ESCALATE_AFTER + timedelta(minutes=1))
        assert len(_sms(session, case.id)) == sent_before_stop

        # ...a fresh request sends nothing...
        outcome = request_documents(session, row, now=T0 + timedelta(days=1))
        assert outcome.requested == []
        assert outcome.reason_codes == ["claimant_opted_out"]

        # ...and the client itself refuses, so no future caller can bypass it.
        with pytest.raises(SmsOptedOut):
            FakeSmsClient(session, row).send("+13105550000", "one more thing")


def test_a_case_with_no_phone_number_is_not_chased(case: Case) -> None:
    with tenant_session() as session:
        row = session.get(Case, case.id)
        row.caller_phone = None
        session.commit()

        outcome = request_documents(session, row, now=T0)
    assert outcome.requested == []
    assert outcome.reason_codes == ["no_caller_phone"]


def test_requesting_twice_does_not_text_twice(case: Case) -> None:
    with tenant_session() as session:
        row = session.get(Case, case.id)
        first = request_documents(session, row, now=T0)
        sent = len(_sms(session, case.id))

        second = request_documents(session, row, now=T0 + timedelta(minutes=5))

    assert second.requested == []
    assert set(second.skipped) == set(first.requested)
    assert sent == len(first.requested)
