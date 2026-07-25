"""The document-gathering loop: what we need, who we asked, and when to stop.

Three pieces, deliberately separated:

- `required_documents` is a **pure** function of the case type and the resolved
  facts. Nothing is hard-coded per case: a case with no police report is never
  chased for one, and a claimant who is not treating is not chased for bills
  that do not exist yet.
- The per-document state machine is a **fold over the case timeline**
  (REQUESTED -> NUDGED_1 -> NUDGED_2 -> ESCALATED_TO_HUMAN -> RECEIVED). There
  is no status column: the events already say what happened, and deriving the
  state from them means it cannot drift from the audit trail.
- The schedule is three rows in the `outbox` table, claimed by
  `run_due_followups`. A table plus a worker function -- no Celery, no Redis.

Two hard limits, both enforced at the point of sending: never more than two
nudges per document, and never anything at all after the claimant texts STOP.
"""

from __future__ import annotations

import enum
import logging
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.comms.sms import SmsOptedOut, get_sms_client, opted_out
from app.db.models import (
    Case,
    CaseEvent,
    CaseType,
    DocType,
    EventKind,
    Outbox,
    OutboxStatus,
)
from app.documents.checklist import missing_documents
from app.facts.resolver import resolve
from app.facts.store import append_event

log = logging.getLogger(__name__)

TASK_TYPE = "followup_nudge"

# The schedule, measured from the initial request. Two nudges, then a human --
# a third nudge is noise, and a document nobody will send is a phone call.
NUDGE_1_AFTER = timedelta(hours=4)
NUDGE_2_AFTER = timedelta(hours=24)
ESCALATE_AFTER = timedelta(hours=48)
MAX_NUDGES = 2


class DocState(enum.StrEnum):
    NOT_REQUESTED = "NOT_REQUESTED"
    REQUESTED = "REQUESTED"
    NUDGED_1 = "NUDGED_1"
    NUDGED_2 = "NUDGED_2"
    ESCALATED_TO_HUMAN = "ESCALATED_TO_HUMAN"
    RECEIVED = "RECEIVED"


# Received outranks everything: a document that arrived is done, whatever
# nudges were in flight when it landed.
_STATE_RANK: dict[DocState, int] = {s: i for i, s in enumerate(DocState)}

NUDGE_STAGES: tuple[DocState, ...] = (DocState.NUDGED_1, DocState.NUDGED_2)

ESCALATION = "document_escalated"
"""Payload marker on the HUMAN_ACTION event. ponytail: EventKind has no
DOCUMENT_ESCALATED member and adding one is a schema change, which needs
sign-off. HUMAN_ACTION plus this marker carries the same information."""

_DOC_VALUES = {d.value for d in DocType}
_STATE_VALUES = {s.value for s in DocState}
_NUDGE_VALUES = {s.value for s in NUDGE_STAGES}


# --- message copy ------------------------------------------------------
# Plain nouns a claimant recognises. "Documentation" gets ignored; "the
# police report" gets sent. Nothing here quotes a fee, predicts an outcome,
# or gives legal advice -- the agent may not, and neither may an SMS.

DOC_LABEL: dict[DocType, str] = {
    DocType.POLICE_REPORT: "police report",
    DocType.INSURANCE_CARD: "insurance card",
    DocType.MEDICAL_BILL: "medical bills",
    DocType.MEDICAL_RECORD: "medical records",
    DocType.PHOTO_SCENE: "photos of the scene",
    DocType.PHOTO_INJURY: "photos of your injuries",
    DocType.DL: "driver's license",
    DocType.PAYSTUB: "recent pay stubs",
}

DOC_ASK: dict[DocType, str] = {
    DocType.POLICE_REPORT: (
        "the police report from the accident (the responding department can "
        "give you a copy, or send us a photo of the one you have)"
    ),
    DocType.INSURANCE_CARD: (
        "a photo of the front and back of the auto insurance card"
    ),
    DocType.MEDICAL_BILL: (
        "any medical bills you have received so far, including the emergency "
        "room bill"
    ),
    DocType.MEDICAL_RECORD: (
        "the discharge paperwork or visit summary from the doctor or hospital "
        "you saw"
    ),
    DocType.PHOTO_SCENE: (
        "photos of the vehicles or the spot where it happened, if you took any"
    ),
    DocType.PHOTO_INJURY: "photos of your injuries",
    DocType.DL: "a photo of your driver's license",
    DocType.PAYSTUB: (
        "your two most recent pay stubs, so we can document the work you missed"
    ),
}

_TAIL = "Reply to this text with a photo. Reply STOP to opt out."


def request_copy(doc_type: DocType, caller_name: str | None = None) -> str:
    who = f"Hi {caller_name}, " if caller_name else "Hi, "
    return (
        f"{who}it's the intake team following up on your case. To move it "
        f"forward we need {DOC_ASK[doc_type]}. {_TAIL}"
    )


def nudge_copy(doc_type: DocType, stage: DocState) -> str:
    if stage is DocState.NUDGED_1:
        return (
            f"Just a quick reminder -- we still need {DOC_ASK[doc_type]}. "
            f"{_TAIL}"
        )
    return (
        f"We haven't received your {DOC_LABEL[doc_type]} yet. It's the piece "
        f"holding your file up, so please send it when you can. {_TAIL}"
    )


# --- what this case actually needs -------------------------------------


# What the case type alone implies, on top of the fact-driven rules in
# `documents.checklist`. Vehicles and hazards get repaired, cleaned up and
# driven away within days, so these are asked for on type rather than waiting
# for a fact to justify them.
CASE_TYPE_DOCS: dict[CaseType, tuple[DocType, ...]] = {
    CaseType.MVA: (DocType.INSURANCE_CARD, DocType.PHOTO_SCENE),
    CaseType.SLIP_AND_FALL: (DocType.PHOTO_SCENE,),
    CaseType.PREMISES: (DocType.PHOTO_SCENE,),
    CaseType.DOG_BITE: (DocType.PHOTO_INJURY,),
}


def required_documents(
    case_type: CaseType, facts: Mapping[str, Any]
) -> list[DocType]:
    """Pure. Case type plus resolved facts in, the document list out.

    The fact-driven half is `documents.checklist.missing_documents` -- that rule
    table already carries the *why* the command centre renders, and a second
    copy here would drift from it. This adds only what the case type implies.
    Returned in DocType declaration order so the UI and the SMS queue agree.
    """
    needed = {r.doc_type for r in missing_documents(dict(facts), set())}
    needed |= set(CASE_TYPE_DOCS.get(case_type, ()))

    # A premises or dog-bite claimant cannot produce the defendant's insurance
    # card -- that arrives from the carrier after the LOR. Chasing them for it
    # is a nudge they can only ignore, which trains them to ignore the rest.
    if case_type is not CaseType.MVA and case_type is not CaseType.UNKNOWN:
        needed.discard(DocType.INSURANCE_CARD)

    return [d for d in DocType if d in needed]


def case_required_documents(session: Session, case: Case) -> list[DocType]:
    """DB shell over the pure function above."""
    facts = {k.value: f.value for k, f in resolve(session, case.id).items()}
    return required_documents(case.case_type, facts)


# --- the state machine -------------------------------------------------


def fold_document_states(
    required: Iterable[DocType], events: Iterable[tuple[EventKind, Mapping[str, Any]]]
) -> dict[DocType, DocState]:
    """Pure core: the timeline in, the current state per document out.

    Highest-ranked state wins, so a RECEIVED document stays received no matter
    what order the events arrive in.
    """
    states: dict[DocType, DocState] = {d: DocState.NOT_REQUESTED for d in required}

    for kind, payload in events:
        raw = payload.get("doc_type")
        if raw is None or raw not in _DOC_VALUES:
            continue
        doc = DocType(raw)

        if kind is EventKind.DOC_RECEIVED:
            new = DocState.RECEIVED
        elif kind is EventKind.SMS_SENT:
            stage = payload.get("stage")
            new = DocState(stage) if stage in _STATE_VALUES else DocState.REQUESTED
        elif kind is EventKind.HUMAN_ACTION and payload.get("action") == ESCALATION:
            new = DocState.ESCALATED_TO_HUMAN
        else:
            continue

        # A document nobody asked for can still be received -- an eager
        # claimant texting a photo is not an error.
        current = states.get(doc, DocState.NOT_REQUESTED)
        if _STATE_RANK[new] > _STATE_RANK[current]:
            states[doc] = new

    return states


_TRACKED_KINDS = (
    EventKind.SMS_SENT,
    EventKind.DOC_RECEIVED,
    EventKind.HUMAN_ACTION,
)


def _timeline(
    session: Session, case_id: uuid.UUID
) -> list[tuple[EventKind, Mapping[str, Any]]]:
    rows = session.scalars(
        select(CaseEvent)
        .where(CaseEvent.case_id == case_id, CaseEvent.kind.in_(_TRACKED_KINDS))
        .order_by(CaseEvent.seq)
    ).all()
    return [(r.kind, r.payload_json) for r in rows]


def document_states(session: Session, case: Case) -> dict[DocType, DocState]:
    """Every required document and where it stands right now."""
    return fold_document_states(
        case_required_documents(session, case), _timeline(session, case.id)
    )


def _nudges_sent(
    events: Iterable[tuple[EventKind, Mapping[str, Any]]], doc_type: DocType
) -> int:
    return sum(
        1
        for kind, p in events
        if kind is EventKind.SMS_SENT
        and p.get("doc_type") == doc_type.value
        and p.get("stage") in _NUDGE_VALUES
    )


# --- requesting and nudging --------------------------------------------


@dataclass(frozen=True, slots=True)
class RequestOutcome:
    requested: list[DocType]
    skipped: list[DocType]
    reason_codes: list[str]


def _enqueue(session: Session, case: Case, doc_type: DocType, now: datetime) -> None:
    """Three rows: two nudges and an escalation. The worker re-checks state
    before acting on any of them, so a document that arrives in the meantime
    silently cancels the rest."""
    for stage, delay in (
        (DocState.NUDGED_1, NUDGE_1_AFTER),
        (DocState.NUDGED_2, NUDGE_2_AFTER),
        (DocState.ESCALATED_TO_HUMAN, ESCALATE_AFTER),
    ):
        session.add(
            Outbox(
                tenant_id=case.tenant_id,
                task_type=TASK_TYPE,
                payload_json={
                    "case_id": str(case.id),
                    "doc_type": doc_type.value,
                    "stage": stage.value,
                },
                run_after=now + delay,
            )
        )


def request_documents(
    session: Session, case: Case, now: datetime | None = None
) -> RequestOutcome:
    """Send the first ask for every outstanding document and schedule the
    chase. Idempotent: a document already requested is not asked for twice.

    Commits.
    """
    now = now or datetime.now(UTC)
    reasons: list[str] = []

    if not case.caller_phone:
        return RequestOutcome([], [], ["no_caller_phone"])
    if opted_out(session, case.id):
        return RequestOutcome([], [], ["claimant_opted_out"])

    states = document_states(session, case)
    client = get_sms_client(session, case)

    requested: list[DocType] = []
    skipped: list[DocType] = []
    for doc_type, state in states.items():
        if state is not DocState.NOT_REQUESTED:
            skipped.append(doc_type)
            reasons.append(f"already_{state.value.lower()}_{doc_type.value.lower()}")
            continue
        client.send(
            case.caller_phone,
            request_copy(doc_type, case.caller_name),
            doc_type=doc_type.value,
            stage=DocState.REQUESTED.value,
        )
        _enqueue(session, case, doc_type, now)
        requested.append(doc_type)

    session.commit()
    log.info("requested %d document(s) for case %s", len(requested), case.id)
    return RequestOutcome(requested, skipped, reasons)


def _handle(session: Session, task: Outbox) -> str:
    """One outbox row. Returns a reason code for the log/UI."""
    payload = task.payload_json
    case = session.get(Case, uuid.UUID(payload["case_id"]))
    if case is None:
        return "case_gone"

    doc_type = DocType(payload["doc_type"])
    stage = DocState(payload["stage"])
    events = _timeline(session, case.id)
    state = fold_document_states([doc_type], events)[doc_type]

    if state is DocState.RECEIVED:
        return f"{doc_type.value}_already_received"
    if state is DocState.ESCALATED_TO_HUMAN:
        return f"{doc_type.value}_already_escalated"

    if stage is DocState.ESCALATED_TO_HUMAN:
        append_event(
            session,
            case,
            EventKind.HUMAN_ACTION,
            {
                "action": ESCALATION,
                "doc_type": doc_type.value,
                "note": (
                    f"{MAX_NUDGES} nudges sent and no {DOC_LABEL[doc_type]}. "
                    "Someone should call."
                ),
            },
        )
        return f"{doc_type.value}_escalated"

    if opted_out(session, case.id):
        return "claimant_opted_out"
    if _nudges_sent(events, doc_type) >= MAX_NUDGES:
        return f"{doc_type.value}_nudge_cap_reached"
    if not case.caller_phone:
        return "no_caller_phone"

    try:
        get_sms_client(session, case).send(
            case.caller_phone,
            nudge_copy(doc_type, stage),
            doc_type=doc_type.value,
            stage=stage.value,
        )
    except SmsOptedOut:
        # Belt and braces: the client refuses even if the check above is ever
        # removed or raced.
        return "claimant_opted_out"
    return f"{doc_type.value}_{stage.value.lower()}"


def run_due_followups(session: Session, now: datetime | None = None) -> list[str]:
    """The worker. Claims every due follow-up task and runs it.

    Called from a FastAPI BackgroundTask (or the demo button). Returns the
    reason code per task, which is what the command centre shows.
    """
    now = now or datetime.now(UTC)
    tasks = session.scalars(
        select(Outbox)
        .where(
            Outbox.task_type == TASK_TYPE,
            Outbox.status == OutboxStatus.PENDING,
            Outbox.run_after <= now,
        )
        .order_by(Outbox.run_after)
    ).all()

    results: list[str] = []
    for task in tasks:
        task.attempts += 1
        try:
            reason = _handle(session, task)
            task.status = OutboxStatus.DONE
        except Exception as exc:  # noqa: BLE001 -- one bad task must not stop the queue
            log.exception("follow-up task %s failed", task.id)
            task.status = OutboxStatus.FAILED
            task.last_error = str(exc)[:500]
            reason = f"failed:{exc}"
        results.append(reason)
        session.commit()

    return results
