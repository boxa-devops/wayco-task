"""Web surfaces: the voice call page, and the command centre.

The command centre is server-rendered Jinja2 with HTMX for the two places a
partial beats a page load (queue filtering, the approval confirm step). No
build step, no client state.

Two things here are deliberate and load-bearing:

- **Nothing on these pages decides anything.** Score, tier, settlement range and
  qualification outcome all come back from `domain.triage`, which is pure and
  unit-tested. The templates format; they do not compute.
- **The three gated actions write an `approvals` row and require a second
  click.** Requesting and granting are separate endpoints, so a single POST
  cannot both ask and answer.
"""

from __future__ import annotations

import base64
import binascii
import logging
import uuid
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, Depends, HTTPException, Request, WebSocket
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.comms.followup import (
    DOC_LABEL,
    TASK_TYPE,
    DocState,
    fold_document_states,
    request_documents,
    required_documents,
    run_due_followups,
)
from app.comms.sms import opted_out, record_inbound
from app.db.models import (
    Approval,
    ApprovalAction,
    Case,
    CaseEvent,
    CaseStatus,
    Document,
    DocType,
    EventKind,
    Outbox,
    OutboxStatus,
    Provider,
)
from app.db.session import get_session
from app.documents.checklist import missing_documents
from app.documents.classify import MAX_BYTES
from app.documents.intake import receive_document
from app.domain.scoring import Tier
from app.domain.triage import triage
from app.facts.keys import FactKey
from app.facts.resolver import ResolvedFact, conflict_reason, resolve
from app.facts.store import append_event
from app.lor.generate import (
    LOR_GENERATED,
    LOR_REFUSED,
    LorRefused,
    MissingFacts,
    generate_lor,
    latest_lor,
    missing_for_lor,
)
from app.voice.pipeline import run_call

log = logging.getLogger(__name__)

router = APIRouter()

_TEMPLATES = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(_TEMPLATES))

# Days of SOL runway below which the queue paints the cell red.
SOL_WARNING_DAYS = 90

# An inbound MMS carries a handful of images at most; a webhook claiming more
# is either a bug or someone probing.
MAX_MEDIA_PER_MESSAGE = 10

# What granting each gate does to the case. The send itself is not wired --
# see the note rendered next to the buttons.
_STATUS_AFTER: dict[ApprovalAction, CaseStatus] = {
    ApprovalAction.REJECT_CASE: CaseStatus.DISQUALIFIED,
    ApprovalAction.SEND_RETAINER: CaseStatus.RETAINER_SENT,
    ApprovalAction.SEND_LOR: CaseStatus.LOR_SENT,
}

_ACTION_LABELS: dict[ApprovalAction, str] = {
    ApprovalAction.REJECT_CASE: "Reject case",
    ApprovalAction.SEND_RETAINER: "Send retainer",
    ApprovalAction.SEND_LOR: "Send LOR",
}

_MONEY_KEYS = frozenset(
    {
        FactKey.MEDICAL_SPECIALS_TO_DATE,
        FactKey.PROJECTED_TREATMENT_COST,
        FactKey.LOST_WAGES,
        FactKey.DEFENDANT_POLICY_LIMITS,
        FactKey.UM_UIM_LIMITS,
    }
)


# --- formatting ---------------------------------------------------------


def _fmt_value(key: FactKey, value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, list):
        return ", ".join(str(v) for v in value) if value else "none"
    if key in _MONEY_KEYS and isinstance(value, (int, float)):
        return f"${value:,.0f}"
    return str(value)


def _describe(event: CaseEvent) -> str:
    """One line per timeline row, in the words a human would use."""
    p = event.payload_json or {}
    match event.kind:
        case EventKind.TURN:
            who = "Caller" if p.get("role") == "user" else "Agent"
            return f"{who}: {p.get('text', '')}"
        case EventKind.TOOL_CALL:
            inputs = ", ".join(f"{k}={v}" for k, v in (p.get("input") or {}).items())
            return f"{p.get('tool')}({inputs}) -> {p.get('result')}"
        case EventKind.FACT_WRITTEN:
            return (
                f"{p.get('key')} = {p.get('value')} "
                f"({p.get('source')}, {float(p.get('confidence', 0)):.0%})"
            )
        case EventKind.CALL_STARTED:
            return f"Call started over {p.get('transport', 'unknown transport')}."
        case EventKind.CALL_ENDED:
            latency = (p.get("latency") or {}).get("p50_ms")
            tail = f", p50 reply {latency} ms" if latency else ""
            return f"Call ended after {p.get('duration_s')}s{tail}."
        case EventKind.SMS_SENT:
            stage = p.get("stage")
            tail = f" [{p.get('doc_type')} / {stage}]" if stage else ""
            return f"SMS to {p.get('to')}: {p.get('body')}{tail}"
        case EventKind.SMS_RECEIVED:
            stop = " (STOP -- opted out)" if p.get("opt_out") else ""
            media = p.get("media_count") or 0
            attached = f" [{media} attachment(s)]" if media else ""
            return f"SMS from {p.get('from')}: {p.get('body')}{attached}{stop}"
        case EventKind.DOC_RECEIVED:
            if p.get("rejected"):
                return f"Document rejected: {p.get('reason')} ({p.get('filename')})"
            facts = ", ".join(p.get("facts_written") or []) or "no new facts"
            return (
                f"{p.get('doc_type')} received via {p.get('received_via')} "
                f"({float(p.get('confidence', 0)):.0%} confidence) -> {facts}"
            )
        case EventKind.STATUS_CHANGED:
            return f"Status {p.get('from')} -> {p.get('to')}."
        case EventKind.APPROVAL_REQUESTED:
            return f"{p.get('action')} requested -- waiting on a human."
        case EventKind.APPROVAL_GRANTED:
            verb = "granted" if p.get("granted") else "declined"
            return f"{p.get('action')} {verb} by {p.get('decided_by')}."
        case EventKind.HUMAN_ACTION if p.get("action") == LOR_GENERATED:
            claim = p.get("claim_number") or "no claim number yet"
            return f"LOR generated for {p.get('insurer')} ({claim})."
        case EventKind.HUMAN_ACTION if p.get("action") == LOR_REFUSED:
            return (
                "LOR refused -- required facts missing: "
                f"{', '.join(p.get('missing') or [])}."
            )
        case _:
            return f"{event.kind.value}: {p}"


# --- view models --------------------------------------------------------


@dataclass(frozen=True, slots=True)
class QueueRow:
    case_id: uuid.UUID
    caller_name: str
    case_type: str
    status: str
    tier: str
    score: int
    outcome: str
    date_of_loss: str
    sol_days: int | None
    sol_level: str

    @property
    def sol_urgent(self) -> bool:
        return self.sol_days is not None and self.sol_days < SOL_WARNING_DAYS


@dataclass(frozen=True, slots=True)
class ConflictRow:
    value: str
    source: str
    confidence: float
    observed_at: datetime
    why_it_lost: str


@dataclass(frozen=True, slots=True)
class FactRow:
    key: str
    value: str
    source: str
    confidence: float
    observed_at: datetime
    conflicts: list[ConflictRow] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ActionRow:
    action: ApprovalAction
    label: str
    pending: Approval | None
    decided: list[Approval]
    # SEND_LOR only: where the generated letter is, and what is still stopping
    # it from being generated. Both empty for the other two gates.
    download_url: str | None = None
    missing: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class DocRow:
    """One line of the document-gathering loop: what we need, why, and where
    the chase has got to."""

    doc_type: DocType
    label: str
    why: str
    state: DocState
    nudges: int

    @property
    def outstanding(self) -> bool:
        return self.state is not DocState.RECEIVED

    @property
    def stalled(self) -> bool:
        return self.state is DocState.ESCALATED_TO_HUMAN


# --- assembly -----------------------------------------------------------


def _facts_of(session: Session, case_id: uuid.UUID) -> dict[FactKey, ResolvedFact]:
    return resolve(session, case_id)


def _plain(resolved: dict[FactKey, ResolvedFact]) -> dict[str, Any]:
    return {k.value: f.value for k, f in resolved.items()}


def _queue_row(case: Case, resolved: dict[FactKey, ResolvedFact], today: date) -> QueueRow:
    facts = _plain(resolved)
    t = triage(facts, today)
    sol = t.qualification.sol
    return QueueRow(
        case_id=case.id,
        caller_name=case.caller_name or str(facts.get("caller_name") or "unknown"),
        case_type=str(facts.get("case_type") or case.case_type.value),
        status=case.status.value,
        tier=t.score.tier.value,
        score=t.score.value,
        outcome=t.qualification.outcome.value,
        date_of_loss=str(facts.get("date_of_loss") or "--"),
        sol_days=sol.days_remaining if sol else None,
        sol_level=sol.level.value if sol else "UNKNOWN",
    )


def _fact_rows(resolved: dict[FactKey, ResolvedFact]) -> list[FactRow]:
    """Resolved facts in FactKey declaration order, conflicts attached."""
    rows = []
    for key in FactKey:
        fact = resolved.get(key)
        if fact is None:
            continue
        rows.append(
            FactRow(
                key=key.value,
                value=_fmt_value(key, fact.value),
                source=fact.source.value,
                confidence=fact.confidence,
                observed_at=fact.observed_at,
                conflicts=[
                    ConflictRow(
                        value=_fmt_value(key, loser.value),
                        source=loser.source.value,
                        confidence=loser.confidence,
                        observed_at=loser.observed_at,
                        why_it_lost=conflict_reason(fact, loser),
                    )
                    for loser in fact.conflicting
                ],
            )
        )
    return rows


def _action_rows(
    session: Session,
    case_id: uuid.UUID,
    facts: dict[FactKey, ResolvedFact] | None = None,
) -> list[ActionRow]:
    approvals = session.scalars(
        select(Approval)
        .where(Approval.case_id == case_id)
        .order_by(Approval.requested_at.desc())
    ).all()
    case = session.get(Case, case_id)

    rows = []
    for action in ApprovalAction:
        download_url, missing = None, []
        if action is ApprovalAction.SEND_LOR and case is not None:
            # Say what the letter is short of *before* the gate is granted, so
            # the operator is not confirming something that will then refuse.
            # `facts` is passed in by the case page, which has already resolved
            # them; the approval route has not, so it resolves here.
            if facts is None:
                facts = _facts_of(session, case_id)
            missing = missing_for_lor(_plain(facts), case.caller_name)
            if latest_lor(session, case_id) is not None:
                download_url = f"/cases/{case_id}/lor.pdf"
        rows.append(
            ActionRow(
                action=action,
                label=_ACTION_LABELS[action],
                pending=next(
                    (a for a in approvals if a.action == action and a.granted is None),
                    None,
                ),
                decided=[
                    a for a in approvals if a.action == action and a.granted is not None
                ],
                download_url=download_url,
                missing=missing,
            )
        )
    return rows


def _doc_rows(
    case: Case, facts: dict[str, Any], events: list[CaseEvent]
) -> list[DocRow]:
    """The document loop, rendered. State comes from folding the timeline, not
    from a status column -- so what the page shows is what the audit trail says.
    """
    required = required_documents(case.case_type, facts)
    timeline = [(e.kind, e.payload_json or {}) for e in events]
    states = fold_document_states(required, timeline)
    why = {r.doc_type: r.why for r in missing_documents(facts, set())}

    nudges: dict[DocType, int] = {}
    for kind, p in timeline:
        if kind is EventKind.SMS_SENT and p.get("stage") in {
            s.value for s in (DocState.NUDGED_1, DocState.NUDGED_2)
        }:
            raw = p.get("doc_type")
            if raw in {d.value for d in DocType}:
                nudges[DocType(raw)] = nudges.get(DocType(raw), 0) + 1

    return [
        DocRow(
            doc_type=doc,
            label=DOC_LABEL.get(doc, doc.value),
            why=why.get(doc, "Already on file."),
            state=state,
            nudges=nudges.get(doc, 0),
        )
        for doc, state in sorted(states.items(), key=lambda kv: list(DocType).index(kv[0]))
    ]


def _providers(session: Session, facts: dict[str, Any]) -> list[Provider]:
    """LOP-accepting providers near the incident. Only asked for when the
    claimant is injured and not treating -- that is the whole trigger."""
    if facts.get("currently_treating") is not False:
        return []
    state = str(facts.get("incident_state") or "").strip().upper()
    stmt = select(Provider).where(Provider.accepts_lop.is_(True))
    if state:
        stmt = stmt.where(Provider.state == state)
    return list(session.scalars(stmt.order_by(Provider.name).limit(5)))


# --- pages --------------------------------------------------------------


@router.get("/voice", response_class=HTMLResponse)
def voice_page() -> HTMLResponse:
    """Mic capture page. ponytail: a static file with no variables in it, so
    reading it beats rendering it."""
    return HTMLResponse(
        (_TEMPLATES / "voice.html").read_text(encoding="utf-8"),
        # No validators on this response, so a browser is free to cache it
        # heuristically and serve yesterday's page after an edit.
        headers={"Cache-Control": "no-store"},
    )


@router.websocket("/voice/ws")
async def voice_ws(websocket: WebSocket) -> None:
    """One websocket, one call, one new case."""
    try:
        case_id = await run_call(websocket)
        log.info("voice call finished: case %s", case_id)
    except Exception:  # noqa: BLE001 -- a dropped call must not kill the server
        log.exception("voice call failed")


@router.get("/", response_class=HTMLResponse)
@router.get("/cases", response_class=HTMLResponse)
def queue(
    request: Request,
    tier: str = "",
    status: str = "",
    session: Session = Depends(get_session),
) -> HTMLResponse:
    """Lead queue, highest score first.

    ponytail: the score is derived, not stored, so ranking the queue resolves
    every case's facts -- one query per case. Fine at demo volume; the fix when
    it is not is a `case_score` column written by the same triage call, not a
    different ranking.
    """
    today = date.today()
    cases = session.scalars(select(Case).order_by(Case.created_at.desc())).all()
    rows = [_queue_row(c, _facts_of(session, c.id), today) for c in cases]

    if tier:
        rows = [r for r in rows if r.tier == tier]
    if status:
        rows = [r for r in rows if r.status == status]
    rows.sort(key=lambda r: r.score, reverse=True)

    context = {
        "rows": rows,
        "tier": tier,
        "status": status,
        "tiers": [t.value for t in Tier],
        "statuses": [s.value for s in CaseStatus],
    }
    # HTMX asks for the rows; a browser asks for the page.
    name = "_queue_rows.html" if request.headers.get("hx-request") else "queue.html"
    return templates.TemplateResponse(request, name, context)


@router.get("/cases/{case_id}", response_class=HTMLResponse)
def case_detail(
    request: Request, case_id: uuid.UUID, session: Session = Depends(get_session)
) -> HTMLResponse:
    case = session.get(Case, case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="no such case")

    resolved = _facts_of(session, case_id)
    facts = _plain(resolved)
    t = triage(facts, date.today())

    events = session.scalars(
        select(CaseEvent).where(CaseEvent.case_id == case_id).order_by(CaseEvent.seq)
    ).all()
    documents = session.scalars(
        select(Document).where(Document.case_id == case_id)
    ).all()

    return templates.TemplateResponse(
        request,
        "case.html",
        {
            "case": case,
            "triage": t,
            "fact_rows": _fact_rows(resolved),
            "conflict_count": sum(1 for f in resolved.values() if f.conflicting),
            "events": [(e, _describe(e)) for e in events],
            "transcript": [
                (e.payload_json.get("role"), e.payload_json.get("text"))
                for e in events
                if e.kind is EventKind.TURN
            ],
            "documents": documents,
            "doc_rows": _doc_rows(case, facts, list(events)),
            "sms_log": [
                (e, _describe(e))
                for e in events
                if e.kind in (EventKind.SMS_SENT, EventKind.SMS_RECEIVED)
            ],
            "opted_out": opted_out(session, case_id),
            "pending_followups": session.scalar(
                select(func.count())
                .select_from(Outbox)
                .where(
                    Outbox.task_type == TASK_TYPE,
                    Outbox.status == OutboxStatus.PENDING,
                )
            )
            or 0,
            "providers": _providers(session, facts),
            "actions": _action_rows(session, case_id, resolved),
        },
    )


# --- the document-gathering loop ----------------------------------------
#
# Two ways in, one code path: the upload form on this page and the simulated
# inbound-SMS webhook both call `documents.intake.receive_document`.


def _decode(blob: str, label: str) -> bytes:
    # Length-check the encoded string before decoding it: `classify.precheck`
    # rejects oversized documents, but only after they are already in memory.
    if len(blob) > MAX_BYTES * 4 // 3 + 1024:
        raise HTTPException(status_code=413, detail=f"{label}: too large")
    try:
        return base64.b64decode(blob, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"{label}: bad base64") from exc


def _require_case(session: Session, case_id: uuid.UUID) -> Case:
    case = session.get(Case, case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="no such case")
    return case


@router.post("/cases/{case_id}/documents")
def upload_document(
    case_id: uuid.UUID,
    payload: dict[str, Any] = Body(...),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Accept one document as base64 JSON.

    ponytail: base64 rather than multipart because `python-multipart` is not in
    the stack table. Ten lines of FileReader in the page is cheaper than a
    dependency, and it makes this endpoint identical in shape to the MMS
    webhook below.
    """
    case = _require_case(session, case_id)
    content = _decode(payload.get("content_base64") or "", "content_base64")

    outcome = receive_document(
        session,
        case,
        content,
        filename=payload.get("filename"),
        media_type=payload.get("content_type"),
        received_via="upload",
    )
    return {
        "document_id": str(outcome.document_id),
        "doc_type": outcome.doc_type.value,
        "confidence": outcome.confidence,
        "rejected": outcome.rejected,
        "reason": outcome.reason,
        "facts_written": [k.value for k in outcome.facts_written],
    }


@router.post("/cases/{case_id}/request-documents")
def request_case_documents(
    case_id: uuid.UUID, session: Session = Depends(get_session)
) -> RedirectResponse:
    """Send the first ask for every outstanding document and schedule the
    nudges. The claimant gets one text per document, not a wall of them."""
    case = _require_case(session, case_id)
    outcome = request_documents(session, case)
    log.info("case %s: requested %s", case_id, outcome.requested)
    return RedirectResponse(f"/cases/{case_id}", status_code=303)


@router.post("/cases/{case_id}/followups/run")
def run_followups(
    case_id: uuid.UUID, session: Session = Depends(get_session)
) -> RedirectResponse:
    """Run the outbox now instead of waiting four hours.

    The demo button for what a `BackgroundTasks` tick (or a cron calling this)
    does in production. It drains every due task, not just this case's -- the
    queue is global and pretending otherwise would hide the real behaviour.
    """
    _require_case(session, case_id)
    log.info("outbox: %s", run_due_followups(session))
    return RedirectResponse(f"/cases/{case_id}", status_code=303)


@router.post("/comms/inbound")
def inbound_sms(
    payload: dict[str, Any] = Body(...), session: Session = Depends(get_session)
) -> dict[str, Any]:
    """Simulated inbound SMS/MMS webhook.

    Shaped like the Twilio callback (`From`, `Body`, media) but taking base64
    media inline, so the whole loop is exercisable with curl and no carrier.
    STOP is honoured here and nowhere else needs to know: `comms.sms` refuses
    to send to a case that has opted out.
    """
    case_id = payload.get("case_id")
    if not case_id:
        raise HTTPException(status_code=400, detail="case_id is required")
    try:
        case = _require_case(session, uuid.UUID(str(case_id)))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="case_id is not a uuid") from exc

    media = payload.get("media") or []
    if len(media) > MAX_MEDIA_PER_MESSAGE:
        raise HTTPException(status_code=400, detail="too many attachments")

    body = str(payload.get("body") or "")
    stop = record_inbound(
        session,
        case,
        from_number=str(payload.get("from") or case.caller_phone or "unknown"),
        body=body,
        media_count=len(media),
    )
    session.commit()

    received = []
    for n, item in enumerate(media):
        outcome = receive_document(
            session,
            case,
            _decode(item.get("content_base64") or "", f"media[{n}]"),
            filename=item.get("filename"),
            media_type=item.get("content_type"),
            received_via="sms",
        )
        received.append(
            {
                "document_id": str(outcome.document_id),
                "doc_type": outcome.doc_type.value,
                "rejected": outcome.rejected,
                "reason": outcome.reason,
                "facts_written": [k.value for k in outcome.facts_written],
            }
        )

    return {"opted_out": stop, "received": received}


# --- the approval gate --------------------------------------------------
#
# Reject, send retainer and send LOR never fire from the agent, and never fire
# from one click. Requesting writes a pending `approvals` row; granting is a
# separate endpoint against that row's id. The status only moves on the grant.


def _action_partial(
    request: Request, session: Session, case_id: uuid.UUID, action: ApprovalAction
) -> HTMLResponse:
    row = next(r for r in _action_rows(session, case_id) if r.action is action)
    return templates.TemplateResponse(
        request, "_action.html", {"case": session.get(Case, case_id), "row": row}
    )


@router.post("/cases/{case_id}/approvals/{action}", response_class=HTMLResponse)
def request_approval(
    request: Request,
    case_id: uuid.UUID,
    action: ApprovalAction,
    session: Session = Depends(get_session),
) -> HTMLResponse:
    """First click. Records that a human asked; changes nothing else."""
    case = session.get(Case, case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="no such case")

    existing = session.scalars(
        select(Approval).where(
            Approval.case_id == case_id,
            Approval.action == action,
            Approval.granted.is_(None),
        )
    ).first()
    if existing is None:
        session.add(
            Approval(tenant_id=case.tenant_id, case_id=case_id, action=action)
        )
        append_event(
            session, case, EventKind.APPROVAL_REQUESTED, {"action": action.value}
        )
        session.commit()

    return _action_partial(request, session, case_id, action)


@router.post("/approvals/{approval_id}/{decision}", response_class=HTMLResponse)
def decide_approval(
    request: Request,
    approval_id: uuid.UUID,
    decision: str,
    session: Session = Depends(get_session),
) -> HTMLResponse:
    """Second click. `grant` is the only thing that lets the action happen."""
    if decision not in {"grant", "cancel"}:
        raise HTTPException(status_code=404, detail="no such decision")

    approval = session.get(Approval, approval_id)
    if approval is None:
        raise HTTPException(status_code=404, detail="no such approval")
    case = session.get(Case, approval.case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="no such case")

    if approval.granted is None:
        granted = decision == "grant"
        approval.granted = granted
        approval.decided_at = datetime.now(UTC)
        # ponytail: no auth in scope, so the operator is a constant. It becomes
        # the session user the day login exists.
        approval.decided_by = "operator"
        append_event(
            session,
            case,
            EventKind.APPROVAL_GRANTED,
            {
                "action": approval.action.value,
                "granted": granted,
                "decided_by": approval.decided_by,
            },
        )
        session.commit()

        if granted:
            _act_on_grant(session, case, approval.action)

    return _action_partial(request, session, approval.case_id, approval.action)


def _act_on_grant(session: Session, case: Case, action: ApprovalAction) -> None:
    """What a granted gate actually does. Runs only after the decision is
    committed, so the grant survives even if the action behind it fails."""
    if action is ApprovalAction.SEND_LOR:
        # `generate_lor` owns the status move for this one: the case reaches
        # LOR_SENT only if a letter was really written. A refusal leaves the
        # grant standing and the status where it was, so the operator can fill
        # the gap and the letter generates on the next attempt.
        try:
            result = generate_lor(session, case)
        except MissingFacts as exc:
            log.warning("case %s: LOR refused, missing %s", case.id, exc.missing)
        else:
            log.info("case %s: LOR at %s", case.id, result.path)
        return

    # The declination letter and the retainer are not wired to a sender. The
    # status move is the whole effect, and the page says so.
    previous = case.status
    case.status = _STATUS_AFTER[action]
    append_event(
        session,
        case,
        EventKind.STATUS_CHANGED,
        {"from": previous.value, "to": case.status.value},
    )
    session.commit()


@router.get("/cases/{case_id}/lor.pdf")
def download_lor(
    case_id: uuid.UUID, session: Session = Depends(get_session)
) -> FileResponse:
    """The generated letter. Nothing is rendered here -- if no approved letter
    exists on the timeline, there is nothing to download."""
    _require_case(session, case_id)
    path = latest_lor(session, case_id)
    if path is None:
        raise HTTPException(status_code=404, detail="no letter on this case")
    return FileResponse(
        path, media_type="application/pdf", filename=f"LOR-{case_id}.pdf"
    )


@router.post("/cases/{case_id}/lor")
def regenerate_lor(
    case_id: uuid.UUID, session: Session = Depends(get_session)
) -> RedirectResponse:
    """Write the letter again -- after the missing facts have been filled in.

    The gate is not re-checked here on purpose: `generate_lor` checks it itself
    and refuses without a granted SEND_LOR, whoever calls it.
    """
    case = _require_case(session, case_id)
    try:
        generate_lor(session, case)
    except MissingFacts as exc:
        raise HTTPException(
            status_code=409, detail={"missing": exc.missing}
        ) from exc
    except LorRefused as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    return RedirectResponse(f"/cases/{case_id}", status_code=303)
