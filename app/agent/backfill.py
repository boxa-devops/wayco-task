"""Post-call transcript backfill -- the one bulk pass over a transcript.

This is the *only* place a whole transcript is handed to the model at once, and
it is deliberately weak: it may write a key nothing captured live, at
TRANSCRIPT_BACKFILL precedence with confidence capped at 0.7. It cannot correct
a live tool call, because it does not overwrite anything -- `case_facts` is
append-only and `facts.resolver` ranks VOICE_TOOL_CALL above TRANSCRIPT_BACKFILL
unconditionally. Restricting the write to keys that are missing is belt and
braces on top of that.

It reuses the intake tool schemas rather than inventing a second extraction
vocabulary, so a value that would have been rejected during the call is
rejected here too, by the same Pydantic models.
"""

from __future__ import annotations

import logging
import uuid
from datetime import date
from typing import Any, NamedTuple

import anthropic
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agent.loop import _client
from app.agent.tools import TOOLS, FactTool, tool_schemas
from app.config import settings
from app.db.models import CaseEvent, CaseFact, EventKind, FactSource
from app.facts.keys import KEY_ORDER, FactKey
from app.facts.store import write_fact

log = logging.getLogger(__name__)

# ponytail: Haiku, not Opus. This pass writes at TRANSCRIPT_BACKFILL -- second
# from the bottom of the precedence ladder -- and only for keys the live tool
# calls missed. A weaker read here is absorbed by the resolver: anything a
# real source also captured outranks it, and MAX_CONFIDENCE caps the rest.
# Document extraction and the intake agent itself stay on Opus deliberately.
# Upgrade path if backfill recall turns out to matter: put it back on Opus 5.
MODEL = "claude-haiku-4-5"
MAX_TOKENS = 2048

MAX_CONFIDENCE = 0.7
"""Ceiling on anything this pass writes. A backfill never gets to be certain."""

_BACKFILL_TOOLS: dict[str, type[FactTool]] = {
    t.name: t for t in TOOLS if issubclass(t, FactTool) and t.fact_keys
}

BACKFILLABLE: frozenset[FactKey] = frozenset(
    key for t in _BACKFILL_TOOLS.values() for key in t.fact_keys.values()
)
"""Keys the intake tools can express.

ponytail: keys outside this set (medical_specials_to_date, treatment_gap_days,
police_report_number...) are not backfilled. They are either derived by
`app/domain/` from other facts or arrive from a document, and giving the
backfill its own schema for them would be a second extraction vocabulary to
keep in sync with `tools.py`.
"""

_SYSTEM = """\
You are reading the transcript of a finished intake call. Facts the assistant
captured live are already stored; the ones below were missed.

Call the record_* tools to capture ONLY these missing keys:
{missing}

Rules:
- Record a value only if the transcript states it or makes it unambiguous.
  Silence is not a "no". If it was not said, leave it out.
- Never infer a value from what is likely, typical, or implied by the injury.
- Convert dates to YYYY-MM-DD. Today is {today}.
- Set confidence honestly; it is capped when stored either way.
- Do not reply with prose. Emit tool calls, or nothing at all."""


class PlannedWrite(NamedTuple):
    """One fact this pass intends to append."""

    key: FactKey
    value: Any
    confidence: float
    source_ref: str


def _transcript(session: Session, case_id: uuid.UUID) -> str:
    rows = session.scalars(
        select(CaseEvent)
        .where(CaseEvent.case_id == case_id, CaseEvent.kind == EventKind.TURN)
        .order_by(CaseEvent.seq)
    ).all()
    return "\n".join(
        f"{r.payload_json.get('role', '?')}: {r.payload_json.get('text', '')}"
        for r in rows
    )


def missing_keys(session: Session, case_id: uuid.UUID) -> set[FactKey]:
    """Backfillable keys with no observation of any kind on this case."""
    present = set(
        session.scalars(
            select(CaseFact.key).where(CaseFact.case_id == case_id).distinct()
        ).all()
    )
    return {k for k in BACKFILLABLE if k.value not in present}


def plan_writes(
    calls: list[tuple[str, dict[str, Any]]], missing: set[FactKey]
) -> list[PlannedWrite]:
    """Pure core: model tool calls in, the facts we are willing to append out.

    Drops anything already captured, anything a tool schema rejects, and
    anything a second call repeats. Caps every confidence.
    """
    remaining = set(missing)
    planned: list[PlannedWrite] = []
    for name, raw_input in calls:
        tool_cls = _BACKFILL_TOOLS.get(name)
        if tool_cls is None:
            continue
        try:
            tool = tool_cls.model_validate(raw_input)
        except ValidationError as exc:
            log.warning("backfill rejected %s: %s", name, exc)
            continue
        confidence = min(tool.confidence, MAX_CONFIDENCE)
        for key, value in tool.facts():
            if key not in remaining:
                continue
            remaining.discard(key)
            planned.append(
                PlannedWrite(key, value, confidence, f"backfill:{tool.name}")
            )
    return planned


def backfill_from_transcript(
    session: Session, case_id: uuid.UUID
) -> list[FactKey]:
    """Run the pass. Returns the keys written, which may be empty.

    Commits. Never raises on an API failure -- a call whose backfill failed is
    still a call with everything the tools captured.
    """
    if not settings.ANTHROPIC_API_KEY:
        log.warning("no ANTHROPIC_API_KEY; skipping backfill for case %s", case_id)
        return []

    missing = missing_keys(session, case_id)
    transcript = _transcript(session, case_id)
    if not missing or not transcript:
        return []

    try:
        response = _client().messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=_SYSTEM.format(
                missing="\n".join(
                    f"- {k.value}"
                    for k in sorted(missing, key=lambda k: KEY_ORDER[k])
                ),
                today=date.today().isoformat(),
            ),
            tools=tool_schemas(),
            messages=[{"role": "user", "content": transcript}],
        )
    except anthropic.APIError as exc:
        log.error("backfill failed for case %s: %s", case_id, exc)
        return []

    calls = [(b.name, b.input) for b in response.content if b.type == "tool_use"]
    written: list[FactKey] = []
    for write in plan_writes(calls, missing):
        write_fact(
            session,
            case_id,
            write.key,
            write.value,
            write.confidence,
            FactSource.TRANSCRIPT_BACKFILL,
            source_ref=write.source_ref,
        )
        written.append(write.key)
    session.commit()
    log.info("backfill wrote %d fact(s) for case %s", len(written), case_id)
    return written
