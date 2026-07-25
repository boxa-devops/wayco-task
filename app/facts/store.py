"""The only way a fact gets into the system: `write_fact()`, append-only.

`case_facts` is an immutable log, not a row of current values. A new
observation is a new row carrying its own key, value, confidence, source and
timestamp; nothing is ever updated in place and nothing is ever deleted. Two
sources disagreeing is therefore not an error to be squashed at write time --
it is data, preserved, and `resolver.resolve()` decides the winner later and
says so. Overwriting would destroy exactly the evidence that makes the
decision auditable.

Not a pure module -- it holds the session writes -- but deterministic in the
part that matters: given the same arguments it appends the same row and never
branches on anything it did not receive. It makes no decision. It does not
score, rank, resolve or reconcile; it validates the key against `FactKey`,
normalises the value to something JSONB round-trips (dates to ISO-8601), and
appends. Because every write funnels through here, "where did this fact come
from?" is always answerable from the table alone.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Case, CaseEvent, CaseFact, EventKind, FactSource
from app.facts.keys import FactKey


class UnknownFactKey(ValueError):
    """Raised when a caller invents a key. The enum is the vocabulary."""


def _json_safe(value: Any) -> Any:
    """JSONB holds scalars fine; dates don't survive the trip, so pin them
    to ISO-8601 at the boundary rather than letting each caller choose."""
    # null is fine *inside* an event payload; write_fact separately refuses to
    # store a bare None as a fact value.
    if value is None:
        return None
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    raise TypeError(f"fact value is not JSON-serialisable: {type(value).__name__}")


def append_event(
    session: Session,
    case: Case,
    kind: EventKind,
    payload: dict[str, Any],
) -> CaseEvent:
    """Append the next entry on a case's timeline. Never updates, never deletes.

    The caller flushes and commits.
    """
    # ponytail: max(seq)+1 races under concurrent writers; the unique
    # constraint on (case_id, seq) turns that into a retryable error rather
    # than corruption. Take a row lock only if calls ever go parallel.
    next_seq = session.scalar(
        select(func.coalesce(func.max(CaseEvent.seq), 0) + 1).where(
            CaseEvent.case_id == case.id
        )
    )
    event = CaseEvent(
        tenant_id=case.tenant_id,
        case_id=case.id,
        seq=next_seq or 1,
        kind=kind,
        payload_json=_json_safe(payload),
    )
    session.add(event)
    return event


def write_fact(
    session: Session,
    case_id: uuid.UUID,
    key: FactKey | str,
    value: Any,
    confidence: float,
    source: FactSource,
    source_ref: str | None = None,
) -> CaseFact:
    """Append one observation and its FACT_WRITTEN event.

    Append-only: this never updates or deletes. Two sources disagreeing is
    data, not an error -- `facts.resolver` sorts it out.

    Both rows are flushed together, so they land or fail together inside
    the caller's transaction. The caller commits.
    """
    try:
        fact_key = FactKey(key)
    except ValueError as exc:
        raise UnknownFactKey(f"not a FactKey: {key!r}") from exc

    if not 0.0 <= confidence <= 1.0:
        raise ValueError(f"confidence must be in [0.0, 1.0], got {confidence!r}")
    if value is None:
        raise ValueError(f"{fact_key} has no value; don't write an unknown as a fact")

    payload = _json_safe(value)

    case = session.get(Case, case_id)
    if case is None:
        raise ValueError(f"no such case: {case_id}")

    fact = CaseFact(
        tenant_id=case.tenant_id,
        case_id=case_id,
        key=fact_key.value,
        value_json=payload,
        confidence=confidence,
        source=source,
        source_ref=source_ref,
    )
    session.add(fact)
    append_event(
        session,
        case,
        EventKind.FACT_WRITTEN,
        {
            "key": fact_key.value,
            "value": payload,
            "confidence": confidence,
            "source": source.value,
            "source_ref": source_ref,
        },
    )
    session.flush()
    return fact
