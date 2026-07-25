"""Many observations of a fact in, one winner plus the conflicts out.

Because `store` never overwrites, a case accumulates several answers for the
same key -- the caller said the 12th, the police report says the 14th. This
module picks between them by a fixed ladder, highest first:

    HUMAN_VERIFIED > DOCUMENT_EXTRACTION > VOICE_TOOL_CALL
                   > TRANSCRIPT_BACKFILL > INFERRED

Source rank decides; confidence breaks ties within a rank; the most recent
observation breaks ties after that. A loser that came close -- within one rank
of the winner, or confident above `CONFLICT_CONFIDENCE` at any rank -- is
reported as a conflict rather than discarded, because "here is the value we
are using and here is what disagreed with it" is the answer a reviewer needs.

Deterministic, and deliberately so: the ranking is a table lookup and a sort,
not a judgement call, so no LLM is anywhere near it and the same observations
always produce the same winner. The real work lives in
`resolve_observations()`, a pure function over plain `FactObservation`
dataclasses with no session and no clock -- which is what lets the seed tests,
the eval runner and the case page all resolve identically. `resolve()` is a
thin database shell that loads rows and hands them to it.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import SOURCE_PRECEDENCE, CaseFact, FactSource
from app.facts.keys import KEY_ORDER, FactKey

# A loser this close in source rank to the winner is a real disagreement
# worth a human's time, however sure of itself it was.
CONFLICT_RANK_DISTANCE = 1
# ...and a loser this confident is worth flagging at any rank distance.
CONFLICT_CONFIDENCE = 0.7
# Below this, the winning value itself is too shaky to act on.
REVIEW_CONFIDENCE = 0.6

_KNOWN_KEYS = {k.value for k in FactKey}


@dataclass(frozen=True, slots=True)
class FactObservation:
    """One row of `case_facts`, detached from the ORM so the resolution
    logic stays a pure function over plain data."""

    key: FactKey
    value: Any
    confidence: float
    source: FactSource
    source_ref: str | None
    observed_at: datetime


@dataclass(frozen=True, slots=True)
class ResolvedFact:
    key: FactKey
    value: Any
    confidence: float
    source: FactSource
    observed_at: datetime
    conflicting: list[FactObservation] = field(default_factory=list)


def _rank(o: FactObservation) -> tuple[int, float, float]:
    """Sort key: source rank asc, then confidence desc, then recency desc."""
    return (
        SOURCE_PRECEDENCE[o.source],
        -o.confidence,
        -o.observed_at.timestamp(),
    )


def _same_value(a: Any, b: Any) -> bool:
    """Agreement test. Strings compare case- and padding-insensitively so
    "Employed" from a tool call doesn't fight " employed " from a backfill.
    ponytail: no date/number coercion -- add it if the eval shows callers
    and documents disagreeing purely on format.
    """
    if isinstance(a, str) and isinstance(b, str):
        return a.strip().casefold() == b.strip().casefold()
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    return a == b


def resolve_observations(
    observations: Iterable[FactObservation],
) -> dict[FactKey, ResolvedFact]:
    """Pure core: winner per key plus the disagreements worth surfacing."""
    by_key: dict[FactKey, list[FactObservation]] = {}
    for o in observations:
        by_key.setdefault(o.key, []).append(o)

    resolved: dict[FactKey, ResolvedFact] = {}
    for key, rows in by_key.items():
        rows.sort(key=_rank)
        winner, *losers = rows
        winner_rank = SOURCE_PRECEDENCE[winner.source]
        conflicts = [
            lo
            for lo in losers
            if not _same_value(lo.value, winner.value)
            and (
                SOURCE_PRECEDENCE[lo.source] - winner_rank <= CONFLICT_RANK_DISTANCE
                or lo.confidence >= CONFLICT_CONFIDENCE
            )
        ]
        resolved[key] = ResolvedFact(
            key=key,
            value=winner.value,
            confidence=winner.confidence,
            source=winner.source,
            observed_at=winner.observed_at,
            conflicting=conflicts,
        )
    return resolved


def resolve(session: Session, case_id: uuid.UUID) -> dict[FactKey, ResolvedFact]:
    """Resolve every fact on a case. RLS scopes the read to the tenant."""
    rows = session.scalars(
        select(CaseFact).where(CaseFact.case_id == case_id)
    ).all()
    return resolve_observations(
        FactObservation(
            key=FactKey(r.key),
            value=r.value_json,
            confidence=r.confidence,
            source=r.source,
            source_ref=r.source_ref,
            observed_at=r.observed_at,
        )
        for r in rows
        # A key retired from the enum shouldn't crash a case view.
        if r.key in _KNOWN_KEYS
    )


def conflict_reason(winner: ResolvedFact, loser: FactObservation) -> str:
    """Why the winner won, in one line a human can read off the screen.

    The UI has to answer "the caller said March 12, the police report says
    March 14 -- which are we using and why", and the answer is always one of
    these three, in this order.
    """
    if SOURCE_PRECEDENCE[loser.source] > SOURCE_PRECEDENCE[winner.source]:
        return f"{winner.source.value} outranks {loser.source.value}."
    if loser.confidence < winner.confidence:
        return (
            f"Same source; kept the more confident reading "
            f"({winner.confidence:.0%} over {loser.confidence:.0%})."
        )
    return "Same source and confidence; kept the more recent observation."


def needs_human_review(resolved: dict[FactKey, ResolvedFact]) -> list[FactKey]:
    """Keys a human should look at: shaky winner, or a live disagreement."""
    flagged = [
        k
        for k, f in resolved.items()
        if f.confidence < REVIEW_CONFIDENCE or f.conflicting
    ]
    return sorted(flagged, key=lambda k: KEY_ORDER[k])
