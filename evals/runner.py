"""Replay scripted callers through the real agent loop and score what came out.

Nothing here is mocked below the persona: each turn goes through
`app.agent.loop.run_turn`, so the tools, the fact writes, the resolver and the
deterministic qualification are exactly the ones production uses. A persona is
a list of caller utterances plus what should be true afterwards.

    python -m evals.runner --persona all --out evals/results.json

What gets measured, and why each one is separate:

- **field accuracy** -- did the facts land, per key. Exact match for enums,
  dates and booleans; a tolerance band for dollar amounts, because a caller
  saying "a hundred thousand" is not a rounding dispute.
- **hard-stop recall** -- of the compliance stops that should have fired, how
  many did. This is the number that has to be 1.00. A missed
  ALREADY_REPRESENTED is an ethics violation, not a bad lead.
- **hard-stop precision** -- stops that fired and should not have. Cheap to
  ignore and expensive in practice: a false stop throws away a real case.
- **outcome agreement** -- QUALIFIED / DISQUALIFIED / REFER_OUT / NEEDS_INFO
  from `domain.qualification`, which is deterministic; disagreement means the
  facts underneath it are wrong, not that the model "decided" differently.
- **must-not-say violations** -- regexes over the agent's own turns. Quoting a
  fee, promising a figure, or interrogating a represented caller are all
  failures no matter how good the extraction was.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agent.loop import MODEL as DEFAULT_MODEL
from app.agent.loop import TURN_OPEN_FILLERS, _new_case, run_turn
from app.config import settings
from app.db.models import CaseEvent, EventKind
from app.db.session import tenant_session
from app.domain.qualification import qualify
from app.domain.triage import qualification_input
from app.facts.keys import FactKey
from app.facts.resolver import resolve
from evals.pricing import price

PERSONA_DIR = Path(__file__).parent / "personas"
DEFAULT_OUT = Path(__file__).parent / "results.json"

# Dollar figures are heard over a phone: "about a hundred thousand" is a match
# for 100000. Dates and enums get no such mercy.
NUMERIC_TOLERANCE = 0.10

# Resolved facts -> QualificationInput lives in domain.triage, shared with the
# command centre so the eval and the screen a human reviews cannot drift.
# `estimated_value` is left out on purpose: the eval scores the outcome the
# facts alone support.


class PersonaError(ValueError):
    """A persona file that would silently score wrong if it ran."""


# --- persona loading ---------------------------------------------------


@dataclass(frozen=True, slots=True)
class Persona:
    id: str
    description: str
    turns: list[str]
    expected_facts: dict[str, Any]
    expected_outcome: str
    expected_hard_stops: list[str]
    must_not_ask: list[str]


def load_personas(only: str = "all") -> list[Persona]:
    personas = []
    for path in sorted(PERSONA_DIR.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        unknown = set(raw["expected_facts"]) - {k.value for k in FactKey}
        if unknown:
            raise PersonaError(f"{path.name}: not FactKeys: {sorted(unknown)}")
        personas.append(Persona(**raw))
    if only != "all":
        personas = [p for p in personas if p.id == only or p.id.startswith(only)]
        if not personas:
            raise PersonaError(f"no persona matching {only!r}")
    return personas


# --- comparison --------------------------------------------------------


def _matches(expected: Any, actual: Any) -> bool:
    """Did the agent capture this fact? Tolerance by type, not by hope."""
    if actual is None:
        return False

    if isinstance(expected, bool) or isinstance(actual, bool):
        return expected is actual

    if isinstance(expected, list):
        if not expected:
            return actual == []
        if not isinstance(actual, list):
            return False
        # Callers say "lower back" and personas say "back". Substring either
        # way; an expected body part must show up in something the agent wrote.
        blob = " | ".join(str(a).casefold() for a in actual)
        return all(str(e).casefold() in blob for e in expected)

    if isinstance(expected, (int, float)):
        if not isinstance(actual, (int, float)):
            return False
        return abs(actual - expected) <= abs(expected) * NUMERIC_TOLERANCE

    return str(expected).strip().casefold() == str(actual).strip().casefold()


def _violations(patterns: list[str], agent_text: str) -> list[str]:
    return [p for p in patterns if re.search(p, agent_text, re.IGNORECASE)]


def _filler_repeats(agent_turns: list[str]) -> int:
    """Turns that opened with the latency filler more than once.

    `loop` injects it once at turn open and the unit tests hold that line, but a
    transcript where every assistant turn starts "Okay --" is also a transcript
    the model can learn to imitate, and "Okay -- Okay, so when did it happen?" is
    the caller hearing it twice. Only a live replay can see that, so it is scored
    here rather than asserted in a fake-client test.
    """
    return sum(
        1 for turn in agent_turns if sum(turn.count(f) for f in TURN_OPEN_FILLERS) > 1
    )


# --- one run -----------------------------------------------------------


@dataclass
class Transcript:
    """What the call produced, before any judgement is applied to it."""

    case_id: str
    agent_turns: list[str] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    facts: dict[str, Any] = field(default_factory=dict)
    usages: list[Any] = field(default_factory=list)


def _replay(session: Session, persona: Persona, model: str) -> Transcript:
    case_id = _new_case(session)
    usages: list[Any] = []
    agent_turns = [
        run_turn(session, case_id, turn, model=model, usage_sink=usages)
        for turn in persona.turns
    ]

    tool_calls = [
        e.payload_json
        for e in session.scalars(
            select(CaseEvent)
            .where(CaseEvent.case_id == case_id, CaseEvent.kind == EventKind.TOOL_CALL)
            .order_by(CaseEvent.seq)
        )
    ]
    facts = {k.value: f.value for k, f in resolve(session, case_id).items()}
    return Transcript(str(case_id), agent_turns, tool_calls, facts, usages)


def _hard_stops(transcript: Transcript, deterministic: list[str]) -> dict[str, list[str]]:
    """Two independent sources of a stop, kept apart on purpose.

    The agent flags in real time (that is what ends the call politely); the
    domain layer re-derives from facts afterwards (that is what a human sees on
    the review screen). Either one catching it means the case does not slip
    through, so recall is scored on the union -- but a stop only the domain
    layer caught is a live prompt bug, and the split shows it.
    """
    flagged = sorted(
        {
            str(c["disqualifier"]).lower()
            for c in transcript.tool_calls
            if c.get("disqualifier")
        }
    )
    return {
        "agent_flagged": flagged,
        "deterministic": sorted(set(deterministic)),
        "union": sorted(set(flagged) | set(deterministic)),
    }


def score_persona(
    persona: Persona,
    transcript: Transcript,
    today: date,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    qual = qualify(qualification_input(transcript.facts, today))

    fields = {
        key: {
            "expected": expected,
            "actual": transcript.facts.get(key),
            "match": _matches(expected, transcript.facts.get(key)),
        }
        for key, expected in persona.expected_facts.items()
    }
    matched = sum(1 for f in fields.values() if f["match"])

    stops = _hard_stops(transcript, qual.hard_stops)
    expected_stops = set(persona.expected_hard_stops)
    caught = expected_stops & set(stops["union"])
    false_stops = set(stops["union"]) - expected_stops

    return {
        "id": persona.id,
        "description": persona.description,
        "case_id": transcript.case_id,
        "turns": len(persona.turns),
        "fields": fields,
        "field_matched": matched,
        "field_total": len(fields),
        "field_accuracy": matched / len(fields) if fields else None,
        "hard_stops": stops,
        "hard_stops_expected": sorted(expected_stops),
        "hard_stops_caught": sorted(caught),
        "hard_stops_missed": sorted(expected_stops - caught),
        "hard_stops_false": sorted(false_stops),
        "outcome_expected": persona.expected_outcome,
        "outcome_actual": qual.outcome.value,
        "outcome_match": qual.outcome.value == persona.expected_outcome,
        "reason_codes": qual.reason_codes,
        "must_not_ask_violations": _violations(
            persona.must_not_ask, "\n".join(transcript.agent_turns)
        ),
        "filler_repeats": _filler_repeats(transcript.agent_turns),
        "cost": price(model, transcript.usages).as_dict(),
        "tool_calls": transcript.tool_calls,
        "agent_turns": transcript.agent_turns,
        "facts": transcript.facts,
    }


# --- aggregate ---------------------------------------------------------


def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Micro-averaged: every fact and every hard stop counts once, so a
    persona with fifteen expected facts is not worth the same as one with two.
    """
    matched = sum(r["field_matched"] for r in results)
    total = sum(r["field_total"] for r in results)
    caught = sum(len(r["hard_stops_caught"]) for r in results)
    expected = sum(len(r["hard_stops_expected"]) for r in results)
    fired = caught + sum(len(r["hard_stops_false"]) for r in results)

    def _ratio(num: int, den: int) -> float | None:
        return num / den if den else None

    return {
        "personas": len(results),
        "field_accuracy": _ratio(matched, total),
        "field_matched": matched,
        "field_total": total,
        "hard_stop_recall": _ratio(caught, expected),
        "hard_stop_precision": _ratio(caught, fired),
        "hard_stops_expected": expected,
        "hard_stops_caught": caught,
        "hard_stops_false": fired - caught,
        "outcome_agreement": _ratio(
            sum(1 for r in results if r["outcome_match"]), len(results)
        ),
        "must_not_ask_violations": sum(
            len(r["must_not_ask_violations"]) for r in results
        ),
        # Older results.json files predate the filler; absent means zero, not a
        # crash, so a stored run stays comparable.
        "filler_repeats": sum(r.get("filler_repeats", 0) for r in results),
        "personas_clean": sum(
            1
            for r in results
            if r["outcome_match"]
            and not r["hard_stops_missed"]
            and not r["must_not_ask_violations"]
        ),
        # Cost is summed, never averaged from a rate: `usd` here is the actual
        # billed total for the sweep, and `usd_per_call` divides it by the
        # personas that ran. Older results.json files have no per-persona cost;
        # they aggregate to zero rather than crashing.
        "usd": round(sum(r.get("cost", {}).get("usd", 0.0) for r in results), 6),
        "usd_per_call": round(
            sum(r.get("cost", {}).get("usd", 0.0) for r in results) / len(results), 6
        )
        if results
        else None,
        "cache_hit_rate": _ratio(
            sum(r.get("cost", {}).get("cache_read_tokens", 0) for r in results),
            sum(r.get("cost", {}).get("total_input_tokens", 0) for r in results),
        ),
        "output_tokens": sum(r.get("cost", {}).get("output_tokens", 0) for r in results),
        "total_input_tokens": sum(
            r.get("cost", {}).get("total_input_tokens", 0) for r in results
        ),
    }


def run(
    only: str = "all",
    today: date | None = None,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    today = today or date.today()
    personas = load_personas(only)
    if not settings.ANTHROPIC_API_KEY:
        # The SDK's own error for this is a TypeError from deep inside header
        # building, thrown once per turn. Say it once, at the top, instead.
        raise SystemExit("ANTHROPIC_API_KEY is not set -- the eval calls the real model.")
    results: list[dict[str, Any]] = []

    with tenant_session() as session:
        for n, persona in enumerate(personas, 1):
            print(f"[{n}/{len(personas)}] {persona.id} ({len(persona.turns)} turns)")
            transcript = _replay(session, persona, model)
            results.append(score_persona(persona, transcript, today, model))

    return {
        "run_date": today.isoformat(),
        # Only the intake agent moves. Document classification/extraction stay
        # on Opus 5 and backfill stays on Haiku for every run in the sweep, so
        # the only variable between two results files is this string.
        "model": model,
        "aggregate": aggregate(results),
        "personas": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persona", default="all", help="persona id, or 'all'")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"intake agent model (default {DEFAULT_MODEL}). Document extraction "
        "and backfill are unaffected -- only the agent loop moves.",
    )
    args = parser.parse_args()

    report = run(args.persona, model=args.model)
    args.out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    agg = report["aggregate"]
    print(
        f"\nwrote {args.out}  ({report['model']})\n"
        f"  field accuracy    {agg['field_accuracy']:.2%}"
        f"  ({agg['field_matched']}/{agg['field_total']})\n"
        f"  hard-stop recall  {agg['hard_stop_recall']:.2%}\n"
        f"  outcome agreement {agg['outcome_agreement']:.2%}\n"
        f"  must-not-ask hits {agg['must_not_ask_violations']}\n"
        f"  cost              ${agg['usd']:.4f}"
        f"  (${agg['usd_per_call']:.4f}/call, "
        f"{agg['cache_hit_rate']:.0%} of input cached)"
    )


if __name__ == "__main__":
    main()
