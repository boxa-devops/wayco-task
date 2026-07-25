"""Lead score and routing tier. Deterministic, auditable, pure.

A bare `score=72` is worthless to the person triaging the queue. What ships is
the breakdown: which factor contributed what, and why. `drivers` is the
product; `value` is the sort key.

Weighting, heaviest first -- expected case value, then liability clarity, then
SOL urgency, then contactability. Value dominates because it already contains
the medical signal (settlement.estimate is driven by specials and severity),
so weighting treatment separately would double-count it. The one exception is
the not-treating penalty: an injured claimant who is not treating is the
highest-leverage thing intake finds, and it is fixable today via a provider
match, so it earns its own visible driver.

Urgency raises the score rather than lowering it: this is an attention
ranking, and a case 60 days from its SOL needs a lawyer today.

The score never decides anything on its own. Tier D routes to a declination
letter, which a human must approve before it goes out.

Pure module: no DB, no I/O, no LLM.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field

from app.domain.qualification import Outcome, QualificationResult
from app.domain.settlement import Confidence, SettlementEstimate
from app.domain.sol import SolStatusLevel

# ---------------------------------------------------------------------------
# CALIBRATION TABLE
#
# ILLUSTRATIVE DEFAULTS. The band edges and point weights below are a starting
# point, not a calibrated model -- a firm tunes them against which of its own
# leads actually converted and what they settled for. Revisit after the first
# few hundred closed cases.
# ---------------------------------------------------------------------------

MAX_VALUE_POINTS = 50
MAX_LIABILITY_POINTS = 25
MAX_SOL_POINTS = 15
MAX_CONTACT_POINTS = 10

# Expected value -> points, evaluated top down on the *capped* p50. Capped,
# because a $2M injury behind a $15k policy is a $15k lead.
VALUE_BANDS: tuple[tuple[int, int], ...] = (
    (250_000, 50),
    (100_000, 44),
    (50_000, 36),
    (25_000, 28),
    (10_000, 18),
    (5_000, 9),
    (0, 2),
)

LIABILITY_POINTS: dict[str, int] = {
    "CLEAR": 25,
    "UNCLEAR": 12,
    "DISPUTED": 5,
}
UNKNOWN_LIABILITY_POINTS = 10

# Urgency, not risk. CRITICAL means "put a lawyer on this today".
SOL_POINTS: dict[SolStatusLevel, int] = {
    SolStatusLevel.CRITICAL: 15,
    SolStatusLevel.WARNING: 12,
    SolStatusLevel.OK: 9,
    SolStatusLevel.UNKNOWN: 4,
    SolStatusLevel.EXPIRED: 0,  # unreachable: expired SOL is a hard stop
}

CONTACT_POINTS_CALLBACK_WINDOW = 5
CONTACT_POINTS_PHONE_VERIFIED = 3
CONTACT_POINTS_LANGUAGE_KNOWN = 2

# The provider-match trigger. Injured and not treating destroys value slowly
# and is the single most actionable finding in an intake call.
NOT_TREATING_PENALTY = -8
LOW_CONFIDENCE_PENALTY = -5

TIER_THRESHOLDS: tuple[tuple[int, str], ...] = (
    (70, "A"),  # transfer to attorney now
    (45, "B"),  # nurture
    (25, "C"),  # refer out
    (0, "D"),  # declination letter
)


class Tier(enum.StrEnum):
    A = "A"
    B = "B"
    C = "C"
    D = "D"


@dataclass(frozen=True, slots=True)
class ScoringFacts:
    """The handful of facts the score needs that are not already inside the
    qualification result or the settlement estimate."""

    liability_clarity: str | None = None
    currently_treating: bool | None = None
    body_parts_injured: list[str] | None = None

    # contactability
    phone_verified: bool | None = None
    best_callback_time: str | None = None
    preferred_language: str | None = None


@dataclass(frozen=True, slots=True)
class ScoreDriver:
    name: str
    contribution: int
    explanation: str


@dataclass(frozen=True, slots=True)
class LeadScore:
    value: int
    tier: Tier
    reason_codes: list[str] = field(default_factory=list)
    drivers: list[ScoreDriver] = field(default_factory=list)


def _value_driver(estimate: SettlementEstimate) -> ScoreDriver:
    points = VALUE_BANDS[-1][1]
    for floor, band_points in VALUE_BANDS:
        if estimate.p50 >= floor:
            points = band_points
            break

    note = " (capped by policy limits)" if estimate.capped_by_policy_limits else ""
    return ScoreDriver(
        name="expected_value",
        contribution=points,
        explanation=f"Midpoint estimate ${estimate.p50:,}{note}.",
    )


def _liability_driver(facts: ScoringFacts) -> ScoreDriver:
    clarity = (facts.liability_clarity or "").upper()
    points = LIABILITY_POINTS.get(clarity, UNKNOWN_LIABILITY_POINTS)
    label = clarity.lower() if clarity in LIABILITY_POINTS else "not yet established"
    return ScoreDriver(
        name="liability_clarity",
        contribution=points,
        explanation=f"Liability {label}.",
    )


def _sol_driver(qualification: QualificationResult) -> ScoreDriver:
    sol = qualification.sol
    level = sol.level if sol is not None else SolStatusLevel.UNKNOWN
    points = SOL_POINTS[level]

    if sol is not None and sol.days_remaining is not None:
        explanation = f"{sol.days_remaining} days to the filing deadline ({level})."
    else:
        explanation = "Filing deadline unknown -- date of loss or state missing."

    return ScoreDriver(name="sol_urgency", contribution=points, explanation=explanation)


def _contact_driver(facts: ScoringFacts) -> ScoreDriver:
    points = 0
    have: list[str] = []

    if facts.phone_verified is True:
        points += CONTACT_POINTS_PHONE_VERIFIED
        have.append("verified number")
    if facts.best_callback_time:
        points += CONTACT_POINTS_CALLBACK_WINDOW
        have.append("callback window")
    if facts.preferred_language:
        points += CONTACT_POINTS_LANGUAGE_KNOWN
        have.append("language")

    explanation = (
        f"Reachable: {', '.join(have)}." if have else "No confirmed way to call back."
    )
    return ScoreDriver(
        name="contactability",
        contribution=min(points, MAX_CONTACT_POINTS),
        explanation=explanation,
    )


def _penalties(
    facts: ScoringFacts, estimate: SettlementEstimate
) -> list[ScoreDriver]:
    drivers: list[ScoreDriver] = []

    injured = facts.body_parts_injured is None or bool(facts.body_parts_injured)
    if facts.currently_treating is False and injured:
        drivers.append(
            ScoreDriver(
                name="not_treating",
                contribution=NOT_TREATING_PENALTY,
                explanation=(
                    "Injured but not in treatment -- no records accruing. "
                    "Provider match is the fix."
                ),
            )
        )

    if estimate.confidence is Confidence.LOW:
        drivers.append(
            ScoreDriver(
                name="thin_data",
                contribution=LOW_CONFIDENCE_PENALTY,
                explanation=(
                    f"Estimate confidence LOW; "
                    f"{len(estimate.unknowns_that_would_move_this)} value-moving "
                    "facts still missing."
                ),
            )
        )

    return drivers


def _tier_for(value: int) -> Tier:
    for floor, tier in TIER_THRESHOLDS:
        if value >= floor:
            return Tier(tier)
    return Tier.D


def score_lead(
    qualification_result: QualificationResult,
    settlement_estimate: SettlementEstimate,
    facts: ScoringFacts,
) -> LeadScore:
    """0-100 plus the routing tier, with every point accounted for.

    A hard stop short-circuits to 0/D: there is no partial credit on an ethics
    violation or an expired deadline. The tier is then floored by the
    qualification outcome -- a refer-out never sorts above C however good the
    numbers look, and an incomplete file never reaches A, because A means
    "hand it to an attorney now" and you cannot hand over a file with holes.
    """
    if qualification_result.hard_stops:
        return LeadScore(
            value=0,
            tier=Tier.D,
            reason_codes=[*qualification_result.hard_stops, "hard_stop"],
            drivers=[
                ScoreDriver(
                    name=stop,
                    contribution=0,
                    explanation="Hard stop -- score forced to 0, tier D.",
                )
                for stop in qualification_result.hard_stops
            ],
        )

    drivers = [
        _value_driver(settlement_estimate),
        _liability_driver(facts),
        _sol_driver(qualification_result),
        _contact_driver(facts),
        *_penalties(facts, settlement_estimate),
    ]

    value = max(0, min(100, sum(d.contribution for d in drivers)))
    tier = _tier_for(value)

    reason_codes = [d.name for d in drivers]

    # Outcome floors. The arithmetic ranks; the qualification decision routes.
    if qualification_result.outcome is Outcome.DISQUALIFIED:
        tier = Tier.D
        reason_codes.append("tier_floored_disqualified")
    elif qualification_result.outcome is Outcome.REFER_OUT and tier in (Tier.A, Tier.B):
        tier = Tier.C
        reason_codes.append("tier_floored_refer_out")
    elif qualification_result.outcome is Outcome.NEEDS_INFO and tier is Tier.A:
        tier = Tier.B
        reason_codes.append("tier_floored_needs_info")

    reason_codes.extend(qualification_result.reason_codes)
    if settlement_estimate.capped_by_policy_limits:
        reason_codes.append("value_capped_by_policy_limits")

    return LeadScore(
        value=value, tier=tier, reason_codes=reason_codes, drivers=drivers
    )
