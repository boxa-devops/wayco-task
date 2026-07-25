"""Settlement range estimation. Deterministic arithmetic, no model call.

The method is the one adjusters and plaintiff firms actually argue over:
economic damages (medicals + projected treatment + lost wages), a severity
tier read off the injury and treatment facts, a multiplier band per tier, then
haircuts for liability risk and comparative fault -- and finally a hard cap at
what can actually be collected. **The cap is the whole point.** A $2M neck is
a $15k case behind a $15k policy, and the most common way to get this wrong is
to model the injury and forget the coverage.

Output is a *range*, not a number, because a point estimate invites being
quoted. `internal_only` is always True and every consumer must honour it:
this number is triage for the firm, never a figure said out loud to a
claimant. Quoting it would be a fee/outcome promise, which the agent may not
make.

`unknowns_that_would_move_this` is the other half of the deliverable -- it is
what intake should go back and ask for, ranked by the fact keys that actually
change the arithmetic.

Pure module: no DB, no I/O, no LLM.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field

from app.facts.keys import FactKey

# ---------------------------------------------------------------------------
# CALIBRATION TABLE
#
# Every number below is an ILLUSTRATIVE DEFAULT, not a valuation model. Real
# deployment replaces these with multipliers regressed against the firm's own
# closed-case data -- by venue, by insurer, by injury type. Jury verdicts in
# Harris County and in rural Illinois do not share a multiplier band. Treat
# this block as configuration a partner signs off on, not as product logic.
# ---------------------------------------------------------------------------

# Multiplier applied to *total economic damages*, per severity tier, as
# (p25, p50, p75). Convention: the multiplier covers the whole claim including
# the specials themselves, so tier 1 at 1.0x means "bills only, no general
# damages" -- the floor for a case with a paper trail but nothing else.
MULTIPLIERS: dict[int, tuple[float, float, float]] = {
    0: (0.0, 0.0, 0.0),  # property damage only -- not a PI case
    1: (1.0, 1.5, 2.0),  # soft tissue, no imaging, short treatment
    2: (1.5, 2.0, 2.75),  # soft tissue, positive imaging, sustained treatment
    3: (2.0, 3.0, 4.0),  # fracture, injections, specialist care
    4: (3.0, 4.0, 5.5),  # surgery or permanent impairment
    5: (4.0, 6.0, 8.0),  # catastrophic
}

SEVERITY_LABELS: dict[int, str] = {
    0: "property_damage_only",
    1: "soft_tissue",
    2: "soft_tissue_with_imaging",
    3: "fracture_or_specialist_care",
    4: "surgery_or_permanent_impairment",
    5: "catastrophic",
}

# Liability risk discount. Disputed liability is not a coin flip in practice --
# it is a discount the carrier will insist on and a plaintiff firm will accept
# to avoid trying it.
LIABILITY_FACTORS: dict[str, float] = {
    "CLEAR": 1.0,
    "UNCLEAR": 0.75,
    "DISPUTED": 0.50,
}
UNKNOWN_LIABILITY_FACTOR = 0.85  # nobody asked yet; assume mild risk

# Treatment gaps. A carrier reads a gap as "the injury resolved and the later
# treatment is litigation-driven". Keyed by *days exceeded*, worst match wins.
TREATMENT_GAP_PENALTY: dict[int, float] = {
    45: 0.80,
    90: 0.65,
}
TREATMENT_GAP_THRESHOLD_DAYS = 45

# Estimates are rounded so nobody mistakes them for precision.
ROUND_TO = 100

# The facts that move the arithmetic. Anything unknown here lands in
# `unknowns_that_would_move_this` and drags confidence down.
VALUE_MOVERS: tuple[FactKey, ...] = (
    FactKey.MEDICAL_SPECIALS_TO_DATE,
    FactKey.PROJECTED_TREATMENT_COST,
    FactKey.LOST_WAGES,
    FactKey.SURGERY_RECOMMENDED,
    FactKey.IMAGING_DONE,
    FactKey.LIABILITY_CLARITY,
    FactKey.CLAIMANT_FAULT_PCT,
    FactKey.DEFENDANT_POLICY_LIMITS,
    FactKey.UM_UIM_LIMITS,
    FactKey.TREATMENT_GAP_DAYS,
)

# Unknown-count bands for confidence. Specials unknown forces LOW regardless.
HIGH_CONFIDENCE_MAX_UNKNOWNS = 2
MEDIUM_CONFIDENCE_MAX_UNKNOWNS = 5


class Confidence(enum.StrEnum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


@dataclass(frozen=True, slots=True)
class SettlementInput:
    """Resolved facts, flattened. Every field optional -- None means nobody
    has asked yet, and is never read as a "no".

    ponytail: `fracture`, `injections_or_specialist_care`,
    `permanent_impairment` and `catastrophic` have no FactKey yet -- the enum
    stops at SURGERY_RECOMMENDED. They are accepted here so the tier ladder is
    complete and testable; extending FactKey to carry them is a schema change
    and needs sign-off first. Until then only tiers 0-2 and 4 are reachable
    from stored facts.
    """

    # damages
    medical_specials_to_date: int | None = None
    projected_treatment_cost: int | None = None
    lost_wages: int | None = None

    # injury / treatment
    body_parts_injured: list[str] | None = None
    ambulance_taken: bool | None = None
    er_visited: bool | None = None
    imaging_done: bool | None = None
    surgery_recommended: bool | None = None
    currently_treating: bool | None = None
    treatment_gap_days: int | None = None

    # severity signals not yet in FactKey -- see class docstring
    fracture: bool | None = None
    injections_or_specialist_care: bool | None = None
    permanent_impairment: bool | None = None
    catastrophic: bool | None = None

    # liability
    liability_clarity: str | None = None
    claimant_fault_pct: int | None = None

    # coverage -- the cap
    defendant_policy_limits: int | None = None
    claimant_has_um_uim: bool | None = None
    um_uim_limits: int | None = None


@dataclass(frozen=True, slots=True)
class SettlementEstimate:
    p25: int
    p50: int
    p75: int
    capped_by_policy_limits: bool = False
    severity_tier: int = 0
    economic_damages: int = 0
    drivers: list[str] = field(default_factory=list)
    unknowns_that_would_move_this: list[FactKey] = field(default_factory=list)
    confidence: Confidence = Confidence.LOW
    internal_only: bool = True
    """Never rendered on a client-facing surface. Quoting it would be an
    outcome promise, which the agent is forbidden from making."""


def _round(value: float) -> int:
    return int(round(value / ROUND_TO) * ROUND_TO)


def severity_tier(i: SettlementInput) -> int:
    """Highest tier whose signal is present. Read top down: the worst thing
    that is true about this claimant decides the band."""
    if i.catastrophic is True:
        return 5
    if i.surgery_recommended is True or i.permanent_impairment is True:
        return 4
    if i.fracture is True or i.injections_or_specialist_care is True:
        return 3

    treated = any((i.ambulance_taken, i.er_visited, i.imaging_done))
    injured = bool(i.body_parts_injured)

    # An explicit empty injury list with no emergency care is the property-
    # damage-only profile. None means unasked, which is not the same answer.
    if i.body_parts_injured is not None and not injured and not treated:
        return 0

    # "Positive imaging" is not a fact we capture -- imaging having been done
    # at all is the available proxy, and it under-reads clean films.
    sustained = i.currently_treating is True or (
        i.medical_specials_to_date is not None
        and i.medical_specials_to_date >= 5_000
    )
    if i.imaging_done is True and sustained:
        return 2
    return 1


def _economic(i: SettlementInput) -> tuple[int, list[str]]:
    drivers: list[str] = []
    total = 0

    if i.medical_specials_to_date:
        total += i.medical_specials_to_date
        drivers.append(f"medical_specials_{i.medical_specials_to_date}")
    if i.projected_treatment_cost:
        total += i.projected_treatment_cost
        drivers.append(f"projected_treatment_{i.projected_treatment_cost}")
    if i.lost_wages:
        total += i.lost_wages
        drivers.append(f"lost_wages_{i.lost_wages}")

    return total, drivers


def _liability_factor(i: SettlementInput) -> tuple[float, list[str]]:
    drivers: list[str] = []

    if i.liability_clarity is None:
        factor = UNKNOWN_LIABILITY_FACTOR
        drivers.append("liability_clarity_unknown")
    else:
        factor = LIABILITY_FACTORS.get(
            i.liability_clarity.upper(), UNKNOWN_LIABILITY_FACTOR
        )
        drivers.append(f"liability_{i.liability_clarity.lower()}")

    if i.claimant_fault_pct:
        # Straight comparative reduction. States that bar recovery outright at
        # 50/51% are handled upstream in qualification, not by zeroing here --
        # the estimate stays honest about what the claim is worth before the
        # bar argument, and the bar is a legal call a human makes.
        pct = max(0, min(100, i.claimant_fault_pct))
        factor *= 1 - pct / 100
        drivers.append(f"comparative_fault_{pct}pct")

    return factor, drivers


def _gap_penalty(i: SettlementInput) -> tuple[float, list[str]]:
    if i.treatment_gap_days is None:
        return 1.0, []

    penalty = 1.0
    matched = 0
    for threshold, value in sorted(TREATMENT_GAP_PENALTY.items()):
        if i.treatment_gap_days > threshold:
            penalty = value
            matched = threshold
    if matched:
        return penalty, [f"treatment_gap_over_{matched}d_{i.treatment_gap_days}d"]
    return 1.0, []


def _policy_cap(i: SettlementInput) -> tuple[int | None, list[str]]:
    """Total collectable. Returns None when the defendant's limits are unknown
    -- UM/UIM alone is not a cap, it is a second layer on top of one."""
    if i.defendant_policy_limits is None:
        return None, ["policy_limits_unknown"]

    cap = i.defendant_policy_limits
    drivers = [f"defendant_policy_limits_{i.defendant_policy_limits}"]

    if i.claimant_has_um_uim is True and i.um_uim_limits:
        cap += i.um_uim_limits
        drivers.append(f"um_uim_limits_{i.um_uim_limits}")

    return cap, drivers


def _unknowns(i: SettlementInput) -> list[FactKey]:
    present: dict[FactKey, object | None] = {
        FactKey.MEDICAL_SPECIALS_TO_DATE: i.medical_specials_to_date,
        FactKey.PROJECTED_TREATMENT_COST: i.projected_treatment_cost,
        FactKey.LOST_WAGES: i.lost_wages,
        FactKey.SURGERY_RECOMMENDED: i.surgery_recommended,
        FactKey.IMAGING_DONE: i.imaging_done,
        FactKey.LIABILITY_CLARITY: i.liability_clarity,
        FactKey.CLAIMANT_FAULT_PCT: i.claimant_fault_pct,
        FactKey.DEFENDANT_POLICY_LIMITS: i.defendant_policy_limits,
        FactKey.UM_UIM_LIMITS: i.um_uim_limits,
        FactKey.TREATMENT_GAP_DAYS: i.treatment_gap_days,
    }
    return [k for k in VALUE_MOVERS if present[k] is None]


def _confidence(i: SettlementInput, unknowns: list[FactKey]) -> Confidence:
    # Without specials there is nothing to multiply -- the range is a
    # placeholder, and saying so is more useful than a wide guess.
    if i.medical_specials_to_date is None:
        return Confidence.LOW
    if len(unknowns) <= HIGH_CONFIDENCE_MAX_UNKNOWNS:
        return Confidence.HIGH
    if len(unknowns) <= MEDIUM_CONFIDENCE_MAX_UNKNOWNS:
        return Confidence.MEDIUM
    return Confidence.LOW


def estimate(facts: SettlementInput) -> SettlementEstimate:
    """Economic damages -> severity band -> liability haircut -> gap penalty
    -> hard cap at policy limits. The cap runs last and is not optional."""
    economic, drivers = _economic(facts)

    tier = severity_tier(facts)
    drivers.append(f"severity_tier_{tier}_{SEVERITY_LABELS[tier]}")

    low, mid, high = MULTIPLIERS[tier]
    values = [economic * low, economic * mid, economic * high]

    liability_factor, liability_drivers = _liability_factor(facts)
    drivers.extend(liability_drivers)
    values = [v * liability_factor for v in values]

    gap_factor, gap_drivers = _gap_penalty(facts)
    drivers.extend(gap_drivers)
    values = [v * gap_factor for v in values]

    cap, cap_drivers = _policy_cap(facts)
    drivers.extend(cap_drivers)

    p25, p50, p75 = (_round(v) for v in values)

    capped = False
    if cap is not None and p75 > cap:
        # MANDATORY. An uncapped estimate is wrong however badly hurt the
        # claimant is -- the carrier cannot pay past the limit.
        capped = True
        p25, p50, p75 = (min(v, cap) for v in (p25, p50, p75))
        drivers.append("capped_by_policy_limits")

    unknowns = _unknowns(facts)
    return SettlementEstimate(
        p25=p25,
        p50=p50,
        p75=p75,
        capped_by_policy_limits=capped,
        severity_tier=tier,
        economic_damages=economic,
        drivers=drivers,
        unknowns_that_would_move_this=unknowns,
        confidence=_confidence(facts, unknowns),
    )
