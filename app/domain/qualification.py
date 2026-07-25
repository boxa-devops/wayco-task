"""Whether this case gets taken, and the reasons behind the answer.

Deterministic and pure: no DB, no I/O, no model call. The LLM's job upstream
was to put facts in; the decision is arithmetic over those facts, so it can be
unit-tested and shown to a partner line by line.

Shape of the answer: hard stops first -- any one of them ends the analysis --
then the four pillars (liability, damages, coverage, urgency), which never
change the outcome on their own but always explain it. `reason_codes` is the
deliverable; `outcome` is the one-word summary of it.

DISQUALIFIED here means "no human has to wonder why". It is still a
recommendation: the agent may not act on it. Rejecting a case, sending a
retainer, and sending an LOR all sit behind a human approval gate.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import date

from app.domain.sol import ClaimType, SolStatus, sol_status
from app.facts.keys import FactKey

# Case types this firm works. Anything else is a referral, not a rejection --
# the caller may well have a real claim, just not one for us.
IN_SCOPE_CASE_TYPES: frozenset[str] = frozenset(
    {"MVA", "SLIP_AND_FALL", "PREMISES", "DOG_BITE"}
)

# Below this the fee does not cover the file. Applied only to a settlement
# estimate that domain.settlement produced -- never to a guess made here.
REFER_OUT_VALUE_FLOOR = 5_000

# Specials thresholds. "Minimal" plus no emergency care and no active
# treatment is the soft-tissue-with-no-paper-trail profile.
MINIMAL_SPECIALS = 2_000
SIGNIFICANT_SPECIALS = 10_000

# Most comparative-negligence states bar recovery at 50% or 51% of fault.
COMPARATIVE_FAULT_BAR_PCT = 50

LOW_POLICY_LIMITS = 25_000
SOLID_POLICY_LIMITS = 100_000

# Without these four the answer would be a coin flip, so we ask again instead.
CRITICAL_FACTS: tuple[FactKey, ...] = (
    FactKey.DATE_OF_LOSS,
    FactKey.INCIDENT_STATE,
    FactKey.AT_FAULT_PARTY,
    FactKey.BODY_PARTS_INJURED,
)


class Outcome(enum.StrEnum):
    QUALIFIED = "QUALIFIED"
    DISQUALIFIED = "DISQUALIFIED"
    REFER_OUT = "REFER_OUT"
    NEEDS_INFO = "NEEDS_INFO"


@dataclass(frozen=True, slots=True)
class QualificationInput:
    """Resolved facts, flattened to plain values.

    Every field is optional because intake is incremental and an unanswered
    question is not a "no" -- None means unknown and is treated as unknown
    everywhere below. `today` is passed in rather than read from the clock so
    the function stays deterministic.
    """

    today: date

    # incident
    date_of_loss: date | None = None
    incident_state: str | None = None
    case_type: str | None = None
    police_report_filed: bool | None = None

    # liability
    at_fault_party: str | None = None
    liability_clarity: str | None = None
    claimant_fault_pct: int | None = None
    independent_witnesses: bool | None = None

    # injury and treatment
    body_parts_injured: list[str] | None = None
    ambulance_taken: bool | None = None
    er_visited: bool | None = None
    imaging_done: bool | None = None
    surgery_recommended: bool | None = None
    currently_treating: bool | None = None
    medical_specials_to_date: int | None = None

    # coverage
    defendant_policy_limits: int | None = None
    claimant_has_um_uim: bool | None = None
    defendant_commercial: bool | None = None

    # intake
    already_represented: bool | None = None

    # set by domain.settlement once there is enough to estimate on
    estimated_value: int | None = None

    claim_type: ClaimType = ClaimType.PERSONAL_INJURY
    defendant_is_government: bool = False


@dataclass(frozen=True, slots=True)
class QualificationResult:
    outcome: Outcome
    reason_codes: list[str] = field(default_factory=list)
    hard_stops: list[str] = field(default_factory=list)
    missing_critical_facts: list[FactKey] = field(default_factory=list)
    sol: SolStatus | None = None


def _hard_stops(i: QualificationInput, sol: SolStatus) -> list[str]:
    """Any one of these ends the case. Order is the order a human would hit
    them: the ethics violation first, then the ones that are merely fatal."""
    stops: list[str] = []

    if i.already_represented is True:
        stops.append("already_represented")

    if i.at_fault_party == "CALLER":
        stops.append("caller_at_fault")

    if sol.is_expired:
        stops.append("sol_expired")

    # An explicitly empty injury list is a "no injuries" answer; None is
    # nobody having asked yet. Any emergency-care signal outranks the list --
    # that combination is a contradiction, not a rejection.
    if i.body_parts_injured is not None and not i.body_parts_injured:
        treated = any(
            (i.ambulance_taken, i.er_visited, i.imaging_done, i.surgery_recommended)
        )
        if not treated:
            stops.append("no_injury")

    return stops


def _liability_reasons(i: QualificationInput) -> list[str]:
    reasons: list[str] = []

    if i.at_fault_party == "OTHER_PARTY":
        reasons.append("other_party_at_fault")
    elif i.at_fault_party == "SHARED":
        reasons.append("shared_fault")
    elif i.at_fault_party == "UNKNOWN":
        reasons.append("fault_undetermined")

    if i.liability_clarity == "CLEAR":
        reasons.append("clear_liability")
    elif i.liability_clarity == "DISPUTED":
        reasons.append("disputed_liability")
    elif i.liability_clarity == "UNCLEAR":
        reasons.append("unclear_liability")

    if i.claimant_fault_pct is not None:
        if i.claimant_fault_pct >= COMPARATIVE_FAULT_BAR_PCT:
            reasons.append("comparative_fault_bar_risk")
        elif i.claimant_fault_pct > 0:
            reasons.append("comparative_fault")

    if i.police_report_filed is True:
        reasons.append("police_report_filed")
    elif i.police_report_filed is False:
        reasons.append("no_police_report")

    if i.independent_witnesses is True:
        reasons.append("independent_witnesses")

    return reasons


def _damages_reasons(i: QualificationInput) -> list[str]:
    """Medical signal. This is the pillar that actually moves case value, so
    it is the one worth reading first in the UI."""
    reasons: list[str] = []

    if i.ambulance_taken is True:
        reasons.append("ambulance_from_scene")
    if i.er_visited is True:
        reasons.append("er_treatment")
    if i.imaging_done is True:
        reasons.append("imaging_done")
    if i.surgery_recommended is True:
        reasons.append("surgery_recommended")

    if not any(
        (i.ambulance_taken, i.er_visited, i.imaging_done, i.surgery_recommended)
    ):
        reasons.append("no_emergency_care")

    # Injured and not treating is the single most actionable thing intake
    # finds: it is the provider-match trigger, and it is fixable today.
    if i.currently_treating is True:
        reasons.append("currently_treating")
    elif i.currently_treating is False:
        reasons.append("not_treating")

    if i.medical_specials_to_date is not None:
        if i.medical_specials_to_date >= SIGNIFICANT_SPECIALS:
            reasons.append("significant_specials")
        elif i.medical_specials_to_date < MINIMAL_SPECIALS:
            reasons.append("minimal_specials")

    return reasons


def _coverage_reasons(i: QualificationInput) -> list[str]:
    """What can actually be collected. Limits cap the case however hurt the
    claimant is, so thin coverage is a triage fact, not a footnote."""
    reasons: list[str] = []

    if i.defendant_policy_limits is None:
        reasons.append("policy_limits_unknown")
    elif i.defendant_policy_limits <= LOW_POLICY_LIMITS:
        reasons.append("low_policy_limits")
    elif i.defendant_policy_limits >= SOLID_POLICY_LIMITS:
        reasons.append("solid_policy_limits")

    if i.claimant_has_um_uim is True:
        reasons.append("um_uim_available")
    elif i.claimant_has_um_uim is False:
        reasons.append("no_um_uim")

    if i.defendant_commercial is True:
        reasons.append("commercial_defendant")

    return reasons


def _missing_critical(i: QualificationInput) -> list[FactKey]:
    present = {
        FactKey.DATE_OF_LOSS: i.date_of_loss,
        FactKey.INCIDENT_STATE: i.incident_state,
        FactKey.AT_FAULT_PARTY: i.at_fault_party,
        FactKey.BODY_PARTS_INJURED: i.body_parts_injured,
    }
    return [k for k in CRITICAL_FACTS if present[k] is None]


def _is_low_value(i: QualificationInput) -> str | None:
    """Refer-out test. Prefers a real settlement estimate; falls back to the
    no-paper-trail profile only when every input it needs is known."""
    if i.estimated_value is not None:
        if i.estimated_value < REFER_OUT_VALUE_FLOOR:
            return "below_value_floor"
        return None

    if (
        i.medical_specials_to_date is not None
        and i.medical_specials_to_date < MINIMAL_SPECIALS
        and i.currently_treating is False
        and not any(
            (i.ambulance_taken, i.er_visited, i.imaging_done, i.surgery_recommended)
        )
    ):
        return "minimal_damages"
    return None


def qualify(i: QualificationInput) -> QualificationResult:
    """Hard stops, then the four pillars. Reason codes come back either way --
    a disqualified case still gets its liability and damages picture, because
    the human reviewing the rejection needs to see what was thrown away."""
    sol = sol_status(
        i.date_of_loss,
        i.incident_state,
        i.today,
        claim_type=i.claim_type,
        defendant_is_government=i.defendant_is_government,
    )

    hard_stops = _hard_stops(i, sol)
    reasons = [
        *_liability_reasons(i),
        *_damages_reasons(i),
        *_coverage_reasons(i),
        *sol.reason_codes,
    ]
    missing = _missing_critical(i)

    if hard_stops:
        return QualificationResult(
            outcome=Outcome.DISQUALIFIED,
            reason_codes=[*hard_stops, *reasons],
            hard_stops=hard_stops,
            missing_critical_facts=missing,
            sol=sol,
        )

    # A known-out-of-scope case type is decisive even with facts missing --
    # no amount of further intake makes a med-mal claim into a case we take.
    if i.case_type is not None and i.case_type not in IN_SCOPE_CASE_TYPES:
        return QualificationResult(
            outcome=Outcome.REFER_OUT,
            reason_codes=["out_of_scope_case_type", *reasons],
            missing_critical_facts=missing,
            sol=sol,
        )

    if missing:
        return QualificationResult(
            outcome=Outcome.NEEDS_INFO,
            reason_codes=[
                *(f"missing_{k.value}" for k in missing),
                *reasons,
            ],
            missing_critical_facts=missing,
            sol=sol,
        )

    if (low := _is_low_value(i)) is not None:
        return QualificationResult(
            outcome=Outcome.REFER_OUT,
            reason_codes=[low, *reasons],
            sol=sol,
        )

    return QualificationResult(
        outcome=Outcome.QUALIFIED,
        reason_codes=reasons,
        sol=sol,
    )
