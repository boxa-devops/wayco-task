"""Statute-of-limitations math.

`SOL_BY_STATE` is **deployment-time configuration**, not product logic. Every
firm fills it in for the states it actually practices in, and a paralegal --
not this code -- owns the numbers. Five states (CA, NY, TX, FL, IL) are
seeded here as a deliberate scope cut for the take-home; an unseeded state
returns UNKNOWN rather than guessing, because a wrong deadline is worse than
no deadline.

The numbers below are the ordinary tort deadlines only. Real SOL analysis has
tolling for minors and incapacity, discovery-rule delays, med-mal and
dram-shop special periods, and per-city notice ordinances shorter than the
state rule. None of that is modelled. This function triages; a lawyer decides.

Pure module: no DB, no I/O, no LLM.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import date

# Days remaining below which the case stops being a lead and starts being a
# fire drill.
CRITICAL_DAYS = 90
WARNING_DAYS = 180


@dataclass(frozen=True, slots=True)
class SolRule:
    """One state's filing deadlines, in the units a statute states them in."""

    personal_injury_years: int
    wrongful_death_years: int
    govt_notice_days: int
    notes: str


SOL_BY_STATE: dict[str, SolRule] = {
    "CA": SolRule(
        personal_injury_years=2,
        wrongful_death_years=2,
        govt_notice_days=180,
        notes=(
            "CCP 335.1. Public-entity claim must be presented within 6 months "
            "(Gov. Code 911.2); suit then follows the rejection notice clock."
        ),
    ),
    "NY": SolRule(
        personal_injury_years=3,
        wrongful_death_years=2,
        govt_notice_days=90,
        notes=(
            "CPLR 214(5), 3 years -- unusually long. Notice of claim against a "
            "municipality is 90 days, and the suit period drops to 1 year 90 days."
        ),
    ),
    "TX": SolRule(
        personal_injury_years=2,
        wrongful_death_years=2,
        govt_notice_days=180,
        notes=(
            "CPRC 16.003. Tort Claims Act notice is 6 months, but home-rule "
            "cities commonly shorten it to 45 or 90 days by charter -- check the "
            "municipality before relying on 180."
        ),
    ),
    "FL": SolRule(
        personal_injury_years=2,
        wrongful_death_years=2,
        govt_notice_days=1095,
        notes=(
            "Shortened from 4 years to 2 for causes accruing on or after "
            "2023-03-24; older losses may still be on the 4-year clock. Sec. "
            "768.28 presuit notice is 3 years, plus a 180-day agency review period."
        ),
    ),
    "IL": SolRule(
        personal_injury_years=2,
        wrongful_death_years=2,
        govt_notice_days=365,
        notes=(
            "735 ILCS 5/13-202. Claims against a local public entity run on a "
            "1-year period (745 ILCS 10/8-101), not a notice letter."
        ),
    ),
}


class SolStatusLevel(enum.StrEnum):
    EXPIRED = "EXPIRED"
    CRITICAL = "CRITICAL"
    WARNING = "WARNING"
    OK = "OK"
    UNKNOWN = "UNKNOWN"


class ClaimType(enum.StrEnum):
    PERSONAL_INJURY = "PERSONAL_INJURY"
    WRONGFUL_DEATH = "WRONGFUL_DEATH"


@dataclass(frozen=True, slots=True)
class SolStatus:
    """The deadline, the runway, and why we say so.

    `deadline` and `days_remaining` are None only when the level is UNKNOWN --
    a missing date of loss or a state nobody configured.
    """

    level: SolStatusLevel
    deadline: date | None = None
    days_remaining: int | None = None
    rule: SolRule | None = None
    reason_codes: list[str] = field(default_factory=list)

    @property
    def is_expired(self) -> bool:
        return self.level is SolStatusLevel.EXPIRED


def _add_years(d: date, years: int) -> date:
    """Anniversary date. Feb 29 lands on Feb 28 in a non-leap year, which is
    the conservative direction -- the earlier of the two candidate deadlines."""
    try:
        return d.replace(year=d.year + years)
    except ValueError:
        return d.replace(year=d.year + years, day=28)


def sol_status(
    date_of_loss: date | None,
    state: str | None,
    today: date,
    *,
    claim_type: ClaimType = ClaimType.PERSONAL_INJURY,
    defendant_is_government: bool = False,
) -> SolStatus:
    """Days left to file, and how loudly to shout about it.

    A government defendant swaps the governing deadline to the notice period,
    because missing that kills the claim long before the ordinary SOL runs.
    """
    if date_of_loss is None:
        return SolStatus(SolStatusLevel.UNKNOWN, reason_codes=["sol_dol_unknown"])

    key = (state or "").strip().upper()
    rule = SOL_BY_STATE.get(key)
    if rule is None:
        return SolStatus(
            SolStatusLevel.UNKNOWN,
            reason_codes=["sol_state_unknown" if key else "sol_state_missing"],
        )

    reasons: list[str] = []
    if defendant_is_government:
        deadline = date.fromordinal(date_of_loss.toordinal() + rule.govt_notice_days)
        reasons.append("sol_govt_notice_deadline")
    elif claim_type is ClaimType.WRONGFUL_DEATH:
        deadline = _add_years(date_of_loss, rule.wrongful_death_years)
    else:
        deadline = _add_years(date_of_loss, rule.personal_injury_years)

    days_remaining = (deadline - today).days
    if days_remaining < 0:
        level = SolStatusLevel.EXPIRED
    elif days_remaining < CRITICAL_DAYS:
        level = SolStatusLevel.CRITICAL
    elif days_remaining < WARNING_DAYS:
        level = SolStatusLevel.WARNING
    else:
        level = SolStatusLevel.OK

    reasons.append(f"sol_{level.value.lower()}")
    return SolStatus(
        level=level,
        deadline=deadline,
        days_remaining=days_remaining,
        rule=rule,
        reason_codes=reasons,
    )
