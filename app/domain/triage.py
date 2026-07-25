"""Resolved facts -> the three pure domain functions, in one place.

The resolver hands back JSONB values keyed by `FactKey`. Qualification,
settlement and scoring each want a different flat dataclass of those values.
Mapping them is mechanical and was already being done inside the eval runner;
doing it twice would let the command centre and the eval score the same case
differently, which is the one bug that would make both useless.

Field names in `QualificationInput`, `SettlementInput` and `ScoringFacts` are
deliberately identical to their `FactKey` values, so the mapping is a name
match rather than a hand-written table that rots.

Order matters: settlement runs first because qualification's refer-out floor
reads the estimate, and scoring reads both.

Pure module: no DB, no I/O, no LLM.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

from app.domain.qualification import QualificationInput, QualificationResult, qualify
from app.domain.scoring import LeadScore, ScoringFacts, score_lead
from app.domain.settlement import SettlementEstimate, SettlementInput, estimate
from app.facts.keys import FactKey

_FACT_NAMES = {k.value for k in FactKey}

# JSONB gave these back as ISO strings; the domain layer takes `date`.
_DATE_FIELDS = frozenset({"date_of_loss", "first_treatment_date", "last_treatment_date"})


def _from_facts(cls: type, facts: dict[str, Any]) -> dict[str, Any]:
    """Every field of `cls` that shares a name with a FactKey, if we have it.

    Missing stays missing: None means nobody asked, and every domain dataclass
    already reads None as unknown rather than as "no".
    """
    kwargs: dict[str, Any] = {}
    for name in cls.__dataclass_fields__:
        if name not in _FACT_NAMES:
            continue
        value = facts.get(name)
        if value is None:
            continue
        if name in _DATE_FIELDS:
            try:
                value = date.fromisoformat(str(value))
            except ValueError:
                continue  # something non-date landed in the store; skip it
        kwargs[name] = value
    return kwargs


def settlement_input(facts: dict[str, Any]) -> SettlementInput:
    return SettlementInput(**_from_facts(SettlementInput, facts))


def scoring_facts(facts: dict[str, Any]) -> ScoringFacts:
    return ScoringFacts(**_from_facts(ScoringFacts, facts))


def qualification_input(
    facts: dict[str, Any], today: date, estimated_value: int | None = None
) -> QualificationInput:
    return QualificationInput(
        today=today, estimated_value=estimated_value, **_from_facts(QualificationInput, facts)
    )


@dataclass(frozen=True, slots=True)
class CaseTriage:
    qualification: QualificationResult
    estimate: SettlementEstimate
    score: LeadScore


def triage(facts: dict[str, Any], today: date) -> CaseTriage:
    """One case, fully triaged. Deterministic -- same facts, same answer."""
    est = estimate(settlement_input(facts))

    # The refer-out floor only gets a number when there is a number worth
    # trusting. Without specials the estimate is 0, and feeding that in would
    # refer out every case nobody has asked about medical bills yet.
    value = est.p50 if facts.get("medical_specials_to_date") is not None else None

    qual = qualify(qualification_input(facts, today, estimated_value=value))
    return CaseTriage(
        qualification=qual,
        estimate=est,
        score=score_lead(qual, est, scoring_facts(facts)),
    )
