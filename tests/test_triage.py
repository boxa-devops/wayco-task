"""Resolved facts -> domain inputs. The mapping is mechanical, which is
exactly why it needs a test: a renamed field fails silently as "unknown".
"""

from __future__ import annotations

from datetime import date

from app.domain.settlement import Confidence
from app.domain.triage import (
    qualification_input,
    scoring_facts,
    settlement_input,
    triage,
)

TODAY = date(2026, 7, 25)

_FULL = {
    "date_of_loss": "2025-03-14",
    "incident_state": "CA",
    "case_type": "MVA",
    "at_fault_party": "OTHER_PARTY",
    "liability_clarity": "CLEAR",
    "body_parts_injured": ["neck", "lower back"],
    "er_visited": True,
    "imaging_done": True,
    "currently_treating": True,
    "medical_specials_to_date": 14200,
    "lost_wages": 3200,
    "defendant_policy_limits": 25000,
    "already_represented": False,
    "best_callback_time": "weekday mornings",
    "preferred_language": "en",
}


def test_dates_are_parsed_not_passed_through_as_strings() -> None:
    assert qualification_input(_FULL, TODAY).date_of_loss == date(2025, 3, 14)


def test_unparseable_date_is_dropped_rather_than_crashing() -> None:
    assert qualification_input({"date_of_loss": "sometime in March"}, TODAY).date_of_loss is None


def test_missing_facts_stay_none_not_false() -> None:
    i = settlement_input({})
    assert i.currently_treating is None
    assert i.medical_specials_to_date is None


def test_each_dataclass_gets_only_the_fields_it_declares() -> None:
    s = settlement_input(_FULL)
    assert s.medical_specials_to_date == 14200
    assert s.defendant_policy_limits == 25000

    f = scoring_facts(_FULL)
    assert f.liability_clarity == "CLEAR"
    assert f.best_callback_time == "weekday mornings"
    # Not a FactKey, so nothing can set it from the store.
    assert f.phone_verified is None


def test_estimate_is_capped_and_the_cap_reaches_the_score() -> None:
    t = triage(_FULL, TODAY)
    assert t.estimate.capped_by_policy_limits is True
    assert t.estimate.p75 == 25000
    assert "value_capped_by_policy_limits" in t.score.reason_codes


def test_value_floor_is_not_applied_when_specials_are_unknown() -> None:
    """The estimate is 0 without specials. Feeding that into the refer-out
    floor would refer out every case nobody has asked about bills yet."""
    facts = {k: v for k, v in _FULL.items() if k != "medical_specials_to_date"}
    t = triage(facts, TODAY)

    assert t.estimate.confidence is Confidence.LOW
    assert "below_value_floor" not in t.qualification.reason_codes
    assert t.qualification.outcome.value == "QUALIFIED"


def test_hard_stop_forces_tier_d() -> None:
    t = triage({**_FULL, "already_represented": True}, TODAY)

    assert t.qualification.hard_stops == ["already_represented"]
    assert t.score.value == 0
    assert t.score.tier.value == "D"
