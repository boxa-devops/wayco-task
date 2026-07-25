from __future__ import annotations

from dataclasses import replace
from datetime import date

from app.domain.qualification import QualificationInput, qualify
from app.domain.scoring import ScoringFacts, Tier, score_lead
from app.domain.settlement import SettlementInput, estimate

TODAY = date(2026, 7, 25)

GOOD_CASE = QualificationInput(
    today=TODAY,
    date_of_loss=date(2026, 5, 2),
    incident_state="TX",
    case_type="MVA",
    police_report_filed=True,
    at_fault_party="OTHER_PARTY",
    liability_clarity="CLEAR",
    claimant_fault_pct=0,
    independent_witnesses=True,
    body_parts_injured=["neck", "lower back"],
    ambulance_taken=True,
    er_visited=True,
    imaging_done=True,
    surgery_recommended=True,
    currently_treating=True,
    medical_specials_to_date=40_000,
    defendant_policy_limits=250_000,
    claimant_has_um_uim=True,
    defendant_commercial=False,
)

GOOD_VALUE = SettlementInput(
    medical_specials_to_date=40_000,
    projected_treatment_cost=0,
    lost_wages=0,
    body_parts_injured=["neck", "lower back"],
    er_visited=True,
    imaging_done=True,
    surgery_recommended=True,
    currently_treating=True,
    treatment_gap_days=0,
    fracture=False,
    permanent_impairment=False,
    catastrophic=False,
    liability_clarity="CLEAR",
    claimant_fault_pct=0,
    defendant_policy_limits=250_000,
    claimant_has_um_uim=True,
    um_uim_limits=100_000,
)

GOOD_FACTS = ScoringFacts(
    liability_clarity="CLEAR",
    currently_treating=True,
    body_parts_injured=["neck", "lower back"],
    phone_verified=True,
    best_callback_time="weekday mornings",
    preferred_language="en",
)


def _score(
    case: QualificationInput = GOOD_CASE,
    value: SettlementInput = GOOD_VALUE,
    facts: ScoringFacts = GOOD_FACTS,
):
    return score_lead(qualify(case), estimate(value), facts)


# --- the happy path ----------------------------------------------------


def test_strong_case_is_tier_a() -> None:
    score = _score()

    assert score.tier is Tier.A
    assert score.value >= 70
    assert {d.name for d in score.drivers} == {
        "expected_value",
        "liability_clarity",
        "sol_urgency",
        "contactability",
    }


def test_every_point_is_accounted_for_by_a_driver() -> None:
    score = _score()
    assert score.value == sum(d.contribution for d in score.drivers)


def test_drivers_carry_an_explanation() -> None:
    score = _score()
    assert all(d.explanation for d in score.drivers)


# --- hard stops --------------------------------------------------------


def test_hard_stop_forces_zero_and_tier_d() -> None:
    score = _score(case=replace(GOOD_CASE, already_represented=True))

    assert score.value == 0
    assert score.tier is Tier.D
    assert "already_represented" in score.reason_codes
    assert "hard_stop" in score.reason_codes


def test_expired_sol_forces_tier_d_however_good_the_numbers() -> None:
    score = _score(case=replace(GOOD_CASE, date_of_loss=date(2020, 1, 1)))

    assert score.value == 0
    assert score.tier is Tier.D
    assert "sol_expired" in score.reason_codes


# --- weighting ---------------------------------------------------------


def test_expected_value_outweighs_every_other_factor() -> None:
    big = _score()
    small = _score(
        value=replace(GOOD_VALUE, medical_specials_to_date=800, surgery_recommended=False)
    )

    value_delta = big.drivers[0].contribution - small.drivers[0].contribution
    assert value_delta >= 25
    assert small.value < big.value


def test_policy_limits_cap_drags_the_score_down() -> None:
    """Same injury, thin policy. Value is what is collectable, not what hurts."""
    thin = _score(value=replace(GOOD_VALUE, defendant_policy_limits=15_000,
                                claimant_has_um_uim=False, um_uim_limits=0))

    assert thin.value < _score().value
    assert "value_capped_by_policy_limits" in thin.reason_codes


def test_disputed_liability_costs_points_twice() -> None:
    """Once through the estimate, once through the liability driver -- both
    are real and both are visible."""
    disputed = _score(
        value=replace(GOOD_VALUE, liability_clarity="DISPUTED"),
        facts=replace(GOOD_FACTS, liability_clarity="DISPUTED"),
    )
    clear = _score()

    assert disputed.value < clear.value
    liability = next(d for d in disputed.drivers if d.name == "liability_clarity")
    assert liability.contribution == 5


def test_urgent_sol_scores_higher_than_a_relaxed_one() -> None:
    """Urgency is an attention ranking: 60 days out beats 2 years out."""
    urgent = _score(case=replace(GOOD_CASE, date_of_loss=date(2024, 9, 1)))
    relaxed = _score()

    urgent_sol = next(d for d in urgent.drivers if d.name == "sol_urgency")
    relaxed_sol = next(d for d in relaxed.drivers if d.name == "sol_urgency")
    assert urgent_sol.contribution > relaxed_sol.contribution


def test_unreachable_claimant_loses_the_contactability_points() -> None:
    unreachable = _score(
        facts=replace(
            GOOD_FACTS,
            phone_verified=None,
            best_callback_time=None,
            preferred_language=None,
        )
    )
    contact = next(d for d in unreachable.drivers if d.name == "contactability")
    assert contact.contribution == 0
    assert unreachable.value < _score().value


# --- penalties ---------------------------------------------------------


def test_injured_and_not_treating_is_a_visible_penalty() -> None:
    score = _score(facts=replace(GOOD_FACTS, currently_treating=False))
    penalty = next(d for d in score.drivers if d.name == "not_treating")
    assert penalty.contribution < 0


def test_thin_data_is_penalised_and_named() -> None:
    score = _score(value=SettlementInput())
    penalty = next(d for d in score.drivers if d.name == "thin_data")
    assert penalty.contribution < 0


# --- tier floors -------------------------------------------------------


def test_refer_out_never_sorts_above_c() -> None:
    score = _score(case=replace(GOOD_CASE, case_type="MEDICAL_MALPRACTICE"))

    assert score.tier is Tier.C
    assert "tier_floored_refer_out" in score.reason_codes


def test_incomplete_file_cannot_reach_a() -> None:
    score = _score(case=replace(GOOD_CASE, incident_state=None))

    assert score.tier is not Tier.A
    assert "tier_floored_needs_info" in score.reason_codes


def test_weak_case_lands_in_d() -> None:
    weak_case = replace(
        GOOD_CASE,
        date_of_loss=None,
        incident_state=None,
        liability_clarity="DISPUTED",
        surgery_recommended=False,
        medical_specials_to_date=400,
        currently_treating=False,
        defendant_policy_limits=None,
    )
    weak_value = SettlementInput(
        medical_specials_to_date=400,
        body_parts_injured=["neck"],
        currently_treating=False,
        liability_clarity="DISPUTED",
    )
    weak_facts = ScoringFacts(
        liability_clarity="DISPUTED",
        currently_treating=False,
        body_parts_injured=["neck"],
    )
    score = _score(case=weak_case, value=weak_value, facts=weak_facts)

    assert score.tier is Tier.D
    assert score.value < 25


def test_score_is_clamped_to_0_100() -> None:
    for case in (GOOD_CASE, replace(GOOD_CASE, already_represented=True)):
        score = _score(case=case)
        assert 0 <= score.value <= 100
