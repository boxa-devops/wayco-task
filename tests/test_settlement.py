from __future__ import annotations

from dataclasses import replace

from app.domain.settlement import (
    MULTIPLIERS,
    Confidence,
    SettlementInput,
    estimate,
    severity_tier,
)
from app.facts.keys import FactKey

# Baseline: soft tissue with imaging and sustained treatment, clear liability,
# no fault, no gap, real limits behind it. Every other case below is this one
# with a single thing changed, so a delta is always attributable.
BASE = SettlementInput(
    medical_specials_to_date=10_000,
    projected_treatment_cost=0,
    lost_wages=0,
    body_parts_injured=["neck"],
    ambulance_taken=False,
    er_visited=True,
    imaging_done=True,
    surgery_recommended=False,
    currently_treating=True,
    treatment_gap_days=0,
    fracture=False,
    injections_or_specialist_care=False,
    permanent_impairment=False,
    catastrophic=False,
    liability_clarity="CLEAR",
    claimant_fault_pct=0,
    defendant_policy_limits=1_000_000,
    claimant_has_um_uim=False,
    um_uim_limits=0,
)


# --- severity tiers ----------------------------------------------------


def test_tier_0_property_damage_only() -> None:
    i = replace(
        BASE,
        body_parts_injured=[],
        er_visited=False,
        imaging_done=False,
        currently_treating=False,
        medical_specials_to_date=0,
    )
    assert severity_tier(i) == 0
    assert estimate(i).p75 == 0


def test_tier_1_soft_tissue_no_imaging() -> None:
    i = replace(BASE, imaging_done=False)
    assert severity_tier(i) == 1
    # 10k economic * (1.0, 1.5, 2.0), clear liability, no gap.
    e = estimate(i)
    assert (e.p25, e.p50, e.p75) == (10_000, 15_000, 20_000)


def test_tier_2_imaging_plus_sustained_treatment() -> None:
    assert severity_tier(BASE) == 2
    e = estimate(BASE)
    assert (e.p25, e.p50, e.p75) == (15_000, 20_000, 27_500)


def test_tier_2_needs_sustained_treatment_not_just_imaging() -> None:
    # Imaging done but treatment stopped and bills are small -- still tier 1.
    i = replace(BASE, currently_treating=False, medical_specials_to_date=1_200)
    assert severity_tier(i) == 1


def test_tier_3_fracture_or_specialist_care() -> None:
    assert severity_tier(replace(BASE, fracture=True)) == 3
    assert severity_tier(replace(BASE, injections_or_specialist_care=True)) == 3
    e = estimate(replace(BASE, fracture=True))
    assert (e.p25, e.p50, e.p75) == (20_000, 30_000, 40_000)


def test_tier_4_surgery_or_permanent_impairment() -> None:
    assert severity_tier(replace(BASE, surgery_recommended=True)) == 4
    assert severity_tier(replace(BASE, permanent_impairment=True)) == 4
    e = estimate(replace(BASE, surgery_recommended=True))
    assert (e.p25, e.p50, e.p75) == (30_000, 40_000, 55_000)


def test_tier_5_catastrophic_outranks_everything_below_it() -> None:
    i = replace(BASE, catastrophic=True, imaging_done=False, fracture=False)
    assert severity_tier(i) == 5
    e = estimate(i)
    assert (e.p25, e.p50, e.p75) == (40_000, 60_000, 80_000)


def test_tiers_are_monotonic_in_multiplier() -> None:
    """A worse injury can never be worth less on the same economics."""
    p75s = [MULTIPLIERS[t][2] for t in range(6)]
    assert p75s == sorted(p75s)


def test_unasked_injury_question_is_not_a_no() -> None:
    # body_parts_injured=None means nobody asked; must not collapse to tier 0.
    i = replace(BASE, body_parts_injured=None, imaging_done=False)
    assert severity_tier(i) == 1


# --- the cap -----------------------------------------------------------


def test_policy_limits_cap_binds_on_a_large_case() -> None:
    """The acceptance case: $200k of bills behind a $15k policy."""
    i = replace(
        BASE,
        medical_specials_to_date=200_000,
        surgery_recommended=True,
        defendant_policy_limits=15_000,
    )
    e = estimate(i)

    assert e.p75 <= 15_000
    assert e.capped_by_policy_limits is True
    assert "capped_by_policy_limits" in e.drivers
    # Uncapped this is 200k * 3.0 at the low end -- the cap does the work.
    assert e.p25 == 15_000


def test_um_uim_stacks_on_top_of_the_defendant_limit() -> None:
    i = replace(
        BASE,
        medical_specials_to_date=200_000,
        surgery_recommended=True,
        defendant_policy_limits=15_000,
        claimant_has_um_uim=True,
        um_uim_limits=50_000,
    )
    e = estimate(i)
    assert e.p75 == 65_000
    assert e.capped_by_policy_limits is True


def test_um_uim_limits_ignored_when_coverage_not_confirmed() -> None:
    i = replace(
        BASE,
        medical_specials_to_date=200_000,
        surgery_recommended=True,
        defendant_policy_limits=15_000,
        claimant_has_um_uim=False,
        um_uim_limits=50_000,
    )
    assert estimate(i).p75 == 15_000


def test_unknown_defendant_limits_means_no_cap_and_a_flag() -> None:
    i = replace(BASE, defendant_policy_limits=None, um_uim_limits=50_000)
    e = estimate(i)

    assert e.capped_by_policy_limits is False
    assert "policy_limits_unknown" in e.drivers
    assert FactKey.DEFENDANT_POLICY_LIMITS in e.unknowns_that_would_move_this


def test_cap_does_not_fire_when_the_estimate_is_already_under_it() -> None:
    e = estimate(BASE)
    assert e.capped_by_policy_limits is False
    assert e.p75 == 27_500


# --- liability and comparative fault -----------------------------------


def test_disputed_liability_halves_the_range() -> None:
    clear = estimate(BASE)
    disputed = estimate(replace(BASE, liability_clarity="DISPUTED"))

    assert disputed.p50 == clear.p50 // 2
    assert "liability_disputed" in disputed.drivers


def test_comparative_fault_reduces_proportionally() -> None:
    clear = estimate(BASE)
    at_fault = estimate(replace(BASE, claimant_fault_pct=30))

    assert at_fault.p50 == int(round(clear.p50 * 0.70 / 100) * 100)
    assert "comparative_fault_30pct" in at_fault.drivers


def test_unknown_liability_is_discounted_but_not_zeroed() -> None:
    e = estimate(replace(BASE, liability_clarity=None))
    assert 0 < e.p50 < estimate(BASE).p50
    assert "liability_clarity_unknown" in e.drivers


# --- treatment gap -----------------------------------------------------


def test_treatment_gap_under_the_threshold_costs_nothing() -> None:
    assert estimate(replace(BASE, treatment_gap_days=45)).p50 == estimate(BASE).p50


def test_treatment_gap_over_45_days_applies_a_penalty() -> None:
    e = estimate(replace(BASE, treatment_gap_days=60))
    assert e.p50 == 16_000  # 20_000 * 0.80
    assert "treatment_gap_over_45d_60d" in e.drivers


def test_longer_gap_costs_more() -> None:
    short = estimate(replace(BASE, treatment_gap_days=60))
    long = estimate(replace(BASE, treatment_gap_days=120))
    assert long.p50 < short.p50
    assert "treatment_gap_over_90d_120d" in long.drivers


# --- missing data ------------------------------------------------------


def test_empty_intake_is_low_confidence_with_a_full_unknowns_list() -> None:
    e = estimate(SettlementInput())

    assert e.confidence is Confidence.LOW
    assert (e.p25, e.p50, e.p75) == (0, 0, 0)
    assert FactKey.MEDICAL_SPECIALS_TO_DATE in e.unknowns_that_would_move_this
    assert len(e.unknowns_that_would_move_this) == 10
    assert e.internal_only is True


def test_specials_unknown_forces_low_confidence_even_when_little_else_is() -> None:
    i = replace(BASE, medical_specials_to_date=None)
    e = estimate(i)
    assert e.confidence is Confidence.LOW


def test_a_complete_file_reaches_high_confidence() -> None:
    e = estimate(BASE)
    assert e.confidence is Confidence.HIGH
    assert e.unknowns_that_would_move_this == []


def test_partial_file_lands_medium() -> None:
    i = replace(
        BASE,
        projected_treatment_cost=None,
        lost_wages=None,
        um_uim_limits=None,
        treatment_gap_days=None,
    )
    e = estimate(i)
    assert e.confidence is Confidence.MEDIUM


def test_estimates_are_always_ordered() -> None:
    for case in (BASE, replace(BASE, defendant_policy_limits=1_000), SettlementInput()):
        e = estimate(case)
        assert e.p25 <= e.p50 <= e.p75
