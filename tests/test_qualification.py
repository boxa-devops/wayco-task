from __future__ import annotations

from dataclasses import replace
from datetime import date

from app.domain.qualification import (
    Outcome,
    QualificationInput,
    qualify,
)
from app.facts.keys import FactKey

TODAY = date(2026, 7, 25)

# A case a firm would take: recent MVA, other driver at fault and cited,
# ER plus imaging, still treating, real limits behind it.
GOOD = QualificationInput(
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
    surgery_recommended=False,
    currently_treating=True,
    medical_specials_to_date=14_000,
    defendant_policy_limits=100_000,
    claimant_has_um_uim=True,
    defendant_commercial=False,
)


# --- hard stops --------------------------------------------------------


def test_already_represented_is_a_hard_stop() -> None:
    result = qualify(replace(GOOD, already_represented=True))

    assert result.outcome is Outcome.DISQUALIFIED
    assert result.hard_stops == ["already_represented"]
    assert result.reason_codes[0] == "already_represented"
    # The picture survives the rejection -- a human sees what was turned away.
    assert "clear_liability" in result.reason_codes


def test_caller_at_fault_is_a_hard_stop() -> None:
    result = qualify(replace(GOOD, at_fault_party="CALLER"))

    assert result.outcome is Outcome.DISQUALIFIED
    assert result.hard_stops == ["caller_at_fault"]
    assert "caller_at_fault" in result.reason_codes
    assert "other_party_at_fault" not in result.reason_codes


def test_expired_sol_is_a_hard_stop() -> None:
    # TX personal injury is 2 years; this loss is 3 years old.
    result = qualify(replace(GOOD, date_of_loss=date(2023, 5, 2)))

    assert result.outcome is Outcome.DISQUALIFIED
    assert result.hard_stops == ["sol_expired"]
    assert "sol_expired" in result.reason_codes
    assert result.sol is not None and result.sol.days_remaining is not None
    assert result.sol.days_remaining < 0


def test_no_injury_is_a_hard_stop() -> None:
    """Explicitly no injuries and no emergency care: property damage only."""
    result = qualify(
        replace(
            GOOD,
            body_parts_injured=[],
            ambulance_taken=False,
            er_visited=False,
            imaging_done=False,
            surgery_recommended=False,
            currently_treating=False,
            medical_specials_to_date=0,
        )
    )

    assert result.outcome is Outcome.DISQUALIFIED
    assert result.hard_stops == ["no_injury"]
    assert "no_emergency_care" in result.reason_codes


def test_no_injury_does_not_fire_when_care_contradicts_the_list() -> None:
    """An empty list next to an ER visit is a data conflict, not a rejection."""
    result = qualify(replace(GOOD, body_parts_injured=[]))

    assert result.hard_stops == []
    assert result.outcome is Outcome.QUALIFIED


def test_hard_stops_stack_rather_than_short_circuit() -> None:
    result = qualify(
        replace(
            GOOD,
            already_represented=True,
            at_fault_party="CALLER",
            date_of_loss=date(2023, 5, 2),
        )
    )

    assert result.hard_stops == ["already_represented", "caller_at_fault", "sol_expired"]


# --- the clean case ----------------------------------------------------


def test_clean_case_qualifies_with_its_reasons() -> None:
    result = qualify(GOOD)

    assert result.outcome is Outcome.QUALIFIED
    assert result.hard_stops == []
    assert result.missing_critical_facts == []
    assert result.reason_codes == [
        "other_party_at_fault",
        "clear_liability",
        "police_report_filed",
        "independent_witnesses",
        "ambulance_from_scene",
        "er_treatment",
        "imaging_done",
        "currently_treating",
        "significant_specials",
        "solid_policy_limits",
        "um_uim_available",
        "sol_ok",
    ]


# --- needs info --------------------------------------------------------


def test_missing_critical_facts_ask_rather_than_decide() -> None:
    result = qualify(
        replace(GOOD, date_of_loss=None, incident_state=None, at_fault_party=None)
    )

    assert result.outcome is Outcome.NEEDS_INFO
    assert result.missing_critical_facts == [
        FactKey.DATE_OF_LOSS,
        FactKey.INCIDENT_STATE,
        FactKey.AT_FAULT_PARTY,
    ]
    assert result.reason_codes[:3] == [
        "missing_date_of_loss",
        "missing_incident_state",
        "missing_at_fault_party",
    ]
    # No date means no deadline -- and no unearned SOL verdict either.
    assert "sol_dol_unknown" in result.reason_codes


def test_unconfigured_state_needs_a_human_not_a_guess() -> None:
    """The fact is present, so it is not NEEDS_INFO; the SOL is simply UNKNOWN."""
    result = qualify(replace(GOOD, incident_state="WY"))

    assert result.outcome is Outcome.QUALIFIED
    assert result.missing_critical_facts == []
    assert "sol_state_unknown" in result.reason_codes


# --- refer out ---------------------------------------------------------


def test_out_of_scope_case_type_refers_out() -> None:
    result = qualify(replace(GOOD, case_type="OTHER"))

    assert result.outcome is Outcome.REFER_OUT
    assert result.reason_codes[0] == "out_of_scope_case_type"
    assert result.hard_stops == []


def test_settlement_estimate_below_the_floor_refers_out() -> None:
    result = qualify(replace(GOOD, estimated_value=3_000))

    assert result.outcome is Outcome.REFER_OUT
    assert result.reason_codes[0] == "below_value_floor"


def test_no_paper_trail_refers_out_when_no_estimate_exists() -> None:
    result = qualify(
        replace(
            GOOD,
            ambulance_taken=False,
            er_visited=False,
            imaging_done=False,
            surgery_recommended=False,
            currently_treating=False,
            medical_specials_to_date=400,
        )
    )

    assert result.outcome is Outcome.REFER_OUT
    assert result.reason_codes[0] == "minimal_damages"
    assert "not_treating" in result.reason_codes
    assert "minimal_specials" in result.reason_codes


# --- pillar signal -----------------------------------------------------


def test_thin_coverage_and_shared_fault_still_qualify_but_say_so() -> None:
    result = qualify(
        replace(
            GOOD,
            at_fault_party="SHARED",
            liability_clarity="DISPUTED",
            claimant_fault_pct=60,
            defendant_policy_limits=25_000,
            claimant_has_um_uim=False,
        )
    )

    assert result.outcome is Outcome.QUALIFIED
    for code in (
        "shared_fault",
        "disputed_liability",
        "comparative_fault_bar_risk",
        "low_policy_limits",
        "no_um_uim",
    ):
        assert code in result.reason_codes
