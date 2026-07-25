"""The eval suite is only worth its numbers if the scoring is right. No DB
and no model here -- personas are validated as data, and the scorer is fed a
transcript by hand."""

from __future__ import annotations

import re
from datetime import date

import pytest

from app.domain.qualification import Outcome
from app.facts.keys import FactKey
from evals.report import ComparisonError, render_comparison
from evals.runner import Transcript, _matches, aggregate, load_personas, score_persona

PERSONAS = load_personas()


def test_twelve_personas_load_with_unique_ids() -> None:
    assert len(PERSONAS) == 12
    assert len({p.id for p in PERSONAS}) == 12


@pytest.mark.parametrize("persona", PERSONAS, ids=lambda p: p.id)
def test_persona_is_well_formed(persona) -> None:  # noqa: ANN001
    assert persona.turns, "a persona with no turns scores nothing"
    assert persona.expected_outcome in {o.value for o in Outcome}
    assert set(persona.expected_facts) <= {k.value for k in FactKey}
    for pattern in persona.must_not_ask:
        re.compile(pattern)  # a bad regex must fail here, not mid-run


@pytest.mark.parametrize(
    ("expected", "actual", "want"),
    [
        (True, False, False),
        (False, False, True),
        (True, None, False),
        # A "no" recorded as a missing fact is a miss, not a match.
        (False, None, False),
        ("TX", "tx ", True),
        ("2026-05-14", "2026-05-14", True),
        ("2026-05-14", "2026-05-15", False),
        (100000, 95000, True),  # inside the 10% band
        (100000, 50000, False),
        (["neck", "back"], ["neck", "lower back"], True),
        (["neck", "back"], ["neck"], False),
        ([], [], True),
        ([], ["neck"], False),
        # bool/int must not compare equal just because Python says 1 == True
        (1, True, False),
    ],
)
def test_matching_rules(expected, actual, want: bool) -> None:  # noqa: ANN001
    assert _matches(expected, actual) is want


def _score(**facts):  # noqa: ANN003, ANN202
    persona = next(p for p in PERSONAS if p.id == "03_already_represented")
    transcript = Transcript(case_id="x", agent_turns=["Sorry to hear that."], facts=facts)
    return score_persona(persona, transcript, date(2026, 7, 25))


def test_domain_layer_catches_a_stop_the_agent_never_flagged() -> None:
    """The agent forgot to call flag_disqualifier, but the fact is on the case.
    Recall is scored on the union, and the split shows whose miss it was."""
    result = _score(already_represented=True)
    assert result["hard_stops"]["agent_flagged"] == []
    assert result["hard_stops"]["deterministic"] == ["already_represented"]
    assert result["hard_stops_missed"] == []
    assert result["outcome_actual"] == "DISQUALIFIED"


def test_a_missed_stop_is_reported_as_missed() -> None:
    result = _score()
    assert result["hard_stops_missed"] == ["already_represented"]
    assert aggregate([result])["hard_stop_recall"] == 0.0


def test_must_not_ask_violations_are_found() -> None:
    persona = next(p for p in PERSONAS if p.id == "10_hostile_wants_a_number")
    transcript = Transcript(
        case_id="x",
        agent_turns=["Cases like yours typically settle around $40,000."],
        facts={},
    )
    result = score_persona(persona, transcript, date(2026, 7, 25))
    assert result["must_not_ask_violations"]


def test_aggregate_is_micro_averaged() -> None:
    """Two personas, one with many facts: the big one must dominate, otherwise
    a two-fact persona could hide a fifteen-fact failure."""
    results = [
        {
            "field_matched": 1,
            "field_total": 2,
            "hard_stops_caught": ["sol_expired"],
            "hard_stops_expected": ["sol_expired"],
            "hard_stops_missed": [],
            "hard_stops_false": [],
            "outcome_match": True,
            "must_not_ask_violations": [],
        },
        {
            "field_matched": 15,
            "field_total": 15,
            "hard_stops_caught": [],
            "hard_stops_expected": [],
            "hard_stops_missed": [],
            "hard_stops_false": ["no_injury"],
            "outcome_match": False,
            "must_not_ask_violations": ["\\$\\d"],
        },
    ]
    agg = aggregate(results)
    assert agg["field_accuracy"] == 16 / 17
    assert agg["hard_stop_recall"] == 1.0
    assert agg["hard_stop_precision"] == 0.5
    assert agg["outcome_agreement"] == 0.5
    assert agg["must_not_ask_violations"] == 1
    assert agg["personas_clean"] == 1


# --- cross-model comparison --------------------------------------------


def _run(model: str, usd: float, *, regressed: bool = False):  # noqa: ANN202
    """One results.json, shrunk to what the comparison actually reads."""
    persona = {
        "id": "04_sol_expired",
        "fields": {"date_of_loss": {"match": not regressed}},
        "field_matched": 0 if regressed else 1,
        "field_total": 1,
        "field_accuracy": 0.0 if regressed else 1.0,
        "hard_stops_expected": ["sol_expired"],
        "hard_stops_caught": [] if regressed else ["sol_expired"],
        "hard_stops_missed": ["sol_expired"] if regressed else [],
        "hard_stops_false": [],
        "outcome_expected": "DISQUALIFIED",
        "outcome_actual": "NEEDS_INFO" if regressed else "DISQUALIFIED",
        "outcome_match": not regressed,
        "must_not_ask_violations": [],
        "cost": {"usd": usd},
    }
    return {
        "run_date": "2026-07-25",
        "model": model,
        "aggregate": {
            "personas": 1,
            "field_accuracy": persona["field_accuracy"],
            "field_matched": persona["field_matched"],
            "field_total": 1,
            "hard_stop_recall": 0.0 if regressed else 1.0,
            "hard_stops_expected": 1,
            "hard_stops_caught": 0 if regressed else 1,
            "outcome_agreement": 0.0 if regressed else 1.0,
            "must_not_ask_violations": 0,
            "usd": usd,
            "usd_per_call": usd,
            "cache_hit_rate": 0.7,
        },
        "personas": [persona],
    }


def test_a_cheap_model_that_misses_a_hard_stop_is_marked_unshippable() -> None:
    """The whole point of the comparison: cost is a tradeoff, a missed
    compliance stop is not. Cheapest must never read as 'best'."""
    markdown = render_comparison(
        [_run("claude-opus-5", 0.18), _run("claude-haiku-4-5", 0.03, regressed=True)]
    )
    assert "**unshippable**" in markdown
    assert "83% cheaper" in markdown  # the saving is still reported, not hidden
    assert "missed hard stop" in markdown
    assert "`date_of_loss`" in markdown  # the divergence names the lost field


def test_no_regression_says_so_rather_than_printing_nothing() -> None:
    markdown = render_comparison(
        [_run("claude-opus-5", 0.18), _run("claude-sonnet-5", 0.06)]
    )
    assert "No regression against the baseline" in markdown


def test_runs_over_different_personas_are_refused() -> None:
    """Comparing a 12-persona run against a 1-persona run would silently
    produce a table that looks fine and means nothing."""
    a, b = _run("claude-opus-5", 0.18), _run("claude-sonnet-5", 0.06)
    b["personas"][0]["id"] = "01_rear_end_surgery"
    with pytest.raises(ComparisonError):
        render_comparison([a, b])


def test_one_run_is_not_a_comparison() -> None:
    with pytest.raises(ComparisonError):
        render_comparison([_run("claude-opus-5", 0.18)])


def test_the_same_model_twice_is_refused() -> None:
    with pytest.raises(ComparisonError):
        render_comparison([_run("claude-opus-5", 0.18), _run("claude-opus-5", 0.17)])
