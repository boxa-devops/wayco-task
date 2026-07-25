"""The backfill's job is to be weak on purpose: it may only fill gaps, its
confidence is capped, and a value the intake tools would reject is rejected
here too. `plan_writes` is the pure core of that, so it is testable without a
database or an API key.
"""

from __future__ import annotations

from app.agent.backfill import MAX_CONFIDENCE, BACKFILLABLE, plan_writes
from app.facts.keys import FactKey


def test_only_missing_keys_are_written() -> None:
    calls = [
        (
            "record_injury",
            {
                "confidence": 0.9,
                "er_visited": True,
                "ambulance_taken": False,
                "imaging_done": True,
            },
        )
    ]
    planned = plan_writes(calls, {FactKey.ER_VISITED, FactKey.AMBULANCE_TAKEN})

    # imaging_done was already captured live, so the backfill leaves it alone.
    assert {p.key for p in planned} == {FactKey.ER_VISITED, FactKey.AMBULANCE_TAKEN}
    # False is a value, not a missing field.
    assert dict((p.key, p.value) for p in planned)[FactKey.AMBULANCE_TAKEN] is False


def test_confidence_is_capped() -> None:
    planned = plan_writes(
        [("record_injury", {"confidence": 1.0, "er_visited": True})],
        {FactKey.ER_VISITED},
    )
    assert planned[0].confidence == MAX_CONFIDENCE


def test_confidence_below_the_cap_is_kept() -> None:
    planned = plan_writes(
        [("record_injury", {"confidence": 0.4, "er_visited": True})],
        {FactKey.ER_VISITED},
    )
    assert planned[0].confidence == 0.4


def test_a_key_is_written_once_even_if_the_model_repeats_it() -> None:
    call = ("record_injury", {"confidence": 0.8, "er_visited": True})
    planned = plan_writes([call, call], {FactKey.ER_VISITED})
    assert len(planned) == 1


def test_schema_violations_are_dropped_not_written() -> None:
    calls = [
        ("record_incident", {"confidence": 0.8, "date_of_loss": "last Tuesday"}),
        ("record_incident", {"confidence": 0.8, "state": "Texas"}),
        ("not_a_tool", {"confidence": 0.8}),
        ("record_incident", {"confidence": 0.8, "date_of_loss": "2026-03-12"}),
    ]
    planned = plan_writes(calls, {FactKey.DATE_OF_LOSS, FactKey.INCIDENT_STATE})

    assert [p.key for p in planned] == [FactKey.DATE_OF_LOSS]
    assert planned[0].value.isoformat() == "2026-03-12"


def test_source_ref_names_the_tool_it_came_from() -> None:
    planned = plan_writes(
        [("record_treatment", {"confidence": 0.5, "currently_treating": True})],
        {FactKey.CURRENTLY_TREATING},
    )
    assert planned[0].source_ref == "backfill:record_treatment"


def test_backfillable_covers_the_pillar_keys() -> None:
    # A key the tools cannot express would silently never be backfilled, so
    # pin the ones that matter most.
    for key in (
        FactKey.DATE_OF_LOSS,
        FactKey.CURRENTLY_TREATING,
        FactKey.DEFENDANT_POLICY_LIMITS,
        FactKey.AT_FAULT_PARTY,
    ):
        assert key in BACKFILLABLE
