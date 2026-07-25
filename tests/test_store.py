"""Validation guards only -- they fire before the session is touched, so
these run without a database. The DB round-trip is covered by test_rls.py.
"""

from __future__ import annotations

import uuid
from datetime import date

import pytest

from app.db.models import FactSource
from app.facts.keys import FactKey
from app.facts.store import UnknownFactKey, _json_safe, write_fact

CASE_ID = uuid.UUID("33333333-3333-3333-3333-333333333333")


class ExplodingSession:
    """Any DB access here means a guard ran too late."""

    def __getattr__(self, name: str):  # noqa: ANN204
        raise AssertionError(f"session.{name} touched before validation")


def test_unknown_key_raises() -> None:
    with pytest.raises(UnknownFactKey):
        write_fact(
            ExplodingSession(),  # type: ignore[arg-type]
            CASE_ID,
            "favourite_colour",
            "blue",
            0.9,
            FactSource.VOICE_TOOL_CALL,
        )


@pytest.mark.parametrize("confidence", [-0.1, 1.1])
def test_confidence_out_of_range_raises(confidence: float) -> None:
    with pytest.raises(ValueError):
        write_fact(
            ExplodingSession(),  # type: ignore[arg-type]
            CASE_ID,
            FactKey.ER_VISITED,
            True,
            confidence,
            FactSource.VOICE_TOOL_CALL,
        )


def test_none_value_raises() -> None:
    with pytest.raises(ValueError):
        write_fact(
            ExplodingSession(),  # type: ignore[arg-type]
            CASE_ID,
            FactKey.DATE_OF_LOSS,
            None,
            0.9,
            FactSource.VOICE_TOOL_CALL,
        )


def test_dates_serialise_to_iso() -> None:
    assert _json_safe(date(2026, 3, 12)) == "2026-03-12"
    assert _json_safe(["neck", "back"]) == ["neck", "back"]
