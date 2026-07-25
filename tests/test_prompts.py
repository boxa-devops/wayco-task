"""The already-recorded block appended to each caller turn.

It is the only thing telling the model it has already called a tool -- the
history replays prose turns only -- so if this goes wrong the agent re-records
the whole case every turn and the caller waits through the extra round-trips.
"""

from __future__ import annotations

from datetime import UTC, datetime

from app.agent.prompts import known_facts_block
from app.db.models import FactSource
from app.facts.keys import FactKey
from app.facts.resolver import ResolvedFact


def _fact(key: FactKey, value: object) -> ResolvedFact:
    return ResolvedFact(
        key=key,
        value=value,
        confidence=0.9,
        source=FactSource.VOICE_TOOL_CALL,
        observed_at=datetime(2026, 7, 25, tzinfo=UTC),
    )


def test_no_facts_yet_adds_nothing() -> None:
    assert known_facts_block({}) == ""


def test_block_lists_resolved_values_in_key_order() -> None:
    # Deliberately out of declaration order in the dict.
    block = known_facts_block(
        {
            FactKey.BODY_PARTS_INJURED: _fact(
                FactKey.BODY_PARTS_INJURED, ["neck", "lower back"]
            ),
            FactKey.DATE_OF_LOSS: _fact(FactKey.DATE_OF_LOSS, "2026-07-04"),
            FactKey.CLAIMANT_PHONE: _fact(FactKey.CLAIMANT_PHONE, "+15125550134"),
        }
    )
    assert "Do not call a tool to record any of these again." in block
    assert '- date_of_loss = "2026-07-04"' in block
    assert '- body_parts_injured = ["neck", "lower back"]' in block
    # date_of_loss is declared before body_parts_injured, which is before
    # claimant_phone -- the block follows the enum, not the dict.
    assert (
        block.index("date_of_loss")
        < block.index("body_parts_injured")
        < block.index("claimant_phone")
    )
