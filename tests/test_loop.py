"""The turn loop's latency and honesty rules.

Two things are under test and neither one is the model: how many round trips a
turn costs, and what the agent says when a round trip fails. Both were wrong in
ways that only showed up on a live call -- a turn that spoke, recorded facts,
and then spent a second full round trip being told so, and a fallback line that
apologised for not hearing a caller it had heard perfectly well.

The Anthropic client is faked. What the model writes is not the point; what the
loop does with it is.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import anthropic
import pytest

from app.agent import loop
from app.agent.loop import ACK_REPLY, fallback_reply, turn_open_filler
from app.db.session import tenant_session

# Every turn opens with a content-free filler so the caller is not listening to
# ~2.3 s of silence while the model thinks. It is spoken, so it is part of the
# reply the TURN event stores -- which is why it is on the front of the expected
# text below rather than filtered out of it. `_converse` here is handed one
# message and no history, so this is the filler that turn gets.
FILLER = turn_open_filler(0)


# --- fakes -------------------------------------------------------------


def _tool_use(name: str, call_id: str = "toolu_1") -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", name=name, input={}, id=call_id)


def _text(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


class _FakeStream:
    def __init__(self, round_spec: dict[str, Any]) -> None:
        self._spec = round_spec

    def __enter__(self) -> _FakeStream:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    @property
    def text_stream(self):  # noqa: ANN202 - generator
        if self._spec.get("raises") is not None:
            raise self._spec["raises"]
        yield from self._spec.get("chunks", [])

    def get_final_message(self) -> SimpleNamespace:
        content = [_text(c) for c in self._spec.get("chunks", [])]
        content += [_tool_use(n, f"toolu_{i}") for i, n in enumerate(self._spec.get("tools", []))]
        return SimpleNamespace(
            content=content,
            usage=SimpleNamespace(
                cache_read_input_tokens=0, cache_creation_input_tokens=0
            ),
        )


def _fake_client(rounds: list[dict[str, Any]], calls: list[dict]) -> object:
    """A client that plays `rounds` back in order and records what it was sent."""

    def stream(**kwargs: Any) -> _FakeStream:
        spec = rounds[len(calls)]
        calls.append(kwargs)
        return _FakeStream(spec)

    return SimpleNamespace(messages=SimpleNamespace(stream=stream))


@pytest.fixture
def spoken(monkeypatch) -> list[str]:  # noqa: ANN001
    """Silence the tool layer -- dispatch and the event trail are tested next
    door, and this file is about round trips."""
    monkeypatch.setattr(
        loop,
        "_run_tool",
        lambda session, case, call: SimpleNamespace(
            summary="ok", is_error=False, disqualifier=None, transfer_requested=False
        ),
    )
    return []


def _converse(monkeypatch, rounds: list[dict[str, Any]], spoken: list[str]) -> tuple[str, list[dict]]:
    sent: list[dict] = []
    monkeypatch.setattr(loop, "_client", lambda: _fake_client(rounds, sent))
    reply = loop._converse(
        session=None,
        case=None,
        messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        on_sentence=spoken.append,
        user_text="my neck hurts",
    )
    return reply, sent


# --- the round trip ----------------------------------------------------


def test_a_recording_only_round_that_spoke_ends_the_turn(monkeypatch, spoken) -> None:  # noqa: ANN001
    """The 8.6 second turn. record_* tools return nothing the model needs to
    read, so sending their results back buys a second round trip and a second
    time-to-first-token to be told what the caller already heard."""
    reply, sent = _converse(
        monkeypatch,
        [
            {"chunks": ["Got it, March 12th. "], "tools": ["record_incident"]},
            {"chunks": ["this round must never run"]},
        ],
        spoken,
    )

    assert len(sent) == 1
    assert reply == f"{FILLER} Got it, March 12th."
    assert spoken == [FILLER, "Got it, March 12th."]


def test_a_blocking_tool_still_gets_its_second_round(monkeypatch, spoken) -> None:  # noqa: ANN001
    """A disqualifier is the opposite case: the model has to see the result to
    wind the call down, so the round trip is the point, not overhead."""
    reply, sent = _converse(
        monkeypatch,
        [
            {"chunks": ["I understand. "], "tools": ["flag_disqualifier"]},
            {"chunks": ["Someone from the team will follow up."]},
        ],
        spoken,
    )

    assert len(sent) == 2
    assert reply == f"{FILLER} I understand. Someone from the team will follow up."


def test_a_silent_round_acknowledges_before_the_next_one(monkeypatch, spoken) -> None:  # noqa: ANN001
    """When the model opens with a tool block instead of words, the caller is
    on the phone hearing nothing. Say something now, not after the round trip."""
    reply, sent = _converse(
        monkeypatch,
        [
            {"chunks": [], "tools": ["record_injury"]},
            {"chunks": ["Where does it hurt?"]},
        ],
        spoken,
    )

    assert len(sent) == 2
    # The acknowledgement went out before the second round was ever requested,
    # and it is still needed: the filler covered the wait before round one, this
    # covers the wait before round two.
    assert spoken[:2] == [FILLER, ACK_REPLY]
    assert reply == f"{FILLER} {ACK_REPLY} Where does it hurt?"


# --- the turn-open filler ----------------------------------------------


def test_the_filler_is_said_once_however_many_rounds_run(monkeypatch, spoken) -> None:  # noqa: ANN001
    """The obvious way this breaks: two injection sites, one turn.

    The filler fires at turn open and ACK_REPLY fires per wordless round. Three
    wordless rounds must not produce three of either.
    """
    reply, sent = _converse(
        monkeypatch,
        [
            {"chunks": [], "tools": ["flag_disqualifier"]},
            {"chunks": [], "tools": ["flag_disqualifier"]},
            {"chunks": ["Someone will call you."]},
        ],
        spoken,
    )

    assert len(sent) == 3
    assert spoken.count(FILLER) == 1
    assert spoken.count(ACK_REPLY) == 1
    assert reply.count(FILLER) == 1
    assert reply == f"{FILLER} {ACK_REPLY} Someone will call you."


def test_the_filler_is_content_free() -> None:
    """It is spoken before the model has seen the utterance, so it has to be
    safe straight after "I already have a lawyer" -- no sympathy, no assessment,
    no promise, nothing a persona's must_not_ask would catch."""
    for filler in loop.TURN_OPEN_FILLERS:
        assert len(filler) <= 12
        lowered = filler.lower()
        for banned in ("understand", "sorry", "sound", "help", "we", "your", "case"):
            assert banned not in lowered


def test_a_turn_that_never_answered_says_more_than_the_filler(monkeypatch, spoken) -> None:  # noqa: ANN001
    """The filler must not read as an answer. Every round wordless and the tool
    rounds exhausted: the caller gets a real line, not just "Okay --"."""
    reply, _ = _converse(
        monkeypatch,
        [{"chunks": [], "tools": ["record_injury"]}] * loop.MAX_TOOL_ROUNDS,
        spoken,
    )

    assert reply == f"{FILLER} {ACK_REPLY}"


# --- the cached prefix -------------------------------------------------


def test_the_cached_prefix_is_what_the_next_turn_replays(monkeypatch, spoken) -> None:  # noqa: ANN001
    """The prefix divergence.

    The breakpoint has to sit on the caller's own words, and those words have to
    be replayed next turn byte for byte. The resolved facts change every turn, so
    they ride in a block *after* the breakpoint -- appended inside it, as they
    used to be, the rebuilt history diverged at the previous user turn and the
    cache read stopped there.
    """
    sent: list[dict] = []
    monkeypatch.setattr(
        loop,
        "_client",
        lambda: _fake_client([{"chunks": ["Hello."]}, {"chunks": ["Go on."]}], sent),
    )

    with tenant_session() as session:
        case_id = loop._new_case(session)
        loop.run_turn(session, case_id, "I was rear-ended on March 12th")
        loop.run_turn(session, case_id, "in Austin")

    first, second = sent[0]["messages"], sent[1]["messages"]
    blocks = first[-1]["content"]
    assert blocks[0]["cache_control"] == {"type": "ephemeral"}
    assert blocks[0]["text"] == "I was rear-ended on March 12th"
    # Automatic caching would put the breakpoint on the last block instead --
    # which is exactly where the volatile content is.
    assert "cache_control" not in sent[0]
    assert all("cache_control" not in b for b in blocks[1:])

    # Turn two replays turn one's user message identically, so the cached prefix
    # written at that breakpoint is still a prefix of this request.
    assert second[0]["content"][0]["text"] == blocks[0]["text"]
    assert "cache_control" not in second[0]["content"][0]

    # The turn-open filler is spoken, so it is in the assistant TURN event and
    # comes back in the replay. That is deliberate -- the transcript has to be
    # what the caller heard -- and it is safe: it rides in the assistant turn,
    # behind the breakpoint that sits on the caller's words, so it cannot move
    # the cache and it carries no fact for the backfill to extract.
    assistant = next(m for m in second if m["role"] == "assistant")
    replayed = "".join(
        b["text"] if isinstance(b, dict) else str(b)
        for b in (
            assistant["content"]
            if isinstance(assistant["content"], list)
            else [assistant["content"]]
        )
    )
    assert replayed == f"{turn_open_filler(0)} Hello."
    # Turn two gets the other one, so a 25-turn call is not one token 25 times.
    assert turn_open_filler(1) != turn_open_filler(0)


# --- failure -----------------------------------------------------------


def test_transient_failures_are_retried_and_recorded(monkeypatch, spoken) -> None:  # noqa: ANN001
    overloaded = anthropic.APIStatusError(
        "overloaded",
        response=SimpleNamespace(status_code=529, headers={}, request=None),
        body=None,
    )
    monkeypatch.setattr(loop, "_backoff_s", lambda attempt: 0.0)
    timings: list[dict] = []
    sent: list[dict] = []
    monkeypatch.setattr(
        loop,
        "_client",
        lambda: _fake_client(
            [{"raises": overloaded}, {"chunks": ["Sorry about that."]}], sent
        ),
    )

    reply = loop._converse(
        session=None,
        case=None,
        messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        on_sentence=spoken.append,
        timings=timings,
        user_text="my neck hurts",
    )

    assert reply == f"{FILLER} Sorry about that."
    # The failed attempt is on the stage table rather than invisible inside a
    # turn that just looks slow.
    errors = [t for t in timings if t["stage"] == "llm_error"]
    assert len(errors) == 1
    assert errors[0]["status"] == 529
    assert errors[0]["retrying"] is True


def test_a_bad_key_is_not_retried() -> None:
    """400s and 401s are configuration, not weather. Retrying one just makes
    the caller wait five times as long for the same failure."""
    assert not loop._retryable(
        anthropic.APIStatusError(
            "no credit",
            response=SimpleNamespace(status_code=400, headers={}, request=None),
            body=None,
        )
    )
    assert loop._retryable(
        anthropic.APIStatusError(
            "overloaded",
            response=SimpleNamespace(status_code=529, headers={}, request=None),
            body=None,
        )
    )


def test_preflight_refuses_to_start_without_a_key(monkeypatch) -> None:  # noqa: ANN001
    """Boot is the right place to find out. Mid-call, a dead credential is one
    more fallback line and reads as latency."""
    monkeypatch.setattr(loop.settings, "ANTHROPIC_API_KEY", "")
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        loop.preflight()


def test_the_fallback_never_claims_an_audio_problem_that_did_not_happen() -> None:
    """The bug this replaced: the caller says "March twelfth", the tool writes
    date_of_loss, the round trip fails, and the agent says it could not hear
    them. Three states, three lines, and only one of them mentions audio."""
    heard_nothing = fallback_reply("", spoke=False, facts_written=False)
    got_somewhere = fallback_reply("March twelfth", spoke=False, facts_written=True)
    spoke_already = fallback_reply("March twelfth", spoke=True, facts_written=False)
    our_end = fallback_reply("March twelfth", spoke=False, facts_written=False)

    assert "didn't catch that" in heard_nothing
    # A turn that heard the caller must never apologise for not hearing them.
    for line in (got_somewhere, spoke_already, our_end):
        assert "catch" not in line
        assert "say it again" not in line
    assert got_somewhere == spoke_already == ACK_REPLY
    assert "my end" in our_end
