"""The bridge is the only place voice adds logic of its own: Deepgram hands us
an utterance in pieces, and the agent must be called once, with the whole thing,
and only when the caller is actually finished.

`run_turn` is stubbed -- what is under test is the wiring, not the agent.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable

from pipecat.frames.frames import (
    Frame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import FramePushed
from pipecat.processors.frame_processor import FrameDirection
from pipecat.tests.utils import SleepFrame, run_test

from app.voice import pipeline as voice
from app.voice.pipeline import AgentBridge, TurnStopwatch

CASE_ID = uuid.UUID("44444444-4444-4444-4444-444444444444")


def _transcription(text: str) -> TranscriptionFrame:
    return TranscriptionFrame(text, "caller", "2026-07-25T00:00:00Z")


def _audio() -> TTSAudioRawFrame:
    return TTSAudioRawFrame(b"\x00\x00" * 8, 24000, 1)


async def _observe(stopwatch: TurnStopwatch, *frames: Frame) -> None:
    """Feed frames to the observer the way the pipeline would."""
    for frame in frames:
        await stopwatch.on_push_frame(
            FramePushed(
                source=None,
                destination=None,
                frame=frame,
                direction=FrameDirection.DOWNSTREAM,
                timestamp=0,
            )
        )


def test_utterance_pieces_become_one_agent_turn(monkeypatch) -> None:  # noqa: ANN001
    said: list[str] = []

    def fake_run_turn(
        session: object,
        case_id: uuid.UUID,
        text: str,
        *,
        on_sentence: Callable[[str], None] | None = None,
        timings: list | None = None,
    ) -> str:
        said.append(text)
        # The real loop streams every sentence out before returning them.
        on_sentence("Got it, tell me more.")
        return "Got it, tell me more."

    monkeypatch.setattr(voice, "run_turn", fake_run_turn)
    bridge = AgentBridge(session=None, case_id=CASE_ID, stopwatch=TurnStopwatch())

    down, _ = asyncio.run(
        run_test(
            bridge,
            frames_to_send=[
                _transcription("my neck"),
                _transcription("hurts"),
                UserStoppedSpeakingFrame(),
                # The bridge waits a grace period for straggling transcripts,
                # so hold the pipeline open long enough for the reply.
                SleepFrame(0.5),
            ],
            expected_down_frames=[UserStoppedSpeakingFrame, TTSSpeakFrame],
        )
    )

    assert said == ["my neck hurts"]
    assert down[-1].text == "Got it, tell me more."


def test_the_stopwatch_times_the_first_reply_byte_only() -> None:
    stopwatch = TurnStopwatch()

    asyncio.run(
        _observe(
            stopwatch,
            _transcription("my neck hurts"),
            UserStoppedSpeakingFrame(),
            _audio(),
            _audio(),
        )
    )

    # One measurement per turn, not per audio frame.
    assert len(stopwatch.latencies_ms) == 1
    assert stopwatch.summary()["turns"] == 1


def test_a_turn_without_audio_is_dropped_not_carried_forward() -> None:
    """The regression: a stale start made the next turn's number read as time
    since the earlier turn, which looks cumulative from the start of the call.
    """
    stopwatch = TurnStopwatch()
    started = time.monotonic()

    async def two_turns() -> None:
        await _observe(stopwatch, _transcription("hello"), UserStoppedSpeakingFrame())
        await asyncio.sleep(0.2)  # a turn that never reached TTS
        await _observe(stopwatch, _transcription("still there?"), UserStoppedSpeakingFrame())
        await _observe(stopwatch, _audio())

    asyncio.run(two_turns())
    elapsed_ms = (time.monotonic() - started) * 1000

    assert stopwatch.turn == 2
    assert len(stopwatch.latencies_ms) == 1
    # Turn 2's number covers turn 2 only -- not the 200 ms turn 1 spent silent.
    assert stopwatch.latencies_ms[0] < elapsed_ms - 150


def test_sentences_reach_tts_in_order_as_they_are_written(monkeypatch) -> None:  # noqa: ANN001
    """The point of streaming: TTS starts on sentence one, not on the whole turn.

    Sentences cross from a worker thread to the event loop, so this is also the
    test that would fail if they arrived out of order.
    """
    sentences = ["I'm sorry to hear that.", "Were you hurt?", "Anywhere else?"]

    def fake_run_turn(
        session: object,
        case_id: uuid.UUID,
        text: str,
        *,
        on_sentence: Callable[[str], None] | None = None,
        timings: list | None = None,
    ) -> str:
        for sentence in sentences:
            on_sentence(sentence)
        return " ".join(sentences)

    monkeypatch.setattr(voice, "run_turn", fake_run_turn)
    bridge = AgentBridge(session=None, case_id=CASE_ID, stopwatch=TurnStopwatch())

    down, _ = asyncio.run(
        run_test(
            bridge,
            frames_to_send=[
                _transcription("my back"),
                UserStoppedSpeakingFrame(),
                SleepFrame(0.5),
            ],
            expected_down_frames=[
                UserStoppedSpeakingFrame,
                TTSSpeakFrame,
                TTSSpeakFrame,
                TTSSpeakFrame,
            ],
        )
    )

    # One frame per sentence, in order, and the whole reply is not repeated.
    assert [f.text for f in down if isinstance(f, TTSSpeakFrame)] == sentences


def test_the_debug_feed_mirrors_the_turn_to_the_page(monkeypatch) -> None:  # noqa: ANN001
    """The /voice page's transcript and latency come off this feed."""

    monkeypatch.setattr(
        voice,
        "run_turn",
        lambda s, c, text, on_sentence=None, timings=None: on_sentence("Where?") or "Where?",
    )
    sent: list[dict] = []

    async def debug(message: dict) -> None:
        sent.append(message)

    class _NoEvents:
        """Stands in for the Session: this turn wrote no TOOL_CALL rows."""

        def scalars(self, _statement: object) -> _NoEvents:
            return self

        def all(self) -> list:
            return []

    bridge = AgentBridge(
        session=_NoEvents(), case_id=CASE_ID, stopwatch=TurnStopwatch(), debug=debug
    )

    asyncio.run(
        run_test(
            bridge,
            frames_to_send=[
                _transcription("my back hurts"),
                UserStoppedSpeakingFrame(),
                SleepFrame(0.5),
            ],
            expected_down_frames=[UserStoppedSpeakingFrame, TTSSpeakFrame],
        )
    )

    assert sent == [
        {"t": "caller", "text": "my back hurts"},
        {"t": "stages", "turn": 0, "stages": []},
        {"t": "agent", "text": "Where?"},
    ]

    # Latency is the stopwatch's half of the feed, measured once per turn.
    timed: list[dict] = []

    async def timing_debug(message: dict) -> None:
        timed.append(message)

    asyncio.run(
        _observe(
            TurnStopwatch(timing_debug),
            _transcription("my back hurts"),
            UserStoppedSpeakingFrame(),
            _audio(),
            _audio(),
        )
    )

    assert [m["t"] for m in timed] == ["latency"]
    assert timed[0]["ms"] >= 0
    assert timed[0]["turn"] == 1


def test_transcripts_alone_do_not_call_the_agent(monkeypatch) -> None:  # noqa: ANN001
    said: list[str] = []
    monkeypatch.setattr(
        voice,
        "run_turn",
        lambda s, c, text, on_sentence=None, timings=None: said.append(text) or "hm",
    )
    bridge = AgentBridge(session=None, case_id=CASE_ID, stopwatch=TurnStopwatch())

    # Mid-utterance chunks must not each trigger a turn, and must never reach
    # TTS -- the agent would read the caller back to themselves.
    asyncio.run(
        run_test(
            bridge,
            frames_to_send=[_transcription("I was rear-ended"), SleepFrame(0.5)],
            expected_down_frames=[],
        )
    )

    assert said == []
