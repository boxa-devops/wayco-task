"""Pipecat voice transport for the intake agent.

There is no agent in this file. Deepgram turns audio into text, `run_turn` from
`app/agent/loop.py` does exactly what it does in text mode -- the same tool
schemas, the same fact writes, the same TURN and TOOL_CALL events -- and
ElevenLabs turns its reply back into audio. Everything here is wiring: a raw
PCM serializer, a processor that hands finished utterances to `run_turn`, and
observers that time each turn.

Transport is deliberately Pipecat's FastAPI websocket. Twilio Media Streams is
the same pipeline with a different transport and serializer.

    uvicorn app.main:app --reload   ->   http://localhost:8000/voice
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import statistics
import time
import uuid
import wave
from collections import deque
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import WebSocket
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    OutputAudioRawFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    UserStoppedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.observers.loggers.metrics_log_observer import MetricsLogObserver
from pipecat.observers.user_bot_latency_observer import (
    LatencyBreakdown,
    UserBotLatencyObserver,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.audio.audio_buffer_processor import AudioBufferProcessor
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_processor import UserTurnProcessor
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agent.backfill import backfill_from_transcript
from app.agent.loop import _new_case, run_turn
from app.agent.prompts import VOICE_GREETING
from app.comms.followup import request_documents
from app.config import settings
from app.db.models import Case, CaseEvent, EventKind
from app.db.session import tenant_session
from app.facts.store import append_event

log = logging.getLogger(__name__)

# The caller may pause mid-sentence; end the turn only after this much silence.
USER_SPEECH_TIMEOUT_S = 0.7
# Ceiling on the wait for a straggling transcript once the turn has ended. Only
# spent when the turn ended with nothing buffered to answer.
TRANSCRIPT_GRACE_S = 0.2

# The /voice page's debug feed: JSON messages sent down the same websocket the
# audio uses. Purely observational -- nothing in the call depends on it.
Debug = Callable[[dict], Awaitable[None]] | None


# --- transport plumbing ------------------------------------------------


class RawPCMSerializer(FrameSerializer):
    """Raw little-endian PCM16 in both directions.

    The browser page sends mic frames as bytes and plays reply frames as bytes,
    so there is nothing to encode. Telephony transports swap this for their own
    serializer (Twilio's is base64 mu-law inside JSON) and nothing else changes.
    """

    def __init__(self, *, sample_rate: int, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self._sample_rate = sample_rate

    async def serialize(self, frame: Frame) -> str | bytes | None:
        if isinstance(frame, OutputAudioRawFrame):
            return frame.audio
        return None

    async def deserialize(self, data: str | bytes) -> Frame | None:
        if isinstance(data, bytes) and data:
            return InputAudioRawFrame(
                audio=data, sample_rate=self._sample_rate, num_channels=1
            )
        return None


# --- latency ------------------------------------------------------------


NS_PER_MS = 1_000_000


class TurnStopwatch(BaseObserver):
    """Per-turn stt-final -> tts-first-byte, read off the frame stream.

    An observer rather than a processor: this measures the pipeline, so it has
    no business sitting inside it. It watches the same frames Pipecat's own
    `UserBotLatencyObserver` does, and reports the one span that observer does
    not -- STT's last transcript of the utterance to the first audio byte of
    the reply.

    Exactly one measurement is armed per user turn and consumed by the first
    audio frame of that turn's reply. A turn that never produces audio is
    dropped and logged, not left armed: carrying a stale start forward is what
    made a turn's number read as time since an earlier turn.

    Observers see a frame once per hop, so frame ids are deduped -- otherwise
    one end-of-turn frame opens the turn twice and the second open reports its
    own predecessor as a dropped turn.
    """

    def __init__(self, debug: Debug = None, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self._debug = debug
        self._seen: deque[int] = deque(maxlen=64)
        self._vad_stop_ns: int | None = None
        self._stt_final_ns: int | None = None
        self._armed_ns: int | None = None
        # Read by AgentBridge to tag its own stage lines onto the same turn.
        self.turn = 0
        self.turn_stt_final_ns: int | None = None
        self.first_byte_ns: int | None = None
        self.first_byte_turn = 0
        self.latencies_ms: list[float] = []

    async def on_push_frame(self, data: FramePushed) -> None:
        if data.direction is not FrameDirection.DOWNSTREAM:
            return
        frame = data.frame
        if frame.id in self._seen:
            return
        self._seen.append(frame.id)

        if isinstance(frame, VADUserStoppedSpeakingFrame):
            self._vad_stop_ns = time.monotonic_ns()
        elif isinstance(frame, TranscriptionFrame):
            # Last one before the turn closes is the utterance's final
            # transcript; Deepgram only sets `finalized` when asked to.
            self._stt_final_ns = time.monotonic_ns()
        elif isinstance(frame, UserStoppedSpeakingFrame):
            self._open_turn()
        elif isinstance(frame, TTSAudioRawFrame):
            await self._first_byte()

    def _open_turn(self) -> None:
        now = time.monotonic_ns()
        if self._armed_ns is not None:
            log.warning(
                "turn %d: no audio for this turn, measurement dropped "
                "(not carried into turn %d)",
                self.turn,
                self.turn + 1,
            )
        self.turn += 1
        # No transcript means the turn ended on something other than speech;
        # fall back to the turn-end mark so the number is at worst too small.
        self._armed_ns = self._stt_final_ns or now
        self.turn_stt_final_ns = self._armed_ns
        if self._vad_stop_ns is not None and self._stt_final_ns is not None:
            log.info(
                "turn %d | user-stopped -> stt-final %.0f ms",
                self.turn,
                (self._stt_final_ns - self._vad_stop_ns) / NS_PER_MS,
            )
        self._vad_stop_ns = None
        self._stt_final_ns = None

    async def _first_byte(self) -> None:
        """Audio with no armed turn is the greeting, or a later frame of a
        reply already stamped. Either way it is not a measurement."""
        if self._armed_ns is None:
            return
        self.first_byte_ns = time.monotonic_ns()
        elapsed_ms = (self.first_byte_ns - self._armed_ns) / NS_PER_MS
        self._armed_ns = None
        self.first_byte_turn = self.turn
        self.latencies_ms.append(elapsed_ms)
        log.info(
            "turn %d | stt-final -> tts-first-byte %.0f ms", self.turn, elapsed_ms
        )
        if self._debug is not None:
            await self._debug(
                {"t": "latency", "ms": round(elapsed_ms), "turn": self.turn}
            )

    def summary(self) -> dict[str, Any]:
        if not self.latencies_ms:
            return {"turns": 0}
        return {
            "turns": len(self.latencies_ms),
            "p50_ms": round(statistics.median(self.latencies_ms)),
            "max_ms": round(max(self.latencies_ms)),
            "mean_ms": round(statistics.fmean(self.latencies_ms)),
            # Per-turn values, not just the aggregate: a summary cannot show a
            # turn whose number spans a turn boundary, and that is exactly the
            # shape worth catching.
            "per_turn_ms": [round(ms) for ms in self.latencies_ms],
        }


# --- the bridge ---------------------------------------------------------


class AgentBridge(FrameProcessor):
    """Accumulates a caller utterance and hands it to the text-mode agent.

    Deepgram emits a TranscriptionFrame per finalised chunk, so an utterance
    arrives in pieces; `UserTurnProcessor` upstream decides when the caller is
    actually done. On that signal the pieces are joined and passed to
    `run_turn`, which owns everything that matters -- tool calls, fact writes,
    the event trail. The reply comes back as prose and goes out as speech.

    The reply is spoken a sentence at a time as the model writes it, so TTS
    starts on the first sentence instead of waiting for the whole turn.

    ponytail: `run_turn` is synchronous (SQLAlchemy + the Anthropic SDK), so it
    runs in a worker thread. One turn is in flight at a time, which is why
    sharing a single Session with the rest of the *call* is safe -- but not with
    teardown, which can start while a cancelled turn's thread is still running,
    so `run_call`'s finally block opens its own. It also means no barge-in: the
    caller cannot interrupt a reply that is already speaking.
    Add an InterruptionFrame handler here if the evals show callers talking over
    the agent.
    """

    def __init__(
        self,
        *,
        session: Session,
        case_id: uuid.UUID,
        stopwatch: TurnStopwatch,
        debug: Debug = None,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)
        self._session = session
        self._case_id = case_id
        self._stopwatch = stopwatch
        self._debug = debug
        self._parts: list[str] = []
        # Set by each transcript that lands, so a turn that ended before its
        # last piece arrived waits on the piece rather than on a timer.
        self._transcript = asyncio.Event()
        self._lock = asyncio.Lock()
        self._seq = 0

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, TranscriptionFrame):
            # Swallowed on purpose: transcripts are input, and forwarding text
            # into TTS would make the agent read the caller back to themselves.
            if frame.text.strip():
                self._parts.append(frame.text.strip())
                self._transcript.set()
            return

        await self.push_frame(frame, direction)

        if isinstance(frame, UserStoppedSpeakingFrame):
            # The turn's clock is armed by TurnStopwatch off the same frame --
            # nothing to start here.
            self.create_task(self._flush())

    async def _flush(self) -> None:
        """Answer what the caller just said, once the last piece of it lands.

        End-of-turn is a system frame, and system frames overtake queued ones,
        so the final TranscriptionFrame of an utterance can still be behind us
        when the turn ends. Pipecat's own aggregator waits the same short grace
        for exactly this reason.

        The wait is on the condition, not the clock: whatever transcript is
        already buffered releases it immediately, and the grace only applies
        when the turn ended with nothing to answer -- the one case where a
        straggler is actually still in flight. 200 ms is the ceiling, not the
        floor.
        """
        if not self._parts:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(
                    self._transcript.wait(), timeout=TRANSCRIPT_GRACE_S
                )
        self._transcript.clear()
        async with self._lock:
            if not self._parts:
                return
            text = " ".join(self._parts)
            self._parts.clear()
            await self._emit({"t": "caller", "text": text})

            # `run_turn` is on a worker thread and `push_frame` is a coroutine,
            # so sentences cross back over a queue: one consumer, so they are
            # spoken in the order they were written.
            loop = asyncio.get_running_loop()
            sentences: asyncio.Queue[str | None] = asyncio.Queue()

            def say(sentence: str) -> None:
                loop.call_soon_threadsafe(sentences.put_nowait, sentence)

            speaking = self.create_task(self._speak(sentences))
            timings: list[dict[str, Any]] = []
            try:
                reply = await asyncio.to_thread(
                    run_turn,
                    self._session,
                    self._case_id,
                    text,
                    on_sentence=say,
                    timings=timings,
                )
            finally:
                await sentences.put(None)
                await speaking

            log.info("caller: %s", text)
            log.info("agent: %s", reply)
            await self._log_stages(timings)
            await self._emit({"t": "agent", "text": reply})
            await self._emit_tool_calls()

    async def _log_stages(self, timings: list[dict[str, Any]]) -> None:
        """The LLM and tool stages of the turn just answered.

        Pipecat measures what Pipecat runs -- STT and TTS report their own TTFB
        and `MetricsLogObserver` prints it. The agent is not a Pipecat service:
        it runs on a worker thread outside the pipeline, so no frame crosses a
        processor for the LLM round trips or the tool calls and there is
        nothing for an observer to see. These come from `run_turn` instead,
        stamped on the same monotonic clock so they line up with the
        stopwatch's stt-final mark.
        """
        turn = self._stopwatch.turn
        stt_final_ns = self._stopwatch.turn_stt_final_ns
        for entry in timings:
            extra = " ".join(
                f"{key}={value}"
                for key, value in entry.items()
                if key not in {"stage", "at", "end", "ms"} and value is not None
            )
            offset = ""
            if stt_final_ns is not None:
                since = (entry["at"] * 1e9 - stt_final_ns) / NS_PER_MS
                offset = f" (stt-final +{since:.0f} ms)"
            log.info(
                "turn %d | %s %.0f ms%s %s",
                turn,
                entry["stage"],
                entry["ms"],
                offset,
                extra,
            )

        # The one span that straddles both clocks: the model's first token to
        # the caller actually hearing something.
        first_token = next(
            (e for e in timings if e["stage"] == "llm_first_token"), None
        )
        if (
            first_token is not None
            and self._stopwatch.first_byte_ns is not None
            and self._stopwatch.first_byte_turn == turn
        ):
            gap_ms = (
                self._stopwatch.first_byte_ns - first_token["end"] * 1e9
            ) / NS_PER_MS
            log.info(
                "turn %d | llm-first-token -> tts-first-byte %.0f ms", turn, gap_ms
            )
        await self._emit({"t": "stages", "turn": turn, "stages": timings})

    async def _speak(self, sentences: asyncio.Queue[str | None]) -> None:
        """Push each sentence to TTS until the turn signals it is done.

        Nothing is pushed for the reply as a whole -- `run_turn` guarantees
        every word of it came through here first, so doing both would say the
        turn twice.
        """
        while (sentence := await sentences.get()) is not None:
            await self.push_frame(TTSSpeakFrame(sentence))

    # --- debug feed -----------------------------------------------------

    async def _emit(self, message: dict) -> None:
        if self._debug is not None:
            await self._debug(message)

    async def _emit_tool_calls(self) -> None:
        """Replay the TOOL_CALL rows this turn wrote to the /voice page.

        ponytail: read back from the timeline instead of threading an
        `on_tool_call` callback through `run_turn` -- the events are already
        written, and the debug feed is the only reader. Safe on this session
        because the turn's worker thread has finished by now.
        """
        if self._debug is None:
            return
        rows = self._session.scalars(
            select(CaseEvent)
            .where(
                CaseEvent.case_id == self._case_id,
                CaseEvent.kind == EventKind.TOOL_CALL,
                CaseEvent.seq > self._seq,
            )
            .order_by(CaseEvent.seq)
        ).all()
        for row in rows:
            self._seq = row.seq
            await self._debug(
                {
                    "t": "tool",
                    "name": row.payload_json.get("tool"),
                    "input": row.payload_json.get("input"),
                    "result": row.payload_json.get("result"),
                    "is_error": bool(row.payload_json.get("is_error")),
                    "disqualifier": row.payload_json.get("disqualifier"),
                }
            )


# --- recording ----------------------------------------------------------


def _write_wav(path: Path, audio: bytes, sample_rate: int, channels: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(audio)


# --- the call -----------------------------------------------------------


def _services() -> tuple[DeepgramSTTService, ElevenLabsTTSService]:
    stt = DeepgramSTTService(
        api_key=settings.DEEPGRAM_API_KEY,
        sample_rate=settings.VOICE_IN_SAMPLE_RATE,
        settings=DeepgramSTTService.Settings(model=settings.DEEPGRAM_MODEL),
    )
    tts = ElevenLabsTTSService(
        api_key=settings.ELEVENLABS_API_KEY,
        sample_rate=settings.VOICE_OUT_SAMPLE_RATE,
        settings=ElevenLabsTTSService.Settings(
            voice=settings.ELEVENLABS_VOICE_ID, model=settings.ELEVENLABS_MODEL
        ),
    )
    return stt, tts


async def run_call(websocket: WebSocket, case_id: uuid.UUID | None = None) -> uuid.UUID:
    """Serve one browser call from accept to hang-up. Returns the case id.

    On the way out: CALL_ENDED with the duration and the latency summary, the
    audio on disk, and one transcript backfill pass.
    """
    await websocket.accept()

    with tenant_session() as session:
        case_id = case_id or _new_case(session)
        case = session.get(Case, case_id)
        if case is None:
            raise ValueError(f"no such case: {case_id}")

        started = time.monotonic()

        async def debug(message: dict) -> None:
            """Send one debug frame to the /voice page.

            Text frames on the same socket the audio uses -- the browser tells
            them apart by type. Never allowed to break the call: a page that
            closed early or a send that races the hang-up is not an incident.
            """
            try:
                await websocket.send_json(message)
            except Exception as exc:  # noqa: BLE001 - observability only
                log.warning("debug frame dropped: %s (%s)", message.get("t"), exc)

        append_event(
            session,
            case,
            EventKind.CALL_STARTED,
            {
                "transport": "websocket",
                "started_at": datetime.now(UTC).isoformat(),
                "in_sample_rate": settings.VOICE_IN_SAMPLE_RATE,
                "out_sample_rate": settings.VOICE_OUT_SAMPLE_RATE,
            },
        )
        session.commit()

        transport = FastAPIWebsocketTransport(
            websocket=websocket,
            params=FastAPIWebsocketParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                audio_in_sample_rate=settings.VOICE_IN_SAMPLE_RATE,
                audio_out_sample_rate=settings.VOICE_OUT_SAMPLE_RATE,
                serializer=RawPCMSerializer(
                    sample_rate=settings.VOICE_IN_SAMPLE_RATE
                ),
            ),
        )
        stt, tts = _services()
        stopwatch = TurnStopwatch(debug)
        bridge = AgentBridge(
            session=session, case_id=case_id, stopwatch=stopwatch, debug=debug
        )
        # Stereo so a reviewer can hear who said what: caller left, agent right.
        recorder = AudioBufferProcessor(
            sample_rate=settings.VOICE_IN_SAMPLE_RATE,
            num_channels=2,
            auto_start_recording=True,
        )

        pipeline = Pipeline(
            [
                transport.input(),
                VADProcessor(vad_analyzer=SileroVADAnalyzer()),
                stt,
                UserTurnProcessor(
                    user_turn_strategies=UserTurnStrategies(
                        stop=[
                            SpeechTimeoutUserTurnStopStrategy(
                                user_speech_timeout=USER_SPEECH_TIMEOUT_S
                            )
                        ]
                    )
                ),
                bridge,
                tts,
                transport.output(),
                recorder,
            ]
        )

        # Pipecat's own latency instrumentation, switched on by enable_metrics:
        # per-service TTFB (Deepgram, ElevenLabs), the user-stopped-speaking to
        # bot-speaking span, and the VAD-stop to turn-release wait. Nothing here
        # is hand-rolled -- the only thing this file measures itself is what
        # runs outside the pipeline. Both observers are read-only.
        latency = UserBotLatencyObserver()

        @latency.event_handler("on_latency_measured")
        async def _on_latency(_observer: object, seconds: float) -> None:
            log.info(
                "turn %d | user-stopped -> bot-speaking %.0f ms",
                stopwatch.turn,
                seconds * 1000,
            )

        @latency.event_handler("on_latency_breakdown")
        async def _on_breakdown(
            _observer: object, breakdown: LatencyBreakdown
        ) -> None:
            for event in breakdown.chronological_events():
                log.info("turn %d | %s", stopwatch.turn, event)

        worker = PipelineWorker(
            pipeline,
            params=PipelineParams(
                audio_in_sample_rate=settings.VOICE_IN_SAMPLE_RATE,
                audio_out_sample_rate=settings.VOICE_OUT_SAMPLE_RATE,
                enable_metrics=True,
            ),
            observers=[stopwatch, latency, MetricsLogObserver()],
            enable_rtvi=False,
        )

        audio_path = Path(settings.RECORDINGS_DIR) / f"{case_id}.wav"
        recorded: list[bytes] = []

        @recorder.event_handler("on_audio_data")
        async def _on_audio_data(
            _recorder: AudioBufferProcessor,
            audio: bytes,
            sample_rate: int,
            num_channels: int,
        ) -> None:
            recorded.append(audio)
            _write_wav(audio_path, b"".join(recorded), sample_rate, num_channels)

        @transport.event_handler("on_client_connected")
        async def _on_connected(_transport: object, _ws: WebSocket) -> None:
            # Both disclosures are a fixed line, not a model turn -- see
            # prompts.VOICE_GREETING. It still goes on the timeline as an
            # assistant TURN so the agent's history starts where the call did.
            append_event(
                session,
                case,
                EventKind.TURN,
                {"role": "assistant", "text": VOICE_GREETING},
            )
            session.commit()
            await debug({"t": "case", "case_id": str(case_id)})
            await debug({"t": "agent", "text": VOICE_GREETING})
            await worker.queue_frames([TTSSpeakFrame(VOICE_GREETING)])

        @transport.event_handler("on_client_disconnected")
        async def _on_disconnected(_transport: object, _ws: WebSocket) -> None:
            await worker.cancel(reason="client disconnected")

        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        try:
            await runner.run()
        finally:
            # Nothing awaited from here down. A hang-up cancels this task, and
            # an await in a cancelled task raises instead of running -- which
            # would cost us the CALL_ENDED row and the backfill on every normal
            # end of call. The recorder flushes itself on EndFrame/CancelFrame,
            # so the audio is already on disk by now.
            duration_s = round(time.monotonic() - started, 1)
            latency = stopwatch.summary()

            # Teardown gets its own Session. A hang-up mid-turn cancels the
            # task waiting on `asyncio.to_thread(run_turn, ...)`, but Python
            # cannot cancel the thread -- `run_turn` keeps writing facts and
            # events on `session` while this block runs on the event loop. One
            # Session used from two threads at once corrupts the connection
            # state, and the blast radius is exactly the end-of-call rows a
            # reviewer reads next. Still nothing awaited: tenant_session is a
            # plain context manager.
            with tenant_session() as teardown:
                end_case = teardown.get(Case, case_id)
                if end_case is None:  # pragma: no cover - it was there a moment ago
                    raise ValueError(f"no such case: {case_id}")
                append_event(
                    teardown,
                    end_case,
                    EventKind.CALL_ENDED,
                    {
                        "duration_s": duration_s,
                        "latency": latency,
                        "audio_path": str(audio_path) if recorded else None,
                    },
                )
                teardown.commit()

                log.info(
                    "call %s ended: %ss, stt-final -> tts-first-byte %s",
                    case_id,
                    duration_s,
                    latency,
                )
                # ponytail: runs inline, so hang-up waits on one LLM call. Move
                # it to the outbox table once the worker function exists -- it
                # is a task_type and a payload, nothing more.
                written = backfill_from_transcript(teardown, case_id)
                if written:
                    log.info("backfill added: %s", ", ".join(k.value for k in written))

                # Ask for the documents the case actually needs, now that
                # backfill has had its say. No-ops without a phone number, and
                # the operator can still fire it by hand from the case page.
                outcome = request_documents(teardown, end_case)
                log.info(
                    "documents requested: %s",
                    [d.value for d in outcome.requested] or outcome.reason_codes,
                )

    return case_id
