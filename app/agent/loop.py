"""Text-mode intake agent loop.

Voice is a transport, added later. Everything that matters -- the tool calls,
the fact writes, the event trail -- happens here and is identical whether the
words arrive over a websocket or a terminal.

    python -m app.agent.loop --case-id <uuid>
"""

from __future__ import annotations

import argparse
import random
import re
import time
import uuid
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import anthropic
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agent.prompts import intake_system_prompt, known_facts_block
from app.agent.tools import ToolOutcome, UnknownTool, dispatch, tool_schemas
from app.config import settings
from app.db.models import Case, CaseEvent, CaseStatus, CaseType, EventKind, Tenant
from app.db.session import tenant_session
from app.facts.resolver import resolve
from app.facts.store import append_event

MODEL = "claude-opus-5"
MAX_TOKENS = 1024
REQUEST_TIMEOUT_S = 30.0
# Effort low keeps turns short and latency voice-ready. Thinking is left at the
# model default (adaptive) on purpose: with thinking disabled, Opus 5 can write
# a tool call into its visible text instead of emitting a tool_use block, and
# the call then silently never runs -- fatal for a tool-driven intake.
EFFORT = "low"

# `effort` is an Opus/Sonnet parameter; Haiku rejects it. The eval sweep runs
# the intake agent on Haiku to price the tradeoff, so the request has to drop
# the field rather than 400. Keyed on the family, not the exact id, so a future
# Haiku does not silently reintroduce the error.
NO_EFFORT_PARAM = ("haiku",)

# One user turn should not need more than a couple of rounds of tool calls.
# The cap stops a malformed-arguments loop from burning the call.
MAX_TOOL_ROUNDS = 4

# 529 overloaded is transient and the SDK's default two retries is too thin to
# ride one out mid-call. Own the loop instead (client is built with
# max_retries=0) so the base delay is 100 ms rather than the SDK's 500 ms and so
# every failed attempt lands on the stage table as `llm_error`.
RETRY_ATTEMPTS = 5
RETRY_BASE_S = 0.1
RETRY_MAX_S = 2.0

# A tool that only writes facts needs no answer from the model: the turn can end
# as soon as it has run. A tool the model has to *react* to -- a disqualifier, a
# transfer, an SOL check -- needs a second round. Prefix rather than a name list
# so a new record_* tool is classified correctly the day it is added.
RECORDING_PREFIX = "record_"

# Said while a second round runs, when round one emitted a tool block and no
# words. The caller should never sit in silence waiting on a round trip.
ACK_REPLY = "Got it -- give me one second."

# Spoken the instant the turn opens, before the model round begins. Measured, the
# caller waits p50 ~2.3 s for the model's first token and ~2.9 s for the first
# audible byte; conversational turn-taking wants ~800 ms. This does not make the
# turn faster -- it stops the wait being silence.
#
# Content-free by requirement, not by taste. It is spoken before the model has
# seen the utterance, so it has to be safe directly after "I already have a
# lawyer": anything evaluative ("I understand", "that sounds serious") would read
# as advice, sympathy the firm has not earned, or a promise, all of which the
# compliance rules forbid outright and the persona `must_not_ask` regexes test
# for. Two of them alternating on turn index, so a 25-turn call is not 25
# identical tokens -- and deterministic, so the tests and the evals hear exactly
# what the caller hears.
TURN_OPEN_FILLERS = ("Okay --", "Mm-hm --")


def turn_open_filler(turn_index: int) -> str:
    return TURN_OPEN_FILLERS[turn_index % len(TURN_OPEN_FILLERS)]

# A sentence ends at .!? followed by whitespace. Only whitespace already in the
# buffer counts -- a terminator at the end of the buffer may be mid-token.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
# "Dr. Chen" looks exactly like a sentence end. ponytail: a fixed list, not a
# tokeniser -- these are the ones an intake call actually produces, and the cost
# of missing one is a seam in the audio, not wrong words.
_ABBREVIATIONS = ("dr.", "mr.", "mrs.", "ms.", "st.", "no.", "vs.")

# Waiting for a whole sentence costs a measured p50 476 ms after the first token
# arrives -- dead air on top of the model's own ~2.3 s. So the *first* fragment
# of a turn goes out at a clause boundary instead: a comma, colon, semicolon or
# dash with whitespace after it, or a word break past _FRAGMENT_MIN_CHARS,
# whichever lands first. Only the first -- after that the model writes faster
# than TTS speaks, so every later boundary is free and sentences read better.
_CLAUSE_END = re.compile(r"(?<=[,;:])\s+|(?<=[-–—])\s+")
_FRAGMENT_MIN_CHARS = 40


def _is_abbreviation(part: str) -> bool:
    return part.lower().rsplit(" ", 1)[-1] in _ABBREVIATIONS


def first_fragment(buffer: str) -> tuple[str, str] | None:
    """The first speakable fragment of a turn plus the rest, or None if the
    buffer is not yet worth cutting.

    Rejoining head and rest with a single space reproduces `buffer` exactly, so
    the persisted TURN event says the same words whether or not a cut happened.
    """
    clause = _CLAUSE_END.search(buffer)
    if clause is not None:
        return buffer[: clause.start()], buffer[clause.end() :]
    if len(buffer) >= _FRAGMENT_MIN_CHARS:
        head, space, _ = buffer[:_FRAGMENT_MIN_CHARS].rpartition(" ")
        if space:
            return head, buffer[len(head) + 1 :]
    return None


def split_sentences(buffer: str) -> tuple[list[str], str]:
    """Complete sentences ready to speak, plus the unfinished tail.

    Sentences are what the TTS gets to start on before the model has finished
    writing the rest of the turn -- that head start is the whole point.
    """
    parts = _SENTENCE_END.split(buffer)
    tail = parts.pop()
    done: list[str] = []
    for part in parts:
        if done and _is_abbreviation(done[-1]):
            done[-1] = f"{done[-1]} {part}"
        else:
            done.append(part)
    if done and _is_abbreviation(done[-1]):
        tail = f"{done.pop()} {tail}"
    return done, tail


class _Speaker:
    """Turns a stream of text deltas into whole sentences, in order.

    Holds the full reply too: the model can write prose in one round, call a
    tool, then write more, and the TURN event has to be everything the caller
    actually heard -- not just the last round.
    """

    def __init__(self, on_sentence: Callable[[str], None] | None) -> None:
        self._on_sentence = on_sentence
        self._buffer = ""
        self._said: list[str] = []
        self._first = True
        self._wrote = False

    def feed(self, chunk: str) -> None:
        self._buffer += chunk
        sentences, self._buffer = split_sentences(self._buffer)
        if not sentences and self._first:
            # Nothing said yet this turn and no whole sentence ready: release a
            # clause instead of holding the caller in silence. See _CLAUSE_END.
            cut = first_fragment(self._buffer)
            if cut is not None:
                sentences, self._buffer = [cut[0]], cut[1]
        for sentence in sentences:
            self._emit(sentence)

    def flush(self) -> None:
        """End of a round: whatever is left is a sentence whether it looks
        like one or not."""
        tail, self._buffer = self._buffer.strip(), ""
        if tail:
            self._emit(tail)

    def say(self, sentence: str) -> None:
        """Speak a line the model did not write -- the turn-open filler, an
        acknowledgement, a fallback. It counts as part of the turn because the
        caller heard it, but not as the model having answered."""
        self._emit(sentence, model=False)

    def _emit(self, sentence: str, *, model: bool = True) -> None:
        sentence = sentence.strip()
        if not sentence:
            return
        self._first = False
        self._wrote = self._wrote or model
        self._said.append(sentence)
        if self._on_sentence is not None:
            self._on_sentence(sentence)

    @property
    def spoke(self) -> bool:
        return bool(self._said)

    @property
    def wrote(self) -> bool:
        """The model itself produced prose this turn.

        Distinct from `spoke`: a line we injected to cover a wait means the
        caller heard something, not that they were answered. Every "has this
        turn got anywhere" decision wants this one, or the turn-open filler
        would suppress the acknowledgement and the fallback both.
        """
        return self._wrote

    @property
    def text(self) -> str:
        return " ".join(self._said)


class _LLMFailure(Exception):
    """The model call failed after retries. Carries the line already spoken to
    the caller, because only `_converse` knows what the turn had got through."""

    def __init__(self, reply: str, cause: Exception) -> None:
        super().__init__(str(cause))
        self.reply = reply
        self.cause = cause


def fallback_reply(user_text: str, spoke: bool, facts_written: bool) -> str:
    """What to say when the model call fails.

    A fallback must never assert something that is not true. "I lost you"
    claims an audio problem, and if the caller was heard, tools ran, and the
    facts landed, that is a lie the caller can catch -- they said it, we wrote
    it down, and then we asked them to repeat it. Three cases, three lines:
    nothing was transcribed (a real audio problem), the turn got somewhere
    (acknowledge and move on), or our end broke (say so, vaguely).

    None of them ask for a fact back. Re-asking is what `resolve()` exists to
    prevent, and a fallback is the worst possible place to do it.
    """
    if not user_text.strip():
        return "Sorry, I didn't catch that -- could you say it again?"
    if spoke or facts_written:
        return ACK_REPLY
    return "Sorry, give me just a second -- something hiccuped on my end."


def _stage(
    timings: list[dict[str, Any]] | None,
    stage: str,
    started: float,
    **extra: Any,
) -> None:
    """Record one stage of a turn: when it started, when it ended, how long.

    Pipecat's metrics cover the stages Pipecat owns -- STT and TTS. It cannot
    see these: the agent runs on a worker thread outside the pipeline, so there
    is no frame to observe and no processor to attribute the time to. The
    absolute `at`/`end` marks are on `time.monotonic()`, the same clock the
    voice observer uses, so the two sets of numbers line up.
    """
    if timings is None:
        return
    now = time.monotonic()
    timings.append(
        {"stage": stage, "at": started, "end": now, "ms": (now - started) * 1000, **extra}
    )


@lru_cache
def _client() -> anthropic.Anthropic:
    """Built lazily so importing this module works without an API key.

    `max_retries=0` on purpose: `_stream_round` owns the retry loop, and two
    layers of backoff would multiply the wait on a call that is already late.
    """
    return anthropic.Anthropic(
        api_key=settings.ANTHROPIC_API_KEY or None,
        timeout=REQUEST_TIMEOUT_S,
        max_retries=0,
    )


def _retryable(exc: anthropic.APIError) -> bool:
    """529 overloaded, 500s, 429, and connection drops. A 400 or a 401 is a bug
    or an empty balance -- retrying either just makes the caller wait longer."""
    if isinstance(exc, anthropic.APIConnectionError):
        return True
    status = getattr(exc, "status_code", None)
    return status is not None and (status == 429 or status >= 500)


def _backoff_s(attempt: int) -> float:
    """Exponential from a 100 ms base, jittered so a fleet of calls retrying
    off the same outage does not come back in lockstep."""
    return min(RETRY_BASE_S * 2**attempt, RETRY_MAX_S) * random.uniform(0.5, 1.5)


def preflight() -> None:
    """One cheap call at boot. Raises RuntimeError with a readable message.

    An expired key or an empty balance is a 401/400 on the first real turn --
    which on voice means the caller hears the fallback line and the failure
    looks like a latency problem. Better to refuse to start.
    """
    if not settings.ANTHROPIC_API_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY is not set -- the agent cannot run.")
    try:
        _client().messages.create(
            model=MODEL, max_tokens=1, messages=[{"role": "user", "content": "ok"}]
        )
    except anthropic.APIStatusError as exc:
        raise RuntimeError(
            f"Anthropic preflight failed ({exc.status_code} {exc.type}): {exc.message}\n"
            "Check ANTHROPIC_API_KEY and the workspace credit balance."
        ) from exc
    except anthropic.APIConnectionError as exc:
        raise RuntimeError(f"Anthropic unreachable at boot: {exc}") from exc


def _history(session: Session, case_id: uuid.UUID) -> list[dict[str, Any]]:
    """Rebuild the conversation from the event log -- the API is stateless.

    ponytail: only the prose turns are replayed, not the tool_use/tool_result
    blocks from earlier turns. Keeps context small, and the facts they produced
    are in the store either way. What the model loses is any memory of having
    called a tool -- so `run_turn` appends the resolved facts to the live turn
    instead. Replaying the tool blocks is the alternative, at several times the
    context.

    Content is a one-element block list rather than a bare string so that a
    replayed turn is byte-identical to the turn as it was originally sent --
    which is what the cached prefix was keyed on. See `run_turn`.
    """
    rows = session.scalars(
        select(CaseEvent)
        .where(CaseEvent.case_id == case_id, CaseEvent.kind == EventKind.TURN)
        .order_by(CaseEvent.seq)
    ).all()
    return [
        {
            "role": r.payload_json["role"],
            "content": [{"type": "text", "text": r.payload_json["text"]}],
        }
        for r in rows
    ]


def _run_tool(session: Session, case: Case, call: Any) -> ToolOutcome:
    """Run one tool call and put it on the timeline either way."""
    try:
        outcome = dispatch(session, case, call.name, call.input)
    except (UnknownTool, ValidationError) as exc:
        outcome = ToolOutcome(
            summary=f"Rejected: {exc}. Fix the arguments and call it again.",
            is_error=True,
        )
    append_event(
        session,
        case,
        EventKind.TOOL_CALL,
        {
            "tool": call.name,
            "input": call.input,
            "result": outcome.summary,
            "is_error": outcome.is_error,
            "disqualifier": outcome.disqualifier,
            "transfer_requested": outcome.transfer_requested,
        },
    )
    return outcome


def _stream_round(
    speaker: _Speaker,
    timings: list[dict[str, Any]] | None,
    round_no: int,
    **kwargs: Any,
) -> tuple[Any, bool, float]:
    """One streamed model round, retried on transient failures.

    Returns the final message, whether any prose came out, and the monotonic
    mark the (successful) attempt started at, so the caller can time the round
    against the same clock the voice observer uses.

    Retries stop the moment a token has been spoken: the sentences are already
    on their way to TTS, and a second attempt would say the turn twice. Every
    failed attempt is stamped as an `llm_error` stage -- a round that dies
    invisibly is exactly the gap that made this look like a latency problem
    rather than a failure.
    """
    for attempt in range(RETRY_ATTEMPTS):
        started = time.monotonic()
        spoke = False
        try:
            with _client().messages.stream(**kwargs) as stream:
                for chunk in stream.text_stream:
                    if not spoke:
                        spoke = True
                        _stage(timings, "llm_first_token", started, round=round_no)
                    speaker.feed(chunk)
                return stream.get_final_message(), spoke, started
        except anthropic.APIError as exc:
            status = getattr(exc, "status_code", None)
            retrying = (
                not spoke and _retryable(exc) and attempt < RETRY_ATTEMPTS - 1
            )
            _stage(
                timings,
                "llm_error",
                started,
                round=round_no,
                attempt=attempt + 1,
                error=type(exc).__name__,
                status=status,
                retrying=retrying,
            )
            if not retrying:
                raise
            time.sleep(_backoff_s(attempt))
    raise AssertionError("unreachable: the last attempt always raises")


def _converse(
    session: Session,
    case: Case,
    messages: list[dict[str, Any]],
    model: str = MODEL,
    usage_sink: list[Any] | None = None,
    on_sentence: Callable[[str], None] | None = None,
    timings: list[dict[str, Any]] | None = None,
    user_text: str = "",
) -> str:
    """Drive the tool-call loop until the model answers with prose.

    Streamed, so `on_sentence` fires on the first sentence rather than after the
    whole turn is written -- on voice that is the difference between the caller
    hearing a reply start and the caller hearing silence. Every word of the
    return value has been handed to `on_sentence` first.

    A round whose only tool calls were `record_*` ends the turn: those tools
    write facts and return nothing the model needs to read, so sending their
    results back costs a second full round trip -- half the turn's latency --
    to be told something the caller already heard. A round that ran a blocking
    tool (a disqualifier, a transfer) still goes back, because the model has to
    react to it.
    """
    tools = tool_schemas()
    system = intake_system_prompt()
    extra: dict[str, Any] = (
        {} if any(f in model for f in NO_EFFORT_PARAM) else {"output_config": {"effort": EFFORT}}
    )
    speaker = _Speaker(on_sentence)
    # Before the round, not after it: by the time round one returns the silence
    # has already happened. See TURN_OPEN_FILLERS. `// 2` because history holds a
    # user and an assistant message per past turn -- `len(messages)` alone is
    # always odd here, which would pin the same filler on every turn of the call.
    speaker.say(turn_open_filler(len(messages) // 2))
    tools_run = 0
    acked = False

    for round_no in range(1, MAX_TOOL_ROUNDS + 1):
        try:
            response, first_token, started = _stream_round(
                speaker,
                timings,
                round_no,
                model=model,
                max_tokens=MAX_TOKENS,
                system=system,
                tools=tools,
                messages=messages,
                **extra,
            )
        except anthropic.APIError as exc:
            # A round that already spoke needs no apology bolted onto it -- the
            # caller heard a whole sentence and the facts behind it are written.
            if not speaker.wrote:
                speaker.say(fallback_reply(user_text, False, tools_run > 0))
            raise _LLMFailure(speaker.text, exc) from exc
        # A round that ends in a tool call was a preamble; speak it now rather
        # than holding it back behind the tool round-trip.
        speaker.flush()

        if usage_sink is not None:
            usage_sink.append(response.usage)
        calls = [b for b in response.content if b.type == "tool_use"]
        _stage(
            timings,
            "llm_call",
            started,
            round=round_no,
            tool_use=bool(calls),
            tools=len(calls),
            spoke=first_token,
            cache_read=getattr(response.usage, "cache_read_input_tokens", None),
            cache_write=getattr(response.usage, "cache_creation_input_tokens", None),
        )
        if not calls:
            return speaker.text

        blocking = [c for c in calls if not c.name.startswith(RECORDING_PREFIX)]
        # The model answered with tools and no words, and the next round is a
        # full round trip away. `wrote`, not `spoke`: the turn-open filler is
        # already on the record and would otherwise suppress this. `acked` keeps
        # it to once a turn however many rounds come back wordless.
        if not speaker.wrote and not acked:
            speaker.say(ACK_REPLY)
            acked = True

        results = []
        for call in calls:
            tool_started = time.monotonic()
            outcome = _run_tool(session, case, call)
            tools_run += 1
            _stage(timings, "tool", tool_started, round=round_no, name=call.name)
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": call.id,
                    "content": outcome.summary,
                    "is_error": outcome.is_error,
                }
            )

        # Recording-only round that already spoke: the caller has their answer
        # and the facts are written. A second round trip would add nothing but
        # latency.
        if not blocking and first_token:
            _stage(
                timings, "round_2_skipped", time.monotonic(), round=round_no
            )
            return speaker.text

        messages.append({"role": "assistant", "content": response.content})
        messages.append({"role": "user", "content": results})

    if speaker.wrote or acked:
        return speaker.text
    # Out of tool rounds and the model never answered. The fallback never went
    # through the stream, so hand it over explicitly or the filler is the whole
    # turn. `wrote` again, for the same reason as above -- with the filler always
    # on the record, `speaker.text` is never empty and this could never fire.
    speaker.say(fallback_reply(user_text, speaker.wrote, tools_run > 0))
    return speaker.text


def run_turn(
    session: Session,
    case_id: uuid.UUID,
    user_text: str,
    *,
    model: str = MODEL,
    usage_sink: list[Any] | None = None,
    on_sentence: Callable[[str], None] | None = None,
    timings: list[dict[str, Any]] | None = None,
) -> str:
    """One caller utterance in, one agent reply out.

    Both sides land on the timeline as TURN events, every tool call as a
    TOOL_CALL event, and every fact it captured as an append-only case_fact.
    Commits before returning, so a crash mid-call still leaves what was said.

    `model` and `usage_sink` exist for the eval sweep only -- production calls
    neither, and the defaults are exactly the previous behaviour. `usage_sink`
    collects the raw `Usage` object from every request so cost can be computed
    from tokens actually billed rather than estimated from turn counts.

    `on_sentence` fires per sentence as the reply is written, for callers that
    can start speaking before the turn is finished. Everything in the return
    value has already been through it -- a caller that speaks each sentence must
    not also speak the return value.

    `timings` collects one row per LLM round and per tool call, for callers that
    want to see where a turn's latency went. Instrumentation only -- nothing in
    the turn reads it back.
    """
    case = session.get(Case, case_id)
    if case is None:
        raise ValueError(f"no such case: {case_id}")

    messages = _history(session, case_id)
    # Two blocks, and the order is the whole point. The first is exactly what
    # the caller said and exactly what the TURN event will store, so next turn's
    # history rebuild reproduces it byte for byte -- and the cache breakpoint
    # sits on it. The second is the resolved facts, which change every turn;
    # they ride *after* the breakpoint so they cannot move it.
    #
    # Appending them inside one block, as this used to, put volatile text inside
    # the cached region: the prefix the next turn rebuilt diverged at the
    # previous user turn, so the cache read stopped there and round one of every
    # turn read zero cached tokens.
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": user_text,
            "cache_control": {"type": "ephemeral"},
        }
    ]
    facts = known_facts_block(resolve(session, case_id))
    if facts:
        content.append({"type": "text", "text": facts})
    messages.append({"role": "user", "content": content})
    append_event(session, case, EventKind.TURN, {"role": "user", "text": user_text})

    try:
        reply = _converse(
            session, case, messages, model, usage_sink, on_sentence, timings, user_text
        )
    except _LLMFailure as failure:
        # Fallback path: the caller still gets a turn and the failure is on the
        # record. Facts written before the failure are kept -- they are real,
        # and the reply `_converse` chose already accounts for them.
        append_event(
            session,
            case,
            EventKind.TURN,
            {"role": "assistant", "text": failure.reply, "error": str(failure.cause)},
        )
        session.commit()
        return failure.reply

    append_event(session, case, EventKind.TURN, {"role": "assistant", "text": reply})
    session.commit()
    return reply


# --- CLI ---------------------------------------------------------------


def _new_case(session: Session) -> uuid.UUID:
    tenant_id = uuid.UUID(settings.DEFAULT_TENANT_ID)
    if session.get(Tenant, tenant_id) is None:
        session.add(Tenant(id=tenant_id, name="Demo Firm"))
        # No relationship() between the two models, so SQLAlchemy orders the
        # mappers alphabetically and would insert `cases` first. Flush the
        # parent row itself rather than adding a relationship the app never uses.
        session.flush()
    case = Case(
        tenant_id=tenant_id, status=CaseStatus.SCREENING, case_type=CaseType.UNKNOWN
    )
    session.add(case)
    session.commit()
    return case.id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case-id", help="Existing case. Omit it and a new case is created."
    )
    args = parser.parse_args()

    with tenant_session() as session:
        case_id = uuid.UUID(args.case_id) if args.case_id else _new_case(session)
        print(f"case {case_id}   (blank line or 'quit' to hang up)\n")
        while True:
            try:
                text = input("caller> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not text or text.lower() in {"quit", "exit"}:
                break
            print(f"agent > {run_turn(session, case_id, text)}\n")


if __name__ == "__main__":
    main()
