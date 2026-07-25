"""Sentence splitting for streamed replies.

This is what lets TTS start on the first sentence instead of the whole turn, so
the failure modes are both audible: split too eagerly and the caller hears a
word chopped in half, split too late and the latency win is gone.
"""

from __future__ import annotations

from app.agent.loop import _Speaker, first_fragment, split_sentences


def _feed(chunks: list[str]) -> list[str]:
    """Stream `chunks` through a Speaker and collect what it would say."""
    spoken: list[str] = []
    speaker = _Speaker(spoken.append)
    for chunk in chunks:
        speaker.feed(chunk)
    speaker.flush()
    assert speaker.text == " ".join(spoken)
    return spoken


def test_a_terminator_at_the_buffer_edge_is_not_a_sentence_yet() -> None:
    # "Got it." could still be "Got it.5 miles" -- wait for the whitespace.
    done, tail = split_sentences("I'm sorry to hear that. Got it.")
    assert done == ["I'm sorry to hear that."]
    assert tail == "Got it."


def test_an_abbreviation_does_not_end_a_sentence() -> None:
    # The dash releases the first fragment early (see the fragment tests); what
    # matters here is that "Dr. Chen" is not torn in half by the sentence split.
    assert _feed(["Got it -- Dr. ", "Chen at Austin Spine. ", "When did you go? "]) == [
        "Got it --",
        "Dr. Chen at Austin Spine.",
        "When did you go?",
    ]


def test_sentences_survive_arbitrary_chunk_boundaries() -> None:
    whole = "Were you hurt? I'm sorry. Tell me where."
    per_char = _feed(list(whole))
    assert per_char == ["Were you hurt?", "I'm sorry.", "Tell me where."]
    # Same text, one chunk -- the split must not depend on how it arrived.
    assert _feed([whole]) == per_char


def test_flush_speaks_a_reply_that_never_terminated() -> None:
    # The model can stop mid-sentence on max_tokens. Say it anyway.
    assert _feed(["And how long have you been"]) == ["And how long have you been"]


def test_nothing_said_is_nothing_spoken() -> None:
    assert _feed(["  ", "\n"]) == []


# --- the first fragment of a turn ---------------------------------------
#
# Holding the first sentence costs a measured p50 476 ms of dead air, so the
# first fragment goes out on a clause boundary instead. Everything after it is
# sentence-granular, and the words must be identical either way.


def test_a_clause_boundary_releases_the_first_fragment() -> None:
    assert first_fragment("Okay, when did that happen?") == (
        "Okay,",
        "when did that happen?",
    )
    assert first_fragment("Got it -- and where do you") == ("Got it --", "and where do you")


def test_a_long_run_without_punctuation_breaks_on_a_word() -> None:
    # 40 chars in with no comma anywhere: break at the last whole word.
    head, rest = first_fragment("I want to make sure I have understood that correctly")
    assert head == "I want to make sure I have understood"
    assert rest == "that correctly"


def test_nothing_is_cut_before_it_is_worth_cutting() -> None:
    assert first_fragment("So I need to ask") is None
    # A comma mid-number is not a clause boundary -- no whitespace after it.
    assert first_fragment("The bills came to 12,500") is None


def test_a_whole_sentence_already_in_hand_is_not_cut_up() -> None:
    # The cut only earns its seam when there is nothing complete to say yet.
    assert _feed(["Okay, that helps. ", "When did it happen? "]) == [
        "Okay, that helps.",
        "When did it happen?",
    ]


def test_only_the_first_fragment_is_early() -> None:
    # Streamed a word at a time: the opening clause goes out on its comma, and
    # every clause after it waits for its sentence.
    spoken = _feed(list("Okay, that helps. Were you taken in, or did you go later? "))
    assert spoken == [
        "Okay,",
        "that helps.",
        "Were you taken in, or did you go later?",
    ]


def test_the_fragment_cut_does_not_change_the_words() -> None:
    # What the TURN event records must not depend on where TTS was handed a seam.
    reply = "Okay, I'm sorry that happened -- when did the crash happen?"
    assert " ".join(_feed(list(reply))) == reply
    speaker = _Speaker(None)
    speaker.feed(reply)
    speaker.flush()
    assert speaker.text == reply


def test_an_acknowledgement_already_spoken_ends_the_early_window() -> None:
    # say() counts as the first thing the caller heard, so the model's own
    # opening clause is no longer the fragment that masks the wait.
    spoken: list[str] = []
    speaker = _Speaker(spoken.append)
    speaker.say("Okay --")
    speaker.feed("That sounds painful, when did it happen? ")
    assert spoken == ["Okay --", "That sounds painful, when did it happen?"]
