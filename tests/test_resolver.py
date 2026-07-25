from __future__ import annotations

from datetime import datetime, timedelta, timezone

from app.db.models import FactSource
from app.facts.keys import FactKey
from app.facts.resolver import (
    FactObservation,
    needs_human_review,
    resolve_observations,
)

T0 = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)


def obs(
    key: FactKey,
    value: object,
    source: FactSource,
    confidence: float = 1.0,
    minutes: int = 0,
) -> FactObservation:
    return FactObservation(
        key=key,
        value=value,
        confidence=confidence,
        source=source,
        source_ref=None,
        observed_at=T0 + timedelta(minutes=minutes),
    )


# --- precedence --------------------------------------------------------


def test_source_rank_beats_confidence_and_recency() -> None:
    """A low-confidence, older, higher-ranked source still wins."""
    resolved = resolve_observations(
        [
            obs(FactKey.DATE_OF_LOSS, "2026-03-14", FactSource.VOICE_TOOL_CALL, 1.0, 10),
            obs(
                FactKey.DATE_OF_LOSS,
                "2026-03-12",
                FactSource.HUMAN_VERIFIED,
                0.65,
                0,
            ),
        ]
    )
    winner = resolved[FactKey.DATE_OF_LOSS]
    assert winner.value == "2026-03-12"
    assert winner.source is FactSource.HUMAN_VERIFIED


def test_confidence_breaks_tie_within_same_source() -> None:
    resolved = resolve_observations(
        [
            obs(FactKey.INCIDENT_STATE, "TX", FactSource.VOICE_TOOL_CALL, 0.5, 5),
            obs(FactKey.INCIDENT_STATE, "CA", FactSource.VOICE_TOOL_CALL, 0.9, 0),
        ]
    )
    assert resolved[FactKey.INCIDENT_STATE].value == "CA"


def test_recency_breaks_tie_on_equal_source_and_confidence() -> None:
    resolved = resolve_observations(
        [
            obs(FactKey.INCIDENT_CITY, "Austin", FactSource.VOICE_TOOL_CALL, 0.8, 0),
            obs(FactKey.INCIDENT_CITY, "Dallas", FactSource.VOICE_TOOL_CALL, 0.8, 30),
        ]
    )
    assert resolved[FactKey.INCIDENT_CITY].value == "Dallas"


def test_keys_are_resolved_independently() -> None:
    resolved = resolve_observations(
        [
            obs(FactKey.AMBULANCE_TAKEN, True, FactSource.VOICE_TOOL_CALL),
            obs(FactKey.ER_VISITED, False, FactSource.INFERRED, 0.4),
        ]
    )
    assert set(resolved) == {FactKey.AMBULANCE_TAKEN, FactKey.ER_VISITED}
    assert resolved[FactKey.ER_VISITED].value is False


# --- agreement is not conflict ----------------------------------------


def test_agreement_across_sources_is_not_a_conflict() -> None:
    resolved = resolve_observations(
        [
            obs(
                FactKey.DATE_OF_LOSS,
                "2026-03-12",
                FactSource.DOCUMENT_EXTRACTION,
                0.95,
            ),
            obs(FactKey.DATE_OF_LOSS, "2026-03-12", FactSource.VOICE_TOOL_CALL, 0.9),
            obs(FactKey.DATE_OF_LOSS, "2026-03-12", FactSource.INFERRED, 0.9),
        ]
    )
    assert resolved[FactKey.DATE_OF_LOSS].conflicting == []
    assert needs_human_review(resolved) == []


def test_agreement_is_insensitive_to_case_and_padding() -> None:
    resolved = resolve_observations(
        [
            obs(FactKey.EMPLOYMENT_STATUS, "Employed", FactSource.VOICE_TOOL_CALL),
            obs(FactKey.EMPLOYMENT_STATUS, " employed ", FactSource.TRANSCRIPT_BACKFILL),
        ]
    )
    assert resolved[FactKey.EMPLOYMENT_STATUS].conflicting == []


# --- conflict detection ------------------------------------------------


def test_adjacent_rank_disagreement_is_a_conflict() -> None:
    """Police report vs caller: one rank apart, different values."""
    resolved = resolve_observations(
        [
            obs(
                FactKey.DATE_OF_LOSS,
                "2026-03-14",
                FactSource.DOCUMENT_EXTRACTION,
                0.9,
            ),
            obs(FactKey.DATE_OF_LOSS, "2026-03-12", FactSource.VOICE_TOOL_CALL, 0.5),
        ]
    )
    fact = resolved[FactKey.DATE_OF_LOSS]
    assert fact.value == "2026-03-14"
    assert [c.value for c in fact.conflicting] == ["2026-03-12"]
    assert needs_human_review(resolved) == [FactKey.DATE_OF_LOSS]


def test_distant_low_confidence_disagreement_is_ignored() -> None:
    """Two ranks apart and under 0.7 -- not worth a human's attention."""
    resolved = resolve_observations(
        [
            obs(
                FactKey.CLAIMANT_FAULT_PCT,
                0,
                FactSource.DOCUMENT_EXTRACTION,
                0.9,
            ),
            obs(FactKey.CLAIMANT_FAULT_PCT, 20, FactSource.INFERRED, 0.69),
        ]
    )
    assert resolved[FactKey.CLAIMANT_FAULT_PCT].conflicting == []


def test_distant_high_confidence_disagreement_is_a_conflict() -> None:
    """Same distance, but confidence >= 0.7 promotes it to a conflict."""
    resolved = resolve_observations(
        [
            obs(
                FactKey.CLAIMANT_FAULT_PCT,
                0,
                FactSource.DOCUMENT_EXTRACTION,
                0.9,
            ),
            obs(FactKey.CLAIMANT_FAULT_PCT, 20, FactSource.INFERRED, 0.7),
        ]
    )
    fact = resolved[FactKey.CLAIMANT_FAULT_PCT]
    assert [c.value for c in fact.conflicting] == [20]


def test_same_source_disagreement_is_a_conflict() -> None:
    """Distance 0 is within one step -- a caller who changed their story."""
    resolved = resolve_observations(
        [
            obs(FactKey.ALREADY_REPRESENTED, False, FactSource.VOICE_TOOL_CALL, 0.9, 0),
            obs(FactKey.ALREADY_REPRESENTED, True, FactSource.VOICE_TOOL_CALL, 0.5, 5),
        ]
    )
    fact = resolved[FactKey.ALREADY_REPRESENTED]
    assert fact.value is False
    assert [c.value for c in fact.conflicting] == [True]


def test_conflicts_are_ordered_by_precedence() -> None:
    resolved = resolve_observations(
        [
            obs(FactKey.DEFENDANT_POLICY_LIMITS, 100_000, FactSource.HUMAN_VERIFIED),
            obs(
                FactKey.DEFENDANT_POLICY_LIMITS,
                50_000,
                FactSource.VOICE_TOOL_CALL,
                0.8,
            ),
            obs(
                FactKey.DEFENDANT_POLICY_LIMITS,
                30_000,
                FactSource.DOCUMENT_EXTRACTION,
                0.8,
            ),
        ]
    )
    fact = resolved[FactKey.DEFENDANT_POLICY_LIMITS]
    assert fact.value == 100_000
    assert [c.source for c in fact.conflicting] == [
        FactSource.DOCUMENT_EXTRACTION,
        FactSource.VOICE_TOOL_CALL,
    ]


# --- human review ------------------------------------------------------


def test_low_confidence_winner_needs_review() -> None:
    resolved = resolve_observations(
        [obs(FactKey.SURGERY_RECOMMENDED, True, FactSource.INFERRED, 0.59)]
    )
    assert needs_human_review(resolved) == [FactKey.SURGERY_RECOMMENDED]


def test_confidence_at_threshold_does_not_need_review() -> None:
    resolved = resolve_observations(
        [obs(FactKey.SURGERY_RECOMMENDED, True, FactSource.INFERRED, 0.6)]
    )
    assert needs_human_review(resolved) == []


def test_review_list_is_deduped_and_key_ordered() -> None:
    resolved = resolve_observations(
        [
            # conflict
            obs(FactKey.DATE_OF_LOSS, "2026-03-14", FactSource.DOCUMENT_EXTRACTION, 0.9),
            obs(FactKey.DATE_OF_LOSS, "2026-03-12", FactSource.VOICE_TOOL_CALL, 0.9),
            # low confidence AND a conflict -- must appear once
            obs(FactKey.INCIDENT_STATE, "TX", FactSource.INFERRED, 0.5, 0),
            obs(FactKey.INCIDENT_STATE, "CA", FactSource.INFERRED, 0.5, 5),
        ]
    )
    assert needs_human_review(resolved) == [FactKey.DATE_OF_LOSS, FactKey.INCIDENT_STATE]


# --- empty case --------------------------------------------------------


def test_empty_case_resolves_to_empty_dict() -> None:
    assert resolve_observations([]) == {}
    assert needs_human_review({}) == []
