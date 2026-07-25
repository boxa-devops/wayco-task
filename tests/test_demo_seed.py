"""The seeded queue has to look like a real queue.

Nothing in `demo_seed` sets a tier -- the tiers come out of `domain.triage`
reading the seeded facts. So the checks that matter are that each of the five
cases still carries the one behaviour it was kept for: the policy-limit cap,
the treatment gap, the live fact conflict, the untreated claimant, the ethics
hard stop.

Pure: the seed's fact tuples go through the real resolver and the real triage,
no database involved.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from app.demo_seed import _CASES
from app.domain.scoring import Tier
from app.domain.triage import triage
from app.facts.resolver import FactObservation, resolve_observations

# The seed uses fixed dates, so SOL runway -- and therefore the score -- moves
# as real time passes. Pin the clock here; the behaviour is the assertion, not
# any particular number.
TODAY = datetime(2026, 7, 25, tzinfo=UTC).date()

_BASE = datetime(2026, 7, 20, 9, 0, tzinfo=UTC)


def _observations(spec: dict) -> list[FactObservation]:
    return [
        FactObservation(
            key=key,
            value=value.isoformat() if hasattr(value, "isoformat") else value,
            confidence=confidence,
            source=source,
            source_ref=ref,
            observed_at=_BASE + timedelta(minutes=n),
        )
        for n, (key, value, confidence, source, ref) in enumerate(spec["facts"])
    ]


def _spec(name: str) -> dict:
    return next(c for c in _CASES if c["name"] == name)


def _resolved(spec: dict) -> dict[str, object]:
    """Seed tuples -> resolved facts, exactly as the case page does it."""
    return {k.value: f.value for k, f in resolve_observations(_observations(spec)).items()}


def _triage_of(name: str):
    return triage(_resolved(_spec(name)), TODAY)


def test_seed_is_five_cases_with_unique_names() -> None:
    names = [c["name"] for c in _CASES]
    assert len(names) == 5
    assert len(set(names)) == 5


def test_whitfield_is_tier_a_with_the_cap_binding() -> None:
    """The headline case. Severe enough to rank A, but the medicine prices it
    above what is collectable, so the range collapses onto the $250k policy
    plus the $100k UM layer. Tier and cap have to hold at the same time --
    that is the pairing the queue exists to show."""
    t = _triage_of("Angela Whitfield")
    assert t.score.tier is Tier.A
    assert t.estimate.capped_by_policy_limits
    assert t.estimate.p50 == t.estimate.p75 == 350_000
    assert t.estimate.p25 < 350_000, "cap should bind the top of the range, not flatten it"
    assert "value_capped_by_policy_limits" in t.score.reason_codes


def test_raman_is_a_tier_d_hard_stop() -> None:
    """Already represented. No partial credit on an ethics rule."""
    t = _triage_of("Priya Raman")
    assert t.score.value == 0
    assert t.score.tier is Tier.D
    assert t.qualification.hard_stops


def test_delgado_carries_live_conflicts() -> None:
    """The conflict view needs something to show: the caller said the 12th,
    the police report says the 14th, and the two coverage numbers disagree."""
    resolved = resolve_observations(_observations(_spec("Maria Delgado")))
    conflicted = {k.value for k, f in resolved.items() if f.conflicting}
    assert conflicted == {"date_of_loss", "defendant_policy_limits"}


def test_hobbs_is_injured_and_not_treating() -> None:
    """The provider-match trigger: injured, no treatment, so no records are
    accruing. The scorer has to name it rather than just mark the case down."""
    facts = _resolved(_spec("Darnell Hobbs"))
    assert facts["currently_treating"] is False
    assert facts["body_parts_injured"]
    t = _triage_of("Darnell Hobbs")
    assert "not_treating" in {d.name for d in t.score.drivers}


def test_salinas_takes_the_treatment_gap_penalty() -> None:
    t = _triage_of("Hector Salinas")
    assert any(d.startswith("treatment_gap_over_90d") for d in t.estimate.drivers)
