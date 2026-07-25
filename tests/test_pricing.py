"""Money maths. Wrong here and every number in the model comparison is wrong."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from evals.pricing import RATES, UnknownModel, price


@dataclass
class FakeUsage:
    """Shaped like anthropic's Usage, including the `None`s."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int | None = None
    cache_read_input_tokens: int | None = None


def test_prices_each_bucket_at_its_own_multiplier() -> None:
    cost = price(
        "claude-opus-5",
        [FakeUsage(input_tokens=1_000_000, output_tokens=1_000_000)],
    )
    # $5 of input + $25 of output, nothing cached.
    assert cost.usd == pytest.approx(30.0)

    cached = price(
        "claude-opus-5",
        [
            FakeUsage(
                cache_creation_input_tokens=1_000_000,
                cache_read_input_tokens=1_000_000,
            )
        ],
    )
    # 1.25x write + 0.10x read, both off the $5 input rate.
    assert cached.usd == pytest.approx(5 * 1.25 + 5 * 0.10)


def test_cache_reads_are_cheaper_than_paying_full_price() -> None:
    """The whole reason loop.py sets a breakpoint. If this ever inverts, the
    caching in the agent loop is costing money instead of saving it."""
    uncached = price("claude-opus-5", [FakeUsage(input_tokens=100_000)])
    cached = price("claude-opus-5", [FakeUsage(cache_read_input_tokens=100_000)])
    assert cached.usd < uncached.usd


def test_none_cache_fields_are_not_treated_as_missing_attributes() -> None:
    cost = price("claude-opus-5", [FakeUsage(input_tokens=10)])
    assert cost.cache_write == 0 and cost.cache_read == 0
    assert cost.total_input == 10


def test_sums_across_every_request_in_a_run() -> None:
    cost = price("claude-haiku-4-5", [FakeUsage(input_tokens=5)] * 4)
    assert cost.uncached_input == 20


def test_cache_hit_rate_is_over_all_input_not_just_reads() -> None:
    cost = price(
        "claude-opus-5",
        [FakeUsage(input_tokens=250, cache_read_input_tokens=750)],
    )
    assert cost.cache_hit_rate == pytest.approx(0.75)


def test_empty_run_costs_nothing_and_does_not_divide_by_zero() -> None:
    cost = price("claude-opus-5", [])
    assert cost.usd == 0.0
    assert cost.cache_hit_rate is None


def test_cheaper_model_is_actually_cheaper_on_identical_tokens() -> None:
    usage = [FakeUsage(input_tokens=100_000, output_tokens=10_000)]
    costs = {m: price(m, usage).usd for m in RATES}
    assert costs["claude-haiku-4-5"] < costs["claude-sonnet-5"] < costs["claude-opus-5"]


def test_unknown_model_raises_rather_than_costing_zero() -> None:
    with pytest.raises(UnknownModel):
        price("claude-not-a-model", [FakeUsage(input_tokens=1_000_000)])
