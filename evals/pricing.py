"""Turn a run's `Usage` objects into dollars.

Deliberately not in `app/domain/` -- this is harness instrumentation, not a
case-domain rule. Nothing in the product reads it.

The token counts are real: every `messages.create` in the eval hands its
`response.usage` to a sink, and the numbers below are summed from those. Only
the per-token rates are a table, because the API does not return a price.

    cache write  1.25x the input rate   (paid once, when the prefix is stored)
    cache read   0.10x the input rate   (paid every turn after)

That spread is the whole reason `app/agent/loop.py` sets a cache breakpoint:
an intake call resends its entire history every turn, so by the end of a call
most of the input is a re-read of tokens already sent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

CACHE_WRITE_MULTIPLIER = 1.25
CACHE_READ_MULTIPLIER = 0.10


@dataclass(frozen=True, slots=True)
class Rate:
    """USD per million tokens."""

    input: float
    output: float


# Rates in effect on the run date, not list price where the two differ.
# Claude Sonnet 5 is on introductory pricing ($2/$10) through 2026-08-31; it
# reverts to $3/$15 after that, which would move its cost column up by ~50%.
# Anything quoted from a Sonnet 5 run needs that caveat attached.
RATES: dict[str, Rate] = {
    "claude-opus-5": Rate(input=5.00, output=25.00),
    "claude-sonnet-5": Rate(input=2.00, output=10.00),
    "claude-haiku-4-5": Rate(input=1.00, output=5.00),
}


class UnknownModel(KeyError):
    """A model with no rate. Better than silently costing zero."""


@dataclass(frozen=True, slots=True)
class Cost:
    uncached_input: int
    cache_write: int
    cache_read: int
    output: int
    usd: float

    @property
    def total_input(self) -> int:
        return self.uncached_input + self.cache_write + self.cache_read

    @property
    def cache_hit_rate(self) -> float | None:
        """Share of input tokens served from cache. None when nothing ran."""
        return self.cache_read / self.total_input if self.total_input else None

    def as_dict(self) -> dict[str, Any]:
        return {
            "uncached_input_tokens": self.uncached_input,
            "cache_write_tokens": self.cache_write,
            "cache_read_tokens": self.cache_read,
            "output_tokens": self.output,
            "total_input_tokens": self.total_input,
            "cache_hit_rate": self.cache_hit_rate,
            "usd": self.usd,
        }


def _field(usage: Any, name: str) -> int:
    """`cache_*` fields are None, not 0, when nothing was cached."""
    return getattr(usage, name, None) or 0


def price(model: str, usages: Iterable[Any]) -> Cost:
    """Sum a run's usage records and cost them at `model`'s rate."""
    if model not in RATES:
        raise UnknownModel(f"no rate for {model!r}; add it to evals.pricing.RATES")
    rate = RATES[model]

    uncached = write = read = out = 0
    for u in usages:
        uncached += _field(u, "input_tokens")
        write += _field(u, "cache_creation_input_tokens")
        read += _field(u, "cache_read_input_tokens")
        out += _field(u, "output_tokens")

    usd = (
        uncached * rate.input
        + write * rate.input * CACHE_WRITE_MULTIPLIER
        + read * rate.input * CACHE_READ_MULTIPLIER
        + out * rate.output
    ) / 1_000_000

    return Cost(uncached, write, read, out, usd)
