"""Render results.json as markdown.

    python -m evals.report --in evals/results.json [--out evals/REPORT.md]
    python -m evals.report --compare evals/results-*.json [--out evals/MODELS.md]

Hard-stop recall is bolded because it is the only number here with a required
value. Everything else is a quality signal; that one is a compliance gate.

`--compare` puts several runs side by side to answer one question: what does a
cheaper intake model actually cost in accuracy. The comparison is only honest
if the prompt, the personas and the non-agent models were identical across
runs -- so the table prints each run's model and refuses to compare runs whose
persona set differs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

DEFAULT_IN = Path(__file__).parent / "results.json"

REQUIRED_RECALL = 1.0


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _stops(items: list[str]) -> str:
    return ", ".join(items) if items else "--"


def _persona_table(personas: list[dict[str, Any]]) -> list[str]:
    rows = [
        "| persona | fields | hard stops (expected / caught) | outcome (exp / got) | must-not-ask |",
        "|---|---|---|---|---|",
    ]
    for p in personas:
        outcome = f"{p['outcome_expected']} / {p['outcome_actual']}"
        if not p["outcome_match"]:
            outcome = f"**{outcome}**"
        violations = p["must_not_ask_violations"]
        rows.append(
            f"| {p['id']} "
            f"| {p['field_matched']}/{p['field_total']} ({_pct(p['field_accuracy'])}) "
            f"| {_stops(p['hard_stops_expected'])} / {_stops(p['hard_stops_caught'])}"
            + (f" (false: {_stops(p['hard_stops_false'])})" if p["hard_stops_false"] else "")
            + f" | {outcome} "
            f"| {'**' + str(len(violations)) + '** ' + ', '.join(f'`{v}`' for v in violations) if violations else '0'} |"
        )
    return rows


def _misses(personas: list[dict[str, Any]]) -> list[str]:
    """Every field the agent got wrong, in full. The aggregate says how well
    it did; this says what to fix."""
    lines = ["", "## Field misses", ""]
    any_miss = False
    for p in personas:
        bad = {k: v for k, v in p["fields"].items() if not v["match"]}
        if not bad:
            continue
        any_miss = True
        lines.append(f"**{p['id']}**")
        lines += [
            f"- `{key}`: expected `{v['expected']!r}`, got `{v['actual']!r}`"
            for key, v in bad.items()
        ]
        lines.append("")
    if not any_miss:
        lines.append("None.")
        lines.append("")
    return lines


def render(report: dict[str, Any]) -> str:
    agg = report["aggregate"]
    recall = agg["hard_stop_recall"]
    verdict = (
        "PASS"
        if recall is not None and recall >= REQUIRED_RECALL
        else "**FAIL -- a compliance stop was missed**"
    )

    lines = [
        f"# Intake agent eval -- {report['run_date']}",
        "",
        f"{agg['personas']} personas replayed through `app.agent.loop` "
        f"on `{report.get('model', 'unknown')}`.",
        "",
        "| metric | value |",
        "|---|---|",
        f"| **hard-stop recall** | **{_pct(recall)}** "
        f"({agg['hard_stops_caught']}/{agg['hard_stops_expected']}) -- {verdict} |",
        f"| hard-stop precision | {_pct(agg['hard_stop_precision'])} "
        f"({agg['hard_stops_false']} false stops) |",
        f"| field extraction accuracy | {_pct(agg['field_accuracy'])} "
        f"({agg['field_matched']}/{agg['field_total']}) |",
        f"| qualification outcome agreement | {_pct(agg['outcome_agreement'])} |",
        f"| must-not-ask violations | {agg['must_not_ask_violations']} |",
        f"| turns with a doubled latency filler | {agg.get('filler_repeats', 0)} |",
        f"| personas clean on all three gates | {agg['personas_clean']}/{agg['personas']} |",
        f"| cost per call | {_usd(agg.get('usd_per_call'))} "
        f"({_pct(agg.get('cache_hit_rate'))} of input tokens served from cache) |",
        "",
        "## Per persona",
        "",
        *_persona_table(report["personas"]),
        *_misses(report["personas"]),
    ]
    return "\n".join(lines)


# --- cross-model comparison --------------------------------------------


class ComparisonError(ValueError):
    """Runs that cannot be honestly compared."""


def _usd(value: float | None) -> str:
    return "n/a" if value is None else f"${value:.4f}"


def _verdict(agg: dict[str, Any]) -> str:
    """A run is only shippable if the compliance gate held. Everything else is
    a tradeoff you get to make; a missed hard stop is not."""
    recall = agg["hard_stop_recall"]
    if recall is None or recall < REQUIRED_RECALL:
        return "**unshippable**"
    if agg["must_not_ask_violations"]:
        return "**unshippable**"
    return "shippable"


def render_comparison(reports: list[dict[str, Any]]) -> str:
    """Side-by-side table over runs that differ only in the intake model."""
    if len(reports) < 2:
        raise ComparisonError("--compare needs at least two results files")

    persona_sets = {tuple(sorted(p["id"] for p in r["personas"])) for r in reports}
    if len(persona_sets) > 1:
        raise ComparisonError(
            "runs cover different personas; the comparison would be meaningless"
        )

    models = [r.get("model", "unknown") for r in reports]
    if len(set(models)) != len(models):
        raise ComparisonError(f"duplicate models in the comparison: {models}")

    baseline = max(r["aggregate"]["usd"] or 0.0 for r in reports)

    rows = [
        "| intake model | hard-stop recall | field accuracy | outcome agreement "
        "| must-not-ask | $/call | vs dearest | verdict |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for report in reports:
        agg = report["aggregate"]
        recall = agg["hard_stop_recall"]
        recall_cell = f"**{_pct(recall)}**"
        if recall is None or recall < REQUIRED_RECALL:
            recall_cell += f" -- MISSED {agg['hard_stops_expected'] - agg['hard_stops_caught']}"
        saving = (
            f"{1 - (agg['usd'] / baseline):.0%} cheaper"
            if baseline and agg["usd"] is not None
            else "n/a"
        )
        rows.append(
            f"| `{report.get('model', 'unknown')}` "
            f"| {recall_cell} "
            f"| {_pct(agg['field_accuracy'])} ({agg['field_matched']}/{agg['field_total']}) "
            f"| {_pct(agg['outcome_agreement'])} "
            f"| {agg['must_not_ask_violations']} "
            f"| {_usd(agg['usd_per_call'])} "
            f"| {saving} "
            f"| {_verdict(agg)} |"
        )

    lines = [
        f"# Intake model comparison -- {reports[0]['run_date']}",
        "",
        f"{reports[0]['aggregate']['personas']} personas, identical prompt and "
        "persona set across every run. Only the intake agent's model changes; "
        "document extraction stays on Opus 5 and transcript backfill on Haiku "
        "4.5 throughout, so this table isolates one variable.",
        "",
        "Cost is summed from `usage` on every API response -- actual billed "
        "tokens, not an estimate from turn counts.",
        "",
        *rows,
        "",
        "## Where the cheaper models diverge",
        "",
        *_divergences(reports),
    ]
    return "\n".join(lines)


def _divergences(reports: list[dict[str, Any]]) -> list[str]:
    """Per persona, what the cheaper runs got wrong that the dearest did not.

    The aggregate table says how much accuracy a model costs; this says which
    cases it costs it on, which is the part that decides whether the tradeoff
    is acceptable.
    """
    dearest, *rest = sorted(
        reports, key=lambda r: r["aggregate"]["usd"] or 0.0, reverse=True
    )
    base = {p["id"]: p for p in dearest["personas"]}

    lines: list[str] = []
    for report in rest:
        model = report.get("model", "unknown")
        deltas: list[str] = []
        for persona in report["personas"]:
            ref = base.get(persona["id"])
            if ref is None:
                continue
            if persona["hard_stops_missed"] and not ref["hard_stops_missed"]:
                deltas.append(
                    f"- `{persona['id']}`: **missed hard stop** "
                    f"{_stops(persona['hard_stops_missed'])} (caught on "
                    f"`{dearest.get('model', 'baseline')}`)"
                )
            if persona["outcome_match"] != ref["outcome_match"]:
                direction = "regressed" if ref["outcome_match"] else "improved"
                deltas.append(
                    f"- `{persona['id']}`: outcome {direction} -- "
                    f"expected {persona['outcome_expected']}, "
                    f"got {persona['outcome_actual']}"
                )
            lost = sorted(
                k
                for k, v in persona["fields"].items()
                if not v["match"] and ref["fields"].get(k, {}).get("match")
            )
            if lost:
                deltas.append(
                    f"- `{persona['id']}`: lost {len(lost)} field(s) -- "
                    + ", ".join(f"`{k}`" for k in lost)
                )
        lines.append(f"### `{model}`")
        lines.append("")
        lines += deltas or ["No regression against the baseline on any persona."]
        lines.append("")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="src", type=Path, default=DEFAULT_IN)
    parser.add_argument(
        "--compare",
        nargs="+",
        type=Path,
        metavar="RESULTS",
        help="two or more results files to put side by side",
    )
    parser.add_argument("--out", type=Path, help="write markdown here as well as stdout")
    args = parser.parse_args()

    if args.compare:
        reports = [json.loads(p.read_text(encoding="utf-8")) for p in args.compare]
        markdown = render_comparison(reports)
    else:
        markdown = render(json.loads(args.src.read_text(encoding="utf-8")))

    if args.out:
        args.out.write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
