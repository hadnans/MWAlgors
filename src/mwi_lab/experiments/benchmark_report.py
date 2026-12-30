"""The longer benchmark with a written report, shared by tools/run_benchmark.py and `mwi-lab benchmark` (Qt-free)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from mwi_lab.experiments.benchmark import FIRST_SEED, run_benchmark, run_one
from mwi_lab.experiments.benchmark_stats import rank

FAST_S = 0.5          # seconds per picture
FAST_SEEDS, SLOW_SEEDS = 20, 5


def run_planned(algorithms: Sequence[str], cases: Sequence[str], seeds: int | None = None, fast_only: bool = False,
                jobs: int = 1, root: Path | None = None) -> dict[str, Any]:
    """seeds None: 20 scans per case for methods under 0.5 s a picture, 5 for the others."""
    fast, slow = list(algorithms), []
    if seeds is None or fast_only:
        probe = {a: run_one((a, "clean", FIRST_SEED))["time_s"] for a in algorithms}
        fast = [a for a in algorithms if probe[a] is not None and probe[a] < FAST_S]
        slow = [] if fast_only else [a for a in algorithms if a not in fast]
    groups = [(fast, seeds or FAST_SEEDS), (slow, seeds or SLOW_SEEDS)]
    results = [run_benchmark(names, cases, [FIRST_SEED + i for i in range(n)], jobs=jobs, root=root)
               for names, n in groups if names]
    if not results:
        raise ValueError("No method is left to run.")
    out = dict(results[0])
    out["algorithms"] = [a for r in results for a in r["algorithms"]]
    out["seeds"] = max((r["seeds"] for r in results), key=len)
    out["rows"] = [row for r in results for row in r["rows"]]
    return out


def report(result: dict[str, Any]) -> str:
    """Markdown: ranking, found per case, failed runs."""
    rows = result["rows"]
    lines = ["# Benchmark", "", f"{result['created']}, commit {result['commit']}, {len(rows)} pictures.", "",
             "## Ranking", "",
             "Methods with the same rank cannot be told apart (p > 0.05, Holm-corrected).", "",
             "| Rank | Method | Found | 95 % range | False spots | Error median / 90 % (mm) | Seconds | p to best |",
             "|---|---|---|---|---|---|---|---|"]
    for e in rank(rows):
        lines.append(f"| {e['rank']} | {e['algorithm']} | {e['found']} of {e['total']} | "
                     f"{100 * e['low']:.0f}–{100 * e['high']:.0f} % | {e['false_spots']:.2f} | "
                     f"{e['error_median_mm']:.1f} / {e['error_90_mm']:.1f} | {e['time_s']:.3f} | {e['p_best']:.3f} |")
    lines += ["", "## Found per case (%)", "", "| Method | " + " | ".join(result["cases"]) + " |",
              "|---" * (len(result["cases"]) + 1) + "|"]
    for a in result["algorithms"]:
        cells = []
        for case in result["cases"]:
            mine = [r for r in rows if r["algorithm"] == a and r["case"] == case]
            total = sum(r["found"] + r["missed"] for r in mine)
            cells.append(f"{100 * sum(r['found'] for r in mine) / total:.0f}" if total else "–")
        lines.append(f"| {a} | " + " | ".join(cells) + " |")
    failed = [r for r in rows if r["failed"]]
    lines += ["", "## Failed runs", ""]
    lines += [f"- {r['algorithm']}, {r['case']}, scan {r['seed']}: {r['failed']}" for r in failed] or ["None."]
    return "\n".join(lines) + "\n"
