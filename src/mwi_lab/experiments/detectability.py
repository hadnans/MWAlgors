"""Smallest target that can be found: targets of falling strength against as many empty scans (Qt-free).

    python -m mwi_lab.experiments.detectability --report detect.md

The score of a scan is 1 - p of `assess_evidence`: p is how often random data look as good.
"""

from __future__ import annotations

import argparse
import dataclasses
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from mwi_lab.experiments.benchmark import FIRST_SEED, bench_domain
from mwi_lab.metrics.evidence import assess_evidence
from mwi_lab.preprocessing.reference import has_subtraction, subtract_background
from mwi_lab.synthetic.hard_cases import HardCase, simulate

STRENGTHS = (1.0, 0.5, 0.25, 0.12, 0.06)
FOUND, FALSE_ALARMS = 0.9, 0.1
BASE = HardCase(changed_echoes=1.0)


def _score(job: tuple[float, int]) -> float:
    strength, seed = job
    if strength == 0.0:
        ds = simulate(dataclasses.replace(BASE, n_targets=0), seed).target
    else:
        where = simulate(BASE, seed).target.ground_truth["targets"][0]
        ds = simulate(BASE, seed, targets=[(where["x"], where["y"], strength)]).target
    if ds.reference_S is not None and not has_subtraction(ds):
        ds = subtract_background(ds, "empty_reference")
    return 1.0 - assess_evidence(ds, bench_domain(), eps_confirmed=True).p


def roc(empty: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """(false alarm share, found share, area under the curve)."""
    limits = np.unique(np.concatenate([empty, target]))[::-1]
    false = np.array([0.0, *(np.mean(empty >= x) for x in limits)])
    found = np.array([0.0, *(np.mean(target >= x) for x in limits)])
    ranks = rankdata(np.concatenate([target, empty]))
    n, m = len(target), len(empty)
    return false, found, float((ranks[:n].sum() - n * (n + 1) / 2) / (n * m))


def found_at(empty: np.ndarray, target: np.ndarray, false_alarms: float = FALSE_ALARMS) -> float:
    """Share of targets found when at most this share of the empty scans raises an alarm."""
    false, found, _ = roc(empty, target)
    return float(found[false <= false_alarms + 1e-12].max())


def detectability(strengths: Sequence[float] = STRENGTHS, runs: int = 40, jobs: int = 1) -> dict:
    work = [(0.0, FIRST_SEED + 1000 + i) for i in range(runs)]
    work += [(s, FIRST_SEED + i) for s in strengths for i in range(runs)]
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as pool:
            scores = list(pool.map(_score, work))
    else:
        scores = [_score(job) for job in work]
    scores = np.asarray(scores)
    empty = scores[:runs]
    rows = []
    for i, s in enumerate(strengths):
        target = scores[runs * (i + 1): runs * (i + 2)]
        false, found, area = roc(empty, target)
        rows.append({"strength": s, "area": area, "found": found_at(empty, target), "roc": (false, found)})
    enough = [row["strength"] for row in rows if row["found"] >= FOUND]
    return {"runs": runs, "rows": rows, "smallest": min(enough) if enough else None}


def table(result: dict) -> str:
    lines = ["# Smallest target that can be found", "",
             f"{result['runs']} scans per strength and {result['runs']} empty scans.", "",
             "| Target strength | Area under ROC | Found at 10 % false alarms |", "|---|---|---|"]
    lines += [f"| {r['strength']:g} | {r['area']:.2f} | {100 * r['found']:.0f} % |" for r in result["rows"]]
    smallest = result["smallest"]
    lines += ["", f"Found in 90 % at 10 % false alarms down to strength {smallest:g}." if smallest is not None
              else "No tested strength is found in 90 % at 10 % false alarms."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=40)
    ap.add_argument("--strengths", nargs="+", type=float, default=list(STRENGTHS))
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--report", type=Path, help="save as Markdown")
    args = ap.parse_args(argv)
    text = table(detectability(args.strengths, args.runs, args.jobs))
    print(text)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
