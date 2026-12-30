"""Algorithms x hard cases x seeds: what is found, what is missed, what is made up, and how long it takes (Qt-free)."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

from mwi_lab.algorithms.registry import build_algorithm_registry
from mwi_lab.experiments.manager import ExperimentManager
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.pipelines.quick import prepare
from mwi_lab.synthetic.hard_cases import CASES, simulate

QUICK = {"algorithms": ["das", "bpa", "dmas"], "cases": ["clean", "two_targets", "empty"], "seeds": [1000, 1001]}
CONTEXT = {"has_forward_model": True, "forward_model_kind": "homogeneous"}
FIRST_SEED = 1000  # 0-99 are for tuning

_registry: dict[str, Any] | None = None  # one per process


def bench_domain() -> ImagingDomain:
    """The inside of the simulated ring (radius 80 mm), 2.5 mm pixels."""
    return ImagingDomain(x_range=(-0.05, 0.05), y_range=(-0.05, 0.05), nx=41, ny=41, phantom_radius_m=0.047)


def image_algorithms() -> list[str]:
    return [k for k, entry in build_algorithm_registry().items() if entry.kind == "image"]


def run_one(job: tuple[str, str, int]) -> dict[str, Any]:
    """One picture, prepared as Quick Image does it."""
    global _registry
    if _registry is None:
        _registry = build_algorithm_registry()
    algorithm, case, seed = job
    row: dict[str, Any] = {"algorithm": algorithm, "case": case, "seed": seed}
    try:
        ds, _ = prepare(simulate(case, seed).target, _registry[algorithm].manifest)
        rec = ExperimentManager(_registry).run_and_record(ds, bench_domain(), algorithm, context=dict(CONTEXT))
    except Exception as exc:  # noqa: BLE001 - a refusal or a crash is a result too
        n = (CASES[case] if isinstance(case, str) else case).n_targets  # a sweep passes the HardCase itself
        return {**row, "found": 0, "missed": n, "false_spots": 0, "errors_mm": [None] * n, "time_s": None,
                "failed": f"{type(exc).__name__}: {exc}"[:200]}
    m = rec.metrics
    return {
        **row,
        "found": m["found"],
        "missed": m["missed"],
        "false_spots": m["false_spots"],
        "errors_mm": [None if e is None else round(1e3 * e, 2) for e in m["target_errors_m"]],
        "time_s": round(rec.result.runtime_s, 4),
        "failed": None,
    }


def commit_id(root: Path) -> str:
    """The checked-out commit; "+changes" when files differ from it."""

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()

    try:
        return git("rev-parse", "--short", "HEAD") + ("+changes" if git("status", "--porcelain", "-uno") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_benchmark(
    algorithms: Sequence[str], cases: Iterable[str], seeds: Sequence[int], jobs: int = 1, root: Path | None = None
) -> dict[str, Any]:
    cases = list(cases)
    work = [(a, c, s) for a in algorithms for c in cases for s in seeds]
    if jobs > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        with ProcessPoolExecutor(jobs) as pool:
            rows = list(pool.map(run_one, work, chunksize=4))
    else:
        rows = [run_one(job) for job in work]
    return {
        "commit": commit_id(root or Path.cwd()),
        "created": datetime.now().isoformat(timespec="seconds"),
        "algorithms": list(algorithms),
        "cases": cases,
        "seeds": list(seeds),
        "rows": rows,
    }


def _sums(result: dict[str, Any]) -> dict[tuple[str, str, int], dict[str, Any]]:
    return {(r["algorithm"], r["case"], r["seed"]): r for r in result["rows"]}


def summary(result: dict[str, Any]) -> list[str]:
    """One line per algorithm: targets found, false spots per picture, median time, failures."""
    out = [f"{'algorithm':26s} {'found':>11s} {'false spots':>12s} {'seconds':>9s}  failed"]
    for a in result["algorithms"]:
        rows = [r for r in result["rows"] if r["algorithm"] == a]
        found, total = sum(r["found"] for r in rows), sum(r["found"] + r["missed"] for r in rows)
        times = sorted(r["time_s"] for r in rows if r["time_s"] is not None)
        failed = sum(r["failed"] is not None for r in rows)
        out.append(
            f"{a:26s} {found:4d} of {total:4d} {sum(r['false_spots'] for r in rows) / max(len(rows), 1):12.2f} "
            f"{times[len(times) // 2] if times else float('nan'):9.3f}  {failed or ''}".rstrip()
        )
    return out


def compare(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """What got better or worse for each algorithm and case, on the pictures that are in both results."""
    before, after = _sums(old), _sums(new)
    both = [k for k in after if k in before]
    out: list[str] = []
    for a, c in dict.fromkeys((a, c) for a, c, _ in both):
        pairs = [(before[k], after[k]) for k in both if k[:2] == (a, c)]
        for key, label, more_is_better in (("found", "targets found", True), ("false_spots", "false spots", False)):
            x, y = sum(p[key] for p, _ in pairs), sum(q[key] for _, q in pairs)
            if x != y:
                out.append(f"{'better' if (y > x) == more_is_better else 'worse '}  {a} / {c}: {label} {x} -> {y} in {len(pairs)} pictures")
        x, y = (sum(p["time_s"] or 0.0 for p in side) for side in zip(*pairs))
        if x and y and (max(x, y) > 1.5 * min(x, y)) and max(x, y) > 0.05 * len(pairs):  # short runs vary too much
            out.append(f"{'better' if y < x else 'worse '}  {a} / {c}: time {x / len(pairs):.2f} -> {y / len(pairs):.2f} s")
    return out or [f"No difference in {len(both)} pictures."]
