"""Does low fidelity make the picture worse? Antenna 5 of the clean scan gets a fault of growing strength.

    python tools/study_fidelity.py --out fidelity.md
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from mwi_lab.algorithms.registry import build_algorithm_registry  # noqa: E402
from mwi_lab.experiments.benchmark import CONTEXT, FIRST_SEED, bench_domain  # noqa: E402
from mwi_lab.experiments.manager import ExperimentManager  # noqa: E402
from mwi_lab.metrics.antenna_fidelity import compare_antennas  # noqa: E402
from mwi_lab.pipelines.quick import prepare  # noqa: E402
from mwi_lab.synthetic.hard_cases import simulate  # noqa: E402

FAULTS = (0.0, 0.2, 0.4, 0.6, 0.8)
METHODS = ("das", "dmas", "cf_das", "robust_capon")
ANTENNA = 4  # counted from 0
_registry = None


def _faulty(ds, a: float):
    """Row and column of the antenna pass through h(f)."""
    f = ds.frequencies
    h = 1 - a / (1 + 2j * 5 * (f / 3.2e9 - 3.2e9 / f))

    def apply(s):
        if s is None:
            return None
        out = s.copy()
        out[ANTENNA, :] *= h
        out[:, ANTENNA] *= h
        return out

    return replace(ds, S=apply(ds.S), reference_S=apply(ds.reference_S))


def _run(job: tuple[float, int]) -> dict:
    global _registry
    _registry = _registry or build_algorithm_registry()
    a, seed = job
    scan = simulate("clean", seed)
    out = {"a": a, "score": float(compare_antennas(_faulty(scan.empty, a)).antenna_score[ANTENNA])}
    target = _faulty(scan.target, a)
    for method in METHODS:
        ds, _ = prepare(target, _registry[method].manifest)
        rec = ExperimentManager(_registry).run_and_record(ds, bench_domain(), method, context=dict(CONTEXT))
        errors = [e for e in rec.metrics["target_errors_m"] if e is not None]
        out[method] = (rec.metrics["found"], rec.metrics["found"] + rec.metrics["missed"], errors)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=40)
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--out", type=Path, help="save the table as Markdown")
    args = ap.parse_args(argv)
    work = [(a, FIRST_SEED + i) for a in FAULTS for i in range(args.runs)]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(_run, work))
    lines = ["# Antenna fidelity against picture quality", "",
             f"Clean scan, {args.runs} runs per fault, antenna 5 faulty. Error: mean over the targets found.", "",
             "| Fault a | Likeness of antenna 5 | " + " | ".join(f"{m} found | {m} error (mm)" for m in METHODS) + " |",
             "|---" * (2 + 2 * len(METHODS)) + "|"]
    for a in FAULTS:
        mine = [r for r in rows if r["a"] == a]
        cells = [f"{a:g}", f"{np.nanmean([r['score'] for r in mine]):.3f}"]
        for method in METHODS:
            found, total = sum(r[method][0] for r in mine), sum(r[method][1] for r in mine)
            errors = [e for r in mine for e in r[method][2]]
            cells += [f"{100 * found / total:.0f} %", f"{1e3 * np.mean(errors):.2f}" if errors else "–"]
        lines.append("| " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
