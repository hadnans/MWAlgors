"""Where does a method break? One difficulty of the clean scan is raised step by step (Qt-free).

    python -m mwi_lab.experiments.benchmark_sweep --algorithms das dmas --report sweep.md
"""

from __future__ import annotations

import argparse
import dataclasses
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from mwi_lab.experiments.benchmark import FIRST_SEED, image_algorithms, run_one
from mwi_lab.synthetic.hard_cases import CASES

ENOUGH = 0.8  # a method "breaks" where it finds fewer of the targets than this

# name: (label, HardCase field, five values from easy to hard, other fields to set, how a value is written)
SWEEPS = {
    "noise": ("Noise (times the target echo)", "noise", (0.05, 0.5, 1.0, 2.0, 4.0), {}, "{:g}"),
    "eps_low": ("Permittivity stated too low (ratio)", "assumed_eps_ratio", (1.0, 0.95, 0.9, 0.85, 0.8), {}, "{:g}"),
    "eps_high": ("Permittivity stated too high (ratio)", "assumed_eps_ratio", (1.0, 1.05, 1.1, 1.15, 1.2), {}, "{:g}"),
    "position": ("Antenna position error (mm)", "position_error_m", (0.0, 0.00125, 0.0025, 0.00375, 0.005), {}, "mm"),
    "drift": ("Drift of the direct wave", "drift", (0.0, 0.5, 1.0, 2.0, 4.0), {}, "{:g}"),
    "paths": ("Paths measured", "paths", ("28", "15", "7", "3"), {}, "{}"),
    "second": ("Strength of a second target", "second_strength", (1.0, 0.7, 0.5, 0.35, 0.25), {"n_targets": 2}, "{:g}"),
}


def _written(value, form: str) -> str:
    return f"{1e3 * value:g}" if form == "mm" else form.format(value)


def sweep(algorithms: Sequence[str], names: Sequence[str] | None = None, seeds: int = 20, jobs: int = 1) -> dict:
    """{sweep name: {algorithm: [share of targets found at each step]}}."""
    names = list(names or SWEEPS)
    work = []
    for name in names:
        _, key, values, extra, _ = SWEEPS[name]
        for value in values:
            case = dataclasses.replace(CASES["clean"], **{key: value}, **extra)
            work += [(a, case, FIRST_SEED + i) for a in algorithms for i in range(seeds)]
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as pool:
            rows = list(pool.map(run_one, work, chunksize=4))
    else:
        rows = [run_one(job) for job in work]
    out: dict = {}
    done = iter(rows)
    for name in names:
        out[name] = {a: [] for a in algorithms}
        for _ in SWEEPS[name][2]:
            for a in algorithms:
                mine = [next(done) for _ in range(seeds)]
                total = sum(r["found"] + r["missed"] for r in mine)
                out[name][a].append(sum(r["found"] for r in mine) / total)
    return out


def breaks_at(name: str, shares: Sequence[float]) -> str:
    """The first value with fewer than 80 % found, or that the method held."""
    values, form = SWEEPS[name][2], SWEEPS[name][4]
    for value, share in zip(values, shares):
        if share < ENOUGH:
            return _written(value, form)
    return f"holds to {_written(values[-1], form)}"


def table(result: dict, seeds: int) -> str:
    """Markdown: per method the value where fewer than 80 % are found, then the shares of every step."""
    names = list(result)
    algorithms = list(result[names[0]])
    lines = ["# Where does a method break?", "",
             f"Clean scan, one difficulty raised at a time, {seeds} scans per step. "
             "The table gives the first value where fewer than 80 % of the targets are found.", "",
             "| Method | " + " | ".join(SWEEPS[n][0] for n in names) + " |", "|---" * (len(names) + 1) + "|"]
    lines += [f"| {a} | " + " | ".join(breaks_at(n, result[n][a]) for n in names) + " |" for a in algorithms]
    for name in names:
        label, _, values, _, form = SWEEPS[name]
        lines += ["", f"## {label}: found (%)", "", "| Method | " + " | ".join(_written(v, form) for v in values) + " |",
                  "|---" * (len(values) + 1) + "|"]
        lines += [f"| {a} | " + " | ".join(f"{100 * s:.0f}" for s in result[name][a]) + " |" for a in algorithms]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algorithms", nargs="+", help="default: every imaging algorithm")
    ap.add_argument("--sweeps", nargs="+", choices=list(SWEEPS), default=list(SWEEPS))
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--report", type=Path, help="save as Markdown")
    args = ap.parse_args(argv)
    text = table(sweep(args.algorithms or image_algorithms(), args.sweeps, args.seeds, args.jobs), args.seeds)
    print(text)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
