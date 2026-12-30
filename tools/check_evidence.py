"""How honest is the evidence grade? Many simulated empty scans and scans with a target, graded and counted.

    python tools/check_evidence.py [--empty 1000] [--target 300] [--jobs 5]

Passes when at most 17 of 1,000 empty scans are "supported" (1.7 %) and, from 7 paths up, at least 98 % of the
"supported" spots are within 10 mm of the target. About two minutes. Seeds start at 1000; 0-99 are for tuning.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from mwi_lab.geometry.grid import ImagingDomain  # noqa: E402
from mwi_lab.metrics.evidence import assess_evidence  # noqa: E402
from mwi_lab.synthetic.hard_cases import HardCase, simulate  # noqa: E402

PATHS = ("3", "7", "15", "28", "reflections")
#: What is left after the empty scan was subtracted, relative to the target: drifted direct wave, changed echoes, noise.
LEFT_OVER = ((0.0, 0.0, 1.0), (1.0, 0.0, 0.3), (0.0, 1.0, 0.3), (1.0, 1.0, 0.3))
DOMAIN = ImagingDomain(x_range=(-0.05, 0.05), y_range=(-0.05, 0.05), nx=41, ny=41, phantom_radius_m=0.047)


def one(job: tuple[int, bool]) -> tuple[str, bool, bool, str, bool]:
    """(paths, with target, permittivity confirmed, grade, spot within 10 mm of the target)"""
    index, with_target = job
    paths = PATHS[index % len(PATHS)]
    drift, echoes, noise = LEFT_OVER[index // len(PATHS) % len(LEFT_OVER)]
    confirmed = index // (len(PATHS) * len(LEFT_OVER)) % 2 == 0
    case = HardCase(
        paths=paths, n_targets=int(with_target), drift=drift, changed_echoes=echoes, noise=noise,
        assumed_eps_ratio=1.0 if confirmed else 1.2,
    )
    ds = simulate(case, seed=1000 + index).target
    e = assess_evidence(ds, DOMAIN, eps_confirmed=confirmed)
    near = [np.hypot(e.x_m - t["x"], e.y_m - t["y"]) <= 0.010 for t in ds.ground_truth["targets"]]
    return paths, with_target, confirmed, e.grade, any(near)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--empty", type=int, default=1000)
    ap.add_argument("--target", type=int, default=300)
    ap.add_argument("--jobs", type=int, default=5)
    args = ap.parse_args()
    jobs = [(i, False) for i in range(args.empty)] + [(i, True) for i in range(args.target)]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(one, jobs, chunksize=20))

    print("paths        medium     empty scans supported   target scans supported   of these right")
    for paths in PATHS:
        for confirmed in (True, False):
            part = [r for r in rows if r[0] == paths and r[2] == confirmed]
            empty = Counter(r[3] for r in part if not r[1])
            hits = [r for r in part if r[1]]
            good = [r for r in hits if r[3] == "supported"]
            print(
                f"{paths:12s} {'known' if confirmed else 'searched':9s} "
                f"{empty['supported']:5d} of {empty.total():<14d} {len(good):6d} of {len(hits):<13d} "
                f"{sum(r[4] for r in good):4d}"
            )
    false = sum(r[3] == "supported" for r in rows if not r[1])
    many = [r for r in rows if r[1] and r[0] != "3" and r[3] == "supported"]
    right = sum(r[4] for r in many) / max(len(many), 1)
    ok = false <= 0.017 * args.empty and (right >= 0.98 or not args.target)
    print(f"{false} of {args.empty} empty scans supported (limit 1.7 %); "
          f"{100 * right:.1f} % of {len(many)} supported spots with 7 or more paths are right (limit 98 %).")
    print("PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
