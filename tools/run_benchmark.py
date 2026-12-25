"""Run the algorithms on simulated hard scans and save what they find.

    python tools/run_benchmark.py --quick
    python tools/run_benchmark.py --out benchmarks/new.json --compare benchmarks/baseline.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(ROOT / "src"))

from mwi_lab.experiments.benchmark import (  # noqa: E402
    FIRST_SEED, QUICK, compare, image_algorithms, run_benchmark, summary,
)
from mwi_lab.synthetic.hard_cases import CASES  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algorithms", nargs="+", help="default: every imaging algorithm")
    ap.add_argument("--skip", nargs="+", default=[], help="algorithms to leave out")
    ap.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    ap.add_argument("--seeds", type=int, default=5, help="scans per case")
    ap.add_argument("--quick", action="store_true", help="3 algorithms, 3 cases, 2 scans each")
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--out", type=Path, help="save the result as JSON")
    ap.add_argument("--compare", type=Path, help="an older result to compare with")
    args = ap.parse_args(argv)

    if args.quick:
        algorithms, cases, seeds = QUICK["algorithms"], QUICK["cases"], QUICK["seeds"]
    else:
        algorithms = [a for a in args.algorithms or image_algorithms() if a not in args.skip]
        cases, seeds = args.cases, [FIRST_SEED + i for i in range(args.seeds)]
    start = time.perf_counter()
    result = run_benchmark(algorithms, cases, seeds, jobs=1 if args.quick else args.jobs, root=ROOT)
    print("\n".join(summary(result)))
    print(f"{len(result['rows'])} pictures in {time.perf_counter() - start:.0f} s, commit {result['commit']}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        head = {k: v for k, v in result.items() if k != "rows"}
        rows = ",\n".join("  " + json.dumps(r) for r in result["rows"])  # one picture per line, for readable diffs
        args.out.write_text(json.dumps(head, indent=1)[:-2] + ',\n "rows": [\n' + rows + "\n ]\n}\n", encoding="utf-8")
        print(f"Saved {args.out}")
    if args.compare:
        print("\n".join(compare(json.loads(args.compare.read_text(encoding="utf-8")), result)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
