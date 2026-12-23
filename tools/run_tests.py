"""Run every test file in its own process, several at a time.

    python tools/run_tests.py [test files...]
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JOBS = 6
TIMEOUT_S = 300


def run(path: Path) -> tuple[Path, bool, str, str]:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as log_dir:
        env = dict(
            os.environ,
            QT_QPA_PLATFORM="offscreen",
            MPLBACKEND="Agg",
            OMP_NUM_THREADS="2",
            PYTHONUTF8="1",
            MWI_LAB_LOG_DIR=log_dir,
        )
        cmd = [sys.executable, "-m", "pytest", str(path), "-q", "-o", "addopts="]
        try:
            proc = subprocess.run(
                cmd, cwd=ROOT, env=env, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            return path, False, f"TIMEOUT after {TIMEOUT_S} s", ""
    out = proc.stdout + proc.stderr
    lines = [line for line in out.splitlines() if line.strip()]
    summary = lines[-1].strip("= ") if lines else f"exit {proc.returncode}"
    return path, proc.returncode == 0, summary, "\n".join(out.splitlines()[-30:])


def main(argv: list[str]) -> int:
    files = [Path(a).resolve() for a in argv] or sorted((ROOT / "tests").rglob("test_*.py"))
    totals = {"passed": 0, "failed": 0, "error": 0}
    bad = 0
    with ThreadPoolExecutor(max_workers=JOBS) as pool:
        for path, ok, summary, tail in pool.map(run, files):
            for count, word in re.findall(r"(\d+) (passed|failed|error)", summary):
                totals[word] += int(count)
            bad += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {path.relative_to(ROOT).as_posix()}: {summary}", flush=True)
            if not ok and tail:
                print(tail, flush=True)
    print(f"TOTAL: {len(files)} files, {totals['passed']} passed, {totals['failed']} failed, "
          f"{totals['error']} errors, {bad} file(s) not ok")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
