"""Cable / channel health of each measured Touchstone file (Qt-free)."""

from __future__ import annotations

from typing import Optional

import numpy as np

DEAD_S21_DB = -90.0  # median |S21| below this: nothing is coming through
MIN_COHERENCE = 0.5  # lag-1 coherence below this: the trace is noise
OPEN_S11_DB = -1.0  # median |S11| above this ...
OPEN_S11_STD_DB = 0.3  # ... with less ripple than this: open or unplugged
MAX_PASSIVE_MAG = 1.05  # |S| above this is non-physical for a passive measurement
WEAK_BELOW_MEDIAN_DB = 30.0  # weaker than the other transmission files by this much
MIN_POINTS_FOR_COHERENCE = 8


def lag1_coherence(x: np.ndarray) -> float:
    """|sum conj(x[k]) x[k+1]| / sum |x|^2; unaffected by the phase slope of a cable delay."""
    power = float(np.sum(np.abs(x) ** 2))
    if power <= 0.0:
        return 0.0
    return float(np.abs(np.sum(np.conj(x[:-1]) * x[1:])) / power)


def _db(mag: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(mag, 1e-15))


def _trace_issues(x: np.ndarray, name: str) -> list[str]:
    if not np.all(np.isfinite(x)):
        return [f"dead {name} (non-finite values)"]
    if not np.any(np.abs(x) > 0):
        return [f"dead {name} (all zero)"]
    issues = []
    if float(np.max(np.abs(x))) > MAX_PASSIVE_MAG:
        issues.append(f"non-physical |{name}| > {MAX_PASSIVE_MAG}")
    if x.size >= MIN_POINTS_FOR_COHERENCE and lag1_coherence(x) < MIN_COHERENCE:
        issues.append(f"noisy {name}")
    return issues


def diagnose_files(
    reflections: list[np.ndarray], transmissions: list[Optional[np.ndarray]], name: str = "S21"
) -> list[str]:
    """One status string per file: "OK" or "WARN: ...". `transmissions[i]` is None for 1-port / Tx == Rx."""
    medians = [
        float(np.median(_db(np.abs(t)))) if t is not None and np.all(np.isfinite(t)) else None for t in transmissions
    ]
    statuses = []
    for i, (s11, tr) in enumerate(zip(reflections, transmissions)):
        issues = _trace_issues(s11, "S11")
        if not issues:
            db11 = _db(np.abs(s11))
            if float(np.median(db11)) > OPEN_S11_DB and float(np.std(db11)) < OPEN_S11_STD_DB:
                issues.append("open/unplugged port (|S11| near 0 dB)")
        if tr is not None:
            med = medians[i]
            if med is not None and med < DEAD_S21_DB:
                issues.append(f"dead {name} (median {med:.0f} dB)")
            else:
                found = _trace_issues(tr, name)
                issues.extend(found)
                others = [m for j, m in enumerate(medians) if j != i and m is not None]
                if not found and med is not None and others and med < float(np.median(others)) - WEAK_BELOW_MEDIAN_DB:
                    issues.append(f"weak {name} (median {med:.0f} dB)")
        statuses.append("WARN: " + ", ".join(issues) if issues else "OK")
    return statuses
