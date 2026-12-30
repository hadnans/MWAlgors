"""Ranges and paired tests for benchmark results (Qt-free)."""

from __future__ import annotations

import numpy as np
from scipy.stats import binomtest


def wilson(k, n, z=1.96):
    """95 % range for k found out of n."""
    if n == 0:
        return float("nan"), float("nan")
    p, q = k / n, z * z / n
    mid, half = (p + q / 2) / (1 + q), z * np.sqrt(p * (1 - p) / n + q / (4 * n)) / (1 + q)
    return float(mid - half), float(mid + half)


def paired_p(a, b):
    """a, b: found yes/no on the same scans. Returns (gained, lost, p)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    gained, lost = int(np.sum(~a & b)), int(np.sum(a & ~b))
    return gained, lost, float(binomtest(gained, gained + lost, 0.5).pvalue) if gained + lost else 1.0


def _all_found(rows):
    """(case, seed) -> every target found. Pictures without a target are left out."""
    return {(r["case"], r["seed"]): r["missed"] == 0 for r in rows if r["found"] + r["missed"] > 0}


def rank(rows):
    """One entry per algorithm, best first. Methods that cannot be told apart from the group leader share its rank."""
    out = []
    for name in dict.fromkeys(r["algorithm"] for r in rows):
        mine = [r for r in rows if r["algorithm"] == name]
        k, n = sum(r["found"] for r in mine), sum(r["found"] + r["missed"] for r in mine)
        errors = [e for r in mine for e in r["errors_mm"] if e is not None]
        times = [r["time_s"] for r in mine if r["time_s"] is not None]
        low, high = wilson(k, n)
        out.append({
            "algorithm": name, "found": k, "total": n, "low": low, "high": high,
            "false_spots": sum(r["false_spots"] for r in mine) / len(mine),
            "error_median_mm": float(np.median(errors)) if errors else float("nan"),
            "error_90_mm": float(np.percentile(errors, 90)) if errors else float("nan"),
            "time_s": float(np.median(times)) if times else float("nan"),
        })
    out.sort(key=lambda e: (-(e["found"] / e["total"] if e["total"] else 0.0), e["false_spots"]))
    hits = {e["algorithm"]: _all_found([r for r in rows if r["algorithm"] == e["algorithm"]]) for e in out}

    def p_between(a, b):
        shared = [key for key in hits[a] if key in hits[b]]
        return paired_p([hits[a][key] for key in shared], [hits[b][key] for key in shared])[2]

    def holm(p):                      # corrects for testing many methods against the same one
        order = np.argsort(p)
        stepped = np.maximum.accumulate(np.asarray(p)[order] * np.arange(len(p), 0, -1))
        fixed = np.empty(len(p))
        fixed[order] = np.minimum(stepped, 1.0)
        return fixed

    if not out:
        return out
    best = out[0]["algorithm"]
    against_best = holm([p_between(best, e["algorithm"]) for e in out[1:]]) if len(out) > 1 else []
    out[0]["p_best"], out[0]["rank"] = 1.0, 1
    for e, p in zip(out[1:], against_best):
        e["p_best"] = float(p)
    start = 0
    while start < len(out) - 1:       # everything not clearly worse than the leader shares the leader's rank
        rest = out[start + 1:]
        p = holm([p_between(out[start]["algorithm"], e["algorithm"]) for e in rest])
        worse = next((i for i, value in enumerate(p) if value <= 0.05), len(rest))
        for e in rest[:worse]:
            e["rank"] = out[start]["rank"]
        start += worse + 1
        if start < len(out):
            out[start]["rank"] = start + 1
    return out
