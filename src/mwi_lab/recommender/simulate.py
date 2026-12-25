"""Phase 7: Rank algorithms by simulating the user's setup (7.1) and advise what to measure next (7.2)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from mwi_lab.algorithms.registry import execute_algorithm
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.preprocessing.reference import subtract_background
from mwi_lab.preprocessing.time_conversion import auto_time
from mwi_lab.synthetic.hard_cases import HardCase, simulate

_SIM_CACHE: dict[tuple[Any, ...], list["SimRank"]] = {}


@dataclass(frozen=True)
class SimRank:
    algorithm_id: str
    hits: int
    n_scans: int
    hit_rate: float
    mean_error_m: float
    mean_time_s: float
    reason: str


def _peak_xy(image: np.ndarray, domain: ImagingDomain) -> tuple[float, float]:
    img = np.nan_to_num(np.asarray(image, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mask = domain.get_phantom_mask().reshape(img.shape)
    masked = np.where(mask, img, -np.inf)
    idx = int(np.argmax(masked))
    iy, ix = np.unravel_index(idx, img.shape)
    return float(domain.x[ix]), float(domain.y[iy])


def _eval_algorithm_on_case(
    registry: dict[str, Any],
    algo_id: str,
    domain: ImagingDomain,
    case: HardCase,
    n_scans: int,
    seed: int,
    hit_tol_m: float = 0.012,
) -> SimRank:
    rng = np.random.default_rng(seed)
    hits = 0
    errors: list[float] = []
    times: list[float] = []
    needs_time = registry[algo_id].manifest.requires_domain == "time"

    for i in range(n_scans):
        r = float(rng.uniform(0.012, 0.032))
        ang = float(rng.uniform(0.0, 2.0 * np.pi))
        tx, ty = r * float(np.cos(ang)), r * float(np.sin(ang))
        pair = simulate(case, seed=seed + i * 17, targets=[(tx, ty, 1.0)])
        ds = subtract_background(pair.target, "empty_reference")
        if needs_time:
            ds = auto_time(ds)
        t0 = time.perf_counter()
        res = execute_algorithm(registry, algo_id, ds, domain)
        times.append(time.perf_counter() - t0)
        px, py = _peak_xy(res.intensity, domain)
        err = float(np.hypot(px - tx, py - ty))
        errors.append(err)
        if err <= hit_tol_m:
            hits += 1

    rate = hits / max(1, n_scans)
    mean_err = float(np.mean(errors)) if errors else float("nan")
    mean_t = float(np.mean(times)) if times else 0.0
    reason = f"Found the target in {hits} of {n_scans} simulated scans like yours."
    return SimRank(algo_id, hits, n_scans, rate, mean_err, mean_t, reason)


def rank_by_simulation(
    ds: MWIDataset,
    registry: dict[str, Any],
    domain: ImagingDomain,
    algorithms: Sequence[str] = ("robust_image", "bpa", "das"),
    n_scans: int = 12,
    noise: float = 0.05,
    drift: float = 0.0,
    seed: int = 0,
    use_cache: bool = True,
) -> list[SimRank]:
    """Simulate `n_scans` synthetic scans matching `ds` and rank compatible algorithms (7.1)."""
    freqs = np.asarray(ds.frequencies, dtype=np.float64) if ds.frequencies is not None else np.linspace(2e9, 6e9, 21)
    n_freq = int(min(max(freqs.size, 11), 31))
    n_paths = int(ds.tx_rx_pairs.shape[0]) if ds.tx_rx_pairs is not None else int(ds.n_channels)
    f_lo, f_hi = float(np.min(freqs)), float(np.max(freqs))
    cand = tuple(a for a in algorithms if a in registry)
    key = (n_paths, round(f_lo, -7), round(f_hi, -7), n_freq, round(float(ds.permittivity_bg), 2), round(noise, 4), round(drift, 4), cand, int(n_scans), int(seed))
    if use_cache and key in _SIM_CACHE:
        return list(_SIM_CACHE[key])

    case = HardCase(noise=float(noise), drift=float(drift), n_freq=n_freq)
    ranked = [
        _eval_algorithm_on_case(registry, aid, domain, case, int(n_scans), int(seed))
        for aid in cand
    ]
    ranked.sort(key=lambda r: (-r.hit_rate, r.mean_error_m, r.mean_time_s))
    if use_cache:
        _SIM_CACHE[key] = list(ranked)
    return ranked


def what_to_measure_next(
    ds: MWIDataset,
    registry: dict[str, Any],
    domain: ImagingDomain,
    algorithm: str = "robust_image",
    n_scans: int = 8,
    noise: float = 0.05,
    drift: float = 0.0,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Estimate hit-rate gain from better repeat, wider band, or all pairs (7.2)."""
    if algorithm not in registry:
        raise KeyError(f"Unknown algorithm: {algorithm}")
    n_freq = int(min(max(ds.n_freq, 11), 31)) if ds.frequencies is not None else 21
    base_case = HardCase(noise=float(noise), drift=float(drift), n_freq=n_freq)
    base = _eval_algorithm_on_case(registry, algorithm, domain, base_case, int(n_scans), int(seed))

    variants = [
        ("lower_noise", "Lower noise / average repeats", HardCase(noise=0.25 * float(noise), drift=float(drift), n_freq=n_freq)),
        ("less_drift", "Take a fresher empty scan (less drift)", HardCase(noise=float(noise), drift=0.1 * float(drift), n_freq=n_freq)),
        ("wider_band", "Measure a wider frequency band", HardCase(noise=float(noise), drift=float(drift), n_freq=min(n_freq + 10, 51))),
    ]
    out: list[dict[str, Any]] = []
    for key, label, case in variants:
        r = _eval_algorithm_on_case(registry, algorithm, domain, case, int(n_scans), int(seed))
        gain_pts = round(100.0 * (r.hit_rate - base.hit_rate), 1)
        out.append(
            {
                "action": key,
                "label": label,
                "base_hit_rate": base.hit_rate,
                "variant_hit_rate": r.hit_rate,
                "gain_pts": gain_pts,
                "advice": f"{label}: {r.hits}/{r.n_scans} hits (vs {base.hits}/{base.n_scans}, {gain_pts:+.1f} pts).",
            }
        )
    out.sort(key=lambda d: -float(d["gain_pts"]))
    return out
