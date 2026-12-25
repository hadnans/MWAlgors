"""#4 Minimum Variance (MVDR-Capon) Beamforming.

Lane: Time traces s(t) | Role: Imaging (qualitative) | Output: Qualitative energy / focus map

Principle: w_opt = R^{-1} a / (a^H R^{-1} a), I_MVDR = 1 / (a^H R^{-1} a)

Designs data-adaptive weights per pixel to minimize clutter variance subject to unit gain on
look direction.

Assumptions: Phase-coherent signals, accurate velocity v (sensitive to self-nulling).
Failure modes: Target self-nulling when speed error > ~5% or coherent multipath without smoothing.

How to edit: change the math in the kernel / ``run()`` below; add or change a knob in ``PARAMS``
(the GUI form updates itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.algorithms._core.delays import compute_bistatic_delays
from mwi_lab.algorithms._core.results import make_result

KIND = "image"

#: Parameters this file fixes (they select this variant of the shared kernel).
FIXED = {'robust_uncertainty_eps': 0.0}

SPEC = AlgorithmManifest(
    algorithm_id="mvdr",
    name="Minimum Variance (MVDR-Capon) Beamforming",
    original_number=4,
    category="Beamforming",
    implementation_status="implemented",
    requires_domain="time",
    input_lane="time_traces",
    role="reconstruction",
    output_kind="qualitative_map",
    regularizer="diagonal_loading",
    regularization_param="diagonal_loading",
    psf_kind="effective",
    principle="w_opt = R^{-1} a / (a^H R^{-1} a), I_MVDR = 1 / (a^H R^{-1} a)",
    requires_complex_phase=True,
    min_channels=2,
    compute_cost="high",
    documentation={
        "physical_intuition": "Designs data-adaptive weights per pixel to minimize clutter variance subject to unit gain on look direction.",
        "math_summary": "w_opt = R^{-1} a / (a^H R^{-1} a), I_MVDR = 1 / (a^H R^{-1} a)",
        "symbols": "R: diagonally loaded spatial covariance matrix with forward-backward averaging",
        "assumptions": "Phase-coherent signals, accurate velocity v (sensitive to self-nulling).",
        "pros_cons": "Pros: super-resolution and clutter nulling. Cons: O(M^3) solve per pixel, self-nulling if v is off.",
        "complexity": "O(P * M^3) via regularized linear solve",
        "failure_modes": "Target self-nulling when speed error > ~5% or coherent multipath without smoothing.",
    },
)

PARAMS = [
    ParamSpec("diagonal_loading", "float", 0.05, min=0.0, max=10.0, step=0.01, help="Regularizer delta, as a fraction of trace(R)/M. Larger = more robust, wider mainlobe (DAS-like).", log_scale=True),
    ParamSpec("window_half_samples", "int", 4, min=1, max=64, step=1, unit="samples", help="Half-length of the local time window used around each delay."),
    ParamSpec("forward_backward", "bool", True, help="Forward-backward averaging of the covariance (decorrelates coherent echoes)."),
    ParamSpec("chunk_pixels", "int", 512, min=16, max=16384, step=64, unit="px", help="Pixels per batched covariance solve (memory vs speed)."),
]


def canonical_channel_order(ds: MWIDataset) -> np.ndarray:
    """Deterministic geometry-based channel ordering so FB averaging / spatial smoothing ignore input order."""
    pairs = ds.tx_rx_pairs
    pos = ds.antenna_positions
    n_ch = int(ds.time_signals.shape[0]) if ds.time_signals is not None else 0
    if pos is None or pairs is None or pairs.shape[0] != n_ch or n_ch == 0:
        return np.arange(n_ch, dtype=np.int64)
    tx_pos = pos[pairs[:, 0], :2]
    rx_pos = pos[pairs[:, 1], :2]
    mid = 0.5 * (tx_pos + rx_pos)
    ang = np.round(np.arctan2(mid[:, 1], mid[:, 0]), 8)
    rad = np.round(np.linalg.norm(mid, axis=1), 8)
    sep = np.round(np.linalg.norm(tx_pos - rx_pos, axis=1), 8)
    d_ang = np.round(np.arctan2(rx_pos[:, 1] - tx_pos[:, 1], rx_pos[:, 0] - tx_pos[:, 0]), 8)
    return np.lexsort((d_ang, sep, rad, ang)).astype(np.int64)


def run_mvdr(
    ds: MWIDataset,
    domain: ImagingDomain,
    diagonal_loading: float = 0.05,
    window_half_samples: int = 4,
    forward_backward: bool = True,
    robust_uncertainty_eps: float = 0.0,
    chunk_pixels: int = 512,
) -> ReconstructionResult:
    """Algorithm #4: Minimum Variance Distortionless Response (MVDR / Capon & Robust Capon).

    Uses local delayed time snapshots across channels to build the sample covariance
    R = (1/K) X X^H + delta * I (+ optional forward-backward averaging), then solves
    R w = a via regularized linear solve (never raw matrix inversion).
    """
    if ds.time_signals is None or ds.time is None:
        raise ValueError("MVDR requires time_signals and time axis.")
    if not ds.has_phase:
        raise ValueError("MVDR requires phase-preserving RF or complex analytic signals (not envelope).")

    perm = canonical_channel_order(ds)
    sig = ds.time_signals[perm]
    tau, _, _ = compute_bistatic_delays(ds, domain)
    tau = tau[:, perm]
    n_pix, m = tau.shape
    if m < 2:
        raise ValueError("MVDR requires at least 2 channels.")

    t0 = float(ds.time[0])
    dt = float(ds.time[1] - ds.time[0]) if ds.time.size > 1 else 1.0
    offsets = np.arange(-window_half_samples, window_half_samples + 1, dtype=np.int64)
    n_snap = offsets.size
    ch_idx = np.arange(m, dtype=np.int64)[None, :, None]
    eye_m = np.eye(m, dtype=np.complex128)
    J = np.fliplr(eye_m)
    a = np.ones((m, 1), dtype=np.complex128)  # steering vector after delay alignment = all ones
    intensity = np.zeros(n_pix, dtype=np.float64)

    # Batched over pixel chunks: snapshots X [C, M, K] -> R [C, M, M] -> one batched solve.
    # The chunk is also capped so that the dense M x M path stays below about 250 MB.
    chunk = max(1, min(int(chunk_pixels), int(250e6 / (16 * m * m))))
    for start in range(0, n_pix, chunk):
        end = min(start + chunk, n_pix)
        tau_c = tau[start:end]
        center_idx = np.rint((tau_c - t0) / dt).astype(np.int64)
        valid = (tau_c >= ds.time[0]) & (tau_c <= ds.time[-1])
        idx_win = np.clip(center_idx[:, :, None] + offsets[None, None, :], 0, ds.time.size - 1)
        X = sig[ch_idx, idx_win].astype(np.complex128)  # [C, M, K]
        X[~valid, :] = 0.0
        tr = np.sum(np.abs(X) ** 2, axis=(1, 2)) / n_snap  # trace(R), unchanged by the averaging
        loading = diagonal_loading + robust_uncertainty_eps
        n_col = n_snap * (2 if forward_backward else 1)
        if n_col < m and loading >= 1e-6:
            # R = Y Y^H has rank <= n_col < M, so (Woodbury) solve an n_col system instead of an M system.
            Y = np.concatenate([X, np.conj(X)], axis=2) if forward_backward else X
            Y = Y / np.sqrt(n_col)
            ok = tr > 1e-24
            if not np.any(ok):
                continue
            Y, d = Y[ok], loading * tr[ok] / m
            Yh = np.conj(np.swapaxes(Y, 1, 2))
            b = np.sum(Yh, axis=2, keepdims=True)  # Y^H a with a = ones
            z = np.linalg.solve(Yh @ Y + d[:, None, None] * np.eye(n_col), b)
            denom = (m - np.real(np.sum(np.conj(b) * z, axis=(1, 2)))) / d
            vals = np.zeros(end - start, dtype=np.float64)
            vals[ok] = 1.0 / np.maximum(denom, 1e-18)
            intensity[start:end] = vals
            continue
        R = (X @ np.conj(np.swapaxes(X, 1, 2))) / max(1, n_snap)  # [C, M, M]
        if forward_backward:
            R = 0.5 * (R + np.conj(R))
        delta = loading * (tr / m)
        R_reg = R + delta[:, None, None] * eye_m[None]
        ok = tr > 1e-24
        if not np.any(ok):
            continue
        z = np.linalg.solve(R_reg[ok], np.broadcast_to(a, (int(ok.sum()), m, 1)))  # R_reg z = a
        denom = np.real(np.sum(np.conj(a)[None] * z, axis=(1, 2)))
        vals = np.zeros(end - start, dtype=np.float64)
        vals[ok] = 1.0 / np.maximum(denom, 1e-18)
        intensity[start:end] = vals

    algo_id = "robust_capon" if robust_uncertainty_eps > 0.0 else "mvdr"
    algo_name = "Robust Capon" if robust_uncertainty_eps > 0.0 else "MVDR / Capon Beamforming"
    return make_result(
        algo_id,
        algo_name,
        domain,
        ds,
        intensity,
        {
            "diagonal_loading": diagonal_loading,
            "window_half_samples": window_half_samples,
            "forward_backward": forward_backward,
            "robust_uncertainty_eps": robust_uncertainty_eps,
        },
    )


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    return run_mvdr(ds, domain, **{**params, **FIXED})
