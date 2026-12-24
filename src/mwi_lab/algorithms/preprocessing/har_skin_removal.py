"""Skin / Early-Time Artifact Removal Suite (HAR, rotation subtraction, Wiener, PCA).
Lane: time_traces | Role: preprocessing | Output: processed_signal. Principle: x_clean,m = x_m - w_m^T X_{-m} on an entropy-derived early-time window."""
from __future__ import annotations

from typing import Any

import numpy as np

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset

KIND = "transform"
SPEC = AlgorithmManifest(
    algorithm_id="skin_artifact_removal_har", name="Skin / Early-Time Artifact Removal Suite (HAR)", original_number=None,
    category="D->Calibration", implementation_status="implemented", requires_domain="time", input_lane="time_traces",
    role="preprocessing", output_kind="processed_signal", regularizer="wiener", regularization_param=None, psf_kind="none",
    principle="x_clean,m(t) = x_m(t) - w_m^T X_{-m}(t) restricted to an entropy-derived early-time artifact window",
    requires_complex_phase=False, compute_cost="low",
    documentation={
        "physical_intuition": "The skin echo is strong and nearly identical across channels, so it is predicted from neighbour channels and subtracted in the early-time window.",
        "math_summary": "H(t) = -sum_m p_m log p_m / log M; window [0,t_min] from the entropy minimum; q_m = argmin sum_W (x_m - q^T b_m)^2 + delta|q|^2; x~_m = x_m - q_m^T b_m.",
        "symbols": "x_m: trace of channel m, b_m: FIR-lagged neighbour traces, W: artifact window, delta: Tikhonov damping.",
        "assumptions": "Skin reflection is correlated across channels and arrives earlier than tumour echoes.",
        "pros_cons": "Pros: cheap, data driven. Cons: shallow tumours overlapping the skin echo are attenuated.",
        "complexity": "O(M^2 * N_t * filter_order)",
        "failure_modes": "Very shallow tumors overlapping early skin reflection can be partially attenuated; rotation subtraction requires symmetric array rotation.",
    },
)
PARAMS = [
    ParamSpec("method", "choice", "har_wiener", choices=("har_wiener", "rotation_subtraction", "wiener_only", "pca_ica"), help="har_wiener | rotation_subtraction (neighbour-channel difference) | wiener_only (whole trace) | pca_ica (remove 1st PC in window)"),
    ParamSpec("filter_order", "int", 5, min=1, max=21, step=1, unit="taps", help="Wiener FIR tap length per neighbor channel"),
    ParamSpec("entropy_smooth", "int", 7, min=3, max=31, step=2, unit="samples", help="Smoothing window for entropy curve minima detection"),
    ParamSpec("reg_delta", "float", 1e-4, min=1e-8, max=1e-1, log_scale=True, help="Tikhonov damping for Wiener normal equations"),
]


def _window(x: np.ndarray, smooth: int) -> int:
    """End index of the early-time artifact window from the entropy curve (fallback 15% of trace)."""
    p = x**2 + 1e-30
    p = p / p.sum(0, keepdims=True)
    h = -(p * np.log(p)).sum(0) / np.log(max(x.shape[0], 2))
    k = np.ones(smooth) / smooth
    hs = np.convolve(h, k, mode="same")
    pk = int(np.argmax((x**2).sum(0)))
    d = np.diff(hs[pk:])
    mins = np.where((d[:-1] < 0) & (d[1:] >= 0))[0]
    end = pk + int(mins[0]) + 1 if mins.size else int(0.15 * x.shape[1])
    return int(np.clip(end, smooth, x.shape[1]))


def _wiener(x: np.ndarray, m: int, end: int, order: int, delta: float, nb: int = 4) -> np.ndarray:
    M, N = x.shape
    idx = [j for j in range(max(0, m - nb), min(M, m + nb + 1)) if j != m]
    lags = np.arange(order) - order // 2
    B = np.stack([np.roll(x[j], s) for j in idx for s in lags], axis=1)  # [N, K]
    Bw, yw = B[:end], x[m, :end]
    G = Bw.conj().T @ Bw  # analytic traces are complex
    q = np.linalg.solve(G + delta * (np.real(np.trace(G)) / len(G) + 1e-30) * np.eye(len(G)), Bw.conj().T @ yw)
    return B @ q


def apply(ds: MWIDataset, method: str = "har_wiener", filter_order: int = 5, entropy_smooth: int = 7, reg_delta: float = 1e-4) -> MWIDataset:
    """Return a copy of ds with the skin/early-time artifact removed from ds.time_signals."""
    if ds.time_signals is None or ds.time_signals.shape[0] < 2:
        raise ValueError("needs ds.time_signals with >=2 channels: convert S to time domain first (IFFT/ICZT).")
    x = np.real(np.asarray(ds.time_signals)).astype(np.float64) if not np.iscomplexobj(ds.time_signals) else np.asarray(ds.time_signals)
    M, N = x.shape
    end = N if method == "wiener_only" else _window(np.abs(x), entropy_smooth)
    out = x.copy()
    if method in ("har_wiener", "wiener_only"):
        for m in range(M):
            est = _wiener(x, m, end, filter_order, reg_delta)
            out[m, :end] = x[m, :end] - est[:end]
    elif method == "rotation_subtraction":
        out[:, :end] = x[:, :end] - np.roll(x, 1, axis=0)[:, :end]
    elif method == "pca_ica":
        u, s, vt = np.linalg.svd(x[:, :end], full_matrices=False)
        out[:, :end] = x[:, :end] - s[0] * np.outer(u[:, 0], vt[0])
    else:
        raise ValueError(f"unknown method '{method}': use har_wiener | rotation_subtraction | wiener_only | pca_ica")
    res = ds.copy()
    res.time_signals = out
    res.metadata = dict(res.metadata or {}, har_window_end=int(end))
    res.processing_history.append(f"skin_artifact_removal_har({method}, window={end})")
    return res
