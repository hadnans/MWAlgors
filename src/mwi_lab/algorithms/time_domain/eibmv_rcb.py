"""Eigenspace-based MVDR / RCB with automatic diagonal loading.
Lane: Time traces s(t) | Role: Imaging (qualitative) | Output: Qualitative energy / focus map.
Principle: w = Es Es^H R_dl^-1 a / (a^H R_dl^-1 a), R_dl = R + gamma I with gamma from the RCB uncertainty sphere.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from mwi_lab.algorithms._core.delays import compute_bistatic_delays
from mwi_lab.algorithms._core.results import make_result
from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain

KIND = "image"
_WIN = 4  # half-length of the local snapshot window (samples)
_CHUNK = 256

SPEC = AlgorithmManifest(
    algorithm_id="eibmv_rcb_auto",
    name="Eigenspace-Based MVDR / RCB with Automatic Diagonal Loading",
    original_number=None, category="Beamforming", implementation_status="implemented",
    requires_domain="time", input_lane="time_traces", role="reconstruction", output_kind="qualitative_map",
    regularizer="diagonal_loading", regularization_param="sv_epsilon", psf_kind="effective",
    principle="w = (R_dl^-1 a) / (a^H R_dl^-1 a) projected onto dominant signal subspace E_s of spatially smoothed covariance R",
    requires_complex_phase=True, min_channels=8, compute_cost="high",
    documentation={
        "physical_intuition": "Robust Capon loading chosen automatically from a steering-uncertainty sphere, then projected on the signal subspace to avoid self-nulling.",
        "math_summary": "R_dl=R+gamma I, gamma=1/lambda with ||(I+lambda R)^-1 a||^2=eps; w=Es Es^H R_dl^-1 a/(a^H R_dl^-1 a); keep lambda_i >= alpha lambda_max.",
        "symbols": "R: forward-backward spatially smoothed covariance; L: subarray length; eps: steering error bound; alpha: eigen threshold.",
        "assumptions": "Delay-aligned channels, steering vector a = ones; mild velocity error.",
        "pros_cons": "Pros: no hand-tuned loading, resists self-cancellation. Cons: eigendecomposition per pixel is costly.",
        "complexity": "O(P * (M*L + L^3))",
        "failure_modes": "Target self-cancellation if sv_epsilon is too small or eig_thresh_frac drops a weak target eigenvalue into noise subspace; fails on coherent multipath without spatial smoothing.",
    },
)

PARAMS = [
    ParamSpec("subarray_frac", "float", 0.5, min=0.25, max=0.75, step=0.05, help="Subarray size L as fraction of channel count M"),
    ParamSpec("auto_loading_mode", "choice", "rcb_norm", choices=("rcb_norm", "trace_frac"), help="rcb_norm (uncertainty sphere epsilon) | trace_frac"),
    ParamSpec("sv_epsilon", "float", 0.5, min=0.0, max=5.0, step=0.05, help="Steering-vector norm error bound epsilon for RCB"),
    ParamSpec("eig_thresh_frac", "float", 0.05, min=0.001, max=0.5, step=0.005, log_scale=True, help="Eigenvalue cutoff alpha * lambda_max for signal subspace"),
]


def run(ds: MWIDataset, domain: ImagingDomain, subarray_frac: float = 0.5, auto_loading_mode: str = "rcb_norm",
        sv_epsilon: float = 0.5, eig_thresh_frac: float = 0.05, **_: Any) -> ReconstructionResult:
    if ds.time_signals is None or ds.time is None:
        raise ValueError("EIBMV-RCB needs time_signals and a time axis; load or convert time-domain data.")
    if not ds.has_phase:
        raise ValueError("EIBMV-RCB needs phase-preserving RF or analytic signals (not envelope).")
    if auto_loading_mode not in ("rcb_norm", "trace_frac"):
        raise ValueError("auto_loading_mode must be rcb_norm | trace_frac")
    sig, t = ds.time_signals, np.asarray(ds.time, float)
    tau, _, _ = compute_bistatic_delays(ds, domain)
    n_pix, m = tau.shape
    if m < 4:
        raise ValueError("EIBMV-RCB needs at least 4 channels.")
    L = int(np.clip(round(subarray_frac * m), 2, m))
    n_sub = m - L + 1
    dt = float(t[1] - t[0])
    offs = np.arange(-_WIN, _WIN + 1)
    ch = np.arange(m)[None, :, None]
    J = np.fliplr(np.eye(L))
    eps = float(np.clip(sv_epsilon, 1e-6, L - 1e-6))
    a0 = np.ones(L)
    out = np.zeros(n_pix)
    chunk = max(1, min(_CHUNK, int(100e6 / (16 * m * m))))
    row = np.arange(L)
    for s0 in range(0, n_pix, chunk):
        sl = slice(s0, min(s0 + chunk, n_pix))
        tc = tau[sl]
        idx = np.clip(np.rint((tc - t[0]) / dt).astype(np.int64)[:, :, None] + offs, 0, t.size - 1)
        X = sig[ch, idx].astype(np.complex128)
        X[~((tc >= t[0]) & (tc <= t[-1]))] = 0.0
        # Sum of all L x L subarray covariances: entry (i, i + k) is a run of n_sub values along diagonal k.
        full = X @ np.conj(np.swapaxes(X, 1, 2))
        R = np.empty((X.shape[0], L, L), dtype=np.complex128)
        for k in range(L):
            diag = np.cumsum(np.diagonal(full, offset=k, axis1=1, axis2=2), axis=1)
            run = diag[:, n_sub - 1 : n_sub - 1 + L - k].copy()
            run[:, 1:] -= diag[:, : L - k - 1]
            R[:, row[: L - k], row[k:]] = run
            R[:, row[k:], row[: L - k]] = np.conj(run)
        R /= n_sub * offs.size
        R = 0.5 * (R + J @ np.conj(R) @ J)
        tr = np.real(np.trace(R, axis1=1, axis2=2))
        ok = tr > 1e-24
        if not ok.any():
            continue
        lam, U = np.linalg.eigh(R[ok])
        lam = np.maximum(lam, 0.0)
        b = np.swapaxes(np.conj(U), 1, 2) @ a0.astype(np.complex128)  # U^H a0 [C, L]
        b2 = np.abs(b) ** 2
        if auto_loading_mode == "rcb_norm":
            lmax = lam.max(1, keepdims=True) + 1e-30
            lo, hi = np.full(lam.shape[0], -8.0), np.full(lam.shape[0], 8.0)  # log10(lambda * lmax)
            for _i in range(40):
                mid = 0.5 * (lo + hi)
                f = (b2 / (1.0 + 10.0 ** mid[:, None] / lmax * lam) ** 2).sum(1)
                big = f > eps  # norm too large -> need larger lambda
                lo = np.where(big, mid, lo)
                hi = np.where(big, hi, mid)
            gamma = lmax[:, 0] / 10.0 ** (0.5 * (lo + hi))
        else:
            gamma = sv_epsilon * tr[ok] / L
        gamma = np.maximum(gamma, 1e-12 * tr[ok])
        coef = b / (lam + gamma[:, None])  # U^H R_dl^-1 a0
        keep = lam >= eig_thresh_frac * lam.max(1, keepdims=True)
        den = np.real(np.sum(np.conj(b) * coef, axis=1))  # a^H R_dl^-1 a
        # w = Es Es^H R_dl^-1 a / den -> U^H w = keep * coef / den ; power = sum lam |U^H w|^2
        uw = keep * coef / np.maximum(den, 1e-30)[:, None]
        v = np.zeros(sl.stop - sl.start)
        v[ok] = np.sum(lam * np.abs(uw) ** 2, axis=1)
        out[sl] = v
    return make_result("eibmv_rcb_auto", SPEC.name, domain, ds, out,
                       {"subarray_frac": subarray_frac, "auto_loading_mode": auto_loading_mode,
                        "sv_epsilon": sv_epsilon, "eig_thresh_frac": eig_thresh_frac})
