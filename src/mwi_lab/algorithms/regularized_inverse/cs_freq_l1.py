"""Compressive-sensing random frequency subsampling + L1 (FISTA). Lane: freq_complex | Role: regularized_inverse | Output: qualitative_map.

Principle: min_x 0.5 || P_Omega A x - y_Omega ||^2 + lambda ||x||_1 via FISTA on a random frequency subset Omega.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from mwi_lab.algorithms._core.operators import build_linear_system
from mwi_lab.algorithms._core.results import make_result
from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain

KIND = "image"
SPEC = AlgorithmManifest(
    algorithm_id="cs_freq_subsample_l1", name="Compressive Sensing Random Frequency Subsampling + L1/NUFFT Reconstruction", original_number=None,
    category="Array & Sampling Design", implementation_status="implemented",
    requires_domain="frequency", input_lane="freq_complex", role="regularized_inverse",
    output_kind="qualitative_map", regularizer="l1", regularization_param="lambda_l1", psf_kind="none",
    principle="min_x 0.5 || P_Omega A x - y_Omega ||_2^2 + lambda ||x||_1 via FISTA",
    requires_complex_phase=True, compute_cost="medium",
    documentation={
        "physical_intuition": "Measuring only a random subset of frequencies turns aliasing into incoherent noise that L1 sparsity removes, so the sweep is acquired faster.",
        "math_summary": "x = argmin 0.5||P_Omega A x - y_Omega||^2 + lambda||x||_1, FISTA with complex soft threshold S_t(z)=z/|z| max(|z|-t,0).",
        "symbols": "Omega: random frequency subset; lambda_l1: penalty relative to ||A^H y||_inf.",
        "assumptions": "Sparse point-like scatterers; Born forward model per frequency.",
        "pros_cons": "Pros: far fewer frequency samples needed. Cons: fails on dense clutter at low subsample fractions.",
        "complexity": "O(I * M * F_sub * P) or O(I * P log P) with NUFFT",
        "failure_modes": "Degrades on dense non-sparse distributed clutter when subsample_frac < 0.2; uniform subsampling creates grating lobes.",
    },
)
PARAMS = [
    ParamSpec("subsample_frac", "float", 0.3, min=0.05, max=1.0, step=0.05, help="Fraction of frequency points retained."),
    ParamSpec("lambda_l1", "float", 0.05, min=1e-5, max=10.0, step=0.01, help="L1 penalty scaled relative to ||A^H y||_inf.", log_scale=True),
    ParamSpec("max_iters", "int", 50, min=10, max=500, step=1, help="Maximum FISTA iterations."),
    ParamSpec("seed", "int", 42, min=0, max=100000, step=1, help="RNG seed for frequency mask."),
]


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Random frequency mask, stacked per-frequency Born operators, complex FISTA."""
    p = {q.name: q.default for q in PARAMS} | params
    if ds.S is None:
        raise ValueError("ds.S is None; load frequency-domain S-parameters first.")
    F = ds.n_freq
    k = int(np.clip(round(float(p["subsample_frac"]) * F), 1, F))
    omega = np.sort(np.random.default_rng(int(p["seed"])).choice(F, size=k, replace=False))
    if ds.is_multistatic:
        parts = [build_linear_system(ds, domain, freq_index=int(i), n_freqs=1) for i in omega]
        A = np.vstack([a for a, _ in parts])
        y = np.concatenate([d for _, d in parts])
    else:
        if ds.frequencies is None or ds.antenna_positions is None:
            raise ValueError("cs_freq_subsample_l1 requires frequencies and antenna_positions.")
        ch_S = ds.get_channel_S()
        assert ch_S is not None
        vel = float(ds.propagation_velocity)
        pts = domain.points
        pos = ds.antenna_positions
        R = np.linalg.norm(pos[:, None, :] - pts[None, :, :], axis=-1)  # [M, P]
        blocks_a, blocks_y = [], []
        for fi in omega:
            k_w = 2.0 * np.pi * float(ds.frequencies[int(fi)]) / vel
            blocks_a.append(np.exp(-1j * 2.0 * k_w * R))
            blocks_y.append(ch_S[:, int(fi)].astype(np.complex128))
        A = np.vstack(blocks_a)
        y = np.concatenate(blocks_y)
    Ah = A.conj().T
    v = np.ones(A.shape[1], dtype=complex)
    for _ in range(15):
        v = Ah @ (A @ v)
        v /= max(np.linalg.norm(v), 1e-30)
    step = 1.0 / (float(np.linalg.norm(A @ v) ** 2) + 1e-12)
    thr = step * float(p["lambda_l1"]) * float(np.max(np.abs(Ah @ y)))
    x = np.zeros(A.shape[1], dtype=complex)
    z, t = x.copy(), 1.0
    for _ in range(int(p["max_iters"])):
        w = z - step * (Ah @ (A @ z - y))
        xn = w * np.maximum(1.0 - thr / np.maximum(np.abs(w), 1e-18), 0.0)
        tn = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        z, x, t = xn + ((t - 1.0) / tn) * (xn - x), xn, tn
    return make_result(SPEC.algorithm_id, SPEC.name, domain, ds, np.abs(x), {k_: p[k_] for k_ in ("subsample_frac", "lambda_l1", "max_iters", "seed")}, complex_image=x)
