"""Sparse Bayesian Learning (SBL / Block-SBL). Lane: multistatic_K | Role: regularized_inverse | Output: uncertainty_map.

Principle: ARD Gaussian prior with EM hyperparameter updates (Woodbury form, N x N inverse per iteration).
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
    algorithm_id="sbl_bayesian_inversion", name="Sparse Bayesian Learning (SBL / Block-SBL)", original_number=None,
    category="Uncertainty Quantification", implementation_status="implemented",
    requires_domain="multistatic", input_lane="multistatic_K", role="regularized_inverse",
    output_kind="uncertainty_map", regularizer="l1", regularization_param="noise_var_init", psf_kind="none",
    principle="Automatic Relevance Determination (ARD) Gaussian prior with EM hyperparameter updates",
    requires_complex_phase=True, requires_multistatic=True, requires_forward_model=True, compute_cost="medium",
    documentation={
        "physical_intuition": "Each pixel gets its own prior variance that EM drives to zero unless the data need it, giving sparse images plus a posterior variance map.",
        "math_summary": "p(x|g)=N(0,diag g); S=s2 I + A diag(g) A^H; mu=diag(g) A^H S^-1 y; g_i <- |mu_i|^2 + Sigma_ii.",
        "symbols": "g: per-pixel prior variances; s2: noise variance; mu, Sigma: posterior mean and covariance.",
        "assumptions": "Spatially sparse scatterers under a Born forward model with Gaussian noise.",
        "pros_cons": "Pros: no sparsity weight to tune, gives posterior variance. Cons: over-prunes extended organs; N x N solve per iteration.",
        "complexity": "O(I * N^2 P) via Woodbury identity when N << P",
        "failure_modes": "Dense inversion scales poorly without Woodbury pruning; pixel-basis SBL over-prunes extended continuous organs.",
    },
)
PARAMS = [
    ParamSpec("max_iter", "int", 50, min=5, max=300, step=1, help="EM / Woodbury iterations."),
    ParamSpec("noise_var_init", "float", 1e-3, min=1e-8, max=1.0, step=1e-4, help="Initial noise variance (relative to mean |y|^2).", log_scale=True),
    ParamSpec("learn_noise_var", "bool", True, help="Jointly estimate measurement noise variance."),
    ParamSpec("basis", "choice", "pixel", choices=("pixel", "wavelet_block"), help="pixel | wavelet_block (2x2 pixel blocks share one variance, for non-sparse tissues)."),
    ParamSpec("freq_index", "int", 0, min=-4096, max=4096, step=1, help="Frequency sample used (negative counts from the end)."),
    ParamSpec("n_freqs", "int", 1, min=1, max=256, step=1, help="Frequencies stacked into one linear system."),
]


def _block_ids(domain: ImagingDomain, P: int) -> np.ndarray:
    gs = tuple(domain.grid_shape)
    if len(gs) < 2 or int(np.prod(gs)) != P:
        return np.arange(P) // 4
    idx = np.arange(P).reshape(gs)
    ij = np.indices(gs[:2])
    bid = (ij[0] // 2) * ((gs[1] + 1) // 2) + (ij[1] // 2)
    return np.broadcast_to(bid.reshape(gs[:2] + (1,) * (len(gs) - 2)), gs).reshape(-1) + 0 * idx.reshape(-1)


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Block/pixel SBL via EM; intensity = |posterior mean|, posterior std in metadata."""
    p = {q.name: q.default for q in PARAMS} | params
    A, y = build_linear_system(ds, domain, freq_index=p["freq_index"], n_freqs=p["n_freqs"])
    N, P = A.shape
    s2 = float(p["noise_var_init"]) * float(np.mean(np.abs(y) ** 2) + 1e-30)
    g = np.full(P, float(np.linalg.norm(A.conj().T @ y) ** 2 / max(P, 1)) / max(float(np.sum(np.abs(A) ** 2)), 1e-30) * P + 1e-12)
    blocks = _block_ids(domain, P) if p["basis"] == "wavelet_block" else None
    eye = np.eye(N)
    for _ in range(int(p["max_iter"])):
        Sy = s2 * eye + (A * g) @ A.conj().T
        SiA = np.linalg.solve(Sy, A)
        mu = g * (A.conj().T @ np.linalg.solve(Sy, y))
        sig = np.maximum(g - g ** 2 * np.sum(A.conj() * SiA, axis=0).real, 0.0)
        g_new = np.abs(mu) ** 2 + sig
        if blocks is not None:
            g_new = (np.bincount(blocks, g_new) / np.bincount(blocks))[blocks]
        if p["learn_noise_var"]:
            dof = max(N - float(np.sum(1.0 - sig / np.maximum(g, 1e-30))), 1.0)
            s2 = max(float(np.linalg.norm(y - A @ mu) ** 2) / dof, 1e-30)
        g = np.maximum(g_new, 1e-30)
    res = make_result(SPEC.algorithm_id, SPEC.name, domain, ds, np.abs(mu), {k: p[k] for k in ("max_iter", "basis", "freq_index", "n_freqs")}, complex_image=mu)
    res.metadata = {**(getattr(res, "metadata", None) or {}), "posterior_std": np.sqrt(sig), "noise_var": s2, "gamma": g}
    return res
