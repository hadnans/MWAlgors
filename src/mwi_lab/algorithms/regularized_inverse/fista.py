"""FISTA (Fast L1 Sparse Recovery).

Lane: Multistatic matrix K(f) | Role: Regularized inverse | Output: Quantitative contrast chi / permittivity

Principle: min 0.5 ||A chi - d||_2^2 + lambda ||chi||_1

Nesterov-accelerated ISTA achieving O(1/k^2) convergence for sparse recovery.

Assumptions: Spatially sparse targets + Born forward operator.
Failure modes: Non-sparse extended phantoms.

How to edit: change the math in the kernel / ``run()`` below; add or change a knob in ``PARAMS``
(the GUI form updates itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.algorithms._core.regularization import LAMBDA_RULES, choose_lambda
from mwi_lab.algorithms._core.results import finalize_chi_result
from mwi_lab.algorithms._core.operators import build_linear_system

KIND = "image"

#: Parameters this file fixes (they select this variant of the shared kernel).
FIXED = {'use_nesterov': True}

SPEC = AlgorithmManifest(
    algorithm_id="fista",
    name="FISTA (Fast L1 Sparse Recovery)",
    original_number=None,
    category="Inverse Scattering",
    implementation_status="implemented",
    requires_domain="multistatic",
    input_lane="multistatic_K",
    role="regularized_inverse",
    output_kind="quantitative_contrast",
    regularizer="l1",
    regularization_param="reg_lambda",
    psf_kind="effective",
    principle="min 0.5 ||A chi - d||_2^2 + lambda ||chi||_1",
    requires_complex_phase=True,
    requires_multistatic=True,
    requires_forward_model=True,
    compute_cost="medium",
    documentation={
        "physical_intuition": "Nesterov-accelerated ISTA achieving O(1/k^2) convergence for sparse recovery.",
        "math_summary": "min 0.5 ||A chi - d||_2^2 + lambda ||chi||_1",
        "symbols": "reg_lambda: sparsity penalty fraction",
        "assumptions": "Spatially sparse targets + Born forward operator.",
        "pros_cons": "Pros: much faster than ISTA, crisp localization. Cons: underestimates contrast magnitude.",
        "complexity": "O(K * M^2 * N_cells)",
        "failure_modes": "Non-sparse extended phantoms.",
    },
)

PARAMS = [
    ParamSpec("reg_lambda", "float", 0.05, min=1e-09, max=1000.0, step=0.001, help="Regularization weight lambda (relative to the operator scale). Larger = smoother / more stable, lower resolution.", log_scale=True),
    ParamSpec("n_iter", "int", 80, min=1, max=500, step=1, help="Iterations. For MLEM/early-stopping methods this IS the regularizer (Qwen: ~6 optimal for itDAS)."),
    ParamSpec("freq_index", "int", 0, min=-4096, max=4096, step=1, help="Frequency sample used (negative counts from the end: -1 = last)."),
    ParamSpec("n_freqs", "int", 8, min=1, max=256, step=1, help="Frequencies stacked into one linear system (1 = single frequency; >1 = evenly spread over the band)."),
    ParamSpec("lambda_rule", "choice", "manual", choices=LAMBDA_RULES, label="Auto lambda", help="manual = use reg_lambda; l_curve / gcv / discrepancy."),
    ParamSpec("noise_level", "optional_float", None, min=0.0, max=1.0, help="Relative noise ||n||/||d|| for discrepancy principle."),
]


def run_fista_l1(
    ds: MWIDataset,
    domain: ImagingDomain,
    reg_lambda: float = 0.05,
    n_iter: int = 80,
    use_nesterov: bool = True,
    freq_index: int = 0,
    n_freqs: int = 8,
    lambda_rule: str = "manual",
    noise_level: float | None = None,
) -> ReconstructionResult:
    """Sparse Recovery via ISTA / FISTA (L1 regularization)."""
    A, d = build_linear_system(ds, domain, freq_index=freq_index, n_freqs=n_freqs)
    if lambda_rule != "manual":
        reg_lambda = choose_lambda(A, d, rule=lambda_rule, noise_level=noise_level).lam_rel
    # Lipschitz constant L = ||A||_2^2 via power iteration
    v = np.ones(A.shape[1], dtype=np.complex128)
    v /= np.linalg.norm(v)
    for _ in range(15):
        v = A.conj().T @ (A @ v)
        norm_v = np.linalg.norm(v)
        if norm_v > 0:
            v /= norm_v
    L = float(np.linalg.norm(A @ v) ** 2) + 1e-12
    step = 1.0 / L
    lam_eff = reg_lambda * float(np.max(np.abs(A.conj().T @ d)))

    x = np.zeros(A.shape[1], dtype=np.complex128)
    y = x.copy()
    t_k = 1.0
    hist: list[float] = []

    for _ in range(n_iter):
        grad = A.conj().T @ (A @ y - d)
        z = y - step * grad
        mag = np.abs(z)
        shrink = np.maximum(1.0 - (step * lam_eff) / np.maximum(mag, 1e-18), 0.0)
        x_next = z * shrink
        if use_nesterov:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_k ** 2))
            y = x_next + ((t_k - 1.0) / t_next) * (x_next - x)
            t_k = t_next
        else:
            y = x_next
        x = x_next
        hist.append(float(np.linalg.norm(A @ x - d)))

    algo_id = "fista" if use_nesterov else "ista"
    algo_name = "FISTA (L1 Sparse Recovery)" if use_nesterov else "ISTA (L1 Sparse Recovery)"
    return finalize_chi_result(
        algo_id,
        algo_name,
        x,
        ds,
        domain,
        {"reg_lambda": reg_lambda, "n_iter": n_iter, "freq_index": freq_index, "n_freqs": n_freqs, "n_freqs": n_freqs},
        history=hist,
    )


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    return run_fista_l1(ds, domain, **{**params, **FIXED})
