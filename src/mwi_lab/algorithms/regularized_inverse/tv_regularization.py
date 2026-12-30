"""Total Variation (TV) Regularization.

Lane: Multistatic matrix K(f) | Role: Regularized inverse | Output: Quantitative contrast chi / permittivity

Principle: min ||A chi - d||_2^2 + lambda sum sqrt(|Dx chi|^2 + |Dy chi|^2 + eps^2)

Edge-preserving IRLS Total Variation regularization favoring piecewise-constant targets.

Assumptions: Piecewise-constant dielectric inclusions.
Failure modes: Over-smoothing smooth gradients.

How to edit: change the math in the kernel / ``run()`` below; add or change a knob in ``PARAMS``
(the GUI form updates itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import sparse

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.algorithms._core.regularization import LAMBDA_RULES, choose_lambda
from mwi_lab.algorithms._core.results import finalize_chi_result
from mwi_lab.algorithms._core.operators import (
    build_linear_system,
    require_2d,
    difference_operators,
    solve_data_plus_sparse,
    tikhonov_solve,
    weighted_smoothing,
)

KIND = "image"

SPEC = AlgorithmManifest(
    algorithm_id="tv_regularization",
    name="Total Variation (TV) Regularization",
    original_number=None,
    category="Inverse Scattering",
    implementation_status="implemented",
    requires_domain="multistatic",
    input_lane="multistatic_K",
    role="regularized_inverse",
    output_kind="quantitative_contrast",
    regularizer="tv",
    regularization_param="reg_lambda",
    psf_kind="effective",
    principle="min ||A chi - d||_2^2 + lambda sum sqrt(|Dx chi|^2 + |Dy chi|^2 + eps^2)",
    requires_complex_phase=True,
    requires_multistatic=True,
    requires_forward_model=True,
    compute_cost="high",
    documentation={
        "physical_intuition": "Edge-preserving IRLS Total Variation regularization favoring piecewise-constant targets.",
        "math_summary": "min ||A chi - d||_2^2 + lambda sum sqrt(|Dx chi|^2 + |Dy chi|^2 + eps^2)",
        "symbols": "reg_lambda: TV weight",
        "assumptions": "Piecewise-constant dielectric inclusions.",
        "pros_cons": "Pros: preserves sharp boundaries without ringing. Cons: staircasing if over-regularized.",
        "complexity": "O(K * N_cells^3)",
        "failure_modes": "Over-smoothing smooth gradients.",
    },
)

PARAMS = [
    ParamSpec("reg_lambda", "float", 0.1, min=1e-09, max=1000.0, step=0.001, help="Regularization weight lambda (relative to the operator scale). Larger = smoother / more stable, lower resolution.", log_scale=True),
    ParamSpec("n_iter", "int", 12, min=1, max=500, step=1, help="Iterations. For MLEM/early-stopping methods this IS the regularizer (Qwen: ~6 optimal for itDAS)."),
    ParamSpec("freq_index", "int", 0, min=-4096, max=4096, step=1, help="Frequency sample used (negative counts from the end: -1 = last)."),
    ParamSpec("n_freqs", "int", 3, min=1, max=256, step=1, help="Frequencies stacked into one linear system (1 = single frequency; >1 = evenly spread over the band)."),
    ParamSpec("lambda_rule", "choice", "manual", choices=LAMBDA_RULES, label="Auto lambda", help="manual = use reg_lambda; l_curve / gcv / discrepancy."),
    ParamSpec("noise_level", "optional_float", None, min=0.0, max=1.0, help="Relative noise ||n||/||d|| for discrepancy principle."),
]


def run_tv_regularization(
    ds: MWIDataset,
    domain: ImagingDomain,
    reg_lambda: float = 0.1,
    n_iter: int = 12,
    freq_index: int = 0,
    n_freqs: int = 3,
    lambda_rule: str = "manual",
    noise_level: float | None = None,
) -> ReconstructionResult:
    """2D Total Variation (TV) Regularization via Iteratively Reweighted Least Squares (IRLS)."""
    require_2d(domain, SPEC.name)
    A, d = build_linear_system(ds, domain, freq_index=freq_index, n_freqs=n_freqs)
    if lambda_rule != "manual":
        reg_lambda = choose_lambda(A, d, rule=lambda_rule, noise_level=noise_level).lam_rel
    ny, nx = domain.grid_shape[:2]
    n_cells = ny * nx

    Dx_f, Dy_f = difference_operators(ny, nx)
    def _backward(n: int) -> sparse.csr_matrix:
        main = np.ones(n)
        main[0] = 0.0
        return sparse.diags([-np.ones(n - 1), main], [-1, 0], format="csr")
    Dx_b = sparse.kron(sparse.eye(ny), _backward(nx), "csr")
    Dy_b = sparse.kron(_backward(ny), sparse.eye(nx), "csr")
    ATd = A.conj().T @ d
    scale = float(np.sum(np.abs(A) ** 2)) / max(1, n_cells)
    lam = reg_lambda * scale
    chi = tikhonov_solve(A, d, reg_lambda)
    eps = 1e-3
    hist: list[float] = []

    eye_n = sparse.eye(n_cells)
    for _ in range(n_iter):
        g_mag = np.sqrt(
            0.5
            * (
                np.abs(Dx_f @ chi) ** 2
                + np.abs(Dy_f @ chi) ** 2
                + np.abs(Dx_b @ chi) ** 2
                + np.abs(Dy_b @ chi) ** 2
            )
        )
        g_ref = max(float(np.max(g_mag)), 1e-12)
        eps_eff = max(eps * g_ref, 1e-12)
        w = g_ref / np.sqrt(g_mag ** 2 + eps_eff ** 2)
        R_tv = 0.5 * (weighted_smoothing(Dx_f, Dy_f, w) + weighted_smoothing(Dx_b, Dy_b, w))
        chi = solve_data_plus_sparse(A, lam * R_tv + 1e-4 * scale * eye_n, ATd)
        hist.append(float(np.linalg.norm(A @ chi - d)))

    return finalize_chi_result(
        "tv_regularization",
        "Total Variation (TV) Regularization",
        chi,
        ds,
        domain,
        {"reg_lambda": reg_lambda, "n_iter": n_iter, "freq_index": freq_index, "n_freqs": n_freqs},
        history=hist,
    )


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    return run_tv_regularization(ds, domain, **params)
