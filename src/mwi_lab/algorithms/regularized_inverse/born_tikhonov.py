"""#6 Born Approximation + Tikhonov.

Lane: Multistatic matrix K(f) | Role: Regularized inverse | Output: Quantitative contrast chi / permittivity

Principle: (A^H A + lambda I) chi = A^H d

Linearized weak-scatterer inversion with L2 Tikhonov damping.

Assumptions: Weak scatterer (|chi| * k * a <= 1).
Failure modes: Strong multiple scattering violates Born linearity.

How to edit: change the math in the kernel / ``run()`` below; add or change a knob in ``PARAMS``
(the GUI form updates itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.algorithms._core.results import finalize_chi_result
from mwi_lab.algorithms._core.operators import build_linear_system
from mwi_lab.algorithms._core.regularization import LAMBDA_RULES, choose_lambda

KIND = "image"

SPEC = AlgorithmManifest(
    algorithm_id="born_tikhonov",
    name="Born Approximation + Tikhonov",
    original_number=6,
    category="Inverse Scattering",
    implementation_status="implemented",
    requires_domain="multistatic",
    input_lane="multistatic_K",
    role="regularized_inverse",
    output_kind="quantitative_contrast",
    regularizer="tikhonov",
    regularization_param="reg_lambda",
    psf_kind="resolution_kernel",
    principle="(A^H A + lambda I) chi = A^H d",
    requires_complex_phase=True,
    requires_multistatic=True,
    requires_forward_model=True,
    compute_cost="high",
    documentation={
        "physical_intuition": "Linearized weak-scatterer inversion with L2 Tikhonov damping.",
        "math_summary": "(A^H A + lambda I) chi = A^H d",
        "symbols": "lambda: Tikhonov regularization parameter",
        "assumptions": "Weak scatterer (|chi| * k * a <= 1).",
        "pros_cons": "Pros: closed-form regularized permittivity estimate. Cons: underestimates high-contrast targets.",
        "complexity": "O(N_cells^3)",
        "failure_modes": "Strong multiple scattering violates Born linearity.",
    },
)

PARAMS = [
    ParamSpec("reg_lambda", "float", 0.01, min=1e-09, max=1000.0, step=0.001, help="Regularization weight lambda (relative to the operator scale). Larger = smoother / more stable, lower resolution.", log_scale=True),
    ParamSpec("freq_index", "int", 0, min=-4096, max=4096, step=1, help="Frequency sample used (negative counts from the end: -1 = last)."),
    ParamSpec("n_freqs", "int", 1, min=1, max=256, step=1, help="Frequencies stacked into one linear system (1 = single frequency; >1 = evenly spread over the band)."),
    ParamSpec("lambda_rule", "choice", "manual", choices=LAMBDA_RULES, label="Auto lambda", help="manual = use reg_lambda; l_curve = L-curve corner; gcv = generalized cross-validation; discrepancy = Morozov (needs noise_level)."),
    ParamSpec("noise_level", "optional_float", None, min=0.0, max=1.0, help="Relative noise ||n||/||d|| for the discrepancy principle (e.g. 0.05 for 26 dB SNR)."),
]


def run_born_tikhonov(
    ds: MWIDataset,
    domain: ImagingDomain,
    reg_lambda: float = 1e-2,
    freq_index: int = 0,
    n_freqs: int = 1,
    lambda_rule: str = "manual",
    noise_level: float | None = None,
) -> ReconstructionResult:
    """Algorithm #6a: Born Approximation with Tikhonov Regularization (A^H A + lam I)^(-1) A^H d.

    ``lambda_rule`` != "manual" picks lambda from the data (L-curve / GCV / discrepancy) and
    overrides ``reg_lambda``; the chosen value is recorded in the result config.
    """
    A, d = build_linear_system(ds, domain, freq_index=freq_index, n_freqs=n_freqs)
    chosen = None
    if lambda_rule != "manual":
        chosen = choose_lambda(A, d, rule=lambda_rule, noise_level=noise_level)
        reg_lambda = chosen.lam_rel
    AHA = A.conj().T @ A
    scale = float(np.trace(AHA).real / max(1, AHA.shape[0]))
    lam = reg_lambda * scale
    rhs = A.conj().T @ d
    chi = np.linalg.solve(AHA + lam * np.eye(AHA.shape[0], dtype=np.complex128), rhs)
    config: dict[str, Any] = {"reg_lambda": reg_lambda, "freq_index": freq_index, "n_freqs": n_freqs, "lambda_rule": lambda_rule}
    if chosen is not None:
        config["lambda_selection"] = chosen.as_dict()
    return finalize_chi_result("born_tikhonov", "Born Approximation + Tikhonov", chi, ds, domain, config)


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    return run_born_tikhonov(ds, domain, **params)
