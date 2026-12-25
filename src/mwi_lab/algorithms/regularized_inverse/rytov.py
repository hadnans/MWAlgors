"""#6 Rytov Approximation.

Lane: Multistatic matrix K(f) | Role: Regularized inverse | Output: Quantitative contrast chi / permittivity

Principle: phi_scat = ln(E_tot / E_inc), A chi = phi_scat * E_inc

Linearizes the complex log-phase scattered field for large smooth bodies.

Assumptions: Smooth permittivity gradient per wavelength; multistatic forward model.
Failure modes: Branch-cut phase wraps or sharp high-contrast boundaries.

How to edit: change the math in the kernel / ``run()`` below; add or change a knob in ``PARAMS``
(the GUI form updates itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import hankel2

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.algorithms._core.results import finalize_chi_result
from mwi_lab.algorithms._core.operators import extract_data_and_operator, match_data_scale, measured_mask, tikhonov_solve

KIND = "image"

SPEC = AlgorithmManifest(
    algorithm_id="rytov",
    name="Rytov Approximation",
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
    principle="phi_scat = ln(E_tot / E_inc), A chi = phi_scat * E_inc",
    requires_complex_phase=True,
    requires_multistatic=True,
    requires_forward_model=True,
    compute_cost="high",
    documentation={
        "physical_intuition": "Linearizes the complex log-phase scattered field for large smooth bodies.",
        "math_summary": "phi_scat = ln(E_tot / E_inc), A chi = phi_scat * E_inc",
        "symbols": "phi_scat: Rytov complex phase perturbation",
        "assumptions": "Smooth permittivity gradient per wavelength; multistatic forward model.",
        "pros_cons": "Pros: handles larger accumulated phase than Born. Cons: phase wrapping at deep nulls.",
        "complexity": "O(N_cells^3)",
        "failure_modes": "Branch-cut phase wraps or sharp high-contrast boundaries.",
    },
)

PARAMS = [
    ParamSpec("reg_lambda", "float", 0.1, min=1e-09, max=1000.0, step=0.001, help="Regularization weight lambda (relative to the operator scale). Larger = smoother / more stable, lower resolution.", log_scale=True),
    ParamSpec("freq_index", "int", 0, min=-4096, max=4096, step=1, help="Frequency sample used (negative counts from the end: -1 = last)."),
]


def run_rytov(
    ds: MWIDataset,
    domain: ImagingDomain,
    reg_lambda: float = 0.1,
    freq_index: int = 0,
) -> ReconstructionResult:
    """Algorithm #6b: Rytov Approximation (log-phase scattered transformation + Tikhonov)."""
    op, F_scat, _ = extract_data_and_operator(ds, domain, freq_index=freq_index)
    F_scat, scale_note = match_data_scale(ds, op, F_scat)
    # Incident field on sensor surface S: E_inc_S[rx, tx]
    diff_s = op.pts_s[:, None, :] - op.pts_s[None, :, :]
    dist_s = np.maximum(np.linalg.norm(diff_s, axis=-1), 1e-4)
    from scipy.special import hankel2
    E_inc_S = (-1j / 4.0) * hankel2(0, op.k_b * dist_s)
    # Rytov data transformation: phi_scat * E_inc_S = log(E_tot_S / E_inc_S) * E_inc_S
    # Normalise by the strongest off-diagonal scattered/incident ratio so an arbitrary
    # constant gain or phase shift cancels when no absolute reference is available.
    diag_mask = np.eye(F_scat.shape[0], F_scat.shape[1], dtype=bool)
    denom_inc = np.where(np.abs(E_inc_S) > 1e-12, E_inc_S, 1e-12)
    off_ratio = np.where(diag_mask, 0.0 + 0.0j, F_scat / denom_inc)
    peak_idx = int(np.argmax(np.abs(off_ratio)))
    c_peak = complex(off_ratio.ravel()[peak_idx])
    if abs(c_peak) > 1e-12:
        norm_factor = c_peak / 0.1
        F_norm = F_scat / norm_factor
    else:
        norm_factor = 1.0 + 0.0j
        F_norm = F_scat
    ratio = 1.0 + F_norm / denom_inc
    phi_scat = np.log(np.maximum(np.abs(ratio), 1e-12)) + 1j * np.angle(ratio)
    F_rytov = phi_scat * E_inc_S
    F_rytov = np.where(diag_mask, F_norm, F_rytov)
    d_rytov = F_rytov.T.ravel()

    rows = measured_mask(ds).T.ravel()
    chi = tikhonov_solve(op.born_linear_matrix()[rows], d_rytov[rows], reg_lambda) * norm_factor
    res = finalize_chi_result(
        "rytov",
        "Rytov Approximation",
        chi,
        ds,
        domain,
        {"reg_lambda": reg_lambda, "freq_index": freq_index},
    )

    if scale_note:
        res.warnings.append(scale_note)
    return res


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    return run_rytov(ds, domain, **params)
