"""#8 Multiplicative Regularized Gauss-Newton (MR-GNI).

Lane: Multistatic matrix K(f) | Role: Nonlinear inverse (quantitative) | Output: Quantitative contrast chi / permittivity

Principle: (J^H J + lam_n L^H L) d_chi = -J^H r - lam_n L^H L chi

Gauss-Newton inversion minimizing F_data(chi) * F_reg(chi) so regularization self-tunes with
misfit.

Assumptions: Differentiable 2D TM MoM forward solver + multistatic calibrated S.
Failure modes: High-contrast cycle skipping without frequency hopping.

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
from mwi_lab.algorithms._core.results import finalize_chi_result, run_on_solver_grid
from mwi_lab.algorithms._core.operators import (
    difference_operators,
    extract_data_and_operator,
    match_data_scale,
    measured_mask,
    require_2d,
    solve_data_plus_sparse,
    tikhonov_solve,
    weighted_smoothing,
)

KIND = "image"

SPEC = AlgorithmManifest(
    algorithm_id="mr_gni",
    name="Multiplicative Regularized Gauss-Newton (MR-GNI)",
    original_number=8,
    category="Inverse Scattering",
    implementation_status="implemented",
    requires_domain="multistatic",
    input_lane="multistatic_K",
    role="nonlinear_inverse",
    output_kind="quantitative_contrast",
    regularizer="multiplicative",
    regularization_param=None,
    psf_kind="none",
    principle="(J^H J + lam_n L^H L) d_chi = -J^H r - lam_n L^H L chi",
    requires_complex_phase=True,
    requires_multistatic=True,
    requires_forward_model=True,
    compute_cost="very_high",
    documentation={
        "physical_intuition": "Gauss-Newton inversion minimizing F_data(chi) * F_reg(chi) so regularization self-tunes with misfit.",
        "math_summary": "(J^H J + lam_n L^H L) d_chi = -J^H r - lam_n L^H L chi",
        "symbols": "J: adjoint-computed Jacobian, lam_n: adaptive multiplicative weight",
        "assumptions": "Differentiable 2D TM MoM forward solver + multistatic calibrated S.",
        "pros_cons": "Pros: edge-preserving, fast Newton convergence, no manual lambda tuning. Cons: heavy per step.",
        "complexity": "O(K * (N_cells^3 + M^2 N_cells^2))",
        "failure_modes": "High-contrast cycle skipping without frequency hopping.",
    },
)

PARAMS = [
    ParamSpec("n_iter", "int", 4, min=1, max=500, step=1, help="Iterations per frequency stage."),
    ParamSpec("freq_index", "int", -1, min=-4096, max=4096, step=1, help="Frequency sample used when n_freqs_hop=1 (negative counts from the end: -1 = last)."),
    ParamSpec("n_freqs_hop", "int", 3, min=1, max=16, step=1, help="Frequency-hopping stages from lowest to highest frequency (1 = single frequency)."),
]


def run_mr_gni(
    ds: MWIDataset,
    domain: ImagingDomain,
    n_iter: int = 4,
    freq_index: int = -1,
    n_freqs_hop: int = 3,
    task_context: Any = None,
) -> ReconstructionResult:
    """Algorithm #8: Multiplicative Regularized Gauss-Newton Inversion (MR-GNI) with optional frequency hopping."""
    from mwi_lab.algorithms._core.operators import select_frequency_indices
    from mwi_lab.algorithms._core.operators import unexplained_share, warn_if_unexplained
    require_2d(domain, SPEC.name)
    hop_indices = select_frequency_indices(ds, freq_index=freq_index, n_freqs=int(n_freqs_hop))
    scale_note: str | None = None
    ny, nx = domain.grid_shape[:2]
    n_cells = ny * nx

    Dx, Dy = difference_operators(ny, nx)
    I_mat = np.eye(n_cells, dtype=np.complex128)
    eye_n = sparse.eye(n_cells)
    hist: list[float] = []
    chi: np.ndarray | None = None

    for stage_idx, fi in enumerate(hop_indices):
        if task_context is not None:
            task_context.check_cancelled()
        op, F_mat, _ = extract_data_and_operator(ds, domain, freq_index=fi)
        F_mat, note = match_data_scale(ds, op, F_mat)
        scale_note = scale_note or note
        rows = measured_mask(ds).T.ravel()
        d_vec = F_mat.T.ravel()[rows]
        norm_d = float(np.sum(np.abs(d_vec) ** 2)) + 1e-18

        if stage_idx == 0 or chi is None:
            chi = tikhonov_solve(op.born_linear_matrix()[rows], d_vec, 0.05)

        def simulate(c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
            # G_D is symmetric, so one factorisation of I - G_D diag(chi) gives the total field
            # and, through its transpose, the total Green's function to the sensors.
            both = np.linalg.solve(I_mat - op.G_D * c[None, :], np.hstack([op.E_inc, op.G_S.T]))
            E_tot, G_S_tot = both[:, : op.n_sensors], both[:, op.n_sensors :].T
            r = (op.G_S @ (c[:, None] * E_tot) - F_mat).T.ravel()[rows]
            return E_tot, G_S_tot, r, float(np.sum(np.abs(r) ** 2)) / norm_d

        def gradient_sq(c: np.ndarray) -> np.ndarray:
            return np.abs(Dx @ c) ** 2 + np.abs(Dy @ c) ** 2

        def physical(c: np.ndarray) -> np.ndarray:
            return np.maximum(c.real, -0.9) + 1j * np.minimum(c.imag, 0.0)

        chi = physical(chi)
        E_tot, G_S_tot, r_vec, f_data = simulate(chi)
        M = op.n_sensors
        for _ in range(max(1, n_iter)):
            if task_context is not None:
                task_context.check_cancelled()
            hist.append(f_data)
            J = np.empty((M * M, n_cells), dtype=np.complex128)
            for j in range(M):
                J[j * M : (j + 1) * M, :] = G_S_tot * E_tot[:, j][None, :]
            J = J[rows]

            # Weighted-L2 factor F_reg = mean((|grad chi|^2 + d2) / (|grad chi_n|^2 + d2)), equal to 1 at chi_n.
            g_sq = gradient_sq(chi)
            delta_sq = max(f_data * float(np.mean(g_sq)), 1e-12)
            L_reg = weighted_smoothing(Dx, Dy, 1.0 / (g_sq + delta_sq))
            lam = f_data * norm_d / n_cells
            damping = 1e-3 * float(np.sum(np.abs(J) ** 2)) / n_cells
            rhs = -(J.conj().T @ r_vec) - lam * (L_reg @ chi)
            d_chi = solve_data_plus_sparse(J, lam * L_reg + damping * eye_n, rhs)

            # Accept a step only if the multiplicative cost F_data * F_reg goes down.
            step = 1.0
            while step > 0.02:
                trial = physical(chi + step * d_chi)
                state = simulate(trial)
                if state[3] * float(np.mean((gradient_sq(trial) + delta_sq) / (g_sq + delta_sq))) < f_data:
                    break
                step *= 0.5
            else:
                break  # no descent left at this frequency
            chi = trial
            E_tot, G_S_tot, r_vec, f_data = state
        hist.append(f_data)

    assert chi is not None
    res = finalize_chi_result(
        "mr_gni",
        "Multiplicative Regularized Gauss-Newton (MR-GNI)",
        chi,
        ds,
        domain,
        {"n_iter": n_iter, "freq_index": freq_index, "n_freqs_hop": len(hop_indices)},
        history=hist,
    )

    if scale_note:
        res.warnings.append(scale_note)
    warn_if_unexplained(res, SPEC.name, unexplained_share(ds, domain, chi, hop_indices))
    return res


def run(ds: MWIDataset, domain: ImagingDomain, task_context: Any = None, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    if task_context is not None:
        params["task_context"] = task_context
    return run_on_solver_grid(run_mr_gni, ds, domain, params)
