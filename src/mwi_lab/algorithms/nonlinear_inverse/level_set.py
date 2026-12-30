"""#9 Level Set Shape Reconstruction.

Lane: Multistatic matrix K(f) | Role: Nonlinear inverse (quantitative) | Output: Quantitative contrast chi / permittivity

Principle: v_n prop -Re((chi_in - chi_out) * E * conj(E_adj))

Evolves zero-level-set boundary phi(r)=0 separating known piecewise contrasts chi_in and
chi_out.

Assumptions: Known piecewise-homogeneous contrast values + forward/adjoint solver.
Failure modes: Wrong chi_in prior or poor initial contour.

How to edit: change the math in the kernel / ``run()`` below; add or change a knob in ``PARAMS``
(the GUI form updates itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.ndimage import distance_transform_edt

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.algorithms._core.results import finalize_chi_result, run_on_solver_grid
from mwi_lab.algorithms._core.operators import extract_data_and_operator, match_data_scale, measured_mask, require_2d

KIND = "image"

SPEC = AlgorithmManifest(
    algorithm_id="level_set",
    name="Level Set Shape Reconstruction",
    original_number=9,
    category="Inverse Scattering",
    implementation_status="implemented",
    requires_domain="multistatic",
    input_lane="multistatic_K",
    role="nonlinear_inverse",
    output_kind="quantitative_contrast",
    regularizer="shape_prior",
    regularization_param=None,
    psf_kind="none",
    principle="v_n prop -Re((chi_in - chi_out) * E * conj(E_adj))",
    requires_complex_phase=True,
    requires_multistatic=True,
    requires_forward_model=True,
    compute_cost="high",
    documentation={
        "physical_intuition": "Evolves zero-level-set boundary phi(r)=0 separating known piecewise contrasts chi_in and chi_out.",
        "math_summary": "v_n prop -Re((chi_in - chi_out) * E * conj(E_adj))",
        "symbols": "phi: signed distance function, chi_in/chi_out: assumed inclusion/background contrasts",
        "assumptions": "Known piecewise-homogeneous contrast values + forward/adjoint solver.",
        "pros_cons": "Pros: handles topology splits/merges automatically. Cons: sensitive to assumed chi_in and init.",
        "complexity": "O(K * N_cells^3)",
        "failure_modes": "Wrong chi_in prior or poor initial contour.",
    },
)

PARAMS = [
    ParamSpec("chi_in", "complex", (0.8-0.1j), help="Contrast inside the shape (complex, e.g. 0.8-0.1j)."),
    ParamSpec("chi_out", "complex", 0j, help="Contrast outside the shape (complex)."),
    ParamSpec("n_iter", "int", 20, min=1, max=500, step=1, help="Iterations per frequency stage."),
    ParamSpec("step_size", "float", 0.4, min=0.001, max=5.0, step=0.01, help="Level-set evolution step size (larger = faster but less stable)."),
    ParamSpec("freq_index", "int", -1, min=-4096, max=4096, step=1, help="Frequency sample used when n_freqs_hop=1 (negative counts from the end: -1 = last)."),
    ParamSpec("n_freqs_hop", "int", 3, min=1, max=16, step=1, help="Frequency-hopping stages from lowest to highest frequency (1 = single frequency)."),
]


def run_level_set(
    ds: MWIDataset,
    domain: ImagingDomain,
    chi_in: complex = 0.8 - 0.1j,
    chi_out: complex = 0.0 + 0.0j,
    n_iter: int = 20,
    step_size: float = 0.4,
    freq_index: int = -1,
    n_freqs_hop: int = 3,
    task_context: Any = None,
) -> ReconstructionResult:
    """Algorithm #9: Level Set Shape Reconstruction with optional frequency hopping."""
    from mwi_lab.algorithms._core.operators import select_frequency_indices
    from mwi_lab.algorithms._core.operators import unexplained_share, warn_if_unexplained
    require_2d(domain, SPEC.name)
    hop_indices = select_frequency_indices(ds, freq_index=freq_index, n_freqs=int(n_freqs_hop))
    scale_note: str | None = None
    ny, nx = domain.grid_shape[:2]
    phi: np.ndarray | None = None
    hist: list[float] = []

    for stage_idx, fi in enumerate(hop_indices):
        if task_context is not None:
            task_context.check_cancelled()
        op, F_mat, _ = extract_data_and_operator(ds, domain, freq_index=fi)
        F_mat, note = match_data_scale(ds, op, F_mat)
        scale_note = scale_note or note
        mask = measured_mask(ds)
        F_mat = F_mat * mask
        if stage_idx == 0 or phi is None:
            A0 = op.born_linear_matrix()
            chi_init = np.abs(A0.conj().T @ F_mat.T.ravel()).reshape(ny, nx)
            thr = 0.5 * float(np.max(chi_init))
            mask0 = chi_init >= thr
            if not np.any(mask0):
                mask0[ny // 2, nx // 2] = True
            phi = (distance_transform_edt(mask0) - distance_transform_edt(~mask0)) * domain.dx

        I_mat = np.eye(op.n_cells, dtype=np.complex128)
        step, best_misfit, best_phi = step_size, np.inf, phi
        for it in range(max(1, n_iter)):
            if task_context is not None:
                task_context.check_cancelled()
            # An assumed contrast that is too strong makes the shape shrink until nothing is left.
            if not np.any(phi >= 0.0):  # back to the best shape, in smaller steps
                phi, step = best_phi.copy(), 0.5 * step
            H = (phi >= 0.0).astype(np.float64)
            chi = chi_in * H + chi_out * (1.0 - H)
            # G_D is symmetric, so the adjoint system is the conjugate of the forward one: factor once.
            lu = lu_factor(I_mat - op.G_D * chi.ravel()[None, :], check_finite=False)
            E_tot = lu_solve(lu, op.E_inc, check_finite=False)
            F_sim = op.G_S @ (chi.ravel()[:, None] * E_tot)
            resid = mask * F_sim - F_mat
            hist.append(float(np.linalg.norm(resid)))
            if hist[-1] < best_misfit:
                best_misfit, best_phi = hist[-1], phi.copy()

            E_adj = lu_solve(lu, op.G_S.T @ np.conj(resid), check_finite=False).conj()

            vn = -np.real((chi_in - chi_out) * np.sum(E_tot * np.conj(E_adj), axis=1)).reshape(ny, nx)
            vn_norm = vn / (float(np.max(np.abs(vn))) + 1e-18)
            phi = phi + step * domain.dx * vn_norm

            if (it + 1) % 5 == 0:
                inside = phi >= 0.0
                if np.any(inside) and np.any(~inside):
                    phi = (distance_transform_edt(inside) - distance_transform_edt(~inside)) * domain.dx
        phi = best_phi

    assert phi is not None
    H = (phi >= 0.0).astype(np.float64)
    chi_final = (chi_in * H + chi_out * (1.0 - H)).ravel()
    res = finalize_chi_result(
        "level_set",
        "Level Set Shape Reconstruction",
        chi_final,
        ds,
        domain,
        {"chi_in": str(chi_in), "chi_out": str(chi_out), "n_iter": n_iter, "freq_index": freq_index, "n_freqs_hop": len(hop_indices)},
        history=hist,
        metadata={"phi": phi},
    )

    if scale_note:
        res.warnings.append(scale_note)
    warn_if_unexplained(res, SPEC.name, unexplained_share(ds, domain, chi_final, hop_indices))
    return res


def run(ds: MWIDataset, domain: ImagingDomain, task_context: Any = None, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    if task_context is not None:
        params["task_context"] = task_context
    return run_on_solver_grid(run_level_set, ds, domain, params)
