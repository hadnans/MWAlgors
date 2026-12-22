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
from scipy.ndimage import distance_transform_edt

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.algorithms._core.results import finalize_chi_result
from mwi_lab.algorithms._core.operators import extract_data_and_operator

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
    ParamSpec("n_iter", "int", 20, min=1, max=500, step=1, help="Iterations. For MLEM/early-stopping methods this IS the regularizer (Qwen: ~6 optimal for itDAS)."),
    ParamSpec("step_size", "float", 0.4, min=0.001, max=5.0, step=0.01, help="Level-set evolution step size (larger = faster but less stable)."),
    ParamSpec("freq_index", "int", -1, min=-4096, max=4096, step=1, help="Frequency sample used (negative counts from the end: -1 = last)."),
]


def run_level_set(
    ds: MWIDataset,
    domain: ImagingDomain,
    chi_in: complex = 0.8 - 0.1j,
    chi_out: complex = 0.0 + 0.0j,
    n_iter: int = 20,
    step_size: float = 0.4,
    freq_index: int = -1,
) -> ReconstructionResult:
    """Algorithm #9: Level Set Shape Reconstruction for piecewise-homogeneous contrast."""
    fi = freq_index if freq_index >= 0 else ds.n_freq // 2
    op, F_mat, _ = extract_data_and_operator(ds, domain, freq_index=fi)
    ny, nx = domain.grid_shape[:2]

    # Initialize level-set SDF phi from qualitative adjoint peak
    A0 = op.born_linear_matrix()
    chi_init = np.abs(A0.conj().T @ F_mat.T.ravel()).reshape(ny, nx)
    thr = 0.5 * float(np.max(chi_init))
    mask0 = chi_init >= thr
    if not np.any(mask0):
        mask0[ny // 2, nx // 2] = True
    phi = distance_transform_edt(mask0) - distance_transform_edt(~mask0)
    phi = phi * domain.dx
    hist: list[float] = []

    for it in range(max(1, n_iter)):
        H = (phi >= 0.0).astype(np.float64)
        chi = chi_in * H + chi_out * (1.0 - H)
        E_tot, F_sim = op.forward_exact(chi.ravel())
        resid = F_sim - F_mat  # [M_rx, M_tx]
        hist.append(float(np.linalg.norm(resid)))

        # Adjoint field: E_adj = (I - G_D^H diag(conj(chi)))^(-1) (G_S^H resid)
        I_mat = np.eye(op.n_cells, dtype=np.complex128)
        adj_sys = I_mat - op.G_D.conj().T * np.conj(chi.ravel())[None, :]
        E_adj = np.linalg.solve(adj_sys, op.G_S.conj().T @ resid)

        # Normal velocity v_n = -Re((chi_in - chi_out) * sum_j E_j * conj(E_adj_j))
        vn = -np.real((chi_in - chi_out) * np.sum(E_tot * np.conj(E_adj), axis=1)).reshape(ny, nx)
        vn_norm = vn / (float(np.max(np.abs(vn))) + 1e-18)
        phi = phi + step_size * domain.dx * vn_norm

        if (it + 1) % 5 == 0:
            inside = phi >= 0.0
            if np.any(inside) and np.any(~inside):
                phi = (distance_transform_edt(inside) - distance_transform_edt(~inside)) * domain.dx

    H = (phi >= 0.0).astype(np.float64)
    chi_final = (chi_in * H + chi_out * (1.0 - H)).ravel()
    return finalize_chi_result(
        "level_set",
        "Level Set Shape Reconstruction",
        chi_final,
        ds,
        domain,
        {"chi_in": str(chi_in), "chi_out": str(chi_out), "n_iter": n_iter},
        history=hist,
        metadata={"phi": phi},
    )


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    return run_level_set(ds, domain, **params)
