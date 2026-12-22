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

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.algorithms._core.results import finalize_chi_result
from mwi_lab.algorithms._core.operators import extract_data_and_operator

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
    ParamSpec("n_iter", "int", 8, min=1, max=500, step=1, help="Iterations per frequency stage."),
    ParamSpec("freq_index", "int", -1, min=-4096, max=4096, step=1, help="Frequency sample used when n_freqs_hop=1 (negative counts from the end: -1 = last)."),
    ParamSpec("n_freqs_hop", "int", 1, min=1, max=16, step=1, help="Frequency-hopping stages from lowest to highest frequency (1 = single frequency)."),
]


def run_mr_gni(
    ds: MWIDataset,
    domain: ImagingDomain,
    n_iter: int = 8,
    freq_index: int = -1,
    n_freqs_hop: int = 1,
) -> ReconstructionResult:
    """Algorithm #8: Multiplicative Regularized Gauss-Newton Inversion (MR-GNI) with optional frequency hopping."""
    from mwi_lab.algorithms._core.operators import select_frequency_indices
    fi_single = freq_index if freq_index >= 0 else ds.n_freq // 2
    hop_indices = select_frequency_indices(ds, freq_index=fi_single, n_freqs=int(n_freqs_hop))
    ny, nx = domain.grid_shape[:2]
    n_cells = ny * nx

    Dx = np.zeros((n_cells, n_cells), dtype=np.complex128)
    Dy = np.zeros((n_cells, n_cells), dtype=np.complex128)
    for y in range(ny):
        for x in range(nx):
            idx = y * nx + x
            if x + 1 < nx:
                Dx[idx, idx] = -1.0; Dx[idx, idx + 1] = 1.0
            if y + 1 < ny:
                Dy[idx, idx] = -1.0; Dy[idx, idx + nx] = 1.0

    I_mat = np.eye(n_cells, dtype=np.complex128)
    hist: list[float] = []
    chi: np.ndarray | None = None

    for stage_idx, fi in enumerate(hop_indices):
        op, F_mat, _ = extract_data_and_operator(ds, domain, freq_index=fi)
        d_vec = F_mat.T.ravel()
        norm_d = float(np.sum(np.abs(d_vec) ** 2)) + 1e-18

        if stage_idx == 0 or chi is None:
            A0 = op.born_linear_matrix()
            chi = np.linalg.solve(
                A0.conj().T @ A0 + 0.05 * float(np.trace(A0.conj().T @ A0).real / n_cells) * I_mat,
                A0.conj().T @ d_vec,
            )

        for _ in range(max(1, n_iter)):
            E_tot, F_sim = op.forward_exact(chi)
            r_vec = (F_sim - F_mat).T.ravel()
            f_data = float(np.sum(np.abs(r_vec) ** 2)) / norm_d
            hist.append(f_data)

            sys_mat = I_mat - chi[:, None] * op.G_D
            G_S_tot = np.linalg.solve(sys_mat.T, op.G_S.T).T
            M = op.n_sensors
            J = np.empty((M * M, n_cells), dtype=np.complex128)
            for j in range(M):
                J[j * M : (j + 1) * M, :] = G_S_tot * E_tot[:, j][None, :]

            gx = Dx @ chi
            gy = Dy @ chi
            g_sq = np.abs(gx) ** 2 + np.abs(gy) ** 2
            g_scale = max(float(np.mean(g_sq)), 1e-8)
            delta_sq = max(f_data * g_scale, 1e-6 * g_scale)
            b_w = g_scale / (g_sq + delta_sq)
            L_reg = Dx.conj().T @ (b_w[:, None] * Dx) + Dy.conj().T @ (b_w[:, None] * Dy)

            JHJ = J.conj().T @ J
            jhj_scale = max(float(np.trace(JHJ).real / max(1, n_cells)), 1e-12)
            lam = max(f_data, 1e-3) * 0.15 * jhj_scale
            rhs = -(J.conj().T @ r_vec) - lam * (L_reg @ chi)
            d_chi = np.linalg.solve(JHJ + lam * L_reg + 1e-3 * jhj_scale * I_mat, rhs)
            chi = chi + 0.5 * d_chi
            chi = np.maximum(chi.real, -0.9) + 1j * np.minimum(chi.imag, 0.0)

    assert chi is not None
    return finalize_chi_result(
        "mr_gni",
        "Multiplicative Regularized Gauss-Newton (MR-GNI)",
        chi,
        ds,
        domain,
        {"n_iter": n_iter, "freq_index": fi_single, "n_freqs_hop": len(hop_indices)},
        history=hist,
    )


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    return run_mr_gni(ds, domain, **params)
