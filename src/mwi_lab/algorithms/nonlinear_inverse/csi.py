"""#7 Contrast Source Inversion (CSI).

Lane: Multistatic matrix K(f) | Role: Nonlinear inverse (quantitative) | Output: Quantitative contrast chi / permittivity

Principle: chi = sum_j(w_j * conj(E_j)) / sum_j(|E_j|^2)

Alternately updates contrast source w_j (Polak-Ribiere CG) and closed-form contrast chi without
full forward solves.

Assumptions: Absolutely calibrated multistatic scattered S + 2D TM Green's forward operator.
Failure modes: Single-frequency local minima or uncalibrated S-parameter scale.

How to edit: change the math in the kernel / ``run()`` below; add or change a knob in ``PARAMS``
(the GUI form updates itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.algorithms._core.results import finalize_chi_result, run_on_solver_grid
from mwi_lab.algorithms._core.operators import extract_data_and_operator, match_data_scale, measured_mask, require_2d

KIND = "image"

SPEC = AlgorithmManifest(
    algorithm_id="csi",
    name="Contrast Source Inversion (CSI)",
    original_number=7,
    category="Inverse Scattering",
    implementation_status="implemented",
    requires_domain="multistatic",
    input_lane="multistatic_K",
    role="nonlinear_inverse",
    output_kind="quantitative_contrast",
    regularizer="multiplicative",
    regularization_param=None,
    psf_kind="none",
    principle="chi = sum_j(w_j * conj(E_j)) / sum_j(|E_j|^2)",
    requires_complex_phase=True,
    requires_multistatic=True,
    requires_forward_model=True,
    compute_cost="high",
    documentation={
        "physical_intuition": "Alternately updates contrast source w_j (Polak-Ribiere CG) and closed-form contrast chi without full forward solves.",
        "math_summary": "chi = sum_j(w_j * conj(E_j)) / sum_j(|E_j|^2)",
        "symbols": "w_j: contrast source, E_j: total field, G_D/G_S: Green's operators",
        "assumptions": "Absolutely calibrated multistatic scattered S + 2D TM Green's forward operator.",
        "pros_cons": "Pros: handles multiple scattering without inner forward solves. Cons: can stall in local minima at high ka.",
        "complexity": "O(K * M * N_cells^2)",
        "failure_modes": "Single-frequency local minima or uncalibrated S-parameter scale.",
    },
)

PARAMS = [
    ParamSpec("n_iter", "int", 25, min=1, max=500, step=1, help="Iterations per frequency stage."),
    ParamSpec("freq_index", "int", -1, min=-4096, max=4096, step=1, help="Frequency sample used when n_freqs_hop=1 (negative counts from the end: -1 = last)."),
    ParamSpec("n_freqs_hop", "int", 3, min=1, max=16, step=1, help="Frequency-hopping stages from lowest to highest frequency (1 = single frequency)."),
]


def run_csi(
    ds: MWIDataset,
    domain: ImagingDomain,
    n_iter: int = 25,
    freq_index: int = -1,
    n_freqs_hop: int = 3,
    task_context: Any = None,
) -> ReconstructionResult:
    """Algorithm #7: Contrast Source Inversion (CSI) with Polak-Ribiere CG updates & optional frequency hopping."""
    from mwi_lab.algorithms._core.operators import select_frequency_indices
    require_2d(domain, SPEC.name)
    hop_indices = select_frequency_indices(ds, freq_index=freq_index, n_freqs=int(n_freqs_hop))
    scale_note: str | None = None
    hist: list[float] = []
    chi: np.ndarray | None = None

    for stage_idx, fi in enumerate(hop_indices):
        if task_context is not None:
            task_context.check_cancelled()
        op, F_mat, _ = extract_data_and_operator(ds, domain, freq_index=fi)
        F_mat, note = match_data_scale(ds, op, F_mat)
        scale_note = scale_note or note
        G_S, G_D, E_inc = op.G_S, op.G_D, op.E_inc
        mask = measured_mask(ds)
        F_mat = F_mat * mask
        norm_f = float(np.sum(np.abs(F_mat) ** 2)) + 1e-18

        if stage_idx == 0 or chi is None:
            g_0 = G_S.conj().T @ F_mat
            denom_0 = float(np.sum(np.abs(mask * (G_S @ g_0)) ** 2)) + 1e-18
            alpha_0 = float(np.sum(np.abs(g_0) ** 2)) / denom_0
            w = alpha_0 * g_0
            E = E_inc + G_D @ w
            chi = np.sum(w * np.conj(E), axis=1) / (np.sum(np.abs(E) ** 2, axis=1) + 1e-18)
        else:
            # Warm-start contrast source w from previous frequency's chi estimate
            E, _ = op.forward_exact(chi)
            w = chi[:, None] * E

        v_dir = np.zeros_like(w)
        g_prev = np.zeros_like(w)

        for it in range(max(1, n_iter)):
            if task_context is not None:
                task_context.check_cancelled()
            rho = F_mat - mask * (G_S @ w)
            r = chi[:, None] * E - w
            norm_d = float(np.sum(np.abs(chi[:, None] * E_inc) ** 2)) + 1e-18
            cost = float(np.sum(np.abs(rho) ** 2)) / norm_f + float(np.sum(np.abs(r) ** 2)) / norm_d
            hist.append(cost)

            g = -(G_S.conj().T @ rho) / norm_f - (r - G_D.conj().T @ (np.conj(chi)[:, None] * r)) / norm_d
            if it == 0:
                v_dir = -g
            else:
                num_beta = float(np.real(np.sum(g * np.conj(g - g_prev))))
                den_beta = float(np.sum(np.abs(g_prev) ** 2)) + 1e-18
                beta = max(0.0, num_beta / den_beta)
                v_dir = -g + beta * v_dir
            g_prev = g

            Gsv = mask * (G_S @ v_dir)
            Gdv = v_dir - chi[:, None] * (G_D @ v_dir)
            num_a = float(np.real(np.sum(rho * np.conj(Gsv)))) / norm_f + float(np.real(np.sum(r * np.conj(Gdv)))) / norm_d
            den_a = float(np.sum(np.abs(Gsv) ** 2)) / norm_f + float(np.sum(np.abs(Gdv) ** 2)) / norm_d + 1e-18
            alpha = num_a / den_a

            w = w + alpha * v_dir
            E = E_inc + G_D @ w
            chi = np.sum(w * np.conj(E), axis=1) / (np.sum(np.abs(E) ** 2, axis=1) + 1e-18)
            chi = np.maximum(chi.real, -0.9) + 1j * np.minimum(chi.imag, 0.0)

    assert chi is not None
    res = finalize_chi_result(
        "csi",
        "Contrast Source Inversion (CSI)",
        chi,
        ds,
        domain,
        {"n_iter": n_iter, "freq_index": freq_index, "n_freqs_hop": len(hop_indices)},
        history=hist,
    )

    if scale_note:
        res.warnings.append(scale_note)
    return res


def run(ds: MWIDataset, domain: ImagingDomain, task_context: Any = None, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    if task_context is not None:
        params["task_context"] = task_context
    return run_on_solver_grid(run_csi, ds, domain, params)
