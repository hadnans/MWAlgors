"""#16 Truncated SVD (TSVD).

Lane: Multistatic matrix K(f) | Role: Regularized inverse | Output: Quantitative contrast chi / permittivity

Principle: chi_Nt = sum_{n=1}^{Nt} (u_n^H d / sigma_n) v_n

SVD of Born operator A truncated at N_t modes to quantify Degrees of Freedom and regularize.

Assumptions: Linearized Born regime and multistatic forward operator.
Failure modes: Truncating too late causes noise explosion; too early blurs target.

How to edit: change the math in the kernel / ``run()`` below; add or change a knob in ``PARAMS``
(the GUI form updates itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.algorithms._core.results import finalize_chi_result
from mwi_lab.algorithms._core.operators import build_linear_system

KIND = "image"

SPEC = AlgorithmManifest(
    algorithm_id="tsvd",
    name="Truncated SVD (TSVD)",
    original_number=16,
    category="Inverse Scattering",
    implementation_status="implemented",
    requires_domain="multistatic",
    input_lane="multistatic_K",
    role="regularized_inverse",
    output_kind="quantitative_contrast",
    regularizer="tsvd",
    regularization_param="n_modes",
    psf_kind="resolution_kernel",
    principle="chi_Nt = sum_{n=1}^{Nt} (u_n^H d / sigma_n) v_n",
    requires_complex_phase=True,
    requires_multistatic=True,
    requires_forward_model=True,
    compute_cost="high",
    documentation={
        "physical_intuition": "SVD of Born operator A truncated at N_t modes to quantify Degrees of Freedom and regularize.",
        "math_summary": "chi_Nt = sum_{n=1}^{Nt} (u_n^H d / sigma_n) v_n",
        "symbols": "sigma_n: singular values, Nt: retained DoF modes",
        "assumptions": "Linearized Born regime and multistatic forward operator.",
        "pros_cons": "Pros: reveals exact system DoF before inversion. Cons: O(N^3) SVD on large grids.",
        "complexity": "O(min(M^4, N_cells^2 * M^2))",
        "failure_modes": "Truncating too late causes noise explosion; too early blurs target.",
    },
)

PARAMS = [
    ParamSpec("n_modes", "optional_int", None, min=1, max=100000, step=1, help="Singular modes kept (truncation rank k); empty = from energy ratio."),
    ParamSpec("energy_ratio", "float", 0.99, min=0.5, max=1.0, step=0.001, help="Singular-value energy kept when n_modes is empty."),
    ParamSpec("freq_index", "int", 0, min=-4096, max=4096, step=1, help="Frequency sample used (negative counts from the end: -1 = last)."),
    ParamSpec("n_freqs", "int", 8, min=1, max=256, step=1, help="Frequencies stacked into one linear system (1 = single frequency; >1 = evenly spread over the band)."),
]


def run_tsvd(
    ds: MWIDataset,
    domain: ImagingDomain,
    n_modes: Optional[int] = None,
    energy_ratio: float = 0.99,
    freq_index: int = 0,
    n_freqs: int = 8,
) -> ReconstructionResult:
    """Algorithm #16: Truncated Singular-Value Decomposition (TSVD) & DoF Analysis."""
    A, d = build_linear_system(ds, domain, freq_index=freq_index, n_freqs=n_freqs)
    # Eigenvectors of the smaller Gram matrix give the leading singular triplets far faster than a full
    # SVD. Only modes well above rounding error are used, so squaring the singular values is harmless.
    wide = A.shape[0] <= A.shape[1]
    ev, Q = np.linalg.eigh(A @ A.conj().T if wide else A.conj().T @ A)
    svals, Q = np.sqrt(np.maximum(ev[::-1], 0.0)), Q[:, ::-1]
    usable = max(1, int(np.sum(svals > 1e-7 * svals[0])))
    if n_modes is None:
        cum = np.cumsum(svals ** 2) / (np.sum(svals ** 2) + 1e-18)
        nt = min(int(np.searchsorted(cum, energy_ratio)) + 1, usable)
    else:
        nt = min(max(1, n_modes), usable)

    Q, power = Q[:, :nt], np.maximum(svals[:nt] ** 2, 1e-300)
    if wide:  # chi = A^H U s^-2 U^H d
        chi = A.conj().T @ (Q @ ((Q.conj().T @ d) / power))
    else:  # chi = V s^-2 V^H A^H d
        chi = Q @ ((Q.conj().T @ (A.conj().T @ d)) / power)
    return finalize_chi_result(
        "tsvd",
        "Truncated SVD (TSVD)",
        chi,
        ds,
        domain,
        {"n_modes": nt, "freq_index": freq_index, "n_freqs": n_freqs, "n_freqs": n_freqs},
        metadata={"singular_values": svals, "dof_retained": nt},
    )


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    return run_tsvd(ds, domain, **params)
