"""Orthogonal Matching Pursuit (OMP).

Lane: Multistatic matrix K(f) | Role: Regularized inverse | Output: Quantitative contrast chi / permittivity

Principle: Select max |A_j^H r|, solve least squares on active support.

Greedy sparse column selection with orthogonal least-squares projection.

Assumptions: Point-like sparse contrast support.
Failure modes: Correlated columns or distributed scatterers.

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

KIND = "image"

SPEC = AlgorithmManifest(
    algorithm_id="omp",
    name="Orthogonal Matching Pursuit (OMP)",
    original_number=None,
    category="Inverse Scattering",
    implementation_status="implemented",
    requires_domain="multistatic",
    input_lane="multistatic_K",
    role="regularized_inverse",
    output_kind="quantitative_contrast",
    regularizer="sparsity_k",
    regularization_param="sparsity_k",
    psf_kind="effective",
    principle="Select max |A_j^H r|, solve least squares on active support.",
    requires_complex_phase=True,
    requires_multistatic=True,
    requires_forward_model=True,
    documentation={
        "physical_intuition": "Greedy sparse column selection with orthogonal least-squares projection.",
        "math_summary": "Select max |A_j^H r|, solve least squares on active support.",
        "symbols": "sparsity_k: max target pixels",
        "assumptions": "Point-like sparse contrast support.",
        "pros_cons": "Pros: ultra-fast sparse localization. Cons: fails for extended targets.",
        "complexity": "O(k * M^2 * N_cells)",
        "failure_modes": "Correlated columns or distributed scatterers.",
    },
)

PARAMS = [
    ParamSpec("sparsity_k", "int", 5, min=1, max=500, step=1, help="Number of atoms (non-zero pixels) selected - the sparsity prior."),
    ParamSpec("freq_index", "int", 0, min=-4096, max=4096, step=1, help="Frequency sample used (negative counts from the end: -1 = last)."),
    ParamSpec("n_freqs", "int", 8, min=1, max=256, step=1, help="Frequencies stacked into one linear system (1 = single frequency; >1 = evenly spread over the band)."),
]


def run_omp(
    ds: MWIDataset,
    domain: ImagingDomain,
    sparsity_k: int = 5,
    freq_index: int = 0,
    n_freqs: int = 8,
) -> ReconstructionResult:
    """Orthogonal Matching Pursuit (OMP) greedy sparse reconstruction."""
    A, d = build_linear_system(ds, domain, freq_index=freq_index, n_freqs=n_freqs)
    col_norms = np.linalg.norm(A, axis=0) + 1e-18
    A_norm = A / col_norms[None, :]
    residual = d.copy()
    support: list[int] = []
    hist: list[float] = []

    for _ in range(min(sparsity_k, A.shape[1])):
        corr = np.abs(A_norm.conj().T @ residual)
        for idx in support:
            corr[idx] = -1.0
        best = int(np.argmax(corr))
        support.append(best)
        A_sub = A[:, support]
        coef, *_ = np.linalg.lstsq(A_sub, d, rcond=None)
        residual = d - A_sub @ coef
        hist.append(float(np.linalg.norm(residual)))

    chi = np.zeros(A.shape[1], dtype=np.complex128)
    if support:
        A_sub = A[:, support]
        coef, *_ = np.linalg.lstsq(A_sub, d, rcond=None)
        chi[support] = coef
    return finalize_chi_result("omp", "Orthogonal Matching Pursuit (OMP)", chi, ds, domain, {"sparsity_k": sparsity_k, "freq_index": freq_index, "n_freqs": n_freqs}, history=hist)


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    return run_omp(ds, domain, **params)
