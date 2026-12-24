"""#14 Direct Inversion (Adjoint Operator).

Lane: Multistatic matrix K(f) | Role: Imaging (qualitative) | Output: Quantitative contrast chi / permittivity

Principle: chi_hat = A^H d

Applies the linear adjoint A^H d of the Born forward operator.

Assumptions: Multistatic data + configured 2D TM forward operator.
Failure modes: Non-quantitative amplitudes; multiple scattering bias.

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
    algorithm_id="adjoint",
    name="Direct Inversion (Adjoint Operator)",
    original_number=14,
    category="Inverse Scattering",
    implementation_status="implemented",
    requires_domain="multistatic",
    input_lane="multistatic_K",
    role="reconstruction",
    output_kind="quantitative_contrast",
    regularizer="none",
    regularization_param=None,
    psf_kind="linear",
    principle="chi_hat = A^H d",
    requires_complex_phase=True,
    requires_multistatic=True,
    requires_forward_model=True,
    compute_cost="medium",
    documentation={
        "physical_intuition": "Applies the linear adjoint A^H d of the Born forward operator.",
        "math_summary": "chi_hat = A^H d",
        "symbols": "A: 2D TM Born operator, d: scattered field vector",
        "assumptions": "Multistatic data + configured 2D TM forward operator.",
        "pros_cons": "Pros: stable, never amplifies noise. Cons: qualitative and blurry.",
        "complexity": "O(M^2 * N_cells)",
        "failure_modes": "Non-quantitative amplitudes; multiple scattering bias.",
    },
)

PARAMS = [
    ParamSpec("freq_index", "int", 0, min=-4096, max=4096, step=1, help="Frequency sample used (negative counts from the end: -1 = last)."),
    ParamSpec("n_freqs", "int", 8, min=1, max=256, step=1, help="Frequencies stacked into one linear system (1 = single frequency; >1 = evenly spread over the band)."),
]


def run_adjoint_inversion(ds: MWIDataset, domain: ImagingDomain, freq_index: int = 0, n_freqs: int = 8) -> ReconstructionResult:
    """Algorithm #14: Direct Inversion via Adjoint Operator chi_hat = A^H d."""
    A, d = build_linear_system(ds, domain, freq_index=freq_index, n_freqs=n_freqs)
    chi = A.conj().T @ d
    # Scale lightly by Fro norm squared for stable display
    scale = float(np.sum(np.abs(A) ** 2) / max(1, A.shape[1])) + 1e-18
    return finalize_chi_result("adjoint", "Direct Adjoint Inversion (A^H d)", chi / scale, ds, domain, {"freq_index": freq_index, "n_freqs": n_freqs, "n_freqs": n_freqs})


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    return run_adjoint_inversion(ds, domain, **params)
