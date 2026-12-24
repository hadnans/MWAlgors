"""ISTA (L1 Sparse Recovery).

Lane: Multistatic matrix K(f) | Role: Regularized inverse | Output: Quantitative contrast chi / permittivity

Principle: min 0.5 ||A chi - d||_2^2 + lambda ||chi||_1

Proximal gradient soft-thresholding solving L1-regularized inverse scattering.

Assumptions: Spatially sparse inclusions + Born forward operator.
Failure modes: Over-thresholding zeroes weak scatterers.

Shared kernel: ``run_fista_l1`` lives in ``fista.py``; this file only sets different defaults.

How to edit: change the math in the kernel / ``run()`` below; add or change a knob in ``PARAMS``
(the GUI form updates itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.algorithms.regularized_inverse.fista import run_fista_l1

KIND = "image"

#: Parameters this file fixes (they select this variant of the shared kernel).
FIXED = {'use_nesterov': False}

SPEC = AlgorithmManifest(
    algorithm_id="ista",
    name="ISTA (L1 Sparse Recovery)",
    original_number=None,
    category="Inverse Scattering",
    implementation_status="implemented",
    requires_domain="multistatic",
    input_lane="multistatic_K",
    role="regularized_inverse",
    output_kind="quantitative_contrast",
    regularizer="l1",
    regularization_param="reg_lambda",
    psf_kind="effective",
    principle="min 0.5 ||A chi - d||_2^2 + lambda ||chi||_1",
    requires_complex_phase=True,
    requires_multistatic=True,
    requires_forward_model=True,
    compute_cost="medium",
    documentation={
        "physical_intuition": "Proximal gradient soft-thresholding solving L1-regularized inverse scattering.",
        "math_summary": "min 0.5 ||A chi - d||_2^2 + lambda ||chi||_1",
        "symbols": "reg_lambda: sparsity penalty fraction",
        "assumptions": "Spatially sparse inclusions + Born forward operator.",
        "pros_cons": "Pros: sharp sparse support. Cons: slower convergence than FISTA.",
        "complexity": "O(K * M^2 * N_cells)",
        "failure_modes": "Over-thresholding zeroes weak scatterers.",
    },
)

PARAMS = [
    ParamSpec("reg_lambda", "float", 0.05, min=1e-09, max=1000.0, step=0.001, help="Regularization weight lambda (relative to the operator scale). Larger = smoother / more stable, lower resolution.", log_scale=True),
    ParamSpec("n_iter", "int", 80, min=1, max=500, step=1, help="Iterations. For MLEM/early-stopping methods this IS the regularizer (Qwen: ~6 optimal for itDAS)."),
    ParamSpec("freq_index", "int", 0, min=-4096, max=4096, step=1, help="Frequency sample used (negative counts from the end: -1 = last)."),
    ParamSpec("n_freqs", "int", 8, min=1, max=256, step=1, help="Frequencies stacked into one linear system (1 = single frequency; >1 = evenly spread over the band)."),
]


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    return run_fista_l1(ds, domain, **{**params, **FIXED})
