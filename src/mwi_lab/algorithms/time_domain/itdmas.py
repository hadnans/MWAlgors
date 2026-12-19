"""#3 Iterative DMAS (itDMAS).

Lane: Time traces s(t) | Role: Imaging (qualitative) | Output: Qualitative energy / focus map

Principle: Same MLEM loop as itDAS with pairwise DMAS backprojection.

MLEM iterative update using rectified DMAS as the backprojector.

Assumptions: Nonnegative envelopes and constant velocity v.
Failure modes: Velocity mismatch or excessive iterations.

Shared kernel: ``run_itdas`` lives in ``itdas.py``; this file only sets different defaults.

How to edit: change the math in the kernel / ``run()`` below; add or change a knob in ``PARAMS``
(the GUI form updates itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.algorithms.time_domain.itdas import run_itdas

KIND = "image"

#: Parameters this file fixes (they select this variant of the shared kernel).
FIXED = {'use_dmas': True}

SPEC = AlgorithmManifest(
    algorithm_id="itdmas",
    name="Iterative DMAS (itDMAS)",
    original_number=3,
    category="Beamforming",
    implementation_status="implemented",
    requires_domain="time",
    input_lane="time_traces",
    role="reconstruction",
    output_kind="qualitative_map",
    regularizer="early_stopping",
    regularization_param="n_iter",
    psf_kind="effective",
    principle="Same MLEM loop as itDAS with pairwise DMAS backprojection.",
    requires_nonnegative_data=True,
    min_channels=2,
    compute_cost="high",
    documentation={
        "physical_intuition": "MLEM iterative update using rectified DMAS as the backprojector.",
        "math_summary": "Same MLEM loop as itDAS with pairwise DMAS backprojection.",
        "symbols": "Rectified nonnegative DMAS outputs per iteration",
        "assumptions": "Nonnegative envelopes and constant velocity v.",
        "pros_cons": "Pros: sharpens mainlobe. Cons: slower, can sharpen clutter if mis-delayed.",
        "complexity": "O(K * P * M)",
        "failure_modes": "Velocity mismatch or excessive iterations.",
    },
)

PARAMS = [
    ParamSpec("n_iter", "int", 6, min=1, max=500, step=1, help="Iterations. For MLEM/early-stopping methods this IS the regularizer (Qwen: ~6 optimal for itDAS)."),
]


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    return run_itdas(ds, domain, **{**params, **FIXED})
