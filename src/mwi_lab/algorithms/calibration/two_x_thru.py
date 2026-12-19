"""#23 2x-Thru De-embedding (IEEE P370).

Lane: Complex spectrum S(f) | Role: Calibration & metrology | Output: Processed dataset (signals)

Principle: Fixture = bisection of the measured 2x-Thru

Measures two fixture halves connected back to back, splits the result in two, and removes one
half from each side of the DUT measurement.

Assumptions: Symmetric fixture halves.
Failure modes: Asymmetric fixtures; reflections inside the 2x-Thru.

Entry point: needs external input; see ``HOW_TO_RUN``.
How to edit: change the function below; add or change a knob in ``PARAMS`` (the GUI form updates
itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain

KIND = "unavailable"

SPEC = AlgorithmManifest(
    algorithm_id="2x_thru",
    name="2x-Thru De-embedding (IEEE P370)",
    original_number=23,
    category="Metrology & Calibration",
    implementation_status="requires_external_standards",
    requires_domain="frequency",
    input_lane="freq_complex",
    role="calibration",
    output_kind="processed_signal",
    regularizer="none",
    principle="Fixture = bisection of the measured 2x-Thru",
    requires_geometry=False,
    requires_calibration_standards=True,
    compute_cost="low",
    documentation={
        "physical_intuition": "Measures two fixture halves connected back to back, splits the result in two, and removes one half from each side of the DUT measurement.",
        "math_summary": "S_2xThru = A * B, A = B^T (symmetric) -> DUT = A^-1 S_meas B^-1",
        "symbols": "A, B: fixture halves",
        "assumptions": "Symmetric fixture halves.",
        "pros_cons": "Pros: no SOLT standards at the DUT plane. Cons: assumes symmetry.",
        "complexity": "O(Nf)",
        "failure_modes": "Asymmetric fixtures; reflections inside the 2x-Thru.",
    },
)

PARAMS: list[ParamSpec] = []


#: Shown in the GUI when the user tries to run this entry.
HOW_TO_RUN = "Needs measured calibration standards. Use Preprocessing -> Calibration & De-embedding dialog to load them (solver: mwi_lab/preprocessing/calibration.py)."


def apply(ds: MWIDataset, **params: Any) -> MWIDataset:
    raise NotImplementedError(HOW_TO_RUN)
