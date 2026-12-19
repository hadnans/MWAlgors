"""#21 TRL Calibration.

Lane: Complex spectrum S(f) | Role: Calibration & metrology | Output: Processed dataset (signals)

Principle: Error boxes from Thru, Reflect, Line (eigenvalue problem)

Uses a Thru, an unknown-but-symmetric Reflect and one or more Lines to solve the error boxes
without fully known standards.

Assumptions: Line lengths differ by 20-160 deg of phase; same line impedance.
Failure modes: Line phase near 0 or 180 deg makes the problem singular.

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
    algorithm_id="trl",
    name="TRL Calibration",
    original_number=21,
    category="Metrology & Calibration",
    implementation_status="requires_external_standards",
    requires_domain="frequency",
    input_lane="freq_complex",
    role="calibration",
    output_kind="processed_signal",
    regularizer="none",
    principle="Error boxes from Thru, Reflect, Line (eigenvalue problem)",
    requires_geometry=False,
    requires_calibration_standards=True,
    compute_cost="low",
    documentation={
        "physical_intuition": "Uses a Thru, an unknown-but-symmetric Reflect and one or more Lines to solve the error boxes without fully known standards.",
        "math_summary": "T_line T_thru^-1 eigen-decomposition -> error boxes; multiline-TRL for broadband",
        "symbols": "T: cascade (T-) matrices",
        "assumptions": "Line lengths differ by 20-160 deg of phase; same line impedance.",
        "pros_cons": "Pros: very accurate, self-calibrating standards. Cons: band-limited per line.",
        "complexity": "O(Nf)",
        "failure_modes": "Line phase near 0 or 180 deg makes the problem singular.",
    },
)

PARAMS: list[ParamSpec] = []


#: Shown in the GUI when the user tries to run this entry.
HOW_TO_RUN = "Needs measured calibration standards. Use Preprocessing -> Calibration & De-embedding dialog to load them (solver: mwi_lab/preprocessing/calibration.py)."


def apply(ds: MWIDataset, **params: Any) -> MWIDataset:
    raise NotImplementedError(HOW_TO_RUN)
