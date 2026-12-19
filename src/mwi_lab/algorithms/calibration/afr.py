"""#24 Automatic Fixture Removal (AFR).

Lane: Complex spectrum S(f) | Role: Calibration & metrology | Output: Processed dataset (signals)

Principle: TDR-assisted fixture bisection

Combines a 2x-Thru (or 1x reflect) measurement with time-domain gating to characterize and
remove the fixture automatically.

Assumptions: Symmetric fixture; measured thru.
Failure modes: Overlapping fixture/DUT reflections.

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
    algorithm_id="afr",
    name="Automatic Fixture Removal (AFR)",
    original_number=24,
    category="Metrology & Calibration",
    implementation_status="requires_external_standards",
    requires_domain="frequency",
    input_lane="freq_complex",
    role="calibration",
    output_kind="processed_signal",
    regularizer="none",
    principle="TDR-assisted fixture bisection",
    requires_geometry=False,
    requires_calibration_standards=True,
    compute_cost="low",
    documentation={
        "physical_intuition": "Combines a 2x-Thru (or 1x reflect) measurement with time-domain gating to characterize and remove the fixture automatically.",
        "math_summary": "Fixture from gated 2x-Thru / reflect -> de-embed",
        "symbols": "—",
        "assumptions": "Symmetric fixture; measured thru.",
        "pros_cons": "Pros: automatic. Cons: symmetry and gating assumptions.",
        "complexity": "O(Nf log Nf)",
        "failure_modes": "Overlapping fixture/DUT reflections.",
    },
)

PARAMS: list[ParamSpec] = []


#: Shown in the GUI when the user tries to run this entry.
HOW_TO_RUN = "Needs measured calibration standards. Use Preprocessing -> Calibration & De-embedding dialog to load them (solver: mwi_lab/preprocessing/calibration.py)."


def apply(ds: MWIDataset, **params: Any) -> MWIDataset:
    raise NotImplementedError(HOW_TO_RUN)
