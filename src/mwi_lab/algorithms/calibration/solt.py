"""#20 SOLT Calibration.

Lane: Complex spectrum S(f) | Role: Calibration & metrology | Output: Processed dataset (signals)

Principle: 12-term error model from Short, Open, Load, Thru

Measures known Short/Open/Load/Thru standards to solve the VNA's systematic error terms, then
removes them from the DUT measurement.

Assumptions: Accurately known standard definitions.
Failure modes: Imperfect standard definitions; connector repeatability.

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
    algorithm_id="solt",
    name="SOLT Calibration",
    original_number=20,
    category="Metrology & Calibration",
    implementation_status="requires_external_standards",
    requires_domain="frequency",
    input_lane="freq_complex",
    role="calibration",
    output_kind="processed_signal",
    regularizer="none",
    principle="12-term error model from Short, Open, Load, Thru",
    requires_geometry=False,
    requires_calibration_standards=True,
    compute_cost="low",
    documentation={
        "physical_intuition": "Measures known Short/Open/Load/Thru standards to solve the VNA's systematic error terms, then removes them from the DUT measurement.",
        "math_summary": "S_meas = E_D + E_T S / (1 - E_S S) per port; Thru gives transmission terms",
        "symbols": "E_D directivity, E_S source match, E_T tracking",
        "assumptions": "Accurately known standard definitions.",
        "pros_cons": "Pros: industry standard, broadband. Cons: needs good standard models at high f.",
        "complexity": "O(Nf)",
        "failure_modes": "Imperfect standard definitions; connector repeatability.",
    },
)

PARAMS: list[ParamSpec] = []


#: Shown in the GUI when the user tries to run this entry.
HOW_TO_RUN = "Needs measured calibration standards. Use Preprocessing -> Calibration & De-embedding dialog to load them (solver: mwi_lab/preprocessing/calibration.py)."


def apply(ds: MWIDataset, **params: Any) -> MWIDataset:
    raise NotImplementedError(HOW_TO_RUN)
