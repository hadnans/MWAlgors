"""#37 Background Subtraction.

Lane: Time traces s(t) | Role: Preprocessing | Output: Processed dataset (signals)

Principle: s_m(t) - b(t), b = mean_m s_m (or empty-scene reference, or neighbour)

Removes the part of the signal that is common to all channels (skin, coupling), leaving the
target echoes that differ between channels.

Assumptions: Clutter is common-mode across channels (or an empty-scene scan exists).
Failure modes: Array irregularities break the common-mode assumption; centred targets attenuated.

Entry point: ``apply(ds, **params) -> MWIDataset`` (the GUI pushes the result as a new dataset step).
How to edit: change the function below; add or change a knob in ``PARAMS`` (the GUI form updates
itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.preprocessing.time_domain import subtract_time_background

KIND = "transform"

SPEC = AlgorithmManifest(
    algorithm_id="background_subtraction",
    name="Background Subtraction",
    original_number=37,
    category="Clutter Suppression",
    implementation_status="implemented",
    requires_domain="time",
    input_lane="time_traces",
    role="preprocessing",
    output_kind="processed_signal",
    regularizer="none",
    principle="s_m(t) - b(t), b = mean_m s_m (or empty-scene reference, or neighbour)",
    requires_geometry=False,
    compute_cost="low",
    documentation={
        "physical_intuition": "Removes the part of the signal that is common to all channels (skin, coupling), leaving the target echoes that differ between channels.",
        "math_summary": "spatial_average: s_m - mean_k s_k; empty_reference: s_m - s_m^ref; rotational: s_m - s_{m+1}",
        "symbols": "s_m: trace of channel m",
        "assumptions": "Clutter is common-mode across channels (or an empty-scene scan exists).",
        "pros_cons": "Pros: the single biggest SCR improvement. Cons: centred/symmetric targets are partly removed.",
        "complexity": "O(M Nt)",
        "failure_modes": "Array irregularities break the common-mode assumption; centred targets attenuated.",
    },
)

PARAMS = [
    ParamSpec("mode", "choice", "spatial_average", choices=("spatial_average", "empty_reference", "rotational_differential"), help="How the background is estimated."),
    ParamSpec("step_shift", "int", 1, min=1, max=1000, step=1, help="Channel shift for the rotational differential mode."),
]


def apply(ds: MWIDataset, mode: str = "spatial_average", step_shift: int = 1) -> MWIDataset:
    return subtract_time_background(ds, mode=mode, step_shift=step_shift)  # type: ignore[arg-type]
