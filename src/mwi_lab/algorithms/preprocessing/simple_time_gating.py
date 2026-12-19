"""#34 Simple Time-Gating.

Lane: Time traces s(t) | Role: Preprocessing | Output: Processed dataset (signals)

Principle: s(t) = 0 for t < t_cut (early-time / coupling removal)

Zeroes the early part of every trace, where antenna coupling and the skin reflection live, so
later (deeper) echoes dominate the image.

Assumptions: All clutter arrives before t_cut and all targets after it.
Failure modes: t_cut too late removes shallow targets; hard edge rings.

Entry point: ``apply(ds, **params) -> MWIDataset`` (the GUI pushes the result as a new dataset step).
How to edit: change the function below; add or change a knob in ``PARAMS`` (the GUI form updates
itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.preprocessing.time_domain import apply_time_gate

KIND = "transform"

SPEC = AlgorithmManifest(
    algorithm_id="simple_time_gating",
    name="Simple Time-Gating",
    original_number=34,
    category="Clutter Suppression",
    implementation_status="implemented",
    requires_domain="time",
    input_lane="time_traces",
    role="preprocessing",
    output_kind="processed_signal",
    regularizer="none",
    principle="s(t) = 0 for t < t_cut (early-time / coupling removal)",
    requires_geometry=False,
    compute_cost="low",
    documentation={
        "physical_intuition": "Zeroes the early part of every trace, where antenna coupling and the skin reflection live, so later (deeper) echoes dominate the image.",
        "math_summary": "s_g(t) = s(t) * 1[t >= t_cut]",
        "symbols": "t_cut: cut time",
        "assumptions": "All clutter arrives before t_cut and all targets after it.",
        "pros_cons": "Pros: trivial, fast. Cons: shallow targets inside the cut are lost.",
        "complexity": "O(M Nt)",
        "failure_modes": "t_cut too late removes shallow targets; hard edge rings.",
    },
)

PARAMS = [
    ParamSpec("t_cut_ns", "float", 1.0, min=0.0, max=1e6, step=0.1, unit="ns", help="Everything before this time is removed."),
    ParamSpec("shape", "choice", "hard", choices=("hard", "tukey"), help="Hard cut or smooth Tukey edge."),
]


def apply(ds: MWIDataset, t_cut_ns: float = 1.0, shape: str = "hard") -> MWIDataset:
    if ds.time is None:
        raise ValueError("Simple time-gating requires time_signals (run Frequency -> Time first).")
    t0 = float(ds.time[0])
    return apply_time_gate(ds, t0, t_cut_ns * 1e-9, gate_type="notch", taper_fraction=0.1, shape=shape)  # type: ignore[arg-type]
