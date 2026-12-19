"""#18 Time Domain Gating (TDG).

Lane: Time traces s(t) | Role: Preprocessing | Output: Processed dataset (signals)

Principle: s_g(t) = g(t) s(t); optional S_g(f) = FFT{s_g}

Keeps (or removes) only the echoes that arrive inside a chosen time window, e.g. to drop antenna
ringing or the skin reflection.

Assumptions: Wanted and unwanted echoes are separated in time by more than the pulse width ~1/B.
Failure modes: Gate too narrow cuts target energy; hard edges create sinc ringing in S(f).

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
    algorithm_id="tdg",
    name="Time Domain Gating (TDG)",
    original_number=18,
    category="Time-Domain Analysis",
    implementation_status="implemented",
    requires_domain="time",
    input_lane="time_traces",
    role="preprocessing",
    output_kind="processed_signal",
    regularizer="none",
    principle="s_g(t) = g(t) s(t); optional S_g(f) = FFT{s_g}",
    requires_geometry=False,
    compute_cost="low",
    documentation={
        "physical_intuition": "Keeps (or removes) only the echoes that arrive inside a chosen time window, e.g. to drop antenna ringing or the skin reflection.",
        "math_summary": "s_g(t) = g(t) s(t), g = Tukey or rectangular window on [t_start, t_stop]",
        "symbols": "g(t): gate, s(t): time trace",
        "assumptions": "Wanted and unwanted echoes are separated in time by more than the pulse width ~1/B.",
        "pros_cons": "Pros: simple, strong clutter reduction. Cons: hard gates ring; overlapping echoes cannot be separated.",
        "complexity": "O(M Nt)",
        "failure_modes": "Gate too narrow cuts target energy; hard edges create sinc ringing in S(f).",
    },
)

PARAMS = [
    ParamSpec("t_start_ns", "float", 0.0, min=-1e6, max=1e6, step=0.1, unit="ns", help="Gate start time."),
    ParamSpec("t_stop_ns", "float", 0.0, min=-1e6, max=1e6, step=0.1, unit="ns", help="Gate stop time; 0 or <= start = end of the record."),
    ParamSpec("gate_type", "choice", "bandpass", choices=("bandpass", "notch"), help="bandpass keeps the window; notch removes it."),
    ParamSpec("taper_fraction", "float", 0.25, min=0.0, max=1.0, step=0.05, help="Tukey taper fraction (smooth edges -> fewer ringing artifacts)."),
    ParamSpec("shape", "choice", "tukey", choices=("tukey", "hard"), help="Smooth Tukey gate or hard rectangular gate."),
]


def _gate_bounds(ds: MWIDataset, t_start_ns: float, t_stop_ns: float) -> tuple[float, float]:
    if ds.time is None:
        raise ValueError("Time gating requires time_signals (run Frequency -> Time first).")
    t0 = t_start_ns * 1e-9
    t1 = t_stop_ns * 1e-9
    if t1 <= t0:
        t1 = float(ds.time[-1])
    return t0, t1


def apply(
    ds: MWIDataset,
    t_start_ns: float = 0.0,
    t_stop_ns: float = 0.0,
    gate_type: str = "bandpass",
    taper_fraction: float = 0.25,
    shape: str = "tukey",
) -> MWIDataset:
    t0, t1 = _gate_bounds(ds, t_start_ns, t_stop_ns)
    return apply_time_gate(ds, t0, t1, gate_type=gate_type, taper_fraction=taper_fraction, shape=shape)  # type: ignore[arg-type]
