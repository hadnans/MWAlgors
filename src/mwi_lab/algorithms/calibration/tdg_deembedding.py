"""#22 Time-Domain Gating (for De-embedding).

Lane: Complex spectrum S(f) | Role: Calibration & metrology | Output: Processed dataset (signals)

Principle: S_g(f) = FFT{g(t) IFFT{S(f)}}

Gates out the fixture/connector reflections in time and transforms back, giving gated
S-parameters at the DUT reference plane.

Assumptions: Fixture and DUT responses separated by > ~100 ps (more than the pulse width).
Failure modes: Overlapping fixture/DUT responses; hard gates causing spectral ripple.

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
    algorithm_id="tdg_deembedding",
    name="Time-Domain Gating (for De-embedding)",
    original_number=22,
    category="Metrology & Calibration",
    implementation_status="implemented",
    requires_domain="time",
    input_lane="freq_complex",
    role="calibration",
    output_kind="processed_signal",
    regularizer="none",
    principle="S_g(f) = FFT{g(t) IFFT{S(f)}}",
    requires_geometry=False,
    compute_cost="low",
    documentation={
        "physical_intuition": "Gates out the fixture/connector reflections in time and transforms back, giving gated S-parameters at the DUT reference plane.",
        "math_summary": "S_g(f) = FFT{ g(t) s(t) }, s(t) = IFFT{S(f)}",
        "symbols": "g(t): gate around the DUT response",
        "assumptions": "Fixture and DUT responses separated by > ~100 ps (more than the pulse width).",
        "pros_cons": "Pros: no calibration standards needed. Cons: only partial information; truncation errors at band edges.",
        "complexity": "O(M Nf log Nf)",
        "failure_modes": "Overlapping fixture/DUT responses; hard gates causing spectral ripple.",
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
    return apply_time_gate(
        ds, t0, t1, gate_type=gate_type, taper_fraction=taper_fraction, shape=shape, return_gated_S=True  # type: ignore[arg-type]
    )
