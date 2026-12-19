"""#19 Pulse Compression (Matched Filter).

Lane: Time traces s(t) | Role: Preprocessing | Output: Processed dataset (signals)

Principle: y(t) = s(t) * h*(-t)  (correlation with the reference pulse)

Correlates each trace with the transmitted (or average) pulse, compressing long/chirped pulses
into sharp peaks and maximizing SNR.

Assumptions: Known or estimable reference waveform; linear, time-invariant channel.
Failure modes: Wrong reference pulse; dispersion smears the compressed peak.

Entry point: ``apply(ds, **params) -> MWIDataset`` (the GUI pushes the result as a new dataset step).
How to edit: change the function below; add or change a knob in ``PARAMS`` (the GUI form updates
itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.preprocessing.time_domain import pulse_compression_matched_filter

KIND = "transform"

SPEC = AlgorithmManifest(
    algorithm_id="pulse_compression",
    name="Pulse Compression (Matched Filter)",
    original_number=19,
    category="Time-Domain Analysis",
    implementation_status="implemented",
    requires_domain="time",
    input_lane="time_traces",
    role="preprocessing",
    output_kind="processed_signal",
    regularizer="none",
    principle="y(t) = s(t) * h*(-t)  (correlation with the reference pulse)",
    requires_geometry=False,
    compute_cost="low",
    documentation={
        "physical_intuition": "Correlates each trace with the transmitted (or average) pulse, compressing long/chirped pulses into sharp peaks and maximizing SNR.",
        "math_summary": "y(t) = IFFT{ S(f) H*(f) }",
        "symbols": "h(t): reference waveform, H: its spectrum",
        "assumptions": "Known or estimable reference waveform; linear, time-invariant channel.",
        "pros_cons": "Pros: optimal SNR for white noise. Cons: range sidelobes unless weighted.",
        "complexity": "O(M Nt log Nt)",
        "failure_modes": "Wrong reference pulse; dispersion smears the compressed peak.",
    },
)

PARAMS = [
    ParamSpec("reference", "choice", "mean", choices=("mean", "channel"), help="Reference pulse: mean of all channels, or one channel."),
    ParamSpec("reference_channel", "int", 0, min=0, max=100000, step=1, help="Channel used when reference = channel."),
]


def apply(ds: MWIDataset, reference: str = "mean", reference_channel: int = 0) -> MWIDataset:
    if ds.time_signals is None:
        raise ValueError("Pulse compression requires time_signals (run Frequency -> Time first).")
    ref = None
    if reference == "channel":
        ref = ds.time_signals[min(max(0, reference_channel), ds.time_signals.shape[0] - 1)]
    return pulse_compression_matched_filter(ds, reference_waveform=ref)
