"""#17 Time-Domain Reflectometry (TDR).

Lane: Complex spectrum S(f) | Role: Preprocessing | Output: Feature arrays / analysis curves

Principle: rho(d) = IFFT{S11(f) W(f)}, d = v t / 2

Turns the reflection spectrum S11(f) into a reflection-vs-distance profile, so each impedance
step (connector, antenna feed, interface) shows up as a peak at its distance.

Assumptions: Calibrated S11; harmonic frequency grid for low-pass impulse/step modes (else band-pass
envelope).
Failure modes: Non-harmonic grid in step mode; wrong v shifts every distance.

Entry point: ``analyze(ds, **params) -> dict`` (title, x, curves, summary; plotted by the GUI).
How to edit: change the function below; add or change a knob in ``PARAMS`` (the GUI form updates
itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.preprocessing.time_conversion import run_tdr

KIND = "analysis"

SPEC = AlgorithmManifest(
    algorithm_id="tdr",
    name="Time-Domain Reflectometry (TDR)",
    original_number=17,
    category="Metrology & Calibration",
    implementation_status="implemented",
    requires_domain="frequency",
    input_lane="freq_complex",
    role="preprocessing",
    output_kind="features",
    regularizer="none",
    principle="rho(d) = IFFT{S11(f) W(f)}, d = v t / 2",
    requires_geometry=False,
    compute_cost="low",
    documentation={
        "physical_intuition": "Turns the reflection spectrum S11(f) into a reflection-vs-distance profile, so each impedance step (connector, antenna feed, interface) shows up as a peak at its distance.",
        "math_summary": "rho(t) = IFFT{S11(f) W(f)}; step mode integrates the impulse; d = v t / 2",
        "symbols": "S11: reflection coefficient, W: spectral window, v: propagation speed",
        "assumptions": "Calibrated S11; harmonic frequency grid for low-pass impulse/step modes (else band-pass envelope).",
        "pros_cons": "Pros: locates discontinuities, reference planes and fixture lengths. Cons: resolution v/(2B).",
        "complexity": "O(Nf log Nf)",
        "failure_modes": "Non-harmonic grid in step mode; wrong v shifts every distance.",
    },
)

PARAMS = [
    ParamSpec("step_mode", "bool", False, help="Step response (impedance profile) instead of impulse response. Needs a harmonic grid."),
    ParamSpec("pad_factor", "int", 8, min=1, max=64, step=1, help="Zero-padding factor (smoother curve, no new resolution)."),
    ParamSpec("window", "choice", "kaiser", choices=("none", "hann", "hamming", "kaiser", "tukey", "blackman"), help="Spectral window: sidelobes vs mainlobe width (the PSF trade-off)."),
]


def analyze(ds: MWIDataset, step_mode: bool = False, pad_factor: int = 8, window: str = "kaiser") -> dict[str, Any]:
    """Return the TDR reflection profile of the first channel vs distance."""
    out = run_tdr(ds, step_mode=step_mode, pad_factor=pad_factor, window=window)  # type: ignore[arg-type]
    prof = np.asarray(out["reflection_profile"], dtype=np.float64)
    d = np.asarray(out["distance_m"], dtype=np.float64)
    i_pk = int(np.argmax(np.abs(prof))) if prof.size else 0
    return {
        "title": "TDR reflection profile (channel 0)",
        "x": d, "x_label": "Distance", "x_unit": "m",
        "curves": {"|rho(d)|": np.abs(prof)},
        "y_label": "Reflection", "y_unit": "",
        "summary": {"strongest reflection at [m]": float(d[i_pk]) if d.size else float("nan")},
        "raw": out,
    }
