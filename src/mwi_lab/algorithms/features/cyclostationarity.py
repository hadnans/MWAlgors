"""#28 Cyclostationarity Analysis.

Lane: Time traces s(t) | Role: Feature extraction | Output: Feature arrays / analysis curves

Principle: R_x^alpha(tau) = < x(t+tau) x*(t) e^{-j 2 pi alpha t} >

Looks for periodic statistics (e.g. breathing, rotation, modulation) hidden in a signal by
correlating it with frequency-shifted copies of itself.

Assumptions: Long enough slow-time record with repeated frames.
Failure modes: Short records; non-periodic targets.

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
from mwi_lab.algorithms.signal.features import cyclostationarity_analysis

KIND = "analysis"

SPEC = AlgorithmManifest(
    algorithm_id="cyclostationarity",
    name="Cyclostationarity Analysis",
    original_number=28,
    category="Feature Extraction",
    implementation_status="implemented",
    requires_domain="time",
    input_lane="time_traces",
    role="feature_extraction",
    output_kind="features",
    regularizer="none",
    principle="R_x^alpha(tau) = < x(t+tau) x*(t) e^{-j 2 pi alpha t} >",
    requires_geometry=False,
    compute_cost="low",
    documentation={
        "physical_intuition": "Looks for periodic statistics (e.g. breathing, rotation, modulation) hidden in a signal by correlating it with frequency-shifted copies of itself.",
        "math_summary": "Cyclic autocorrelation R^alpha(tau); cyclic profile = max_tau |FFT_tau R^alpha|",
        "symbols": "alpha: cycle frequency, tau: lag",
        "assumptions": "Long enough slow-time record with repeated frames.",
        "pros_cons": "Pros: separates periodic targets from stationary noise. Cons: needs many periods.",
        "complexity": "O(N_alpha N_lag N)",
        "failure_modes": "Short records; non-periodic targets.",
    },
)

PARAMS = [
    ParamSpec("channel", "int", 0, min=0, max=100000, step=1, help="Channel analyzed."),
    ParamSpec("max_lag", "int", 32, min=1, max=1024, step=1, help="Maximum lag (samples)."),
    ParamSpec("n_alpha", "int", 32, min=4, max=1024, step=4, help="Number of cycle frequencies evaluated."),
]


def analyze(ds: MWIDataset, channel: int = 0, max_lag: int = 32, n_alpha: int = 32) -> dict[str, Any]:
    if ds.time_signals is None or ds.time is None or ds.time.size < 2:
        raise ValueError("Cyclostationarity analysis requires time_signals (run Frequency -> Time first).")
    ch = min(max(0, channel), ds.time_signals.shape[0] - 1)
    fs = 1.0 / float(ds.time[1] - ds.time[0])
    out = cyclostationarity_analysis(ds.time_signals[ch], fs, max_lag=max_lag, n_alpha=n_alpha)
    prof = np.asarray(out["cyclic_profile"], dtype=np.float64)
    alphas = np.asarray(out["cycle_frequencies_hz"], dtype=np.float64)
    i_pk = int(np.argmax(prof[1:]) + 1) if prof.size > 1 else 0
    return {
        "title": f"Cyclic profile (channel {ch})",
        "x": alphas, "x_label": "Cycle frequency", "x_unit": "Hz",
        "curves": {"cyclic profile": prof}, "y_label": "Cyclic energy", "y_unit": "",
        "summary": {"strongest cycle frequency [Hz]": float(alphas[i_pk]) if alphas.size else 0.0},
        "raw": out,
    }
