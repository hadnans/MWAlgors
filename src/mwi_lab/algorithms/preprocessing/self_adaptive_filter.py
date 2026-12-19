"""#39 Self-Adaptive Filter (Wavelet + NLMS).

Lane: Time traces s(t) | Role: Preprocessing | Output: Processed dataset (signals)

Principle: w <- w + mu e x / (||x||^2 + eps), e = d_wavelet - w^T x

An NLMS adaptive FIR filter learns to reproduce a wavelet-denoised version of each trace,
tracking slowly changing clutter and noise.

Assumptions: Reference (denoised) signal is a good target; slowly varying statistics.
Failure modes: mu too large diverges; too small never converges.

Entry point: ``apply(ds, **params) -> MWIDataset`` (the GUI pushes the result as a new dataset step).
How to edit: change the function below; add or change a knob in ``PARAMS`` (the GUI form updates
itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.algorithms.signal.features import self_adaptive_wavelet_lms

KIND = "transform"

SPEC = AlgorithmManifest(
    algorithm_id="self_adaptive_filter",
    name="Self-Adaptive Filter (Wavelet + NLMS)",
    original_number=39,
    category="Clutter Suppression",
    implementation_status="implemented",
    requires_domain="time",
    input_lane="time_traces",
    role="preprocessing",
    output_kind="processed_signal",
    regularizer="none",
    principle="w <- w + mu e x / (||x||^2 + eps), e = d_wavelet - w^T x",
    requires_geometry=False,
    compute_cost="low",
    documentation={
        "physical_intuition": "An NLMS adaptive FIR filter learns to reproduce a wavelet-denoised version of each trace, tracking slowly changing clutter and noise.",
        "math_summary": "NLMS: w_{n+1} = w_n + mu e_n x_n / (x_n^T x_n + eps), reference d = wavelet-denoised s",
        "symbols": "w: filter taps, mu: step size, e: error",
        "assumptions": "Reference (denoised) signal is a good target; slowly varying statistics.",
        "pros_cons": "Pros: adaptive, online. Cons: convergence transient at the start of each trace.",
        "complexity": "O(M Nt L)",
        "failure_modes": "mu too large diverges; too small never converges.",
    },
)

PARAMS = [
    ParamSpec("filter_order", "int", 8, min=1, max=256, step=1, help="Number of FIR taps."),
    ParamSpec("step_mu", "float", 0.2, min=0.001, max=2.0, step=0.01, help="NLMS step size (0 < mu < 2)."),
    ParamSpec("wavelet", "choice", "db4", choices=("db4", "db8", "sym8", "coif3", "haar"), help="Wavelet used to build the reference signal."),
]


def apply(ds: MWIDataset, filter_order: int = 8, step_mu: float = 0.2, wavelet: str = "db4") -> MWIDataset:
    if ds.time_signals is None:
        raise ValueError("The self-adaptive filter requires time_signals (run Frequency -> Time first).")
    out = ds.copy()
    sig = ds.time_signals
    filt = np.zeros(sig.shape, dtype=np.float64)
    for ch in range(sig.shape[0]):
        filt[ch] = self_adaptive_wavelet_lms(np.real(sig[ch]), filter_order=filter_order, step_mu=step_mu, wavelet=wavelet)["filtered"]
    out.time_signals = filt
    out.time_signal_kind = "rf"
    out.provenance = "derived"
    out.processing_history.append(f"self_adaptive_filter(order={filter_order}, mu={step_mu})")
    return out
