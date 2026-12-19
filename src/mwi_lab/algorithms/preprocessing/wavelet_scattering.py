"""#27 Wavelet Scattering & DWT Denoising.

Lane: Time traces s(t) | Role: Preprocessing | Output: Processed dataset (signals)

Principle: s_hat = IDWT{ soft_threshold(DWT{s}, sigma sqrt(2 ln N)) }

Splits each trace into wavelet scales, shrinks the small (noise) coefficients and rebuilds the
trace; the same filterbank gives scattering features for classifiers.

Assumptions: Noise is white-ish and the signal is sparse in the wavelet basis.
Failure modes: Too many levels / too strong threshold removes weak echoes.

Entry point: ``apply(ds, **params) -> MWIDataset`` (the GUI pushes the result as a new dataset step).
How to edit: change the function below; add or change a knob in ``PARAMS`` (the GUI form updates
itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.algorithms.signal.features import wavelet_denoise_dataset

KIND = "transform"

SPEC = AlgorithmManifest(
    algorithm_id="wavelet_scattering",
    name="Wavelet Scattering & DWT Denoising",
    original_number=27,
    category="Feature Extraction",
    implementation_status="implemented",
    requires_domain="time",
    input_lane="time_traces",
    role="preprocessing",
    output_kind="processed_signal",
    regularizer="none",
    principle="s_hat = IDWT{ soft_threshold(DWT{s}, sigma sqrt(2 ln N)) }",
    requires_geometry=False,
    compute_cost="low",
    documentation={
        "physical_intuition": "Splits each trace into wavelet scales, shrinks the small (noise) coefficients and rebuilds the trace; the same filterbank gives scattering features for classifiers.",
        "math_summary": "VisuShrink: threshold = sigma sqrt(2 ln N), sigma = MAD(detail_1)/0.6745",
        "symbols": "DWT: discrete wavelet transform, sigma: noise level",
        "assumptions": "Noise is white-ish and the signal is sparse in the wavelet basis.",
        "pros_cons": "Pros: removes noise without blurring sharp echoes. Cons: threshold choice matters.",
        "complexity": "O(M Nt)",
        "failure_modes": "Too many levels / too strong threshold removes weak echoes.",
    },
)

PARAMS = [
    ParamSpec("wavelet", "choice", "db4", choices=("db4", "db8", "sym8", "coif3", "haar"), help="Mother wavelet."),
    ParamSpec("level", "int", 3, min=1, max=10, step=1, help="Decomposition levels."),
]


def apply(ds: MWIDataset, wavelet: str = "db4", level: int = 3) -> MWIDataset:
    if ds.time_signals is None:
        raise ValueError("Wavelet denoising requires time_signals (run Frequency -> Time first).")
    return wavelet_denoise_dataset(ds, wavelet=wavelet, level=level)
