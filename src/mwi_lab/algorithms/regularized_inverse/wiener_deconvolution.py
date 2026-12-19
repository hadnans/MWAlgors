"""Wiener Deconvolution of the Born operator.

Lane: Multistatic matrix K(f) | Role: Regularized inverse | Output: Quantitative contrast chi / permittivity

Principle: chi = (A^H A + NSR * I)^-1 A^H d

The Wiener filter is the minimum-mean-square-error linear inverse when signal and noise are white:
it is Tikhonov regularization whose lambda is the noise-to-signal power ratio (NSR). Each singular
mode is weighted by the filter factor sigma_n^2 / (sigma_n^2 + NSR).

Assumptions: Linear Born model, white noise with known (or guessed) NSR.
Failure modes: Underestimated NSR -> noise explosion; overestimated -> over-smoothed, low contrast.

Shared kernel: ``run_born_tikhonov`` lives in ``born_tikhonov.py``; this file maps NSR -> lambda and
labels the result as Wiener (previously the result was mislabelled "born_tikhonov").

How to edit: change the math in ``run()`` below; add or change a knob in ``PARAMS``
(the GUI form updates itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.algorithms.regularized_inverse.born_tikhonov import run_born_tikhonov
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain

KIND = "image"

SPEC = AlgorithmManifest(
    algorithm_id="wiener_deconvolution",
    name="Wiener Deconvolution",
    original_number=None,
    category="Inverse Scattering",
    implementation_status="implemented",
    requires_domain="multistatic",
    input_lane="multistatic_K",
    role="regularized_inverse",
    output_kind="quantitative_contrast",
    regularizer="wiener",
    regularization_param="noise_to_signal",
    psf_kind="resolution_kernel",
    principle="chi = (A^H A + NSR I)^-1 A^H d",
    requires_complex_phase=True,
    requires_multistatic=True,
    requires_forward_model=True,
    compute_cost="high",
    documentation={
        "physical_intuition": "MMSE linear inverse: Tikhonov with lambda equal to the noise-to-signal power ratio.",
        "math_summary": "chi = (A^H A + NSR I)^-1 A^H d; filter factor sigma^2 / (sigma^2 + NSR)",
        "symbols": "A: Born operator, d: scattered data, NSR: noise-to-signal power ratio",
        "assumptions": "Linear Born model; white signal and noise statistics.",
        "pros_cons": "Pros: principled lambda choice when the SNR is known. Cons: same blur as Tikhonov.",
        "complexity": "O(P^3) dense solve",
        "failure_modes": "Wrong NSR: too small -> noise explosion, too large -> over-smoothing.",
    },
)

PARAMS = [
    ParamSpec("noise_to_signal", "float", 0.05, min=1e-9, max=10.0, step=0.001, log_scale=True,
              help="Wiener noise-to-signal power ratio (the regularizer)."),
    ParamSpec("freq_index", "int", 0, min=-4096, max=4096, step=1,
              help="Frequency sample used (negative counts from the end: -1 = last)."),
    ParamSpec("n_freqs", "int", 1, min=1, max=256, step=1,
              help="Frequencies stacked into one linear system (1 = single frequency)."),
]


def run_wiener_deconvolution(
    ds: MWIDataset,
    domain: ImagingDomain,
    noise_to_signal: float = 0.05,
    freq_index: int = 0,
    n_freqs: int = 1,
) -> ReconstructionResult:
    res = run_born_tikhonov(ds, domain, reg_lambda=noise_to_signal, freq_index=freq_index, n_freqs=n_freqs)
    res.algorithm_id = "wiener_deconvolution"
    res.algorithm_name = "Wiener Deconvolution"
    res.config = {"noise_to_signal": noise_to_signal, "freq_index": freq_index, "n_freqs": n_freqs}
    if res.processing_history:
        res.processing_history[-1] = "run(wiener_deconvolution)"
    return res


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    return run_wiener_deconvolution(ds, domain, **params)
