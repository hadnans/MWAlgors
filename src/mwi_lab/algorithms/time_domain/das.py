"""#1 Delay-and-Sum (DAS) Beamforming.

Lane: Time traces s(t) | Role: Imaging (qualitative) | Output: Qualitative energy / focus map

Principle: I_DAS(r) = |sum_m w_m(r) s_m(tau_m(r))|^2, tau_m = (R_tx + R_rx)/v

Tests each pixel by fetching the time-aligned echoes across all channels, summing, and squaring.

Assumptions: Single scattering, straight rays, constant background velocity v.
Failure modes: Single loud clutter channel paints the entire image; wrong v causes radial shift and blur.

How to edit: change the math in the kernel / ``run()`` below; add or change a knob in ``PARAMS``
(the GUI form updates itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.algorithms._core.delays import compute_bistatic_delays, interpolate_traces_at_delays
from mwi_lab.algorithms._core.results import make_result

KIND = "image"

SPEC = AlgorithmManifest(
    algorithm_id="das",
    name="Delay-and-Sum (DAS) Beamforming",
    original_number=1,
    category="Beamforming",
    implementation_status="implemented",
    requires_domain="time",
    input_lane="time_traces",
    role="reconstruction",
    output_kind="qualitative_map",
    regularizer="none",
    regularization_param=None,
    psf_kind="linear",
    principle="I_DAS(r) = |sum_m w_m(r) s_m(tau_m(r))|^2, tau_m = (R_tx + R_rx)/v",
    documentation={
        "physical_intuition": "Tests each pixel by fetching the time-aligned echoes across all channels, summing, and squaring.",
        "math_summary": "I_DAS(r) = |sum_m w_m(r) s_m(tau_m(r))|^2, tau_m = (R_tx + R_rx)/v",
        "symbols": "s_m: time trace, tau_m: round-trip delay, v: speed in background",
        "assumptions": "Single scattering, straight rays, constant background velocity v.",
        "pros_cons": "Pros: fast, robust to small phase errors. Cons: auto-term clutter, wide mainlobe.",
        "complexity": "O(P * M)",
        "failure_modes": "Single loud clutter channel paints the entire image; wrong v causes radial shift and blur.",
    },
)

PARAMS = [
    ParamSpec("weighting", "choice", "uniform", choices=("uniform", "radial_spreading", "hann_apodized"), help="Per-channel weight: uniform, sqrt(R_tx R_rx) geometric spreading, or Hann aperture apodization (lower sidelobes, wider mainlobe)."),
    ParamSpec("attenuation_alpha", "float", 0.0, min=0, max=500, step=1, unit="Np/m", help="Path-loss compensation exp(+alpha (R_tx + R_rx)); 0 = off."),
]


def run_das(
    ds: MWIDataset,
    domain: ImagingDomain,
    weighting: Literal["uniform", "radial_spreading", "hann_apodized"] = "uniform",
    attenuation_alpha: float = 0.0,
) -> ReconstructionResult:
    """Algorithm #1: Delay-and-Sum (DAS) & Weighted DAS Beamforming."""
    if ds.time_signals is None or ds.time is None:
        raise ValueError("DAS requires time_signals and time axis.")
    tau, r_tx, r_rx = compute_bistatic_delays(ds, domain)
    samp = interpolate_traces_at_delays(ds.time_signals, ds.time, tau)

    notes: list[str] = []
    if weighting == "uniform":
        w = np.ones_like(r_tx, dtype=np.float64)
    elif weighting == "radial_spreading":
        w = np.sqrt(np.maximum(r_tx * r_rx, 1e-8))
    elif weighting == "hann_apodized":
        m = r_tx.shape[1]
        if m < 8:  # the taper is zero at both ends: of 3 paths only the middle one would count
            w = np.ones_like(r_tx, dtype=np.float64)
            notes.append(f"Hann weighting needs at least 8 paths and there are {m}: all paths count the same.")
        else:
            w = np.hanning(m)[None, :] * np.ones((r_tx.shape[0], 1))
    else:
        raise ValueError(f"Unknown weighting: {weighting}")

    if attenuation_alpha > 0.0:
        w = w * np.exp(attenuation_alpha * (r_tx + r_rx))

    coherent_sum = np.sum(w * samp, axis=1)
    intensity = np.abs(coherent_sum) ** 2
    algo_id = "das" if weighting == "uniform" and attenuation_alpha == 0.0 else "weighted_das"
    algo_name = "Delay-and-Sum (DAS)" if algo_id == "das" else "Weighted DAS"
    return make_result(
        algo_id,
        algo_name,
        domain,
        ds,
        intensity,
        {"weighting": weighting, "attenuation_alpha": attenuation_alpha},
        warnings=notes,
        complex_image=coherent_sum if np.iscomplexobj(coherent_sum) else None,
    )


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    return run_das(ds, domain, **params)
