"""Weighted DAS Beamforming.

Lane: Time traces s(t) | Role: Imaging (qualitative) | Output: Qualitative energy / focus map

Principle: I_WDAS(r) = |sum_m w_m(r) s_m(tau_m(r))|^2

DAS with geometric spreading compensation sqrt(R_tx*R_rx), attenuation, or aperture apodization.

Assumptions: Same as DAS with approximate path-loss model.
Failure modes: Over-amplifies far-field noise when SNR is low.

Shared kernel: ``run_das`` lives in ``das.py``; this file only sets different defaults.

How to edit: change the math in the kernel / ``run()`` below; add or change a knob in ``PARAMS``
(the GUI form updates itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.algorithms.time_domain.das import run_das

KIND = "image"

SPEC = AlgorithmManifest(
    algorithm_id="weighted_das",
    name="Weighted DAS Beamforming",
    original_number=None,
    category="Beamforming",
    implementation_status="implemented",
    requires_domain="time",
    input_lane="time_traces",
    role="reconstruction",
    output_kind="qualitative_map",
    regularizer="none",
    regularization_param=None,
    psf_kind="linear",
    principle="I_WDAS(r) = |sum_m w_m(r) s_m(tau_m(r))|^2",
    documentation={
        "physical_intuition": "DAS with geometric spreading compensation sqrt(R_tx*R_rx), attenuation, or aperture apodization.",
        "math_summary": "I_WDAS(r) = |sum_m w_m(r) s_m(tau_m(r))|^2",
        "symbols": "w_m: radial/attenuation/Hann weight",
        "assumptions": "Same as DAS with approximate path-loss model.",
        "pros_cons": "Pros: balances deep vs shallow targets. Cons: amplifies noise at large R if unchecked.",
        "complexity": "O(P * M)",
        "failure_modes": "Over-amplifies far-field noise when SNR is low.",
    },
)

PARAMS = [
    ParamSpec("weighting", "choice", "radial_spreading", choices=("uniform", "radial_spreading", "hann_apodized"), help="Per-channel weight: uniform, sqrt(R_tx R_rx) geometric spreading, or Hann aperture apodization (lower sidelobes, wider mainlobe)."),
    ParamSpec("attenuation_alpha", "float", 0.0, min=0, max=500, step=1, unit="Np/m", help="Path-loss compensation exp(+alpha (R_tx + R_rx)); 0 = off."),
]


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    return run_das(ds, domain, **params)
