"""Robust Capon Beamforming.

Lane: Time traces s(t) | Role: Imaging (qualitative) | Output: Qualitative energy / focus map

Principle: I_RC(r) = 1 / (a^H (R + (delta + eps) I)^{-1} a)

MVDR with stronger uncertainty-set diagonal loading to prevent target self-nulling.

Assumptions: Same as MVDR, tolerant to mild steering mismatch.
Failure modes: Very large mismatch still degrades focus.

Shared kernel: ``run_mvdr`` lives in ``mvdr.py``; this file only sets different defaults.

How to edit: change the math in the kernel / ``run()`` below; add or change a knob in ``PARAMS``
(the GUI form updates itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.algorithms.time_domain.mvdr import run_mvdr

KIND = "image"

SPEC = AlgorithmManifest(
    algorithm_id="robust_capon",
    name="Robust Capon Beamforming",
    original_number=None,
    category="Beamforming",
    implementation_status="implemented",
    requires_domain="time",
    input_lane="time_traces",
    role="reconstruction",
    output_kind="qualitative_map",
    regularizer="diagonal_loading",
    regularization_param="robust_uncertainty_eps",
    psf_kind="effective",
    principle="I_RC(r) = 1 / (a^H (R + (delta + eps) I)^{-1} a)",
    requires_complex_phase=True,
    min_channels=2,
    compute_cost="high",
    documentation={
        "physical_intuition": "MVDR with stronger uncertainty-set diagonal loading to prevent target self-nulling.",
        "math_summary": "I_RC(r) = 1 / (a^H (R + (delta + eps) I)^{-1} a)",
        "symbols": "robust_uncertainty_eps: steering uncertainty loading",
        "assumptions": "Same as MVDR, tolerant to mild steering mismatch.",
        "pros_cons": "Pros: mitigates self-nulling. Cons: trades some resolution vs ideal MVDR.",
        "complexity": "O(P * M^3)",
        "failure_modes": "Very large mismatch still degrades focus.",
    },
)

PARAMS = [
    ParamSpec("diagonal_loading", "float", 0.05, min=0.0, max=10.0, step=0.01, help="Regularizer delta, as a fraction of trace(R)/M. Larger = more robust, wider mainlobe (DAS-like).", log_scale=True),
    ParamSpec("window_half_samples", "int", 4, min=1, max=64, step=1, unit="samples", help="Half-length of the local time window used around each delay."),
    ParamSpec("forward_backward", "bool", True, help="Forward-backward averaging of the covariance (decorrelates coherent echoes)."),
    ParamSpec("robust_uncertainty_eps", "float", 0.15, min=0.0, max=5.0, step=0.01, help="Robust Capon steering-uncertainty radius (extra loading)."),
    ParamSpec("chunk_pixels", "int", 512, min=16, max=16384, step=64, unit="px", help="Pixels per batched covariance solve (memory vs speed)."),
]


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    return run_mvdr(ds, domain, **params)
