"""#36 Coherence Factor DAS (CF-DAS).

Lane: Time traces s(t) | Role: Imaging (qualitative) | Output: Qualitative energy / focus map

Principle: CF = |sum s_m|^2 / (M * sum |s_m|^2), I = CF * I_DAS

Weights DAS intensity by the normalized channel agreement factor CF in [0, 1].

Assumptions: True scatterer echoes arrive coherently across channels.
Failure modes: Mis-estimated v causes CF -> 0 on true targets.

How to edit: change the math in the kernel / ``run()`` below; add or change a knob in ``PARAMS``
(the GUI form updates itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import uniform_filter

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.algorithms._core.delays import compute_bistatic_delays, interpolate_traces_at_delays
from mwi_lab.algorithms._core.results import make_result

KIND = "image"

#: Parameters this file fixes (they select this variant of the shared kernel).
FIXED = {'generalized_radius': 0}

SPEC = AlgorithmManifest(
    algorithm_id="cf_das",
    name="Coherence Factor DAS (CF-DAS)",
    original_number=36,
    category="Beamforming",
    implementation_status="implemented",
    requires_domain="time",
    input_lane="time_traces",
    role="reconstruction",
    output_kind="qualitative_map",
    regularizer="none",
    regularization_param=None,
    psf_kind="effective",
    principle="CF = |sum s_m|^2 / (M * sum |s_m|^2), I = CF * I_DAS",
    min_channels=2,
    documentation={
        "physical_intuition": "Weights DAS intensity by the normalized channel agreement factor CF in [0, 1].",
        "math_summary": "CF = |sum s_m|^2 / (M * sum |s_m|^2), I = CF * I_DAS",
        "symbols": "CF: coherence factor in [0, 1]",
        "assumptions": "True scatterer echoes arrive coherently across channels.",
        "pros_cons": "Pros: suppresses sidelobes dramatically. Cons: sensitive to velocity error.",
        "complexity": "O(P * M)",
        "failure_modes": "Mis-estimated v causes CF -> 0 on true targets.",
    },
)

PARAMS = [
]


def run_cf_das(
    ds: MWIDataset,
    domain: ImagingDomain,
    generalized_radius: int = 0,
) -> ReconstructionResult:
    """Algorithm #36a: Coherence Factor DAS (CF-DAS) and Generalized CF (GCF-DAS)."""
    if ds.time_signals is None or ds.time is None:
        raise ValueError("CF-DAS requires time_signals and time axis.")
    tau, _, _ = compute_bistatic_delays(ds, domain)
    samp = interpolate_traces_at_delays(ds.time_signals, ds.time, tau)  # [P, M]
    m = samp.shape[1]

    num = np.abs(np.sum(samp, axis=1)) ** 2
    den = m * np.sum(np.abs(samp) ** 2, axis=1) + 1e-18
    cf = np.clip(num / den, 0.0, 1.0)
    i_das = num

    if generalized_radius > 0 and len(domain.grid_shape) == 2:
        size = 2 * generalized_radius + 1
        cf_2d = cf.reshape(domain.grid_shape)
        cf = uniform_filter(cf_2d, size=size, mode="nearest").ravel()
        algo_id = "gcf_das"
        algo_name = "Generalized Coherence Factor DAS (GCF-DAS)"
    else:
        algo_id = "cf_das"
        algo_name = "Coherence Factor DAS (CF-DAS)"

    intensity = cf * i_das
    return make_result(
        algo_id,
        algo_name,
        domain,
        ds,
        intensity,
        {"generalized_radius": generalized_radius},
    )


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    return run_cf_das(ds, domain, **{**params, **FIXED})
