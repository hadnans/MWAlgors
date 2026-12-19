"""#NN My New Algorithm  (copy this file into the folder of its INPUT LANE, then rename it).

Lane: <time_traces | freq_complex | multistatic_K | image | features | any> | Role: <role> | Output: <kind>

Principle: one line of math, e.g.  I(r) = |sum_m s_m(tau_m(r))|^2

Why it works (2-3 sentences), assumptions, and how it fails.

How to edit: change the math in ``run_my_algorithm`` below; add a knob = add a ``ParamSpec`` to
``PARAMS`` plus a keyword argument with the same name (the GUI form updates itself).
Checklist: CONTRIBUTING_ALGORITHMS.md. This file is NOT discovered (it lives outside the plugin folders).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mwi_lab.algorithms._core.results import make_result
from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain

#: image (run) | transform (apply -> MWIDataset) | analysis (analyze -> dict) | postprocess (process) | unavailable
KIND = "image"

SPEC = AlgorithmManifest(
    algorithm_id="my_algorithm",          # unique, snake_case; used in pipelines, CLI and sessions
    name="My New Algorithm",
    original_number=None,                 # Qwen number 1..39, or None for an extension
    category="Beamforming",
    implementation_status="implemented",  # never "implemented" for KIND = "unavailable"
    requires_domain="time",               # time | frequency | multistatic | image | feature | any
    input_lane="time_traces",             # what data it reads (GUI chip colour); see _core/spec.py LANES
    role="reconstruction",                # where it sits in the workflow; see _core/spec.py ROLES
    output_kind="qualitative_map",
    regularizer="none",                   # e.g. "tikhonov" + regularization_param="reg_lambda"
    regularization_param=None,
    psf_kind="linear",                    # linear | effective | resolution_kernel | none (PSF tab)
    principle="I(r) = |sum_m s_m(tau_m(r))|^2",
    requires_complex_phase=False,
    compute_cost="low",
    documentation={
        "physical_intuition": "What the algorithm does, in words.",
        "math_summary": "The formula.",
        "symbols": "s_m: time trace, tau_m: delay",
        "assumptions": "Single scattering, known velocity.",
        "pros_cons": "Pros: ... Cons: ...",
        "complexity": "O(P * M)",
        "failure_modes": "When it breaks.",
    },
)

PARAMS = [
    ParamSpec("gain", "float", 1.0, min=0.0, max=10.0, step=0.1, help="Example knob shown in the GUI form."),
    ParamSpec("mode", "choice", "fast", choices=("fast", "accurate"), help="Example choice knob."),
]


def run_my_algorithm(ds: MWIDataset, domain: ImagingDomain, gain: float = 1.0, mode: str = "fast") -> ReconstructionResult:
    """The kernel: pure numpy on the dataset, returns a ReconstructionResult via make_result()."""
    if ds.time_signals is None or ds.time is None:
        raise ValueError("My algorithm needs time traces: run Frequency -> Time first.")
    intensity = np.zeros(domain.points.shape[0]) * gain  # one value per pixel [P]; replace with the real math
    return make_result(SPEC.algorithm_id, SPEC.name, domain, ds, intensity, {"gain": gain, "mode": mode})


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry (merged PARAMS defaults + user values)."""
    return run_my_algorithm(ds, domain, **params)


# Optional: closed-form PSF expectations shown next to the measured PSF in the PSF tab.
# def psf_theory(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> dict[str, float]:
#     return {"axial_fwhm_m": ...}
