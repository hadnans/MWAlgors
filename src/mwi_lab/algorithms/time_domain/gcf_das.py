"""Generalized Coherence Factor DAS (GCF-DAS).

Lane: Time traces s(t) | Role: Imaging (qualitative) | Output: Qualitative energy / focus map

Principle: GCF = local_mean(CF), I = GCF * I_DAS

Smooths the coherence factor over a spatial neighborhood to reduce speckle/variance.

Assumptions: 2D imaging grid.
Failure modes: Large smoothing radius blurs small clutter suppression.

Shared kernel: ``run_cf_das`` lives in ``cf_das.py``; this file only sets different defaults.

How to edit: change the math in the kernel / ``run()`` below; add or change a knob in ``PARAMS``
(the GUI form updates itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.algorithms.time_domain.cf_das import run_cf_das

KIND = "image"

SPEC = AlgorithmManifest(
    algorithm_id="gcf_das",
    name="Generalized Coherence Factor DAS (GCF-DAS)",
    original_number=None,
    category="Beamforming",
    implementation_status="implemented",
    requires_domain="time",
    input_lane="time_traces",
    role="reconstruction",
    output_kind="qualitative_map",
    regularizer="none",
    regularization_param=None,
    psf_kind="effective",
    principle="GCF = local_mean(CF), I = GCF * I_DAS",
    min_channels=2,
    documentation={
        "physical_intuition": "Smooths the coherence factor over a spatial neighborhood to reduce speckle/variance.",
        "math_summary": "GCF = local_mean(CF), I = GCF * I_DAS",
        "symbols": "generalized_radius: neighborhood radius in pixels",
        "assumptions": "2D imaging grid.",
        "pros_cons": "Pros: more stable than raw CF. Cons: slight spatial smoothing of CF mask.",
        "complexity": "O(P * M)",
        "failure_modes": "Large smoothing radius blurs small clutter suppression.",
    },
)

PARAMS = [
    ParamSpec("generalized_radius", "int", 1, min=0, max=10, step=1, unit="px", help="GCF smoothing radius of the coherence factor; 0 = plain CF."),
]


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    return run_cf_das(ds, domain, **params)
