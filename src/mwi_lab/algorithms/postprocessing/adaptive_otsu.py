"""#29 Adaptive Thresholding Masking (Otsu).

Lane: Reconstructed image | Role: Post-processing | Output: Binary / labelled mask

Principle: t* = argmax_t w0(t) w1(t) (mu0(t) - mu1(t))^2 ; mask = I >= t*

Picks the threshold that best separates 'target' from 'background' pixels in the image histogram
and keeps only the target region.

Assumptions: Bimodal histogram (a target that is brighter than clutter).
Failure modes: Weak targets merged with clutter; strong clutter blobs kept.

Entry point: ``process(result, domain, **params) -> ReconstructionResult`` (applied to the last image).
How to edit: change the function below; add or change a knob in ``PARAMS`` (the GUI form updates
itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.postprocessing.blobs import otsu_threshold_2d

KIND = "postprocess"

SPEC = AlgorithmManifest(
    algorithm_id="adaptive_otsu",
    name="Adaptive Thresholding Masking (Otsu)",
    original_number=29,
    category="Clutter Suppression",
    implementation_status="implemented",
    requires_domain="image",
    input_lane="image",
    role="postprocessing",
    output_kind="mask",
    regularizer="none",
    principle="t* = argmax_t w0(t) w1(t) (mu0(t) - mu1(t))^2 ; mask = I >= t*",
    requires_geometry=False,
    compute_cost="low",
    documentation={
        "physical_intuition": "Picks the threshold that best separates 'target' from 'background' pixels in the image histogram and keeps only the target region.",
        "math_summary": "Otsu: maximize between-class variance of the normalized image histogram",
        "symbols": "w0, w1: class weights, mu0, mu1: class means",
        "assumptions": "Bimodal histogram (a target that is brighter than clutter).",
        "pros_cons": "Pros: parameter-free. Cons: fails on unimodal / multi-target histograms.",
        "complexity": "O(P)",
        "failure_modes": "Weak targets merged with clutter; strong clutter blobs kept.",
    },
)

PARAMS = [
    ParamSpec("n_bins", "int", 128, min=8, max=4096, step=8, help="Histogram bins."),
    ParamSpec("keep_intensity", "bool", True, help="Keep the intensity inside the mask (else output a 0/1 mask)."),
]


def process(result: ReconstructionResult, domain: ImagingDomain, n_bins: int = 128, keep_intensity: bool = True) -> ReconstructionResult:
    """Apply Otsu masking to an existing reconstruction (the last image result)."""
    import copy

    if result.normalized_image is None:
        result.finalize_representations()
    img = np.asarray(result.normalized_image, dtype=np.float64)
    thr = otsu_threshold_2d(img, n_bins=n_bins)
    mask = img >= thr
    out = copy.copy(result)
    out.algorithm_id = "adaptive_otsu"
    out.algorithm_name = f"Otsu mask of {result.algorithm_name}"
    out.complex_image = None
    out.magnitude = None
    out.intensity = (np.asarray(result.intensity) * mask) if keep_intensity and result.intensity is not None else mask.astype(np.float64)
    out.config = {"n_bins": n_bins, "keep_intensity": keep_intensity, "threshold": float(thr)}
    out.processing_history = list(result.processing_history) + ["adaptive_otsu"]
    out.finalize_representations()
    return out
