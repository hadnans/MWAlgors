"""#33 End-to-End Denoising Classifier (DPDCNet).

Lane: Time traces s(t) | Role: Learned (ML / DL) | Output: Feature arrays / analysis curves

Principle: y = Classifier(Denoiser(s))

A denoising front-end and classifier trained jointly on realistic noisy data.

Assumptions: Domain-matched training data; group-split validation by phantom/subject.
Failure modes: Hallucination or amplitude-scale mismatch on real VNA data.

Entry point: needs external input; see ``HOW_TO_RUN``.
How to edit: change the function below; add or change a knob in ``PARAMS`` (the GUI form updates
itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain

KIND = "unavailable"

SPEC = AlgorithmManifest(
    algorithm_id="dpdcnet",
    name="End-to-End Denoising Classifier (DPDCNet)",
    original_number=33,
    category="Deep Learning",
    implementation_status="requires_training_data",
    requires_domain="any",
    input_lane="time_traces",
    role="learned",
    output_kind="features",
    regularizer="learned_prior",
    principle="y = Classifier(Denoiser(s))",
    requires_geometry=False,
    requires_torch=True,
    requires_training_data=True,
    compute_cost="very_high",
    documentation={
        "physical_intuition": "A denoising front-end and classifier trained jointly on realistic noisy data.",
        "math_summary": "y = Classifier(Denoiser(s))",
        "symbols": "theta: learned weights",
        "assumptions": "Domain-matched training data; group-split validation by phantom/subject.",
        "pros_cons": "Pros: fast inference once trained. Cons: simulation-to-measurement domain gap.",
        "complexity": "Training: high; inference: ms",
        "failure_modes": "Hallucination or amplitude-scale mismatch on real VNA data.",
    },
)

PARAMS: list[ParamSpec] = []


#: Shown in the GUI when the user tries to run this entry.
HOW_TO_RUN = "Needs a trained model / training data (and the optional 'torch' extra). Use the ML / DL Lab page; architectures live in mwi_lab/algorithms/ml/lab.py."


def apply(ds: MWIDataset, **params: Any) -> MWIDataset:
    raise NotImplementedError(HOW_TO_RUN)
