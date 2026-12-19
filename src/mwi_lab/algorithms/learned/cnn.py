"""#30 Convolutional Neural Networks (CNNs).

Lane: Reconstructed image | Role: Learned (ML / DL) | Output: Feature arrays / analysis curves

Principle: y = CNN_theta(I)

Convolutional filters learn spatial patterns in images or spectrograms for
classification/segmentation.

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
    algorithm_id="cnn",
    name="Convolutional Neural Networks (CNNs)",
    original_number=30,
    category="Deep Learning",
    implementation_status="requires_training_data",
    requires_domain="any",
    input_lane="image",
    role="learned",
    output_kind="features",
    regularizer="learned_prior",
    principle="y = CNN_theta(I)",
    requires_geometry=False,
    requires_torch=True,
    requires_training_data=True,
    compute_cost="very_high",
    documentation={
        "physical_intuition": "Convolutional filters learn spatial patterns in images or spectrograms for classification/segmentation.",
        "math_summary": "y = CNN_theta(I)",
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
