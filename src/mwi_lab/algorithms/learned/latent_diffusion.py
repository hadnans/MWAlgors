"""#32 Physics-Informed Latent Diffusion Model.

Lane: Multistatic matrix K(f) | Role: Learned (ML / DL) | Output: Quantitative contrast chi / permittivity

Principle: chi ~ p_theta(chi | S), checked by the forward model

A generative diffusion model proposes images; the forward model checks they reproduce the data.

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
    algorithm_id="latent_diffusion",
    name="Physics-Informed Latent Diffusion Model",
    original_number=32,
    category="Deep Learning",
    implementation_status="requires_training_data",
    requires_domain="any",
    input_lane="multistatic_K",
    role="learned",
    output_kind="quantitative_contrast",
    regularizer="learned_prior",
    principle="chi ~ p_theta(chi | S), checked by the forward model",
    requires_geometry=False,
    requires_torch=True,
    requires_training_data=True,
    compute_cost="very_high",
    documentation={
        "physical_intuition": "A generative diffusion model proposes images; the forward model checks they reproduce the data.",
        "math_summary": "chi ~ p_theta(chi | S), checked by the forward model",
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
