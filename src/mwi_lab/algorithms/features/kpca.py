"""#26 Kernel PCA (KPCA).

Lane: Feature matrix | Role: Feature extraction | Output: Feature arrays / analysis curves

Principle: PCA in a kernel feature space K_ij = k(x_i, x_j)

Like PCA but through a nonlinear kernel, so curved (nonlinear) structure between
channels/samples can be separated.

Assumptions: Unsupervised; kernel and gamma chosen sensibly.
Failure modes: Bad gamma gives trivial or noisy components.

Entry point: ``analyze(ds, **params) -> dict`` (title, x, curves, summary; plotted by the GUI).
How to edit: change the function below; add or change a knob in ``PARAMS`` (the GUI form updates
itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.algorithms.signal.features import extract_kpca_features
from mwi_lab.algorithms.features.pca import channel_matrix

KIND = "analysis"

SPEC = AlgorithmManifest(
    algorithm_id="kpca",
    name="Kernel PCA (KPCA)",
    original_number=26,
    category="Feature Extraction",
    implementation_status="implemented",
    requires_domain="any",
    input_lane="features",
    role="feature_extraction",
    output_kind="features",
    regularizer="none",
    principle="PCA in a kernel feature space K_ij = k(x_i, x_j)",
    requires_geometry=False,
    compute_cost="low",
    documentation={
        "physical_intuition": "Like PCA but through a nonlinear kernel, so curved (nonlinear) structure between channels/samples can be separated.",
        "math_summary": "Eigen-decompose the centred kernel matrix K; scores = alpha_k^T K",
        "symbols": "k(.,.): rbf / poly / cosine kernel",
        "assumptions": "Unsupervised; kernel and gamma chosen sensibly.",
        "pros_cons": "Pros: nonlinear manifolds. Cons: O(N^2) memory; kernel choice is a hyper-parameter.",
        "complexity": "O(N^3)",
        "failure_modes": "Bad gamma gives trivial or noisy components.",
    },
)

PARAMS = [
    ParamSpec("n_components", "int", 4, min=1, max=64, step=1, help="Number of kernel components."),
    ParamSpec("kernel", "choice", "rbf", choices=("rbf", "poly", "cosine"), help="Kernel function."),
    ParamSpec("source", "choice", "time_envelope", choices=("time_envelope", "spectrum_magnitude"), help="Rows = channels; columns = |s(t)| or |S(f)| samples."),
]


def analyze(ds: MWIDataset, n_components: int = 4, kernel: str = "rbf", source: str = "time_envelope") -> dict[str, Any]:
    X = channel_matrix(ds, source)
    k = int(min(n_components, X.shape[0]))
    Z, _ = extract_kpca_features(X, n_components=k, kernel=kernel)  # type: ignore[arg-type]
    ch = np.arange(Z.shape[0], dtype=np.float64)
    curves = {f"KPC{i + 1}": Z[:, i] for i in range(min(3, Z.shape[1]))}
    return {
        "title": "Kernel PCA scores per channel",
        "x": ch, "x_label": "Channel", "x_unit": "",
        "curves": curves, "y_label": "Score", "y_unit": "",
        "summary": {"channels": int(Z.shape[0]), "components": int(Z.shape[1])},
        "raw": {"scores": Z},
    }
