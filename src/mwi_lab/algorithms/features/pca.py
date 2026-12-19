"""#25 Principal Component Analysis (PCA).

Lane: Feature matrix | Role: Feature extraction | Output: Feature arrays / analysis curves

Principle: X = U S V^T, keep the k directions of largest variance

Finds the few directions in which the channel signals vary most; these compress the data for
classifiers and reveal shared clutter (first component).

Assumptions: Unsupervised; linear structure. Fit on training data only (leakage!).
Failure modes: Fitting before the train/test split leaks information (guarded in ml/lab.py).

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
from mwi_lab.algorithms.signal.features import extract_pca_features

KIND = "analysis"

SPEC = AlgorithmManifest(
    algorithm_id="pca",
    name="Principal Component Analysis (PCA)",
    original_number=25,
    category="Feature Extraction",
    implementation_status="implemented",
    requires_domain="any",
    input_lane="features",
    role="feature_extraction",
    output_kind="features",
    regularizer="none",
    principle="X = U S V^T, keep the k directions of largest variance",
    requires_geometry=False,
    compute_cost="low",
    documentation={
        "physical_intuition": "Finds the few directions in which the channel signals vary most; these compress the data for classifiers and reveal shared clutter (first component).",
        "math_summary": "Z = (X - mean) V_k, explained variance = s_i^2 / sum s^2",
        "symbols": "X: channels x samples (envelope or |S|), V_k: principal axes",
        "assumptions": "Unsupervised; linear structure. Fit on training data only (leakage!).",
        "pros_cons": "Pros: fast, interpretable. Cons: linear; dominated by large-variance clutter.",
        "complexity": "O(M N min(M, N))",
        "failure_modes": "Fitting before the train/test split leaks information (guarded in ml/lab.py).",
    },
)

PARAMS = [
    ParamSpec("n_components", "int", 8, min=1, max=256, step=1, help="Number of principal components."),
    ParamSpec("source", "choice", "time_envelope", choices=("time_envelope", "spectrum_magnitude"), help="Rows = channels; columns = |s(t)| samples or |S(f)| samples."),
]


def channel_matrix(ds: MWIDataset, source: str) -> np.ndarray:
    """Channels x samples real feature matrix used by the feature-extraction algorithms."""
    if source == "time_envelope" and ds.time_signals is not None:
        return np.abs(ds.time_signals).astype(np.float64)
    ch_S = ds.get_channel_S()
    if ch_S is None:
        raise ValueError("Needs time_signals or S(f).")
    return np.abs(ch_S).astype(np.float64)


def analyze(ds: MWIDataset, n_components: int = 8, source: str = "time_envelope") -> dict[str, Any]:
    X = channel_matrix(ds, source)
    k = int(min(n_components, X.shape[0], X.shape[1]))
    Z, pca = extract_pca_features(X, n_components=k)
    ev = np.asarray(pca.explained_variance_ratio_, dtype=np.float64)
    comp = np.arange(1, ev.size + 1, dtype=np.float64)
    return {
        "title": "PCA explained variance",
        "x": comp, "x_label": "Component", "x_unit": "",
        "curves": {"explained variance ratio": ev, "cumulative": np.cumsum(ev)},
        "y_label": "Variance fraction", "y_unit": "",
        "summary": {"components for 90%": int(np.searchsorted(np.cumsum(ev), 0.9) + 1), "PC1 share": float(ev[0]) if ev.size else 0.0},
        "raw": {"scores": Z},
    }
