"""#35 SVD Subspace Clutter Projection.

Lane: Time traces s(t) | Role: Preprocessing | Output: Processed dataset (signals)

Principle: X_clean = (I - U_k U_k^H) X

The strongest singular vectors of the channel x time matrix are the clutter shared by all
channels; projecting them out leaves the target.

Assumptions: Clutter is low-rank and stronger than the target.
Failure modes: k too large removes the target; k too small leaves clutter.

Entry point: ``apply(ds, **params) -> MWIDataset`` (the GUI pushes the result as a new dataset step).
How to edit: change the function below; add or change a knob in ``PARAMS`` (the GUI form updates
itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain

KIND = "transform"

SPEC = AlgorithmManifest(
    algorithm_id="svd_clutter",
    name="SVD Subspace Clutter Projection",
    original_number=35,
    category="Clutter Suppression",
    implementation_status="implemented",
    requires_domain="time",
    input_lane="time_traces",
    role="preprocessing",
    output_kind="processed_signal",
    regularizer="none",
    principle="X_clean = (I - U_k U_k^H) X",
    requires_geometry=False,
    compute_cost="low",
    documentation={
        "physical_intuition": "The strongest singular vectors of the channel x time matrix are the clutter shared by all channels; projecting them out leaves the target.",
        "math_summary": "X = U S V^H, X_clean = X - U_k (U_k^H X)",
        "symbols": "X: channels x samples, k: number of clutter components removed",
        "assumptions": "Clutter is low-rank and stronger than the target.",
        "pros_cons": "Pros: adaptive, no reference scan. Cons: removes a strong target if k is too large.",
        "complexity": "O(M^2 Nt)",
        "failure_modes": "k too large removes the target; k too small leaves clutter.",
    },
)

PARAMS = [
    ParamSpec("n_clutter_components", "int", 1, min=1, max=64, step=1, help="Number of dominant singular components removed."),
    ParamSpec("domain_target", "choice", "time", choices=("time", "frequency"), help="Apply to time_signals or to S(f)."),
]


def svd_clutter_projection(
    ds: MWIDataset,
    n_clutter_components: int = 1,
    domain_target: str = "time",
) -> MWIDataset:
    """Algorithm #35a: SVD Subspace Clutter Suppression X_clean = (I - sum_{i<=k} u_i u_i^H) X."""
    out = ds.copy()
    if domain_target == "time":
        if ds.time_signals is None:
            raise ValueError("SVD time clutter suppression requires time_signals.")
        X = ds.time_signals
        U, _, _ = np.linalg.svd(X, full_matrices=False)
        k = min(n_clutter_components, U.shape[1])
        U_k = U[:, :k]
        out.time_signals = X - U_k @ (U_k.conj().T @ X)
    elif domain_target == "frequency":
        if ds.S is None:
            raise ValueError("SVD frequency clutter suppression requires S.")
        ch_S = ds.get_channel_S()
        assert ch_S is not None
        U, _, _ = np.linalg.svd(ch_S, full_matrices=False)
        k = min(n_clutter_components, U.shape[1])
        U_k = U[:, :k]
        X_clean = ch_S - U_k @ (U_k.conj().T @ ch_S)
        S_new = np.zeros_like(ds.S)
        pairs = (
            ds.tx_rx_pairs
            if ds.tx_rx_pairs is not None
            else np.array([(i, j) for i in range(ds.n_tx) for j in range(ds.n_rx)], dtype=np.int64)
        )
        for idx, (tx, rx) in enumerate(pairs):
            S_new[tx, rx, :] = X_clean[idx]
        out.S = S_new
    else:
        raise ValueError(f"domain_target must be 'time' or 'frequency', got {domain_target!r}.")
    out.provenance = "derived"
    out.processing_history.append(f"svd_clutter_projection(k={n_clutter_components}, {domain_target})")
    return out


def apply(ds: MWIDataset, n_clutter_components: int = 1, domain_target: str = "time") -> MWIDataset:
    return svd_clutter_projection(ds, n_clutter_components=n_clutter_components, domain_target=domain_target)
