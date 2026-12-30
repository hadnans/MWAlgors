"""Phase 8.1: Learned algorithm selector trained on Phase 7.1 simulation sweeps.

Uses scikit-learn's GradientBoostingRegressor to predict each algorithm's expected
hit rate from setup features as an instant first answer while `rank_by_simulation` runs.
Reports whether the model passes the 3-percentage-point validation gate on unseen setups.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

FEATURE_NAMES: tuple[str, ...] = (
    "n_paths",
    "bandwidth_ghz",
    "f_center_ghz",
    "noise",
    "drift",
    "sigma",
    "eps_r",
)


@dataclass
class SweepRow:
    """One simulated setup result from Phase 7.1."""

    setup_id: str
    features: dict[str, float]
    hit_rates: dict[str, float]


@dataclass
class LearnedSelector:
    """Instant algorithm ranker backed by per-algorithm gradient-boosting regressors."""

    models: dict[str, GradientBoostingRegressor] = field(default_factory=dict)
    val_mae_pts: dict[str, float] = field(default_factory=dict)
    ready_to_ship: bool = False

    def predict_ranking(self, features: Mapping[str, float]) -> list[tuple[str, float]]:
        """Return (algorithm_id, predicted_hit_rate) sorted best-first."""
        if not self.models:
            return []
        x = np.array([[float(features.get(k, 0.0)) for k in FEATURE_NAMES]], dtype=np.float64)
        preds = [
            (aid, float(np.clip(model.predict(x)[0], 0.0, 1.0)))
            for aid, model in self.models.items()
        ]
        preds.sort(key=lambda item: (-item[1], item[0]))
        return preds


def _matrix(rows: Sequence[SweepRow]) -> np.ndarray:
    return np.array(
        [[float(r.features.get(k, 0.0)) for k in FEATURE_NAMES] for r in rows],
        dtype=np.float64,
    )


def fit_learned_selector(
    rows: Sequence[SweepRow],
    *,
    max_mae_pts: float = 3.0,
    seed: int = 0,
) -> LearnedSelector:
    """Train per-algorithm regressors split by ``setup_id`` and check the 3-point gate."""
    if not rows:
        return LearnedSelector()

    setup_ids = sorted({r.setup_id for r in rows})
    algos = sorted({aid for r in rows for aid in r.hit_rates})
    if len(setup_ids) < 2 or not algos:
        return LearnedSelector()

    # Hold out ~25% of unique setups (at least 1) so validation tests unseen setups.
    rng = np.random.default_rng(seed)
    n_val = max(1, int(round(0.25 * len(setup_ids))))
    val_setups = set(rng.choice(setup_ids, size=min(n_val, len(setup_ids) - 1), replace=False).tolist())
    train_rows = [r for r in rows if r.setup_id not in val_setups]
    val_rows = [r for r in rows if r.setup_id in val_setups]

    X_tr = _matrix(train_rows)
    X_va = _matrix(val_rows)
    models: dict[str, GradientBoostingRegressor] = {}
    val_mae: dict[str, float] = {}

    for aid in algos:
        tr_idx = [i for i, r in enumerate(train_rows) if aid in r.hit_rates]
        va_idx = [i for i, r in enumerate(val_rows) if aid in r.hit_rates]
        if len(tr_idx) < 4:
            continue
        y_tr = np.array([float(train_rows[i].hit_rates[aid]) for i in tr_idx], dtype=np.float64)
        model = GradientBoostingRegressor(
            n_estimators=40,
            max_depth=2,
            learning_rate=0.1,
            random_state=seed,
        )
        model.fit(X_tr[tr_idx], y_tr)
        models[aid] = model
        if va_idx:
            y_va = np.array([float(val_rows[i].hit_rates[aid]) for i in va_idx], dtype=np.float64)
            pred = np.clip(model.predict(X_va[va_idx]), 0.0, 1.0)
            val_mae[aid] = float(np.mean(np.abs(pred - y_va)) * 100.0)

    ready = bool(val_mae) and all(err <= float(max_mae_pts) for err in val_mae.values())
    return LearnedSelector(models=models, val_mae_pts=val_mae, ready_to_ship=ready)


def features_from_dataset(
    ds: Any,
    *,
    noise: float = 0.05,
    drift: float = 0.0,
) -> dict[str, float]:
    """Extract selector features from an MWIDataset."""
    freqs = np.asarray(ds.frequencies, dtype=np.float64) if ds.frequencies is not None else np.array([2e9, 6e9])
    f_lo, f_hi = float(np.min(freqs)) / 1e9, float(np.max(freqs)) / 1e9
    n_paths = int(ds.tx_rx_pairs.shape[0]) if ds.tx_rx_pairs is not None else int(ds.n_channels)
    return {
        "n_paths": float(n_paths),
        "bandwidth_ghz": max(0.0, f_hi - f_lo),
        "f_center_ghz": 0.5 * (f_lo + f_hi),
        "noise": float(noise),
        "drift": float(drift),
        "sigma": float(ds.conductivity_bg),
        "eps_r": float(ds.permittivity_bg),
    }
