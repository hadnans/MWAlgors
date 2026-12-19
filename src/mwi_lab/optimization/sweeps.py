"""Parameter Optimization Laboratory: Grid, Random & GP-UCB Surrogate Sweeps."""

from __future__ import annotations

from typing import Any, Literal, Optional
import itertools
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern

from mwi_lab.algorithms.registry import RegisteredAlgorithm
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.experiments.manager import ExperimentManager
from mwi_lab.geometry.grid import ImagingDomain


def run_parameter_sweep(
    dataset: MWIDataset,
    domain: ImagingDomain,
    registry: dict[str, RegisteredAlgorithm],
    algorithm_id: str,
    param_grid: dict[str, list[Any]],
    objective_metric: str = "SCR_dB",
    maximize: bool = True,
    strategy: Literal["grid", "random", "bayesian_gp"] = "grid",
    n_trials: int = 10,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run controlled parameter optimization without test-set leakage."""
    rng = np.random.default_rng(seed)
    mgr = ExperimentManager(registry)
    keys = list(param_grid.keys())
    all_combos = [dict(zip(keys, vals)) for vals in itertools.product(*(param_grid[k] for k in keys))]
    if not all_combos:
        raise ValueError("param_grid must contain at least one parameter combination.")

    if strategy == "grid":
        chosen = all_combos
    elif strategy == "random":
        n_pick = min(n_trials, len(all_combos))
        idx = rng.choice(len(all_combos), size=n_pick, replace=False)
        chosen = [all_combos[int(i)] for i in idx]
    elif strategy == "bayesian_gp":
        # Numeric encoding of candidates for lightweight Gaussian Process UCB selection
        numeric_grid = np.array([[float(c[k]) for k in keys] for c in all_combos], dtype=np.float64)
        n_init = min(3, len(all_combos))
        evaluated_idx = list(rng.choice(len(all_combos), size=n_init, replace=False))
        chosen = []
        y_vals: list[float] = []

        for idx_i in evaluated_idx:
            rec = mgr.run_and_record(dataset, domain, algorithm_id, params=all_combos[int(idx_i)])
            val = float(rec.metrics.get(objective_metric, 0.0) or 0.0)
            y_vals.append(val if maximize else -val)
            chosen.append(all_combos[int(idx_i)])

        gp = GaussianProcessRegressor(
            kernel=Matern(nu=2.5, length_scale_bounds=(1e-3, 1e3)),
            alpha=1e-4,
            normalize_y=True,
            random_state=seed,
        )
        while len(evaluated_idx) < min(n_trials, len(all_combos)):
            X_obs = numeric_grid[evaluated_idx]
            gp.fit(X_obs, np.asarray(y_vals))
            rem_idx = [i for i in range(len(all_combos)) if i not in evaluated_idx]
            mu, std = gp.predict(numeric_grid[rem_idx], return_std=True)
            ucb = mu + 1.96 * std
            next_idx = rem_idx[int(np.argmax(ucb))]
            evaluated_idx.append(next_idx)
            rec = mgr.run_and_record(dataset, domain, algorithm_id, params=all_combos[next_idx])
            val = float(rec.metrics.get(objective_metric, 0.0) or 0.0)
            y_vals.append(val if maximize else -val)
            chosen.append(all_combos[next_idx])

        rows = []
        for c, rec in zip(chosen, mgr.records):
            row = dict(c)
            row.update(
                {
                    "runtime_s": rec.result.runtime_s,
                    "SMR_dB": rec.metrics.get("SMR_dB"),
                    "SCR_dB": rec.metrics.get("SCR_dB"),
                    "localization_error_mm": (
                        rec.metrics["localization_error_m"] * 1e3
                        if rec.metrics.get("localization_error_m") is not None
                        else None
                    ),
                    "NRMSE_er": rec.metrics.get("NRMSE_er"),
                    "objective_value": rec.metrics.get(objective_metric),
                }
            )
            rows.append(row)
        df = pd.DataFrame(rows)
        best_row = df.iloc[int(df["objective_value"].idxmax() if maximize else df["objective_value"].idxmin())].to_dict()
        return df, best_row
    else:
        raise ValueError(f"Unknown optimization strategy: {strategy}")

    rows_std = []
    for params in chosen:
        rec = mgr.run_and_record(dataset, domain, algorithm_id, params=params)
        row = dict(params)
        row.update(
            {
                "runtime_s": rec.result.runtime_s,
                "SMR_dB": rec.metrics.get("SMR_dB"),
                "SCR_dB": rec.metrics.get("SCR_dB"),
                "localization_error_mm": (
                    rec.metrics["localization_error_m"] * 1e3
                    if rec.metrics.get("localization_error_m") is not None
                    else None
                ),
                "NRMSE_er": rec.metrics.get("NRMSE_er"),
                "objective_value": rec.metrics.get(objective_metric),
            }
        )
        rows_std.append(row)

    df = pd.DataFrame(rows_std)
    valid_series = df["objective_value"].dropna()
    if not valid_series.empty:
        best_idx = int(valid_series.idxmax() if maximize else valid_series.idxmin())
        best_row = df.iloc[best_idx].to_dict()
    else:
        best_row = df.iloc[0].to_dict()
    return df, best_row
