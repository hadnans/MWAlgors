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


def _as_numbers(combos: list[dict[str, Any]], keys: list[str]) -> np.ndarray:
    """One row per setting for the Gaussian process. Words and switches get one 0/1 column per value."""
    columns = []
    for k in keys:
        values = [c[k] for c in combos]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
            columns.append(np.array(values, dtype=np.float64)[:, None])
        else:
            names = [str(v) for v in values]
            columns.append(np.array([[float(n == level) for level in dict.fromkeys(names)] for n in names]))
    return np.hstack(columns)


def run_parameter_sweep(
    dataset: MWIDataset,
    domain: ImagingDomain,
    registry: dict[str, RegisteredAlgorithm],
    algorithm_id: str,
    param_grid: dict[str, list[Any]],
    objective_metric: str = "peak_over_background_dB",
    maximize: bool = True,
    strategy: Literal["grid", "random", "bayesian_gp"] = "grid",
    n_trials: int = 10,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Try settings and compare them by one number. Returns every trial and the best one.

    A setting that fails, or gives a picture that shows nothing, gets the reason in the column `error` and no number;
    the others go on. The best one is empty when no setting gave a number.
    """
    rng = np.random.default_rng(seed)
    mgr = ExperimentManager(registry)
    keys = list(param_grid.keys())
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*(param_grid[k] for k in keys))]
    if not combos:
        raise ValueError("param_grid must contain at least one parameter combination.")
    rows: list[dict[str, Any]] = []

    def trial(params: dict[str, Any]) -> float:
        row, value = dict(params), float("nan")
        try:
            rec = mgr.run_and_record(dataset, domain, algorithm_id, params=params)
        except Exception as exc:  # noqa: BLE001 - one setting that does not work must not end the sweep
            row["error"] = str(exc) or type(exc).__name__
        else:
            m, failed = rec.metrics, rec.result.metadata.get("failed_reason")
            error_m, objective = m.get("localization_error_m"), m.get(objective_metric)
            row.update(
                runtime_s=rec.result.runtime_s,
                peak_over_background_dB=m.get("peak_over_background_dB"),
                SMR_dB=m.get("SMR_dB"),
                localization_error_mm=None if error_m is None else error_m * 1e3,
                NRMSE_er=m.get("NRMSE_er"),
            )
            if failed:
                row["error"] = failed
            elif objective is not None and np.isfinite(objective):
                value = float(objective)
        row["objective_value"] = value
        rows.append(row)
        return value if maximize else -value

    if strategy == "grid":
        for params in combos:
            trial(params)
    elif strategy == "random":
        for i in rng.choice(len(combos), size=min(n_trials, len(combos)), replace=False):
            trial(combos[int(i)])
    elif strategy == "bayesian_gp":
        x = _as_numbers(combos, keys)
        done = [int(i) for i in rng.choice(len(combos), size=min(3, len(combos)), replace=False)]
        y = [trial(combos[i]) for i in done]
        gp = GaussianProcessRegressor(
            kernel=Matern(nu=2.5, length_scale_bounds=(1e-3, 1e3)), alpha=1e-4, normalize_y=True, random_state=seed
        )
        while len(done) < min(n_trials, len(combos)):
            rest = [i for i in range(len(combos)) if i not in done]
            valid = np.isfinite(y)
            pick = rest[0]
            if valid.any():
                gp.fit(x[done][valid], np.asarray(y)[valid])
                mean, std = gp.predict(x[rest], return_std=True)
                pick = rest[int(np.argmax(mean + 1.96 * std))]
            done.append(pick)
            y.append(trial(combos[pick]))
    else:
        raise ValueError(f"Unknown optimization strategy: {strategy}")

    df = pd.DataFrame(rows)
    numbers = df["objective_value"].dropna()
    if numbers.empty:
        return df, {}
    return df, df.loc[numbers.idxmax() if maximize else numbers.idxmin()].to_dict()
