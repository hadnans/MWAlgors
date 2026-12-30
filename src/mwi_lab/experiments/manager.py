"""Experiment Manager, Fair Comparison Engine, and Channel Reduction Study."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Any, Literal, Optional
import json
import numpy as np
import pandas as pd

from mwi_lab.algorithms.registry import RegisteredAlgorithm, execute_algorithm
from mwi_lab.core.compatibility import check_algorithm_compatibility
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult, select_channel_indices
from mwi_lab.core.fingerprint import stamp_result
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.metrics.evaluation import LogConvention, evaluate_reconstruction


@dataclass
class ExperimentRecord:
    """Persistent record of one reconstruction run."""

    run_id: str
    timestamp: str
    dataset_name: str
    n_channels: int
    n_freq: int
    f_range_hz: tuple[float, float]
    permittivity_bg: float
    calibration_status: str
    preprocessing_history: list[str]
    algorithm_id: str
    params: dict[str, Any]
    metrics: dict[str, Any]
    result: ReconstructionResult


Prepare = Callable[[MWIDataset, str], MWIDataset]
_DEFAULT: Any = object()


class ExperimentManager:
    """Tracks experiment runs, enforces comparison fairness guards, and runs studies."""

    def __init__(self, registry: dict[str, RegisteredAlgorithm]) -> None:
        self.registry = registry
        self.records: list[ExperimentRecord] = []
        #: Optional (dataset, algorithm_id) -> dataset applied before each run; records keep the original data's hash.
        self.prepare: Optional[Prepare] = None

    def run_and_record(
        self,
        dataset: MWIDataset,
        domain: ImagingDomain,
        algorithm_id: str,
        params: Optional[dict[str, Any]] = None,
        context: Optional[dict[str, Any]] = None,
        convention: LogConvention = "amplitude_20log10",
        prepare: Optional[Prepare] = _DEFAULT,
        task_context: Any = None,
    ) -> ExperimentRecord:
        """Gate execution via Compatibility Engine, run algorithm, compute metrics, store record."""
        if algorithm_id not in self.registry:
            raise KeyError(f"Unknown algorithm: {algorithm_id}")
        manifest = self.registry[algorithm_id].manifest
        compat = check_algorithm_compatibility(manifest, dataset, context=context)
        if not compat.can_run:
            raise RuntimeError(
                f"Compatibility Engine blocked '{algorithm_id}' ({compat.status}): "
                + "; ".join(compat.reasons)
            )

        prepare = self.prepare if prepare is _DEFAULT else prepare
        run_ds = prepare(dataset, algorithm_id) if prepare is not None else dataset
        res = execute_algorithm(
            self.registry, algorithm_id, run_ds, domain, params=params, task_context=task_context
        )
        if run_ds is not dataset:
            medium = run_ds.metadata.get("dispersion_compensation", {}).get("medium", "")
            res.warnings.append(f"Dispersion corrected with {medium}.")
        res.warnings.extend(compat.warnings)
        stamp_result(res, dataset, domain)
        if run_ds is not dataset:
            res.metadata["dispersion"] = run_ds.metadata.get("dispersion_compensation")
        metrics = evaluate_reconstruction(res, domain, dataset=dataset, convention=convention)
        f_range = (
            (float(dataset.frequencies[0]), float(dataset.frequencies[-1]))
            if dataset.frequencies is not None and dataset.frequencies.size > 0
            else (0.0, 0.0)
        )
        rec = ExperimentRecord(
            run_id=f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{len(self.records)+1:03d}_{algorithm_id}",
            timestamp=datetime.now().isoformat(timespec="seconds"),
            dataset_name=dataset.name,
            n_channels=dataset.n_channels,
            n_freq=dataset.n_freq,
            f_range_hz=f_range,
            permittivity_bg=dataset.permittivity_bg,
            calibration_status=dataset.calibration_status,
            preprocessing_history=list(run_ds.processing_history),
            algorithm_id=algorithm_id,
            params=dict(res.config),
            metrics=metrics,
            result=res,
        )
        self.records.append(rec)
        return rec

    def run_many(
        self,
        dataset: MWIDataset,
        domain: ImagingDomain,
        algorithm_ids: list[str],
        context: Optional[dict[str, Any]] = None,
        task_context: Any = None,
    ) -> list[tuple[str, Optional[ExperimentRecord], str]]:
        """Run one after another; each id gets (id, record, "") or (id, None, reason). Cancellation propagates."""
        out: list[tuple[str, Optional[ExperimentRecord], str]] = []
        prepare = self.prepare  # one choice for the whole comparison, even if the switch moves meanwhile
        for i, aid in enumerate(algorithm_ids):
            if task_context is not None:
                task_context.check_cancelled()
                task_context.progress(int(100 * i / max(len(algorithm_ids), 1)), f"Running {aid}...")
            try:
                out.append((aid, self.run_and_record(dataset, domain, aid, context=context, prepare=prepare), ""))
            except Exception as exc:  # noqa: BLE001 - one failure must not lose the other results
                out.append((aid, None, str(exc) or type(exc).__name__))
        if task_context is not None:
            task_context.check_cancelled()
        return out

    def compare_records(
        self,
        records: list[ExperimentRecord],
        intended_independent_var: str = "algorithm_id",
    ) -> tuple[pd.DataFrame, list[str]]:
        """Build a comparison DataFrame with Fairness Guard warnings for confounded factors."""
        warnings: list[str] = []
        if len(records) > 1:
            ref = records[0]
            for r in records[1:]:
                diffs = []
                if r.dataset_name != ref.dataset_name:
                    diffs.append("dataset_name")
                if r.n_channels != ref.n_channels:
                    diffs.append("n_channels")
                if r.f_range_hz != ref.f_range_hz:
                    diffs.append("f_range_hz")
                if r.permittivity_bg != ref.permittivity_bg:
                    diffs.append("permittivity_bg")
                if r.preprocessing_history != ref.preprocessing_history:
                    diffs.append("preprocessing_history")
                unexpected = [d for d in diffs if d != intended_independent_var]
                if unexpected:
                    warnings.append(
                        f"Fairness Guard: '{r.run_id}' differs from '{ref.run_id}' in {unexpected} "
                        f"while intended independent variable is '{intended_independent_var}'."
                    )

        rows = []
        for r in records:
            m = r.metrics
            rows.append(
                {
                    "run_id": r.run_id,
                    "algorithm_id": r.algorithm_id,
                    "n_channels": r.n_channels,
                    "runtime_s": round(r.result.runtime_s, 5),
                    "peak_memory_mb": round(r.result.peak_memory_mb, 3),
                    "SMR_dB": m.get("SMR_dB"),
                    "peak_over_background_dB": m.get("peak_over_background_dB"),
                    "CR_linear": m.get("CR_linear"),
                    "localization_error_mm": (
                        m["localization_error_m"] * 1e3 if m.get("localization_error_m") is not None else None
                    ),
                    "fwhm_x_mm": m["fwhm_x_m"] * 1e3 if m.get("fwhm_x_m") is not None else None,
                    "fwhm_y_mm": m["fwhm_y_m"] * 1e3 if m.get("fwhm_y_m") is not None else None,
                }
            )
        return pd.DataFrame(rows), warnings


def run_channel_reduction_study(
    dataset: MWIDataset,
    domain: ImagingDomain,
    registry: dict[str, RegisteredAlgorithm],
    algorithm_ids: list[str],
    channel_counts: list[int],
    strategy: Literal["uniform", "first_n", "random"] = "uniform",
    seeds: Optional[list[int]] = None,
    convention: LogConvention = "amplitude_20log10",
) -> pd.DataFrame:
    """First-class Channel Reduction Experiment across counts, strategies, and algorithms."""
    mgr = ExperimentManager(registry)
    seed_list = seeds if (strategy == "random" and seeds) else [42]
    rows: list[dict[str, Any]] = []
    total_ch = dataset.n_channels

    for count in channel_counts:
        if count <= 0 or count > total_ch:
            continue
        for seed in seed_list:
            idx = select_channel_indices(total_ch, strategy=strategy, count=count, seed=seed)
            sub_ds = dataset.subset_channels(idx)
            for algo_id in algorithm_ids:
                rec = mgr.run_and_record(sub_ds, domain, algo_id, convention=convention)
                m = rec.metrics
                rows.append(
                    {
                        "channel_count": count,
                        "strategy": strategy,
                        "seed": seed,
                        "algorithm_id": algo_id,
                        "runtime_s": rec.result.runtime_s,
                        "peak_memory_mb": rec.result.peak_memory_mb,
                        "SMR_dB": m.get("SMR_dB"),
                        "peak_over_background_dB": m.get("peak_over_background_dB"),
                        "CR_linear": m.get("CR_linear"),
                        "localization_error_mm": (
                            m["localization_error_m"] * 1e3
                            if m.get("localization_error_m") is not None
                            else None
                        ),
                    }
                )
    return pd.DataFrame(rows)
