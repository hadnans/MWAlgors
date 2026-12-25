"""Auto Image engine (ENHANCEMENT_PLAN 6.1): always a picture, always a grade, always honest."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from mwi_lab import C0
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.core.scan_check import check_scan
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.metrics.evidence import Grade, assess_evidence
from mwi_lab.pipelines.recipe import Step
from mwi_lab.preprocessing.propagation import autofocus_eps_r
from mwi_lab.preprocessing.reference import has_subtraction, subtract_background
from mwi_lab.preprocessing.time_conversion import auto_time


@dataclass
class AutoImage:
    dataset: MWIDataset
    record: Any
    grade: Grade
    reasons: list[str] = field(default_factory=list)
    candidates: list[dict[str, Any]] = field(default_factory=list)
    advice: list[str] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)


def _drop_dead_channels(ds: MWIDataset) -> tuple[MWIDataset, list[str]]:
    """Remove all-zero or non-finite frequency channels from S/tx_rx_pairs."""
    if ds.S is None or ds.tx_rx_pairs is None or ds.tx_rx_pairs.size == 0:
        return ds, []
    pairs = np.asarray(ds.tx_rx_pairs, dtype=np.int64)
    ch = ds.S[pairs[:, 0], pairs[:, 1], :]
    finite = np.all(np.isfinite(ch), axis=1)
    energy = np.sum(np.abs(np.where(np.isfinite(ch), ch, 0.0)) ** 2, axis=1)
    alive = finite & (energy > 0.0)
    if np.all(alive):
        return ds, []
    if not np.any(alive):
        raise ValueError("All channels are zero or non-finite; there is no usable signal to image.")
    dropped = pairs[~alive]
    labels = ", ".join(f"T{int(t)+1}→R{int(r)+1}" for t, r in dropped[:6])
    if len(dropped) > 6:
        labels += f" (+{len(dropped) - 6} more)"
    out = ds.copy()
    out.tx_rx_pairs = pairs[alive].copy()
    out.active_channel_indices = None
    return out, [f"Left out {len(dropped)} dead/non-finite channel(s): {labels}."]


def auto_image(
    ds: MWIDataset,
    registry: dict[str, Any],
    manager: Any,
    domain: ImagingDomain,
    context: Optional[dict[str, Any]] = None,
    budget_s: float = 60.0,
    task_context: Any = None,
    run_extras: bool = True,
) -> AutoImage:
    """Produce a best-effort picture, evidence grade, candidate summaries, and recipe Steps."""
    t0 = time.perf_counter()
    reasons: list[str] = []
    advice: list[str] = []
    steps: list[Step] = []
    candidates: list[dict[str, Any]] = []

    def _check_cancel() -> None:
        if task_context is not None:
            task_context.check_cancelled()

    _check_cancel()
    # 1. Pre-flight check and dead/non-finite channel filtering
    for level, msg in check_scan(ds):
        if level in ("error", "warn"):
            reasons.append(msg)
    work_ds, drop_notes = _drop_dead_channels(ds)
    reasons.extend(drop_notes)

    if work_ds.antenna_positions is None:
        advice.append("Set antenna positions for a calibrated spatial map.")

    _check_cancel()
    # 2. Subtraction: drift-aware when empty reference is attached, plain fallback otherwise
    if work_ds.reference_S is not None and not has_subtraction(work_ds):
        try:
            work_ds = subtract_background(work_ds, "drift_aware")
            rep = work_ds.metadata.get("subtraction_report", {})
            mode_used = "drift_aware" if rep.get("drift_applied") else "empty_reference"
            steps.append(Step("subtract", {"mode": mode_used}))
            if rep.get("drift_applied"):
                reasons.append(
                    f"Drift-aware subtraction applied (removed {100.0 * float(rep.get('drift_removed_frac', 0.0)):.0f}% drift energy)."
                )
            else:
                reasons.append("Subtracted the empty reference scan.")
        except Exception as exc:
            advice.append(f"Empty-scan subtraction skipped: {exc}")
    elif not has_subtraction(work_ds):
        reasons.append("No empty scan was subtracted; static reflections may hide the target.")

    _check_cancel()
    # 3. Permittivity search unless confirmed
    eps_confirmed = bool(work_ds.metadata.get("eps_confirmed"))
    if not eps_confirmed and work_ds.S is not None and work_ds.frequencies is not None and work_ds.antenna_positions is not None:
        try:
            conf = str(work_ds.metadata.get("eps_confidence") or "unsure")
            af = autofocus_eps_r(work_ds, domain, eps_confidence=conf, n_steps=9)
            best_eps = float(af["best_eps_r"])
            if best_eps >= 1.0 and abs(best_eps - float(work_ds.permittivity_bg)) > 0.05:
                work_ds = work_ds.copy()
                work_ds.permittivity_bg = best_eps
                work_ds.propagation_velocity = float(C0 / np.sqrt(best_eps))
                steps.append(Step("set_medium", {"eps_r": best_eps}))
                reasons.append(f"Estimated background εr = {best_eps:.2f} by coherent peak.")
            advice.extend(str(w) for w in af.get("warnings", []))
        except Exception as exc:
            advice.append(f"εr search skipped: {exc}")

    _check_cancel()
    # 4. Primary fast image: robust_image (fallback: bpa, then das)
    primary_order = ["robust_image", "bpa", "das"]
    if work_ds.S is None or work_ds.frequencies is None:
        primary_order = ["das"]

    record = None
    last_err: Optional[Exception] = None
    for aid in primary_order:
        if aid not in registry:
            continue
        try:
            run_ds = work_ds
            if registry[aid].manifest.requires_domain == "time" and run_ds.time_signals is None:
                run_ds = auto_time(run_ds)
                steps.append(Step("sparam_to_time", {"mode": "bandpass"}))
            record = manager.run_and_record(
                run_ds, domain, aid, params={}, context=context, task_context=task_context
            )
            steps.append(Step("image", {"algorithm": aid}))
            candidates.append({"algorithm": aid, "status": "ok", "failed_reason": record.result.metadata.get("failed_reason")})
            work_ds = run_ds
            break
        except Exception as exc:
            last_err = exc
            candidates.append({"algorithm": aid, "status": "failed", "error": str(exc)})

    if record is None:
        raise RuntimeError(f"Auto Image could not produce any image: {last_err}")

    # 5. Optional secondary families while budget remains
    if run_extras and (time.perf_counter() - t0) < float(budget_s):
        for aid in ("bpa", "pci", "omp"):
            if aid == record.algorithm_id or aid not in registry:
                continue
            if (time.perf_counter() - t0) >= float(budget_s):
                break
            _check_cancel()
            try:
                cand_ds = work_ds
                if registry[aid].manifest.requires_domain == "time" and cand_ds.time_signals is None and cand_ds.S is not None:
                    cand_ds = auto_time(cand_ds)
                crec = manager.run_and_record(
                    cand_ds, domain, aid, params={}, context=context, task_context=task_context
                )
                candidates.append(
                    {
                        "algorithm": aid,
                        "status": "ok",
                        "peak_xy": (
                            float(crec.metrics.get("peak_x_m", float("nan"))),
                            float(crec.metrics.get("peak_y_m", float("nan"))),
                        ),
                        "failed_reason": crec.result.metadata.get("failed_reason"),
                    }
                )
            except Exception as exc:
                candidates.append({"algorithm": aid, "status": "failed", "error": str(exc)})

    # 6. Evidence grade
    ev_grade: Grade = "not supported"
    try:
        ev = assess_evidence(work_ds, domain, eps_confirmed=eps_confirmed, scrambles=200)
        ev_grade = ev.grade
        record.result.metadata["evidence"] = ev.as_dict()
        reasons.insert(0, ev.sentence)
    except Exception as exc:
        reasons.append(f"Evidence check unavailable: {exc}")

    return AutoImage(
        dataset=work_ds,
        record=record,
        grade=ev_grade,
        reasons=reasons,
        candidates=candidates,
        advice=advice,
        steps=steps,
    )
