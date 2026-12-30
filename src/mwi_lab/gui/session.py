"""Session persistence (.mwisession): datasets, result, grid, algorithm, medium, recent files and markers.

The undo history is not saved. Arrays are stored with `allow_pickle=False`; metadata
that is neither a NumPy array nor JSON-safe is left out and logged.
"""

from __future__ import annotations

import dataclasses
import io
import json
import os
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Optional

import numpy as np

from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.experiments.manager import ExperimentRecord
from mwi_lab.gui.plotting import MarkerPlotWidget
from mwi_lab.gui.state import AppState, BackgroundMedium
from mwi_lab.logging_config import get_logger

_log = get_logger("gui.session")
_META_PREFIX = "meta__"
KEEP_RUNS = 20  # pictures kept in a session file


def _scalar(value: Any) -> Any:
    if isinstance(value, np.generic) and not isinstance(value, np.complexfloating):
        return value.item()
    raise TypeError(type(value).__name__)


def _json_safe(value: Any) -> tuple[bool, Any]:
    try:
        return True, json.loads(json.dumps(value, default=_scalar))
    except (TypeError, ValueError):
        return False, None


def _pack(obj: Any) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Split a dataclass into JSON values and arrays (metadata arrays get a `meta__` prefix)."""
    values: dict[str, Any] = {}
    arrays: dict[str, np.ndarray] = {}
    for field in dataclasses.fields(obj):
        val = getattr(obj, field.name)
        if field.name == "metadata":
            meta: dict[str, Any] = {}
            for key, item in (val or {}).items():
                if isinstance(item, np.ndarray) and item.dtype != object:
                    arrays[_META_PREFIX + str(key)] = item
                    continue
                ok, safe = _json_safe(item)
                if ok:
                    meta[str(key)] = safe
                else:
                    _log.info("Session: metadata %r was not saved (not an array or JSON value)", key)
            values["metadata"] = meta
        elif isinstance(val, np.ndarray):
            arrays[field.name] = val
        elif val is not None:
            ok, safe = _json_safe(val)
            if ok:
                values[field.name] = safe
            else:
                _log.info("Session: %r was not saved (not a JSON value)", field.name)
    return values, arrays


def _unpack(cls: type, values: dict[str, Any], arrays: dict[str, np.ndarray], **defaults: Any) -> Any:
    names = {f.name for f in dataclasses.fields(cls)}
    kwargs = dict(defaults)
    kwargs.update({k: v for k, v in values.items() if k in names})
    kwargs.update({k: v for k, v in arrays.items() if k in names})
    meta = dict(kwargs.get("metadata") or {})
    meta.update({k[len(_META_PREFIX):]: v for k, v in arrays.items() if k.startswith(_META_PREFIX)})
    kwargs["metadata"] = meta
    if "image_shape" in kwargs:
        kwargs["image_shape"] = tuple(kwargs["image_shape"])
    return cls(**kwargs)


def session_payload(
    state: AppState, plots: dict[str, MarkerPlotWidget], extra: Optional[dict[str, Any]] = None,
    records: Sequence[ExperimentRecord] = (),
) -> dict[str, Any]:
    """Everything a session holds. Reads widgets, so call it on the GUI thread."""
    state.markers_by_plot = {name: plt.export_markers_state() for name, plt in plots.items()}
    medium = state.background_medium
    meta = {
        "recent_files": list(state.recent_files),
        "context_flags": dict(state.context_flags),
        "markers_by_plot": state.markers_by_plot,
        "background_medium": (
            {
                "name": medium.name,
                "eps_r": medium.eps_r,
                "sigma_s_m": medium.sigma_s_m,
                "f_ref_hz": medium.f_ref_hz,
                "velocity_m_s": medium.velocity_m_s,
            }
            if medium is not None
            else None
        ),
        "extra": extra,
    }
    return {
        "meta": meta,
        "dataset": state.dataset,
        "raw": state.raw_dataset,
        "step_data": {s.uid: state.step_data[s.uid] for s in state.recipe() if s.uid in state.step_data},
        "result": state.last_result,
        "metrics": dict(state.last_metrics or {}),
        "runs": list(records)[-KEEP_RUNS:],
    }


def write_payload(path: str | Path, payload: dict[str, Any]) -> Path:
    """Write to a temporary file, then rename over `path`. Safe to run in a worker thread."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("session.json", json.dumps(payload["meta"], indent=2, default=str))

        def _write(stem: str, values: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
            zf.writestr(f"{stem}_meta.json", json.dumps(values, indent=2, default=str))
            buf = io.BytesIO()
            np.savez_compressed(buf, **arrays)
            zf.writestr(f"{stem}_arrays.npz", buf.getvalue())

        if payload["dataset"] is not None:
            _write("dataset", *_pack(payload["dataset"]))
            if payload["raw"] is not None:
                _write("raw", *_pack(payload["raw"]))
            for uid, extra in (payload.get("step_data") or {}).items():
                _write(f"step_{uid}", *_pack(extra))
        if payload["result"] is not None:
            values, arrays = _pack(payload["result"])
            ok, metrics = _json_safe(payload["metrics"])
            values["_metrics"] = metrics if ok else json.loads(json.dumps(payload["metrics"], default=str))
            _write("result", values, arrays)
        for i, rec in enumerate(payload.get("runs") or []):
            values, arrays = _pack(rec.result)
            info = {f.name: getattr(rec, f.name) for f in dataclasses.fields(rec) if f.name != "result"}
            values["_record"] = json.loads(json.dumps(info, default=str))
            _write(f"run_{i:03d}", values, arrays)
    os.replace(tmp, p)
    return p


def save_session(
    path: str | Path,
    state: AppState,
    plots: dict[str, MarkerPlotWidget],
    extra: Optional[dict[str, Any]] = None,
    records: Sequence[ExperimentRecord] = (),
) -> Path:
    """Save the active and raw datasets, last result, medium, recent files and markers."""
    return write_payload(path, session_payload(state, plots, extra, records))


def load_session(
    path: str | Path,
    state: AppState,
    plots: dict[str, MarkerPlotWidget],
    before_markers: Optional[Callable[[], None]] = None,
) -> dict[str, Any]:
    """Restore a .mwisession archive. The returned dict holds "extra" (grid, algorithm) for the window.

    ``before_markers`` draws the new data in ``plots``, so that the markers find their curves.
    """
    p = Path(path)
    with zipfile.ZipFile(p, "r") as zf:
        meta = json.loads(zf.read("session.json").decode("utf-8"))

        def _read(stem: str) -> Optional[tuple[dict[str, Any], dict[str, np.ndarray]]]:
            names = zf.namelist()
            if f"{stem}_meta.json" not in names or f"{stem}_arrays.npz" not in names:
                return None
            values = json.loads(zf.read(f"{stem}_meta.json").decode("utf-8"))
            with np.load(io.BytesIO(zf.read(f"{stem}_arrays.npz")), allow_pickle=False) as z:
                return values, {k: z[k] for k in z.files}

        current, raw, result = _read("dataset"), _read("raw"), _read("result")
        runs = [_read(n[:-len("_meta.json")]) for n in sorted(zf.namelist()) if n.startswith("run_") and n.endswith("_meta.json")]
        step_data = {
            uid: _unpack(MWIDataset, *stored)
            for uid in (n[len("step_"):-len("_meta.json")] for n in zf.namelist() if n.startswith("step_") and n.endswith("_meta.json"))
            if (stored := _read(f"step_{uid}")) is not None
        }

    records = []
    for values, arrays in (r for r in runs if r is not None):
        info = dict(values.pop("_record"))
        info["f_range_hz"] = tuple(info["f_range_hz"])
        records.append(ExperimentRecord(result=_unpack(ReconstructionResult, values, arrays), **info))
    meta["records"] = records

    for r in reversed(meta.get("recent_files", [])):
        state.add_recent_file(r)
    bg = meta.get("background_medium")
    if isinstance(bg, dict):
        state.set_background_medium(
            BackgroundMedium(
                name=bg["name"],
                eps_r=float(bg["eps_r"]),
                sigma_s_m=float(bg["sigma_s_m"]),
                f_ref_hz=float(bg["f_ref_hz"]),
                velocity_m_s=float(bg["velocity_m_s"]),
            )
        )

    if current is not None:
        ds = _unpack(MWIDataset, *current, name=p.stem)
        first = _unpack(MWIDataset, *raw, name=p.stem) if raw is not None else ds
        forward = bool(meta.get("context_flags", {}).get("has_forward_model", False))
        state.restore_dataset(first, ds, forward_available=forward)
        state.step_data.update(step_data)
    if result is not None:
        values, arrays = result
        metrics = values.pop("_metrics", {})
        state.set_result(_unpack(ReconstructionResult, values, arrays), metrics)

    markers_map = meta.get("markers_by_plot", {})
    state.markers_by_plot = markers_map
    if before_markers is not None:
        before_markers()
    for name, items in markers_map.items():
        plt = plots.get(name)
        if plt is not None and isinstance(items, list):
            plt.import_markers_state(items)
    return meta
