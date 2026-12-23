"""Save / load the antenna setup: coordinates, active antennas and file -> Tx/Rx mapping (Qt-free)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from mwi_lab.core.dataset import MWIDataset
from mwi_lab.core.setup_ops import antenna_labels, n_antennas_of, remap_pairs, set_positions, subset_antennas

SCHEMA = "mwi_setup/1"


def _records(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"filename": str(r.get("filename", "")), "tx_idx": int(r["tx_idx"]), "rx_idx": int(r["rx_idx"])} for r in recs
    ]


def save_preset(
    path: str | Path,
    ds: MWIDataset | None,
    positions: np.ndarray,
    active_antennas: list[int],
    file_records: list[dict[str, Any]],
) -> Path:
    """Write a preset in the full-array numbering, also when the dataset is an antenna subset."""
    pre = (ds.metadata or {}).get("pre_subset") if ds is not None else None
    if pre:
        labels = antenna_labels(ds)
        active_antennas = [labels[i] - 1 for i in active_antennas if i < len(labels)]
        positions = pre["positions"] if pre.get("positions") is not None else positions
        file_records = pre.get("file_records") or file_records
    payload = {
        "schema": SCHEMA,
        "antenna_positions": np.asarray(positions, dtype=np.float64).tolist(),
        "active_antennas": [int(i) for i in active_antennas],
        "file_records": _records(file_records),
    }
    out = Path(path)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def load_preset(path: str | Path) -> dict[str, Any]:
    """Read and type-check a preset file; raises ValueError with a readable reason."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("not a JSON object")
        schema = data.get("schema", SCHEMA)
        if schema != SCHEMA:
            raise ValueError(f"unsupported schema '{schema}'")
        preset: dict[str, Any] = {"schema": SCHEMA}
        if data.get("antenna_positions"):
            pos = np.asarray(data["antenna_positions"], dtype=np.float64)
            if pos.ndim != 2 or pos.shape[1] not in (2, 3) or not np.all(np.isfinite(pos)):
                raise ValueError("antenna_positions must be a list of finite [x, y, z]")
            preset["antenna_positions"] = pos
        if "active_antennas" in data:
            preset["active_antennas"] = sorted({int(i) for i in data["active_antennas"]})
        preset["file_records"] = _records(data.get("file_records") or [])
        return preset
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Cannot read setup preset {Path(path).name}: {exc}") from exc


def apply_preset(ds: MWIDataset, preset: dict[str, Any]) -> tuple[MWIDataset, list[str]]:
    """Apply mapping -> positions -> antenna subset. Validates first; returns (dataset, notes)."""
    if (ds.metadata or {}).get("pre_subset"):
        raise ValueError("Undo the antenna subset before loading a setup preset.")
    notes: list[str] = []
    pos = preset.get("antenna_positions")
    n_ant = pos.shape[0] if pos is not None else n_antennas_of(ds)
    active = preset.get("active_antennas")
    if active is not None and (not active or min(active) < 0 or max(active) >= n_ant):
        raise ValueError(f"The preset's active antennas do not fit an array of {n_ant} antennas.")

    updated: list[dict[str, Any]] = []
    changed = False
    ds_records = (ds.metadata or {}).get("file_records") or []
    saved = {Path(r["filename"]).name: r for r in preset.get("file_records") or []}
    if ds_records and saved:
        unmatched = []
        for rec in ds_records:
            name = Path(str(rec.get("filename", ""))).name
            old = (int(rec["tx_idx"]), int(rec["rx_idx"]))
            match = saved.pop(name, None)
            new = (int(match["tx_idx"]), int(match["rx_idx"])) if match else old
            if match is None:
                unmatched.append(name)
            changed = changed or new != old
            updated.append({**rec, "old_tx_idx": old[0], "old_rx_idx": old[1], "tx_idx": new[0], "rx_idx": new[1]})
        if unmatched:
            notes.append(f"{len(unmatched)} loaded file(s) are not in the preset: {', '.join(unmatched[:8])}")
        if saved:
            notes.append(f"{len(saved)} preset file(s) are not loaded: {', '.join(list(saved)[:8])}")

    out = ds
    if changed:
        work = ds.copy()
        if pos is not None:
            work.antenna_positions = np.column_stack([pos, np.zeros((pos.shape[0], 3 - pos.shape[1]))])
            work.tx_rx_pairs = None  # rebuilt by remap_pairs
        out = remap_pairs(work, updated)
    if pos is not None:
        full = np.column_stack([pos, np.zeros((pos.shape[0], 3 - pos.shape[1]))])
        cur = ds.antenna_positions
        if changed or cur is None or cur.shape != full.shape or not np.allclose(cur, full):
            out = set_positions(out, full)
    if active is not None and len(active) < n_ant:
        out = subset_antennas(out, active)
    if out is ds:
        notes.append("The dataset already matches the preset.")
    return out, notes
