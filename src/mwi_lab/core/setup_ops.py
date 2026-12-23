"""Pure dataset operations for the antenna setup: subset, Tx/Rx remap and positions (Qt-free)."""

from __future__ import annotations

from typing import Any

import numpy as np

from mwi_lab.core.dataset import MWIDataset, validate_dataset_shapes

MATRIX_KEYS = ("S11_matrix", "S21_matrix", "S12_matrix", "S22_matrix")


def n_antennas_of(ds: MWIDataset) -> int:
    if ds.antenna_positions is not None:
        return int(ds.antenna_positions.shape[0])
    if ds.S is not None:
        return int(max(ds.S.shape[0], ds.S.shape[1]))
    if ds.tx_rx_pairs is not None and ds.tx_rx_pairs.size:
        return int(ds.tx_rx_pairs.max()) + 1
    return 0


def antenna_labels(ds: MWIDataset, n: int | None = None) -> list[int]:
    """1-based label of every antenna; survives subsetting, so antenna 5 stays "5"."""
    n = n_antennas_of(ds) if n is None else n
    stored = (ds.metadata or {}).get("antenna_labels")
    if stored is not None and len(stored) == n:
        return [int(v) for v in stored]
    return list(range(1, n + 1))


def channel_text(tx: int, rx: int, labels: list[int], primary: str = "S21") -> tuple[str, str]:
    """Reflection and transmission descriptions of one file (0-based indices, labelled output)."""
    lt = labels[tx] if 0 <= tx < len(labels) else tx + 1
    lr = labels[rx] if 0 <= rx < len(labels) else rx + 1
    return f"S11 (Ant {lt}), S22 (Ant {lr})", f"{primary} (Ant {lt}→{lr})"


def channel_pairs(ds: MWIDataset) -> np.ndarray | None:
    """(tx, rx) of every channel, i.e. of every row of the time arrays."""
    if ds.tx_rx_pairs is not None:
        return np.asarray(ds.tx_rx_pairs, dtype=np.int64)
    arr = ds.time_signals if ds.time_signals is not None else ds.reference_time_signals
    if ds.S is not None:
        n_tx, n_rx = ds.S.shape[:2]
        if arr is None or arr.shape[0] == n_tx * n_rx:
            return np.array([(i, j) for i in range(n_tx) for j in range(n_rx)], dtype=np.int64)
    if arr is not None and arr.shape[0] == n_antennas_of(ds):
        return np.array([(i, i) for i in range(arr.shape[0])], dtype=np.int64)
    return None


def clear_time_data(ds: MWIDataset) -> None:
    """Drop time traces derived from S (in place, on a copy); auto-IFFT rebuilds them."""
    ds.time_signals = None
    ds.time = None
    ds.reference_time_signals = None
    ds.time_signal_kind = "none"


def subset_antennas(ds: MWIDataset, idx: list[int]) -> MWIDataset:
    """Keep only the antennas `idx` (0-based, current numbering)."""
    n = n_antennas_of(ds)
    keep = sorted(set(int(i) for i in idx))
    if not keep or keep[0] < 0 or keep[-1] >= n:
        raise ValueError(f"Antenna selection must be a non-empty subset of 1..{n}.")
    new_of = {old: new for new, old in enumerate(keep)}
    keep_arr = np.asarray(keep, dtype=np.int64)
    labels = antenna_labels(ds, n)

    pairs = channel_pairs(ds)
    mask = None
    if pairs is not None:
        mask = np.array([int(t) in new_of and int(r) in new_of for t, r in pairs], dtype=bool)
        if not mask.any():
            raise ValueError("No measurement channel survives this antenna selection; keep both Tx and Rx antennas.")

    out = ds.copy()
    if pairs is None and (out.time_signals is not None or out.reference_time_signals is not None):
        raise ValueError("Time traces cannot be matched to antennas (no tx_rx_pairs).")

    def _cut(arr: np.ndarray) -> np.ndarray:
        for axis in (0, 1):
            if 1 < arr.shape[axis] != n:  # match the matrix to the coordinate table first
                shape = list(arr.shape)
                shape[axis] = n
                sized = np.zeros(shape, dtype=arr.dtype)
                span = tuple(slice(0, min(a, b)) for a, b in zip(arr.shape, shape))
                sized[span] = arr[span]
                arr = sized
            if arr.shape[axis] == n:
                arr = np.take(arr, keep_arr, axis=axis)
        return arr.copy()

    if "pre_subset" not in out.metadata:
        out.metadata["pre_subset"] = {
            "positions": None if ds.antenna_positions is None else ds.antenna_positions.tolist(),
            "file_records": [dict(r) for r in ds.metadata.get("file_records") or []],
        }
    if out.antenna_positions is not None:
        out.antenna_positions = out.antenna_positions[keep_arr].copy()
    if out.S is not None:
        out.S = _cut(out.S)
    if out.reference_S is not None:
        out.reference_S = _cut(out.reference_S)
    for key in MATRIX_KEYS:
        if out.metadata.get(key) is not None:
            out.metadata[key] = _cut(np.asarray(out.metadata[key]))
    if mask is not None:
        if out.time_signals is not None:
            out.time_signals = out.time_signals[mask].copy()
        if out.reference_time_signals is not None:
            out.reference_time_signals = out.reference_time_signals[mask].copy()
        out.tx_rx_pairs = np.array(
            [(new_of[int(t)], new_of[int(r)]) for t, r in pairs[mask]], dtype=np.int64
        ).reshape(-1, 2)
    if out.metadata.get("file_records"):
        recs = []
        for r in out.metadata["file_records"]:
            t, x = int(r["tx_idx"]), int(r["rx_idx"])
            if t in new_of and x in new_of:
                recs.append({**r, "tx_idx": new_of[t], "rx_idx": new_of[x]})
        out.metadata["file_records"] = recs
    out.metadata["antenna_labels"] = [labels[i] for i in keep]
    out.active_channel_indices = None
    out.processing_history.append(f"select_antennas({[labels[i] for i in keep]})")
    validate_dataset_shapes(out)
    return out


def remap_pairs(ds: MWIDataset, records: list[dict[str, Any]]) -> MWIDataset:
    """Move every file's data from (old_tx_idx, old_rx_idx) to (tx_idx, rx_idx)."""
    if ds.S is None:
        raise ValueError("Remapping needs S-parameters.")
    if ds.metadata.get("extra_channels"):
        raise ValueError("Undo the extra S11/S22/S12 channels before changing the file mapping.")
    n_coord = None if ds.antenna_positions is None else int(ds.antenna_positions.shape[0])
    seen: set[tuple[int, int]] = set()
    moves: list[tuple[int, int, int, int]] = []
    for r in records:
        new = (int(r["tx_idx"]), int(r["rx_idx"]))
        old = (int(r.get("old_tx_idx", new[0])), int(r.get("old_rx_idx", new[1])))
        if new in seen:
            raise ValueError(f"Duplicate (Tx, Rx) assignment in the mapping: file {r.get('filename', '')}.")
        seen.add(new)
        if min(new) < 0 or (n_coord is not None and max(new) >= n_coord):
            raise ValueError(f"Tx/Rx of file {r.get('filename', '')} is outside the coordinate table.")
        moves.append((*old, *new))

    out = ds.copy()
    n = n_coord if n_coord is not None else max(n_antennas_of(ds), max(max(p) for p in seen) + 1)

    def _move(arr: np.ndarray) -> np.ndarray:
        dst = np.zeros((n, n, arr.shape[2]), dtype=arr.dtype)
        for ot, orx, nt, nr in moves:
            if ot < arr.shape[0] and orx < arr.shape[1]:
                dst[nt, nr] = arr[ot, orx]
        return dst

    out.S = _move(out.S)
    if out.reference_S is not None:
        out.reference_S = _move(out.reference_S)
    for key in MATRIX_KEYS:
        if out.metadata.get(key) is not None:
            out.metadata[key] = _move(np.asarray(out.metadata[key]))
    out.tx_rx_pairs = np.array([(nt, nr) for _, _, nt, nr in moves], dtype=np.int64).reshape(-1, 2)
    clear_time_data(out)
    out.active_channel_indices = None
    labels = antenna_labels(out, n)
    primary = str(out.metadata.get("primary_transmission", "S21"))
    new_records = []
    for r in records:
        rec = {k: v for k, v in r.items() if k not in ("old_tx_idx", "old_rx_idx")}
        refl, trans = channel_text(int(rec["tx_idx"]), int(rec["rx_idx"]), labels, primary)
        rec["reflection_channels"], rec["transmission_channels"] = refl, trans
        new_records.append(rec)
    out.metadata["file_records"] = new_records
    out.processing_history.append(f"remap_file_pairs(n_files={len(records)})")
    validate_dataset_shapes(out)
    return out


def set_positions(ds: MWIDataset, pos: np.ndarray) -> MWIDataset:
    """Attach antenna coordinates [N, 2|3] in metres."""
    arr = np.asarray(pos, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] not in (2, 3) or arr.shape[0] == 0:
        raise ValueError(f"Antenna coordinates must have shape [n, 3], got {arr.shape}.")
    if arr.shape[1] == 2:
        arr = np.column_stack([arr, np.zeros(arr.shape[0])])
    if ds.tx_rx_pairs is not None and ds.tx_rx_pairs.size and arr.shape[0] <= int(ds.tx_rx_pairs.max()):
        raise ValueError(
            f"The array has {arr.shape[0]} antennas, but the data references antenna {int(ds.tx_rx_pairs.max()) + 1}."
        )
    out = ds.copy()
    out.antenna_positions = arr.copy()
    if len(out.metadata.get("antenna_labels") or []) not in (0, arr.shape[0]):
        out.metadata.pop("antenna_labels", None)
        out.metadata.pop("pre_subset", None)
    out.processing_history.append(f"attach_antenna_array(n={arr.shape[0]})")
    validate_dataset_shapes(out)
    return out
