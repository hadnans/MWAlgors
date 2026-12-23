"""Use S11 / S22 / S12 of every 2-port file as extra imaging channels (off by default)."""

from __future__ import annotations

import numpy as np

from mwi_lab.core.dataset import MWIDataset, validate_dataset_shapes
from mwi_lab.core.setup_ops import clear_time_data
from mwi_lab.preprocessing.reference import has_subtraction


def expand_channels(ds: MWIDataset, reflections: bool = True, reverse: bool = True) -> MWIDataset:
    """For file T{i}_R{j}: S11 -> (i, i), S22 -> (j, j), S12 -> (j, i). Never overwrites a measured pair."""
    records = ds.metadata.get("file_records") or []
    if ds.S is None or ds.tx_rx_pairs is None or not records or ds.metadata.get("S11_matrix") is None:
        raise ValueError("Extra channels need a scan assembled from .s2p files.")
    if ds.metadata.get("extra_channels"):
        raise ValueError("The extra channels are already added.")
    history = " ".join(ds.processing_history).lower()
    if has_subtraction(ds) or ds.calibration_status != "uncalibrated" or "apply_frequency_window" in history or "gate" in history:
        raise ValueError("Add the extra channels on the raw data, before subtraction, calibration, window or gate.")

    other = "S21_matrix" if ds.metadata.get("primary_transmission") == "S12" else "S12_matrix"
    out = ds.copy()
    measured = {(int(t), int(r)) for t, r in out.tx_rx_pairs}
    added: list[tuple[int, int]] = []

    def _add(tx: int, rx: int, key: str, src: tuple[int, int]) -> None:
        trace = np.asarray(ds.metadata[key])[src]
        if (tx, rx) in measured or (tx, rx) in added or not np.any(trace):
            return
        out.S[tx, rx] = trace
        added.append((tx, rx))

    for rec in records:
        i, j = int(rec["tx_idx"]), int(rec["rx_idx"])
        if reflections:
            _add(i, i, "S11_matrix", (i, j))
            _add(j, j, "S22_matrix", (i, j))
        if reverse:
            _add(j, i, other, (i, j))
    if not added:
        raise ValueError("No extra channels to add: every reflection and reverse pair is already measured.")

    out.tx_rx_pairs = np.vstack([out.tx_rx_pairs, np.array(added, dtype=np.int64)])
    clear_time_data(out)
    out.active_channel_indices = None
    out.measurement_mode = "multistatic"
    out.metadata["extra_channels"] = {"reflections": reflections, "reverse": reverse}
    out.processing_history.append(f"expand_channels(added={len(added)})")
    validate_dataset_shapes(out)
    return out
