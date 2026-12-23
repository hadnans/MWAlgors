"""Dataset fingerprint: identifies the data a cached result or a report figure came from."""

from __future__ import annotations

import hashlib
from typing import Optional

import numpy as np

from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain


def dataset_fingerprint(ds: Optional[MWIDataset]) -> str:
    if ds is None:
        return "none"
    h = hashlib.blake2b(digest_size=12)
    h.update(ds.name.encode("utf-8", errors="ignore"))
    h.update(f"{ds.permittivity_bg:.6g}|{ds.propagation_velocity:.6g}".encode("ascii"))
    for arr in (ds.frequencies, ds.S, ds.time_signals, ds.antenna_positions, ds.tx_rx_pairs, ds.reference_S):
        if arr is None:
            h.update(b"-")
            continue
        h.update(str(arr.shape).encode("ascii"))
        h.update(np.ascontiguousarray(arr).tobytes())
    h.update("|".join(ds.processing_history).encode("utf-8", errors="ignore"))
    return h.hexdigest()


def stamp_result(result: ReconstructionResult, ds: MWIDataset, domain: ImagingDomain) -> None:
    """Record on the result where it came from (data, phantom, antennas, time)."""
    import time

    result.metadata = {
        **(result.metadata or {}),
        "dataset_hash": dataset_fingerprint(ds),
        "dataset_name": ds.name,
        "history": list(ds.processing_history),
        "phantom_radius_m": domain.phantom_radius_m,
        "antenna_positions": None if ds.antenna_positions is None else ds.antenna_positions.copy(),
        "created": time.strftime("%H:%M:%S"),
    }
