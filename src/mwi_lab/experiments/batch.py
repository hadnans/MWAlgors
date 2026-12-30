"""Run one processing recipe over many measurement files (Qt-free).

A file that cannot be imaged honestly gets a row that says why. Nothing is assumed silently: when a file
has no antenna positions, the layout of the scan loaded in the app is used, and only when it has the same
number of antennas.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from mwi_lab.core.dataset import MWIDataset
from mwi_lab.core.setup_ops import n_antennas_of, set_positions

RunFile = Callable[[MWIDataset], tuple[Any, dict[str, Any]]]


def with_layout(ds: MWIDataset, positions: Optional[np.ndarray]) -> tuple[MWIDataset, str]:
    """(dataset with antenna positions, where they came from). Raises ValueError when there are none to use."""
    if ds.antenna_positions is not None:
        return ds, "file"
    n = n_antennas_of(ds)
    if positions is None:
        raise ValueError("No antenna positions in this file. Load one scan and set its antennas first.")
    if len(positions) != n:
        raise ValueError(f"No antenna positions in this file, and the loaded layout has {len(positions)} antennas, not {n}.")
    return set_positions(ds, positions), "loaded scan"


def run_batch(
    files: Sequence[Path],
    load: Callable[[Path], MWIDataset],
    run: RunFile,
    positions: Optional[np.ndarray] = None,
    task_context: Any = None,
) -> list[dict[str, Any]]:
    """One row per file. `run(ds)` returns (reconstruction result, metrics). One bad file never stops the rest."""
    rows: list[dict[str, Any]] = []
    for i, path in enumerate(files):
        if task_context is not None:
            task_context.check_cancelled()
            task_context.progress(int(100 * i / max(len(files), 1)), f"Running {path.name}...")
        row: dict[str, Any] = {"file": path.name, "status": "ok", "antenna_layout": ""}
        try:
            ds, row["antenna_layout"] = with_layout(load(path), positions)
            result, metrics = run(ds)
            row.update(algorithm=result.algorithm_id, runtime_s=result.runtime_s, **metrics)
        except Exception as exc:  # noqa: BLE001 - reported in the row
            row["status"] = f"skipped: {exc or type(exc).__name__}"
        rows.append(row)
    return rows
