"""Files to picture in one call: subtract the empty scan if there is one, convert to time, image."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from mwi_lab.core.dataset import MWIDataset
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.metrics.evidence import assess_evidence
from mwi_lab.preprocessing.reference import has_subtraction, subtract_background
from mwi_lab.preprocessing.time_conversion import auto_time

NO_EMPTY_NOTE = "No empty scan: static reflections may hide the target."
FEW_PATHS = 7  # up to here robust_image found the target more often on simulated scans, above it BPA


def n_paths(ds: MWIDataset) -> int:
    """Antenna paths in use; a pair measured in both directions is one path."""
    if ds.tx_rx_pairs is None:
        return ds.n_channels
    return len(np.unique(np.sort(ds.tx_rx_pairs, axis=1), axis=0))


def choose_algorithm(ds: MWIDataset) -> str:
    """The standard picture for this scan."""
    if ds.S is None or ds.frequencies is None:
        return "das"  # time signals only
    return "robust_image" if n_paths(ds) <= FEW_PATHS else "bpa"


def prepare(ds: MWIDataset, manifest: Any) -> tuple[MWIDataset, list[str]]:
    """Subtract the empty scan if there is one and convert to time if the algorithm needs it."""
    notes: list[str] = []
    subtracted = any("empty_reference" in h and "subtract" in h for h in ds.processing_history)
    if ds.reference_S is not None and not subtracted and not has_subtraction(ds):
        ds = subtract_background(ds, "empty_reference")
        notes.append("Subtracted the empty scan.")
    elif subtracted:
        notes.append("The empty scan was already subtracted.")
    elif has_subtraction(ds):
        notes.append("Kept the background subtraction you applied earlier.")
    else:
        notes.append(NO_EMPTY_NOTE)
    if (
        manifest.requires_domain == "time"
        and ds.time_signals is None
        and ds.S is not None
        and ds.frequencies is not None
    ):
        ds = auto_time(ds)
        notes.append("Converted to time signals (Hann window).")
    return ds, notes


def quick_image(
    ds: MWIDataset,
    registry: dict[str, Any],
    manager: Any,
    domain: ImagingDomain,
    context: Optional[dict[str, Any]] = None,
    algorithm: Optional[str] = None,
) -> tuple[MWIDataset, Any, list[str]]:
    """Return (prepared dataset, experiment record, plain-words notes).

    Without `algorithm` it is chosen by the number of paths. The prepared dataset is `ds` itself when nothing had to be
    done to it.
    """
    algorithm = algorithm or choose_algorithm(ds)
    entry = registry[algorithm]
    ds, notes = prepare(ds, entry.manifest)
    record = manager.run_and_record(ds, domain, algorithm, params={}, context=context)
    try:
        evidence = assess_evidence(ds, domain, eps_confirmed=bool(ds.metadata.get("eps_confirmed")))
    except ValueError:  # time signals only, or no antenna positions: nothing to test
        pass
    else:
        record.result.metadata["evidence"] = evidence.as_dict()
        notes.insert(0, evidence.sentence)
    notes += record.result.warnings

    x0, x1 = (round(v * 1000) for v in domain.x_range)
    y0, y1 = (round(v * 1000) for v in domain.y_range)
    notes.append(f"Background εr = {ds.permittivity_bg:.2f}{' (air)' if abs(ds.permittivity_bg - 1) < 0.005 else ''}.")
    notes.append(f"Grid: x {x0} to {x1} mm, y {y0} to {y1} mm, {domain.nx}×{domain.ny} pixels.")
    paths = n_paths(ds)
    notes.append(f"Algorithm: {entry.manifest.name}, for {paths} antenna path{'s' if paths != 1 else ''}.")
    return ds, record, notes
