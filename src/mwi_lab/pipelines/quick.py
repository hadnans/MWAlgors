"""Files to picture in one call: subtract the empty scan if there is one, convert to time, image."""

from __future__ import annotations

from typing import Any, Optional

from mwi_lab.core.dataset import MWIDataset
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.preprocessing.reference import has_subtraction, subtract_background
from mwi_lab.preprocessing.time_conversion import sparam_to_time

NO_EMPTY_NOTE = "No empty scan: static reflections may hide the target."


def quick_image(
    ds: MWIDataset,
    registry: dict[str, Any],
    manager: Any,
    domain: ImagingDomain,
    context: Optional[dict[str, Any]] = None,
    algorithm: str = "das",
) -> tuple[MWIDataset, Any, list[str]]:
    """Return (prepared dataset, experiment record, plain-words notes).

    The prepared dataset is `ds` itself when nothing had to be done to it.
    """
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

    entry = registry[algorithm]
    if (
        entry.manifest.requires_domain == "time"
        and ds.time_signals is None
        and ds.S is not None
        and ds.frequencies is not None
    ):
        ds = sparam_to_time(ds, mode="bandpass", pad_factor=4, window="hann", keep_complex=True)
        notes.append("Converted to time signals (Hann window).")

    record = manager.run_and_record(ds, domain, algorithm, params={}, context=context)

    x0, x1 = (round(v * 1000) for v in domain.x_range)
    y0, y1 = (round(v * 1000) for v in domain.y_range)
    notes.append(f"Background εr = {ds.permittivity_bg:.2f}{' (air)' if abs(ds.permittivity_bg - 1) < 0.005 else ''}.")
    notes.append(f"Grid: x {x0} to {x1} mm, y {y0} to {y1} mm, {domain.nx}×{domain.ny} pixels.")
    notes.append(f"Algorithm: {entry.manifest.name}.")
    return ds, record, notes
