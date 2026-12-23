"""What the user should do next, in one sentence (Qt-free)."""

from __future__ import annotations

from typing import Any


def next_step(state: Any, has_array: bool, validation_worst: str, bad_files: list[str]) -> tuple[str, str, str]:
    """(sentence, button text, page id or main-window handler name). The first match wins."""
    ds = state.dataset
    if ds is None:
        return "Load your scan.", "Import", "_on_load_single_file"
    if bad_files:
        total = len((ds.metadata or {}).get("file_records") or []) or len(bad_files)
        return f"{len(bad_files)} of {total} files need attention.", "Open Geometry", "imaging.geometry"
    if not has_array:
        return "Tell the app where the antennas are.", "Open Geometry", "imaging.geometry"
    subtracted = any("empty_reference" in h and "subtract" in h for h in ds.processing_history)
    if ds.reference_S is not None and not subtracted:
        return "Subtract the empty scan.", "Subtract", "_on_subtract_empty"
    if state.last_result is None:
        return "Ready to make an image.", "Quick Image", "_on_quick_image"
    return "Compare algorithms or export a report.", "Compare", "studies.comparison"
