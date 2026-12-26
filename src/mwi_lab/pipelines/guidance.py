"""What the user should do next, in one sentence (Qt-free)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def next_step(
    state: Any,
    has_array: bool,
    validation_worst: str,
    bad_files: list[str],
    stale: bool = False,
    findings: Sequence[tuple[str, str]] = (),
) -> tuple[str, str, str]:
    """(sentence, button text, page id or main-window handler name).

    `findings` of `check_scan`: the worst one goes in front of the sentence. After the first image only "bad" ones do.
    """
    text, button, target = _action(state, has_array, bad_files, stale)
    if state.dataset is not None and has_array and not bad_files:
        for level in ("bad", "warn") if state.last_result is None else ("bad",):
            for lv, finding in findings:
                if lv == level:
                    return f"{finding.split('. ')[0].rstrip('.')}. {text}", button, target
    return text, button, target


def _action(state: Any, has_array: bool, bad_files: list[str], stale: bool) -> tuple[str, str, str]:
    """The first match wins."""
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
    if stale:
        return "The data changed after this image was made.", "Run again", "_on_run_algorithm"
    return "Compare algorithms or export a report.", "Compare", "studies.comparison"


Reason = tuple[str, str, str, str]  # (key, sentence, button text, page id or main-window handler name)


def _empty_repeat(ds: Any) -> Reason | None:
    changes = ds.metadata.get("empty_repeat") or {}
    if not changes:
        return None
    worst = float(np.median(list(changes.values())))
    if worst <= 0.3:
        return None
    pairs = ", ".join(k for k, v in sorted(changes.items(), key=lambda kv: -kv[1])[:4] if v > 0.3)
    return ("empty_repeat", f"Two scans of the empty setup differ by {100 * worst:.0f} %. Scan it again, first the pairs {pairs}.",
            "Load empty scan", "_on_load_empty_reference_s2p")


def diagnose(ds: Any, result: Any = None) -> list[Reason]:
    """Why a picture of this scan cannot be trusted more, worst first. Empty: nothing found to blame."""
    from mwi_lab.core.scan_check import BIG_CHANGE, FEW_PATHS, common_arrival
    from mwi_lab.metrics.spots import channels
    from mwi_lab.preprocessing.reference import has_subtraction

    if ds is None or ds.S is None or ds.frequencies is None:
        return []
    out: list[Reason] = []
    pairs, rows = channels(ds)
    paths = [(a, b) for a, b in pairs if a != b]
    n = max([0 if ds.antenna_positions is None else len(ds.antenna_positions), *(k + 1 for p in pairs for k in p)])
    missing = [(a, b) for a in range(n) for b in range(a + 1, n) if (a, b) not in paths]
    if paths and len(paths) < FEW_PATHS and missing:  # a one-antenna-at-a-time scan has no pairs to miss
        named = ", ".join(f"{a + 1}→{b + 1}" for a, b in missing[:4])
        out.append(("few_paths", f"Only {len(paths)} of {len(paths) + len(missing)} pairs were measured. Measure {named} too.",
                    "Add files", "data.import"))
    repeat = _empty_repeat(ds)
    if repeat:
        out.append(repeat)
    subtracted = has_subtraction(ds)
    if not subtracted and ds.reference_S is None:
        out.append(("no_empty", "No empty scan was subtracted, so a fixed reflector looks like a target.",
                    "Load empty scan", "_on_load_empty_reference_s2p"))
    elif not subtracted:
        out.append(("no_empty", "The empty scan is attached but not subtracted.", "Subtract", "_on_subtract_empty"))
    norms = np.linalg.norm(rows, axis=1)
    if norms.size:
        noisy = np.zeros(norms.size, dtype=bool)
        if rows.shape[1] > 8:
            noisy = np.linalg.norm(np.diff(rows, 2, axis=1), axis=1) > 1.5 * norms
        dead = norms < 0.03 * float(np.median(norms))
        bad = [f"{a + 1}→{b + 1}" for (a, b), is_bad in zip(pairs, dead | noisy) if is_bad]
        if bad:
            out.append(("bad_channel", f"Channels {', '.join(bad[:6])} are dead or pure noise. Leave them out.",
                        "Check data", "data.validation"))
    if ds.antenna_positions is None:
        out.append(("positions", "The antenna positions are not known.", "Antenna layout", "imaging.geometry"))
    if ds.provenance == "measured" and not ds.metadata.get("eps_confirmed"):
        out.append(("medium", f"The medium is not confirmed (εr {ds.permittivity_bg:g} is assumed).",
                    "Find the focus", "_on_show_focus"))
    t = common_arrival(ds)
    if t is not None:
        out.append(("common_signal", f"Every path has a strong signal at about {t * 1e9:.1f} ns, probably cables or the room.",
                    "Time gate", "signal.preprocessing"))
    if ds.reference_S is not None and not subtracted and pairs:
        empty = channels(ds, ds.reference_S)[1]
        if empty.shape == rows.shape and np.linalg.norm(empty) > 0:
            change = float(np.linalg.norm(rows - empty) / np.linalg.norm(empty))
            if change > BIG_CHANGE:
                out.append(("drift", f"The signals differ from the empty scan by {100 * change:.0f} %: the direct wave drifted.",
                            "Drift-aware subtraction", "signal.preprocessing"))
    found = (getattr(result, "metadata", None) or {}).get("evidence") if result is not None else None
    if found and found.get("grade") != "not supported":
        for value, grid in ((found["x_m"], result.grid_x), (found["y_m"], result.grid_y)):
            span = float(grid[-1] - grid[0])
            if min(value - float(grid[0]), float(grid[-1]) - value) < 0.05 * span:
                out.append(("edge", "The spot lies at the edge of the picture. Make the area larger.",
                            "Set the area", "imaging.geometry"))
                break
    return out
