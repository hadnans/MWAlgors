"""Which measurements of the lab notes are in a folder, told by the file names (Qt-free)."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import skrf as rf

from mwi_lab.io.scan_folder import touchstone_files

# (key, title, pattern, single antenna?, parameter that must hold data, what it is good for)
PHASES = (
    ("P1", "Antennas alone", r"(?:P1_Unloaded_Ant|AntennaLinearReflection)(\d+)", True, (0, 0),
     "comparing the antennas with each other"),
    ("P2", "Antennas on the empty beaker", r"P2_EmptyBeaker_S11_Ant(\d+)", True, (0, 0), "checking the matching"),
    ("P3", "Paths, empty beaker", r"P3_EmptyBeaker_S21_Tx(\d+)_Rx(\d+)", False, (1, 0), "the reference"),
    ("P4", "Paths, phantom", r"P4_Phantom_S21_.*?Tx(\d+)_Rx(\d+)", False, (1, 0), "removing the background"),
    ("P5", "Paths, targets", r"P5_Targets_S21_.*?Tx(\d+)_Rx(\d+)", False, (1, 0), "the picture"),
)


def check_folder(folder: str | Path) -> dict:
    """{"phases": [{title, needed_for, found, missing, done}], "problems": [sentences], "repeat": bool}."""
    files = [Path(f) for f in touchstone_files(folder)]
    found: dict[str, dict] = {key: {} for key, *_ in PHASES}
    problems, grids, repeat = [], {}, False
    for path in files:
        repeat = repeat or bool(re.search(r"_v\d+$|repeat", path.stem, re.I))
        for key, _, pattern, single, port, _ in PHASES:
            m = re.search(pattern, path.stem, re.I)
            if not m:
                continue
            item = int(m.group(1)) if single else (int(m.group(1)), int(m.group(2)))
            found[key][item] = path.name
            try:
                net = rf.Network(str(path))
                grids.setdefault((net.f.size, float(net.f[0]), float(net.f[-1])), []).append(path.name)
                i, j = (min(p, net.nports - 1) for p in port)
                if not np.any(np.abs(net.s[:, i, j]) > 0):
                    problems.append(f"{path.name}: S{port[0] + 1}{port[1] + 1} is empty. Measure it again.")
            except Exception as exc:  # noqa: BLE001 - one broken file must not stop the list
                problems.append(f"{path.name}: cannot be read ({exc}).")
            break
    antennas = [n for key, *_, in PHASES[:2] for n in found[key]]
    pairs = sorted({p for key, *_ in PHASES[2:] for p in found[key]})
    antennas += [n for p in pairs for n in p]
    every = range(1, max(antennas, default=0) + 1)
    phases = []
    for key, title, _, single, _, use in PHASES:
        if single:
            missing = [f"Antenna {n}" for n in every if n not in found[key]]
        else:
            missing = [f"Tx {a} → Rx {b}" for a, b in pairs if (a, b) not in found[key]]
        nothing = not found[key]
        phases.append({"title": title, "needed_for": use, "found": len(found[key]), "missing": missing,
                       "done": not nothing and not missing})
    if len(grids) > 1:
        usual = max(grids, key=lambda g: len(grids[g]))
        others = [name for grid, names in grids.items() if grid != usual for name in names]
        problems.append(f"Different frequency grids: {', '.join(others[:5])}. Use one setting for all files.")
    if files and not repeat:
        problems.append("No repeat scan. Measure one path twice, to know how small a change you can trust.")
    return {"phases": phases, "problems": problems, "repeat": repeat}


def checklist_lines(result: dict) -> list[str]:
    """The result as short lines for a card."""
    lines = []
    for p in result["phases"]:
        if p["done"]:
            lines.append(f"✓ {p['title']}: {p['found']} files.")
        elif not p["found"]:
            lines.append(f"○ {p['title']}: none yet. Needed for {p['needed_for']}.")
        else:
            lines.append(f"! {p['title']}: Missing: {', '.join(p['missing'])}. Needed for {p['needed_for']}.")
    return lines + result["problems"]
