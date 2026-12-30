"""How well does the setup repeat? Two scans of the same thing, compared pair by pair (Qt-free).

The limits of the traffic light are rules of thumb.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import skrf as rf

from mwi_lab.io.multi_s2p import suggest_pair_from_filename
from mwi_lab.io.scan_folder import split_scan_folder
from mwi_lab.metrics.fidelity import spectral_fidelity
from mwi_lab.preprocessing.frequency import build_spectral_window

GOOD_DB, USABLE_DB = -40.0, -25.0     # leftover: below the first good, below the second usable
BAND_HZ = (1e9, 6e9)                  # below 1 GHz almost everything is reflected


@dataclass
class PairRepeat:
    label: str               # "Tx 1 → Rx 3 S21"
    parameter: str           # "S11", "S21", ...
    fidelity: float
    change_db: float         # second minus first, strength over the band
    delay_ps: float
    leftover_db: float       # 20 log10(‖S1 - S2‖ / ‖S1‖)
    light: str               # "good", "usable" or "the target may be hidden"


@dataclass
class Repeatability:
    pairs: list
    leftover_db: float       # median over the transmissions (reflections if there are none)
    light: str
    sentence: str
    margin_db: float | None = None    # target signal over leftover
    notes: list = field(default_factory=list)


def load_scan(files: Iterable[str | Path]) -> dict:
    """{(tx, rx, "S21"): (label, frequencies, values)} from the Touchstone files of one scan."""
    out = {}
    for path in map(Path, files):
        net = rf.Network(str(path))
        f, first = np.unique(net.f, return_index=True)
        tx, rx, _ = suggest_pair_from_filename(path.name)
        name = f"Tx {tx} → Rx {rx}" if tx is not None else path.stem.split("_v")[0]
        for i in range(net.nports):
            for j in range(net.nports):
                values = net.s[first, i, j]
                if np.any(np.abs(values) > 0):            # a one-way analyzer leaves S12 and S22 empty
                    parameter = f"S{i + 1}{j + 1}"
                    key = (name, parameter)
                    if key in out:
                        raise ValueError(f"{name} is in this scan twice. Give one scan at a time.")
                    out[key] = (f"{name} {parameter}", f, values)
    return out


def _on_one_grid(a, b, band):
    """Both curves on the first one's frequencies, inside the common range."""
    _, fa, xa = a
    _, fb, xb = b
    use = (fa >= fb[0]) & (fa <= fb[-1])
    if band is not None and np.sum(use & (fa >= band[0]) & (fa <= band[1])) >= 8:
        use &= (fa >= band[0]) & (fa <= band[1])
    if use.sum() < 8:
        raise ValueError("The two scans have no common frequency range.")
    f = np.linspace(fa[use][0], fa[use][-1], int(use.sum()))
    return (f, np.interp(f, fa, xa.real) + 1j * np.interp(f, fa, xa.imag),
            np.interp(f, fb, xb.real) + 1j * np.interp(f, fb, xb.imag))


def _db(x: float) -> float:
    return float(20.0 * np.log10(max(x, 1e-12)))


def _light(leftover_db: float) -> str:
    if leftover_db < GOOD_DB:
        return "good"
    return "usable" if leftover_db <= USABLE_DB else "the target may be hidden"


def compare_scans(first: dict, second: dict, target: dict | None = None,
                  band: tuple | None = BAND_HZ) -> Repeatability:
    """first, second: the same thing measured twice (from load_scan). target: the scan with the object."""
    keys = [k for k in first if k in second]
    if not keys:
        raise ValueError("The two scans share no antenna pair. Check the file names.")
    notes = []
    if len(keys) < max(len(first), len(second)):
        notes.append(f"Only {len(keys)} curves are in both scans; the others are left out.")
    pairs = []
    for key in keys:
        f, a, b = _on_one_grid(first[key], second[key], band)
        fid, _, delay = spectral_fidelity(a, b, f, build_spectral_window(f.size, window="hann"))
        left = _db(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-300))
        pairs.append(PairRepeat(first[key][0], key[1], float(fid[0]),
                                _db(np.linalg.norm(b) / max(np.linalg.norm(a), 1e-300)),
                                float(delay[0] * 1e12), left, _light(left)))
    through = [p for p in pairs if p.parameter[1] != p.parameter[2]]
    used = through or pairs
    leftover = float(np.median([p.leftover_db for p in used]))
    margin = None
    if target is not None:
        changes = []
        for key in keys:
            if key in target and any(first[key][0] == p.label for p in used):
                _, a, t = _on_one_grid(first[key], target[key], band)
                changes.append(_db(np.linalg.norm(t - a) / max(np.linalg.norm(a), 1e-300)))
        if not changes:
            raise ValueError("The target scan shares no antenna pair with the empty scans.")
        margin = float(np.median(changes)) - leftover
        sentence = (f"The target signal is {abs(margin):.0f} dB {'above' if margin >= 0 else 'below'} "
                    "what changes between two empty scans.")
    else:
        sentence = f"What changes between the two scans is {abs(leftover):.0f} dB below the signal: {_light(leftover)}."
        if leftover >= 0:
            sentence = "Between the two scans as much changes as the whole signal: the target may be hidden."
    return Repeatability(pairs, leftover, _light(leftover), sentence, margin, notes)


def compare_folder(folder: str | Path, second: str | Path, band: tuple | None = BAND_HZ) -> Repeatability:
    """Two empty scans in two folders; a target group found in the first folder is used too."""
    a, b = split_scan_folder(folder), split_scan_folder(second)
    empty = a["empty"] or a["target"]
    return compare_scans(load_scan(empty), load_scan(b["empty"] or b["target"]),
                         load_scan(a["target"]) if a["empty"] and a["target"] else None, band)
