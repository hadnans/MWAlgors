"""A demo VNA measurement on disk: T{i}_R{j}.s2p files with an empty scan."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import skrf as rf

from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers

TARGET_XY_M = (0.025, -0.02)
ARRAY_RADIUS_M = 0.10


def write_demo_scan(folder: str | Path, n: int = 8, n_freq: int = 51) -> Path:
    """Write `target/`, `empty/`, `coords.csv` and `expected.json` under `folder`.

    One 2-port file per antenna pair i < j: S21 = S12 is the simulated path
    (scatterer + static clutter; clutter only for the empty scan), S11/S22 are
    frequency-dependent antenna reflections near -15 dB.
    """
    folder = Path(folder)
    kwargs = dict(
        n_antennas=n, radius_or_length_m=ARRAY_RADIUS_M, f_min_hz=1e9, f_max_hz=6e9,
        n_freq=n_freq, measurement_mode="multistatic", static_clutter_amp=0.6,
    )
    target = simulate_point_scatterers([PointScatterer(*TARGET_XY_M, reflectivity=0.6)], **kwargs)
    empty = simulate_point_scatterers([], **kwargs)
    f = target.frequencies

    def reflection(i: int) -> np.ndarray:
        level = 10.0 ** (-15.0 / 20.0) * (1.0 + 0.25 * np.cos(2.0 * np.pi * f * 0.7e-9 + i))
        return level * np.exp(-2j * np.pi * f * (0.4e-9 + 0.01e-9 * i))

    frequency = rf.Frequency.from_f(f, unit="hz")
    for sub, ds in (("target", target), ("empty", empty)):
        (folder / sub).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            for j in range(i + 1, n):
                s = np.zeros((f.size, 2, 2), dtype=np.complex128)
                s[:, 0, 0], s[:, 1, 1] = reflection(i), reflection(j)
                s[:, 1, 0] = s[:, 0, 1] = ds.S[i, j]
                name = f"T{i + 1}_R{j + 1}"
                rf.Network(frequency=frequency, s=s, z0=50, name=name).write_touchstone(
                    filename=name, dir=str(folder / sub)
                )

    positions = np.asarray(target.antenna_positions)
    rows = "\n".join(f"{x:.9f},{y:.9f},{z:.9f}" for x, y, z in positions)
    (folder / "coords.csv").write_text("x,y,z\n" + rows + "\n", encoding="utf-8")
    expected = {"target_m": [*TARGET_XY_M, 0.0], "tolerance_m": 0.01, "n_antennas": n, "n_freq": n_freq}
    (folder / "expected.json").write_text(json.dumps(expected, indent=2), encoding="utf-8")
    return folder
