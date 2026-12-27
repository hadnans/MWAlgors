"""Where do methods of different families put their strongest spot? For information; it never raises a grade."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

SPOT_M = 0.01


def strongest_spot(image: np.ndarray, grid_x: np.ndarray, grid_y: np.ndarray) -> tuple[float, float]:
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr.max(axis=2)
    iy, ix = np.unravel_index(int(np.nanargmax(arr)), arr.shape)
    return float(grid_x[ix]), float(grid_y[iy])


def agreement_map(
    spots: Sequence[tuple[str, float, float]], grid_x: np.ndarray, grid_y: np.ndarray, radius_m: float = SPOT_M
) -> tuple[np.ndarray, int]:
    """(families within `radius_m` of each pixel, number of families) from (family, x, y) of every picture.

    Two methods of one family count once: they make the same mistakes.
    """
    xx, yy = np.meshgrid(grid_x, grid_y)
    near: dict[str, np.ndarray] = {}
    for family, x, y in spots:
        disc = np.hypot(xx - x, yy - y) <= radius_m
        near[family] = disc | near.get(family, False)
    count = np.sum(list(near.values()), axis=0) if near else np.zeros(xx.shape)
    return np.asarray(count, dtype=np.float64), len(near)
