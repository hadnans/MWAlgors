"""Run a 2D image operator on a 2D image, or slice by slice along z on a 3D volume."""

from __future__ import annotations

from typing import Callable

import numpy as np


def apply_slicewise(image: np.ndarray, grid_shape: tuple[int, ...], fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Return fn applied to every z-slice, shaped `grid_shape` (ny, nx[, nz])."""
    arr = np.asarray(image).reshape(grid_shape)
    if arr.ndim == 2:
        return np.asarray(fn(arr))
    return np.stack([np.asarray(fn(arr[:, :, k])) for k in range(arr.shape[2])], axis=2)
