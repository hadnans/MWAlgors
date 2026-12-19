"""Standard 1D, 2D, and 3D antenna array geometry builders."""

from __future__ import annotations

import numpy as np


def make_linear_array(
    n_antennas: int,
    length_m: float,
    y_offset_m: float = 0.0,
    z_offset_m: float = 0.0,
    axis: str = "x",
) -> np.ndarray:
    """Create a uniformly spaced 1D linear aperture centered at 0 along `axis`."""
    coords = np.linspace(-length_m / 2.0, length_m / 2.0, n_antennas, dtype=np.float64)
    pos = np.zeros((n_antennas, 3), dtype=np.float64)
    if axis == "x":
        pos[:, 0] = coords
        pos[:, 1] = y_offset_m
        pos[:, 2] = z_offset_m
    elif axis == "y":
        pos[:, 0] = y_offset_m
        pos[:, 1] = coords
        pos[:, 2] = z_offset_m
    else:
        raise ValueError(f"axis must be 'x' or 'y', got {axis!r}.")
    return pos


def make_circular_array(
    n_antennas: int,
    radius_m: float,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    start_angle_rad: float = 0.0,
) -> np.ndarray:
    """Create a 2D circular antenna ring (standard breast/head MWI geometry)."""
    angles = start_angle_rad + np.linspace(0.0, 2.0 * np.pi, n_antennas, endpoint=False)
    pos = np.zeros((n_antennas, 3), dtype=np.float64)
    pos[:, 0] = center[0] + radius_m * np.cos(angles)
    pos[:, 1] = center[1] + radius_m * np.sin(angles)
    pos[:, 2] = center[2]
    return pos


def make_planar_array(
    nx: int,
    ny: int,
    width_x_m: float,
    width_y_m: float,
    z_m: float = 0.0,
) -> np.ndarray:
    """Create a uniform 2D rectilinear planar aperture at z = z_m."""
    xs = np.linspace(-width_x_m / 2.0, width_x_m / 2.0, nx, dtype=np.float64)
    ys = np.linspace(-width_y_m / 2.0, width_y_m / 2.0, ny, dtype=np.float64)
    XX, YY = np.meshgrid(xs, ys, indexing="xy")
    return np.column_stack([XX.ravel(), YY.ravel(), np.full(nx * ny, z_m, dtype=np.float64)])


def make_cylindrical_array(
    n_angles: int,
    n_z: int,
    radius_m: float,
    height_m: float,
) -> np.ndarray:
    """Create a 3D cylindrical aperture."""
    ring = make_circular_array(n_angles, radius_m)
    zs = np.linspace(-height_m / 2.0, height_m / 2.0, n_z, dtype=np.float64)
    blocks = []
    for z in zs:
        b = ring.copy()
        b[:, 2] = z
        blocks.append(b)
    return np.vstack(blocks)
