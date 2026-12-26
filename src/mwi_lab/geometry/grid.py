"""Imaging domain grid, ROI masks, and aperture/spatial sampling checks."""

from __future__ import annotations

import dataclasses

from dataclasses import dataclass
from typing import Any, Optional
import numpy as np


@dataclass
class ImagingDomain:
    """2D or 3D Cartesian imaging grid with optional phantom/target/clutter masks."""

    x_range: tuple[float, float] = (-0.08, 0.08)
    y_range: tuple[float, float] = (-0.08, 0.08)
    z_range: Optional[tuple[float, float]] = None
    nx: int = 81
    ny: int = 81
    nz: int = 1
    phantom_radius_m: Optional[float] = None
    phantom_center: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        self.x = np.linspace(self.x_range[0], self.x_range[1], self.nx, dtype=np.float64)
        self.y = np.linspace(self.y_range[0], self.y_range[1], self.ny, dtype=np.float64)
        if self.z_range is not None and self.nz > 1:
            self.z = np.linspace(self.z_range[0], self.z_range[1], self.nz, dtype=np.float64)
            X, Y, Z = np.meshgrid(self.x, self.y, self.z, indexing="xy")
            self.grid_shape = (self.ny, self.nx, self.nz)
            self.points = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
        else:
            z0 = float(self.z_range[0]) if self.z_range is not None else 0.0
            self.z = np.array([z0], dtype=np.float64)
            X, Y = np.meshgrid(self.x, self.y, indexing="xy")
            self.grid_shape = (self.ny, self.nx)
            self.points = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, z0, dtype=np.float64)])

    @property
    def dx(self) -> float:
        return float(abs(self.x[1] - self.x[0])) if self.nx > 1 else 0.0

    @property
    def dy(self) -> float:
        return float(abs(self.y[1] - self.y[0])) if self.ny > 1 else 0.0

    def get_phantom_mask(self) -> np.ndarray:
        """Boolean mask inside circular/cylindrical phantom boundary (or all True if unset)."""
        if self.phantom_radius_m is None:
            return np.ones(self.grid_shape, dtype=bool)
        cx, cy = self.phantom_center
        X = self.points[:, 0].reshape(self.grid_shape)
        Y = self.points[:, 1].reshape(self.grid_shape)
        return ((X - cx) ** 2 + (Y - cy) ** 2) <= self.phantom_radius_m ** 2


def check_aperture_and_sampling(
    antenna_positions: np.ndarray,
    frequencies: Optional[np.ndarray],
    velocity: float,
) -> dict[str, Any]:
    """Compute physical resolution limits, grating-lobe sampling, and alias-free range."""
    pos = np.asarray(antenna_positions, dtype=np.float64)
    n_ant = pos.shape[0]
    min_spacing = float("inf")
    aperture_extent = 0.0
    if n_ant > 1:
        dists = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
        aperture_extent = float(np.max(dists))
        np.fill_diagonal(dists, np.inf)
        min_spacing = float(np.min(dists))

    info: dict[str, Any] = {
        "n_antennas": n_ant,
        "velocity_m_s": velocity,
        "aperture_extent_m": aperture_extent,
        "min_element_spacing_m": min_spacing if np.isfinite(min_spacing) else None,
        "warnings": [],
    }

    if frequencies is not None and frequencies.size >= 2:
        f_min = float(np.min(frequencies))
        f_max = float(np.max(frequencies))
        bw = f_max - f_min
        df = float(np.mean(np.diff(np.sort(frequencies))))
        lambda_min = velocity / f_max if f_max > 0 else float("inf")
        lambda_c = velocity / (0.5 * (f_min + f_max))
        range_res = velocity / (2.0 * bw) if bw > 0 else float("inf")
        unambiguous_range = velocity / (2.0 * df) if df > 0 else float("inf")
        diffraction_limit = lambda_min / 4.0

        info.update(
            {
                "f_min_hz": f_min,
                "f_max_hz": f_max,
                "bandwidth_hz": bw,
                "df_hz": df,
                "lambda_min_m": lambda_min,
                "lambda_center_m": lambda_c,
                "physical_range_resolution_m": range_res,
                "unambiguous_range_m": unambiguous_range,
                "diffraction_limit_m": diffraction_limit,
                "nyquist_spatial_step_m": lambda_min / 2.0,
            }
        )
        if np.isfinite(min_spacing) and min_spacing > lambda_min / 2.0:
            info["warnings"].append(
                f"Element spacing ({min_spacing*1e3:.2f} mm) exceeds lambda_min/2 ({lambda_min*500:.2f} mm): risk of spatial aliasing / grating lobes."
            )
    return info


def suggest_domain(positions: np.ndarray, velocity: float, f_max: Optional[float]) -> Optional["ImagingDomain"]:
    """An imaging grid that fits the antenna array; None when the positions span no area.

    Ring (or any 2-D array): centred on the array, half-width 0.75 x the closest antenna's
    distance from the centre. Line array: its length along the line and the same distance in
    front of it. Pixel size near lambda_min/8, limited to 41-121 pixels per side.
    """
    xy = np.asarray(positions, dtype=np.float64)[:, :2]
    if xy.shape[0] < 2:
        return None
    centre = xy.mean(axis=0)
    spread = np.linalg.svd(xy - centre, compute_uv=False)
    if spread[0] <= 0:
        return None
    if spread.size < 2 or spread[1] < 0.02 * spread[0]:
        along = int(np.argmax(np.ptp(xy, axis=0)))
        length = float(np.ptp(xy[:, along]))
        gap = 0.05 * length
        ranges = [(0.0, 0.0), (0.0, 0.0)]
        ranges[along] = (float(xy[:, along].min()), float(xy[:, along].max()))
        ranges[1 - along] = (float(centre[1 - along]) + gap, float(centre[1 - along]) + length)
        half, mask = length / 2.0, 0.45 * length
    else:
        # All of it counts. A larger share finds targets near the ring, but with few paths and drift it costs many hits.
        half = mask = 0.75 * float(np.min(np.linalg.norm(xy - centre, axis=1)))
        ranges = [(float(c) - half, float(c) + half) for c in centre]
    if half <= 0:
        return None
    ranges = [(round(a, 3), round(b, 3)) for a, b in ranges]
    pixel = velocity / f_max / 8.0 if f_max else (2.0 * half) / 64.0

    def pixels(span: float) -> int:
        n = int(np.ceil(span / pixel - 1e-9)) + 1
        return int(min(121, max(41, n | 1)))

    return ImagingDomain(
        x_range=ranges[0],
        y_range=ranges[1],
        nx=pixels(ranges[0][1] - ranges[0][0]),
        ny=pixels(ranges[1][1] - ranges[1][0]),
        phantom_radius_m=round(mask, 3),
        phantom_center=(round(sum(ranges[0]) / 2.0, 4), round(sum(ranges[1]) / 2.0, 4)),
    )


def finer_domain(domain: ImagingDomain, runtime_s: float, pixel_m: float = 0.002) -> Optional[ImagingDomain]:
    """The same area with pixels of at most `pixel_m`, if that picture can be made in under a second; else None."""
    nx = int(np.ceil((domain.x_range[1] - domain.x_range[0]) / pixel_m - 1e-9)) + 1
    ny = int(np.ceil((domain.y_range[1] - domain.y_range[0]) / pixel_m - 1e-9)) + 1
    if domain.nz > 1 or (nx <= domain.nx and ny <= domain.ny):
        return None
    if runtime_s * (nx * ny) / (domain.nx * domain.ny) >= 1.0:
        return None
    return dataclasses.replace(domain, nx=max(nx, domain.nx), ny=max(ny, domain.ny))
