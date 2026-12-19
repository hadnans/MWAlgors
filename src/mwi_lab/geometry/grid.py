"""Imaging domain grid, ROI masks, and aperture/spatial sampling checks."""

from __future__ import annotations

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
