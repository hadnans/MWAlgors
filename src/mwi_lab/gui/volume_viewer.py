"""Interactive 3D volume & spherical ROI viewer powered by Plotly.

Generates a self-contained HTML figure showing:
- Three orthogonal semi-transparent slice planes (XY at z, XZ at y, YZ at x)
- A 3D scatter cloud of voxels above a dB threshold
- An optional translucent wireframe sphere representing the phantom ROI
- Optional antenna positions
"""

from __future__ import annotations

import tempfile
import webbrowser
from pathlib import Path
from typing import Optional

import numpy as np


def build_volume_3d_figure(
    volume: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    grid_z: np.ndarray,
    *,
    title: str = "3D Reconstruction Volume",
    slice_indices: Optional[tuple[int, int, int]] = None,
    db_floor: float = -20.0,
    sphere_radius_m: Optional[float] = None,
    antenna_positions: Optional[np.ndarray] = None,
    colormap: str = "Inferno",
    max_scatter_points: int = 3500,
):
    """Return a Plotly ``go.Figure`` for a 3D volume shaped ``(ny, nx, nz)``."""
    import plotly.graph_objects as go

    vol = np.asarray(volume, dtype=np.float64)
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D volume (ny, nx, nz), got shape {vol.shape}.")
    ny, nx, nz = vol.shape
    vmax = float(np.nanmax(vol)) if vol.size else 1.0
    norm = vol / vmax if vmax > 0 else np.zeros_like(vol)
    eps = 10.0 ** (db_floor / 10.0)
    vol_db = np.clip(10.0 * np.log10(np.maximum(norm, eps)), db_floor, 0.0)

    iy, ix, iz = slice_indices if slice_indices is not None else (ny // 2, nx // 2, nz // 2)
    iy = int(np.clip(iy, 0, ny - 1))
    ix = int(np.clip(ix, 0, nx - 1))
    iz = int(np.clip(iz, 0, nz - 1))

    # Convert to mm for readable 3D axes
    x_mm = np.asarray(grid_x, dtype=np.float64) * 1e3
    y_mm = np.asarray(grid_y, dtype=np.float64) * 1e3
    z_mm = np.asarray(grid_z, dtype=np.float64) * 1e3

    fig = go.Figure()

    # XY slice plane at z[iz]
    X_xy, Y_xy = np.meshgrid(x_mm, y_mm, indexing="xy")
    Z_xy = np.full_like(X_xy, z_mm[iz])
    fig.add_trace(go.Surface(
        x=X_xy, y=Y_xy, z=Z_xy,
        surfacecolor=vol_db[:, :, iz],
        colorscale=colormap, cmin=db_floor, cmax=0.0,
        opacity=0.65, showscale=True,
        colorbar=dict(title="dB", len=0.7),
        name=f"XY (z={z_mm[iz]:.1f} mm)",
    ))

    # XZ slice plane at y[iy]
    X_xz, Z_xz = np.meshgrid(x_mm, z_mm, indexing="xy")
    Y_xz = np.full_like(X_xz, y_mm[iy])
    fig.add_trace(go.Surface(
        x=X_xz, y=Y_xz, z=Z_xz,
        surfacecolor=vol_db[iy, :, :].T,
        colorscale=colormap, cmin=db_floor, cmax=0.0,
        opacity=0.55, showscale=False,
        name=f"XZ (y={y_mm[iy]:.1f} mm)",
    ))

    # YZ slice plane at x[ix]
    Y_yz, Z_yz = np.meshgrid(y_mm, z_mm, indexing="xy")
    X_yz = np.full_like(Y_yz, x_mm[ix])
    fig.add_trace(go.Surface(
        x=X_yz, y=Y_yz, z=Z_yz,
        surfacecolor=vol_db[:, ix, :].T,
        colorscale=colormap, cmin=db_floor, cmax=0.0,
        opacity=0.55, showscale=False,
        name=f"YZ (x={x_mm[ix]:.1f} mm)",
    ))

    # Thresholded high-energy 3D scatter cloud
    thr_db = max(db_floor * 0.65, -18.0)
    mask = vol_db >= thr_db
    if np.any(mask):
        yy, xx, zz = np.nonzero(mask)
        vals = vol_db[mask]
        if vals.size > max_scatter_points:
            order = np.argsort(vals)[-max_scatter_points:]
            yy, xx, zz, vals = yy[order], xx[order], zz[order], vals[order]
        fig.add_trace(go.Scatter3d(
            x=x_mm[xx], y=y_mm[yy], z=z_mm[zz],
            mode="markers",
            marker=dict(
                size=3.2,
                color=vals,
                colorscale=colormap,
                cmin=db_floor, cmax=0.0,
                opacity=0.65,
            ),
            name=f"Targets (≥ {thr_db:.0f} dB)",
        ))

    # Optional spherical ROI wireframe
    if sphere_radius_m is not None and sphere_radius_m > 0:
        r_mm = float(sphere_radius_m) * 1e3
        u = np.linspace(0, 2 * np.pi, 32)
        v = np.linspace(0, np.pi, 18)
        sx = r_mm * np.outer(np.cos(u), np.sin(v))
        sy = r_mm * np.outer(np.sin(u), np.sin(v))
        sz = r_mm * np.outer(np.ones_like(u), np.cos(v))
        fig.add_trace(go.Surface(
            x=sx, y=sy, z=sz,
            opacity=0.10, showscale=False,
            colorscale=[[0, "#38BDF8"], [1, "#38BDF8"]],
            name=f"ROI sphere (r={r_mm:.1f} mm)",
        ))

    # Optional antenna positions
    if antenna_positions is not None and antenna_positions.size > 0:
        ap = np.asarray(antenna_positions, dtype=np.float64) * 1e3
        az = ap[:, 2] if ap.shape[1] >= 3 else np.zeros(ap.shape[0])
        fig.add_trace(go.Scatter3d(
            x=ap[:, 0], y=ap[:, 1], z=az,
            mode="markers",
            marker=dict(size=4, color="#14B8A6", symbol="diamond"),
            name="Antennas",
        ))

    fig.update_layout(
        title=title,
        template="plotly_dark",
        margin=dict(l=0, r=0, t=42, b=0),
        scene=dict(
            xaxis_title="X (mm)",
            yaxis_title="Y (mm)",
            zaxis_title="Z (mm)",
            aspectmode="data",
        ),
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(0,0,0,0.35)"),
    )
    return fig


def open_volume_3d_html(
    volume: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    grid_z: np.ndarray,
    *,
    output_path: Optional[str | Path] = None,
    open_browser: bool = True,
    **kwargs,
) -> Path:
    """Write the interactive 3D Plotly figure to an HTML file and optionally open it."""
    fig = build_volume_3d_figure(volume, grid_x, grid_y, grid_z, **kwargs)
    if output_path is None:
        fd = tempfile.NamedTemporaryFile(prefix="mwi_3d_", suffix=".html", delete=False)
        path = Path(fd.name)
        fd.close()
    else:
        path = Path(output_path)
    fig.write_html(str(path), include_plotlyjs=True)  # lab PCs may be offline
    if open_browser:
        webbrowser.open(path.as_uri())
    return path


def peak_indices(volume: np.ndarray) -> tuple[int, int, int]:
    """(iy, ix, iz) of the strongest voxel of a (ny, nx, nz) volume."""
    iy, ix, iz = np.unravel_index(int(np.nanargmax(volume)), np.asarray(volume).shape)
    return int(iy), int(ix), int(iz)


def open_result_3d(result, db_floor: float = -30.0, colormap: str = "inferno", open_browser: bool = True) -> Path | None:
    """3D view of a ReconstructionResult on its peak slices, with phantom sphere and antennas."""
    vol = result.normalized_image
    if vol is None or vol.ndim != 3 or result.grid_z is None:
        return None
    meta = result.metadata or {}
    radius = meta.get("phantom_radius_m")
    return open_volume_3d_html(
        vol,
        result.grid_x,
        result.grid_y,
        result.grid_z,
        open_browser=open_browser,
        title=f"3D Volume — {result.algorithm_name}",
        slice_indices=peak_indices(vol),
        db_floor=max(db_floor, -30.0),
        sphere_radius_m=None if radius is None else float(radius),
        antenna_positions=meta.get("antenna_positions"),
        colormap=colormap.capitalize(),
    )
