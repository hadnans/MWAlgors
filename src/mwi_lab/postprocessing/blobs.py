"""Postprocessing, Otsu Adaptive Thresholding (#29), Connected Components & Localization."""

from __future__ import annotations

import dataclasses
from typing import Any, Literal, Optional
import numpy as np
from scipy.ndimage import label, maximum_filter
from scipy.optimize import linear_sum_assignment

from mwi_lab.core.dataset import ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain


def otsu_threshold_2d(image: np.ndarray, n_bins: int = 128) -> float:
    """Algorithm #29: Otsu's between-class variance thresholding for 2D/3D maps."""
    vals = image[np.isfinite(image)].ravel()
    if vals.size < 4 or np.max(vals) <= np.min(vals):
        return float(np.max(vals)) if vals.size else 0.0
    hist, bin_edges = np.histogram(vals, bins=n_bins)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    w1 = np.cumsum(hist).astype(np.float64)
    w2 = np.cumsum(hist[::-1])[::-1].astype(np.float64)
    m1 = np.cumsum(hist * centers) / np.maximum(w1, 1e-12)
    m2 = (np.cumsum((hist * centers)[::-1]) / np.maximum(w2[::-1], 1e-12))[::-1]
    var_between = w1[:-1] * w2[1:] * (m1[:-1] - m2[1:]) ** 2
    return float(centers[int(np.argmax(var_between))])


def match_targets(
    spots: list[dict[str, Any]], targets: list[dict[str, Any]], tolerance_m: float = 0.010
) -> dict[str, Any]:
    """Pair the found spots with all true targets, one to one, within a tolerance.

    `spots` are peaks of `detect_targets`, `targets` the ground truth {x, y, z?}. As many pairs as possible are made,
    then the ones with the least total distance. Without targets every spot is false.
    """
    errors: list[Optional[float]] = [None] * len(targets)
    if spots and targets:
        a = np.array([[s["x_m"], s["y_m"], s.get("z_m", 0.0)] for s in spots], dtype=np.float64)
        b = np.array([[t["x"], t["y"], t.get("z", 0.0)] for t in targets], dtype=np.float64)
        dist = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
        for i, j in zip(*linear_sum_assignment(np.where(dist <= tolerance_m, dist, 1e6))):
            if dist[i, j] <= tolerance_m:
                errors[j] = float(dist[i, j])
    found = sum(e is not None for e in errors)
    return {
        "found": found,
        "missed": len(targets) - found,
        "false_spots": len(spots) - found,
        "target_errors_m": errors,
        "match_tolerance_m": tolerance_m,
    }


def peak_slice(
    result: ReconstructionResult, domain: ImagingDomain
) -> tuple[ReconstructionResult, ImagingDomain, int]:
    """2D view of a 3D result: the z-slice holding the maximum inside the phantom mask."""
    if result.intensity is None:
        raise ValueError("ReconstructionResult has no intensity image.")
    vol = np.asarray(result.intensity, dtype=np.float64).reshape(domain.grid_shape)
    if vol.ndim != 3:
        return result, domain, 0
    masked = np.where(domain.get_phantom_mask(), np.nan_to_num(vol), -np.inf)
    iz = int(np.unravel_index(int(np.argmax(masked)), vol.shape)[2])
    z = float(domain.z[iz])
    dom2d = dataclasses.replace(domain, z_range=(z, z), nz=1)

    def _cut(arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
        return None if arr is None else np.asarray(arr).reshape(domain.grid_shape)[:, :, iz].copy()

    res2d = dataclasses.replace(
        result,
        image_shape=dom2d.grid_shape,
        grid_z=dom2d.z,
        intensity=_cut(result.intensity),
        magnitude=_cut(result.magnitude),
        normalized_image=_cut(result.normalized_image),
        log_image_db=_cut(result.log_image_db),
        complex_image=_cut(result.complex_image),
        permittivity_map=None,
        conductivity_map=None,
    )
    return res2d, dom2d, iz


def detect_targets(
    result: ReconstructionResult,
    domain: ImagingDomain,
    threshold_mode: Literal["relative_max", "otsu"] = "relative_max",
    relative_fraction: float = 0.40,
    apply_phantom_mask: bool = True,
    min_peak_distance_px: int = 3,
    max_targets: int = 5,
) -> dict[str, Any]:
    """Postprocess intensity map to extract localized peaks and connected target blobs.

    Explicitly tags whether phantom boundary masking was applied ('prior_masked' vs 'blind').
    Does NOT assume the largest connected component is the target; ranks peaks by intensity.
    """
    if result.intensity is None:
        raise ValueError("ReconstructionResult has no intensity image.")

    if len(domain.grid_shape) == 3:
        res2d, dom2d, _iz = peak_slice(result, domain)
        out3d = detect_targets(
            res2d, dom2d, threshold_mode, relative_fraction, apply_phantom_mask, min_peak_distance_px, max_targets
        )
        result.target_localization = out3d
        return out3d

    img = np.asarray(result.intensity, dtype=np.float64).copy()
    if apply_phantom_mask:
        mask = domain.get_phantom_mask()
        img = np.where(mask, img, 0.0)

    max_val = float(np.max(img)) if img.size else 0.0
    if max_val <= 0.0:
        return {
            "detection_mode": "prior_masked" if apply_phantom_mask else "blind",
            "threshold_value": 0.0,
            "blobs": [],
            "peaks": [],
            "primary_location": None,
            "binary_mask": np.zeros_like(img, dtype=bool),
        }

    norm = img / max_val
    if threshold_mode == "otsu":
        thresh = otsu_threshold_2d(norm)
    else:
        thresh = float(relative_fraction)

    binary = norm >= thresh
    labeled, n_comp = label(binary)
    cell_area = max(domain.dx * domain.dy, 1e-12)

    blobs: list[dict[str, Any]] = []
    for cid in range(1, n_comp + 1):
        comp_mask = labeled == cid
        comp_vals = norm[comp_mask]
        coords_idx = np.argwhere(comp_mask)
        peak_local_idx = int(np.argmax(comp_vals))
        py, px = int(coords_idx[peak_local_idx, 0]), int(coords_idx[peak_local_idx, 1])
        area_m2 = float(np.sum(comp_mask)) * cell_area
        eq_diameter_m = float(2.0 * np.sqrt(area_m2 / np.pi))
        blobs.append(
            {
                "component_id": cid,
                "peak_norm": float(comp_vals[peak_local_idx]),
                "peak_x_m": float(domain.x[px]),
                "peak_y_m": float(domain.y[py]),
                "area_m2": area_m2,
                "equivalent_diameter_m": eq_diameter_m,
                "pixel_count": int(np.sum(comp_mask)),
            }
        )
    # Rank by peak intensity rather than component size
    blobs.sort(key=lambda b: b["peak_norm"], reverse=True)

    # Local maximum peak detection across image
    size = 2 * min_peak_distance_px + 1
    local_max = (norm == maximum_filter(norm, size=size)) & binary
    peak_coords = np.argwhere(local_max)
    peaks: list[dict[str, Any]] = []
    for rc in peak_coords:
        iy, ix = int(rc[0]), int(rc[1])
        peaks.append(
            {
                "x_m": float(domain.x[ix]),
                "y_m": float(domain.y[iy]),
                "z_m": float(domain.z[0]),
                "norm_intensity": float(norm[iy, ix]),
            }
        )
    peaks.sort(key=lambda p: p["norm_intensity"], reverse=True)
    peaks = peaks[:max_targets]

    primary = (
        {"x": peaks[0]["x_m"], "y": peaks[0]["y_m"], "z": peaks[0]["z_m"]}
        if peaks
        else (
            {"x": blobs[0]["peak_x_m"], "y": blobs[0]["peak_y_m"], "z": float(domain.z[0])}
            if blobs
            else None
        )
    )

    out = {
        "detection_mode": "prior_masked" if apply_phantom_mask else "blind",
        "threshold_mode": threshold_mode,
        "threshold_value": thresh,
        "blobs": blobs,
        "peaks": peaks,
        "primary_location": primary,
        "binary_mask": binary,
    }
    result.target_localization = out
    return out
