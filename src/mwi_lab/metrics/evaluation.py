"""Scientific Performance Metrics with explicit equations and convention tracking."""

from __future__ import annotations

from typing import Any, Literal, Optional
import numpy as np
from scipy.ndimage import label

from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.postprocessing.blobs import detect_targets, match_targets, peak_slice

LogConvention = Literal["amplitude_20log10", "power_10log10"]

PEAK_NOTE = "Not proof of a target: a picture of an empty scan has a brightest point too."


def compute_clutter_metrics(
    image_intensity: np.ndarray,
    target_mask: np.ndarray,
    clutter_mask: np.ndarray,
    convention: LogConvention = "amplitude_20log10",
) -> dict[str, Any]:
    """Compute SMR, SCR, CR, SNR, and CNR with explicit documented formulas.

    Note from docs/REFERENCE_AUDIT.md:
    - [R1] itDAS uses amplitude-based 20*log10(S_max / C_mean) and 20*log10(S_max / C_max)
      where S_max = sqrt(I_max) or amplitude peak.
    - [R3] MICF-DMAS uses intensity-based 10*log10(max(I_t) / max(I_b)).
    """
    I_t = image_intensity[target_mask]
    I_c = image_intensity[clutter_mask]
    if I_t.size == 0 or I_c.size == 0:
        raise ValueError("Both target_mask and clutter_mask must contain at least one pixel.")

    if convention == "amplitude_20log10":
        amp_t = np.sqrt(np.maximum(I_t, 0.0))
        amp_c = np.sqrt(np.maximum(I_c, 0.0))
        s_max = float(np.max(amp_t))
        c_mean = float(np.mean(amp_c)) + 1e-18
        c_max = float(np.max(amp_c)) + 1e-18
        c_std = float(np.std(amp_c)) + 1e-18
        smr_db = float(20.0 * np.log10((s_max + 1e-18) / c_mean))
        scr_db = float(20.0 * np.log10((s_max + 1e-18) / c_max))
        cnr_db = float(20.0 * np.log10(abs(float(np.mean(amp_t)) - float(np.mean(amp_c))) / c_std + 1e-18))
        formula_smr = "SMR = 20*log10(max(A_target) / mean(A_clutter)) [R1]"
        formula_scr = "SCR = 20*log10(max(A_target) / max(A_clutter)) [R1]"
    else:
        s_max = float(np.max(I_t))
        c_mean = float(np.mean(I_c)) + 1e-18
        c_max = float(np.max(I_c)) + 1e-18
        c_std = float(np.std(I_c)) + 1e-18
        smr_db = float(10.0 * np.log10((s_max + 1e-18) / c_mean))
        scr_db = float(10.0 * np.log10((s_max + 1e-18) / c_max))
        cnr_db = float(10.0 * np.log10(abs(float(np.mean(I_t)) - float(np.mean(I_c))) / c_std + 1e-18))
        formula_smr = "SMR = 10*log10(max(I_target) / mean(I_clutter))"
        formula_scr = "SCR = 10*log10(max(I_target) / max(I_clutter)) [R3]"

    cr = float(np.mean(I_t) / (np.mean(I_c) + 1e-18))
    return {
        "convention": convention,
        "SMR_dB": smr_db,
        "SCR_dB": scr_db,
        "CR_linear": cr,
        "CNR_dB": cnr_db,
        "equations": {
            "SMR_dB": formula_smr,
            "SCR_dB": formula_scr,
            "CR_linear": "CR = mean(I_target) / mean(I_clutter)",
        },
    }


def peak_over_background_db(intensity: np.ndarray, mask: np.ndarray, bright: np.ndarray) -> Optional[float]:
    """Brightest point over the median of the picture outside its own spot, in dB.

    The spot is the connected part of `bright` (the pixels above the detection threshold) around the brightest point.
    None when nothing is left outside the spot, or when the background is exactly zero.
    """
    img = np.where(mask, np.nan_to_num(intensity), -np.inf)
    top = np.unravel_index(int(np.argmax(img)), img.shape)
    parts, _ = label(bright)
    outside = mask & (parts != parts[top]) if parts[top] else mask
    background = float(np.median(np.nan_to_num(intensity)[outside])) if np.any(outside) else 0.0
    peak = float(img[top])
    return float(10.0 * np.log10(peak / background)) if peak > 0 and background > 0 else None


def compute_fwhm_2d(image: np.ndarray, domain: ImagingDomain) -> dict[str, float]:
    """Measure 2D Full-Width at Half-Maximum (FWHM) around the peak along x and y."""
    if image.ndim != 2 or image.size == 0:
        return {"fwhm_x_m": float("nan"), "fwhm_y_m": float("nan")}
    iy, ix = np.unravel_index(int(np.argmax(image)), image.shape)
    peak = float(image[iy, ix])
    if peak <= 0:
        return {"fwhm_x_m": float("nan"), "fwhm_y_m": float("nan")}
    half = 0.5 * peak

    def _span(profile: np.ndarray, axis_coords: np.ndarray, peak_idx: int) -> float:
        above = np.where(profile >= half)[0]
        if above.size == 0:
            return 0.0
        # Find contiguous segment containing peak_idx
        splits = np.where(np.diff(above) > 1)[0] + 1
        groups = np.split(above, splits)
        for g in groups:
            if peak_idx in g:
                return float(abs(axis_coords[g[-1]] - axis_coords[g[0]])) + float(
                    abs(axis_coords[1] - axis_coords[0]) if axis_coords.size > 1 else 0.0
                )
        return 0.0

    return {
        "fwhm_x_m": _span(image[iy, :], domain.x, ix),
        "fwhm_y_m": _span(image[:, ix], domain.y, iy),
    }


def evaluate_reconstruction(
    result: ReconstructionResult,
    domain: ImagingDomain,
    dataset: Optional[MWIDataset] = None,
    convention: LogConvention = "amplitude_20log10",
    target_roi_radius_m: float = 0.015,
) -> dict[str, Any]:
    """Compute full metrics dictionary for a ReconstructionResult.

    Clearly marks reference-free vs ground-truth metrics.
    """
    original = result
    slice_z: Optional[float] = None
    if len(domain.grid_shape) == 3:
        result, domain, _iz = peak_slice(original, domain)
        slice_z = float(domain.z[0])
    loc_info = detect_targets(result, domain, apply_phantom_mask=True)
    original.target_localization = loc_info
    img = np.asarray(result.intensity, dtype=np.float64)
    fwhm = compute_fwhm_2d(img, domain) if img.ndim == 2 else {}

    metrics: dict[str, Any] = {
        "algorithm_id": result.algorithm_id,
        "runtime_s": result.runtime_s,
        "peak_memory_mb": result.peak_memory_mb,
        "primary_location": loc_info["primary_location"],
        "n_blobs": len(loc_info["blobs"]),
        "blob_diameter_m": loc_info["blobs"][0]["equivalent_diameter_m"] if loc_info["blobs"] else None,
        **fwhm,
    }
    if slice_z is not None:
        metrics["slice_z_m"] = slice_z
    if img.ndim == 2 and img.size:
        metrics["peak_over_background_dB"] = peak_over_background_db(
            img, domain.get_phantom_mask(), loc_info["binary_mask"]
        )
        metrics["peak_over_background_note"] = PEAK_NOTE

    gt = dataset.ground_truth if dataset is not None else None
    if gt and "targets" in gt:  # an empty list means: known to be empty, so every spot is false
        metrics.update(match_targets(loc_info["peaks"], gt["targets"] or []))
    if gt and "targets" in gt and gt["targets"]:
        metrics["reference_status"] = "ground_truth_available"
        X = domain.points[:, 0].reshape(domain.grid_shape)
        Y = domain.points[:, 1].reshape(domain.grid_shape)
        target_mask = np.zeros(domain.grid_shape, dtype=bool)
        for t in gt["targets"]:
            r = max(float(t.get("radius_m", target_roi_radius_m)), target_roi_radius_m)
            target_mask |= ((X - t["x"]) ** 2 + (Y - t["y"]) ** 2) <= r ** 2

        phantom_mask = domain.get_phantom_mask()
        clutter_mask = phantom_mask & (~target_mask)
        if np.any(target_mask) and np.any(clutter_mask):
            clutter_m = compute_clutter_metrics(img, target_mask, clutter_mask, convention=convention)
            metrics.update(clutter_m)

        # Distance to the nearest true target. It hides missed ones: "missed" and "target_errors_m" tell the whole story.
        if loc_info["primary_location"] is not None:
            px = loc_info["primary_location"]["x"]
            py = loc_info["primary_location"]["y"]
            dz = [
                0.0 if slice_z is None else loc_info["primary_location"]["z"] - float(t.get("z", 0.0))
                for t in gt["targets"]
            ]
            errs = [
                float(np.sqrt((px - t["x"]) ** 2 + (py - t["y"]) ** 2 + d**2))
                for t, d in zip(gt["targets"], dz)
            ]
            metrics["localization_error_m"] = min(errs)
    else:
        metrics["reference_status"] = "reference_free_only"
        # Reference-free dynamic range using thresholded blob vs remainder of phantom
        binary = loc_info["binary_mask"]
        phantom_mask = domain.get_phantom_mask()
        clutter_mask = phantom_mask & (~binary)
        if np.any(binary) and np.any(clutter_mask):
            clutter_m = compute_clutter_metrics(img, binary, clutter_mask, convention=convention)
            clutter_m["note"] = "Reference-free estimate using thresholded ROI as signal mask."
            metrics.update(clutter_m)

    result = original
    if gt and "permittivity_map" in gt and result.permittivity_map is not None:
        er_true = np.asarray(gt["permittivity_map"], dtype=np.float64)
        er_est = np.asarray(result.permittivity_map, dtype=np.float64)
        if er_true.shape == er_est.shape:
            mse = float(np.mean((er_est - er_true) ** 2))
            rmse = float(np.sqrt(mse))
            norm_t = float(np.linalg.norm(er_true)) + 1e-18
            nrmse = float(np.linalg.norm(er_est - er_true) / norm_t)
            corr = float(np.corrcoef(er_est.ravel(), er_true.ravel())[0, 1]) if np.std(er_est) > 0 and np.std(er_true) > 0 else 0.0
            metrics.update({"MSE_er": mse, "RMSE_er": rmse, "NRMSE_er": nrmse, "CORR_er": corr})

    return metrics
