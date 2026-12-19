"""Shared ReconstructionResult builders used by every image-producing algorithm."""

from __future__ import annotations

from typing import Any
import numpy as np

from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain


def make_result(
    algo_id: str,
    algo_name: str,
    domain: ImagingDomain,
    ds: MWIDataset,
    intensity: np.ndarray,
    config: dict[str, Any],
    complex_image: np.ndarray | None = None,
    warnings: list[str] | None = None,
) -> ReconstructionResult:
    """Wrap a per-pixel intensity vector [P] (and optional complex image) into a result."""
    res = ReconstructionResult(
        algorithm_id=algo_id,
        algorithm_name=algo_name,
        image_shape=domain.grid_shape,
        grid_x=domain.x,
        grid_y=domain.y,
        grid_z=domain.z if domain.nz > 1 else None,
        complex_image=complex_image.reshape(domain.grid_shape) if complex_image is not None else None,
        intensity=np.maximum(intensity.reshape(domain.grid_shape).real, 0.0),
        config=config,
        processing_history=list(ds.processing_history) + [f"run({algo_id})"],
        warnings=warnings or [],
    )
    res.finalize_representations()
    return res


def finalize_chi_result(
    algo_id: str,
    algo_name: str,
    chi_vec: np.ndarray,
    ds: MWIDataset,
    domain: ImagingDomain,
    config: dict[str, Any],
    history: list[float] | None = None,
    metadata: dict[str, Any] | None = None,
) -> ReconstructionResult:
    """Wrap a contrast vector chi [P] into a quantitative result (permittivity + conductivity maps)."""
    chi_map = chi_vec.reshape(domain.grid_shape)
    er_map = ds.permittivity_bg * (1.0 + chi_map.real)
    # Under exp(+jwt): eps_tilde = eps_bg*(1+chi) = eps' - j*(sigma / (omega*eps0))
    res = ReconstructionResult(
        algorithm_id=algo_id,
        algorithm_name=algo_name,
        image_shape=domain.grid_shape,
        grid_x=domain.x,
        grid_y=domain.y,
        complex_image=chi_map,
        magnitude=np.abs(chi_map),
        intensity=np.abs(chi_map) ** 2,
        permittivity_map=er_map,
        conductivity_map=-chi_map.imag * ds.permittivity_bg,
        config=config,
        convergence_history=history or [],
        processing_history=list(ds.processing_history) + [f"run({algo_id})"],
        metadata=metadata or {},
    )
    res.finalize_representations()
    return res


def otsu_window_mask(energy_trace: np.ndarray) -> np.ndarray:
    """1D Otsu threshold on trace energy to extract the active echo window."""
    if energy_trace.size < 4 or np.max(energy_trace) <= 0:
        return np.ones_like(energy_trace, dtype=bool)
    hist, bin_edges = np.histogram(energy_trace, bins=64)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    w1 = np.cumsum(hist).astype(np.float64)
    w2 = np.cumsum(hist[::-1])[::-1].astype(np.float64)
    m1 = np.cumsum(hist * centers) / np.maximum(w1, 1e-12)
    m2 = (np.cumsum((hist * centers)[::-1]) / np.maximum(w2[::-1], 1e-12))[::-1]
    var_between = w1[:-1] * w2[1:] * (m1[:-1] - m2[1:]) ** 2
    thresh = centers[int(np.argmax(var_between))]
    mask = energy_trace >= thresh
    return mask if np.any(mask) else np.ones_like(energy_trace, dtype=bool)
