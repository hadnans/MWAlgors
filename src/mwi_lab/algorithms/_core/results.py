"""Shared ReconstructionResult builders used by every image-producing algorithm."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from dataclasses import replace

import numpy as np
from scipy.constants import epsilon_0
from scipy.interpolate import RegularGridInterpolator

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


def _solved_frequency(ds: MWIDataset, config: dict[str, Any]) -> float | None:
    """The frequency a contrast stands for: the last one of a hop, the middle of several solved together."""
    if ds.frequencies is None or ds.frequencies.size == 0:
        return None
    if int(config.get("n_freqs_hop", 1)) > 1:
        return float(ds.frequencies[-1])
    if int(config.get("n_freqs", 1)) > 1:
        return float(np.mean(ds.frequencies))
    return float(ds.frequencies[int(config.get("freq_index", -1))])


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
    f_hz = _solved_frequency(ds, config)
    warnings: list[str] = []
    meta = dict(metadata) if metadata else {}
    if ds.provenance == "measured" and ds.reference_S is None:
        meta["scale_label"] = "relative, not εr"
        warnings.append("No empty reference scan: values are relative, not calibrated εr.")
    finite_er = er_map[np.isfinite(er_map)]
    if finite_er.size > 0 and (float(np.min(finite_er)) < 0.5 or float(np.max(finite_er)) > 100.0):
        warnings.append(
            f"Permittivity is far outside the physical range 1–100 ({float(np.min(finite_er)):.2f} to {float(np.max(finite_er)):.2f})."
        )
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
        conductivity_map=None if f_hz is None else -chi_map.imag * ds.permittivity_bg * 2.0 * np.pi * f_hz * epsilon_0,  # S/m
        config=config,
        convergence_history=history or [],
        processing_history=list(ds.processing_history) + [f"run({algo_id})"],
        warnings=warnings,
        metadata=meta,
    )
    res.finalize_representations()
    return res


#: Unknowns the nonlinear solvers can handle. Every iteration solves dense N x N systems, so time
#: grows with N^3 and memory with N^2: 81 x 81 cells need minutes per iteration and gigabytes.
MAX_SOLVER_CELLS = 41 * 41


def run_on_solver_grid(
    solver: Callable[..., ReconstructionResult], ds: MWIDataset, domain: ImagingDomain, params: dict[str, Any]
) -> ReconstructionResult:
    """Run a dense nonlinear ``solver``, on a coarser grid of the same area when ``domain`` is too fine.

    The contrast is then interpolated back to ``domain`` and the result says so in ``warnings``.
    """
    n_cells = domain.nx * domain.ny
    if domain.nz > 1 or n_cells <= MAX_SOLVER_CELLS:
        return solver(ds, domain, **params)
    shrink = np.sqrt(MAX_SOLVER_CELLS / n_cells)
    coarse = replace(domain, nx=max(2, int(domain.nx * shrink)), ny=max(2, int(domain.ny * shrink)))
    res = solver(ds, coarse, **params)
    chi = RegularGridInterpolator((coarse.y, coarse.x), res.complex_image)((domain.points[:, 1], domain.points[:, 0]))
    out = finalize_chi_result(
        res.algorithm_id, res.algorithm_name, chi, ds, domain,
        {**res.config, "solver_grid": f"{coarse.nx}x{coarse.ny}"},
        history=res.convergence_history, metadata=res.metadata,
    )
    out.warnings.append(
        f"Solved on a {coarse.nx} x {coarse.ny} grid ({coarse.dx * 1e3:.1f} mm cells) and interpolated to "
        f"{domain.nx} x {domain.ny}: this method is too slow on the full grid."
    )
    return out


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
