"""CLEAN Iterative Deconvolution.

Lane: Complex spectrum S(f) | Role: Post-processing | Output: Qualitative energy / focus map

Principle: Res <- Res - loop_gain * alpha * A_atom(r_peak)

Iteratively subtracts the PSF of the brightest point target to reveal weaker targets.

Assumptions: Sparse discrete point scatterers.
Failure modes: Diffuse clutter or poorly calibrated phase.

How to edit: change the math in the kernel / ``run()`` below; add or change a knob in ``PARAMS``
(the GUI form updates itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.algorithms._core.results import make_result

KIND = "image"

SPEC = AlgorithmManifest(
    algorithm_id="clean",
    name="CLEAN Iterative Deconvolution",
    original_number=None,
    category="Beamforming",
    implementation_status="implemented",
    requires_domain="frequency",
    input_lane="freq_complex",
    role="postprocessing",
    output_kind="qualitative_map",
    regularizer="early_stopping",
    regularization_param="max_components",
    psf_kind="effective",
    principle="Res <- Res - loop_gain * alpha * A_atom(r_peak)",
    requires_complex_phase=True,
    compute_cost="medium",
    documentation={
        "physical_intuition": "Iteratively subtracts the PSF of the brightest point target to reveal weaker targets.",
        "math_summary": "Res <- Res - loop_gain * alpha * A_atom(r_peak)",
        "symbols": "loop_gain: fraction subtracted per step",
        "assumptions": "Sparse discrete point scatterers.",
        "pros_cons": "Pros: removes sidelobes masking weak targets. Cons: breaks down on diffuse extended objects.",
        "complexity": "O(K * P * M * Nf)",
        "failure_modes": "Diffuse clutter or poorly calibrated phase.",
    },
)

PARAMS = [
    ParamSpec("max_components", "int", 8, min=1, max=200, step=1, help="Maximum CLEAN components (iterations) - acts as early stopping."),
    ParamSpec("loop_gain", "float", 0.3, min=0.01, max=1.0, step=0.01, help="Fraction of the peak removed per CLEAN iteration."),
    ParamSpec("stop_ratio", "float", 0.05, min=0.0, max=1.0, step=0.01, help="Stop CLEAN when the residual peak falls below this fraction of the first peak."),
]


def run_clean(
    ds: MWIDataset,
    domain: ImagingDomain,
    max_components: int = 10,
    loop_gain: float = 0.3,
    stop_ratio: float = 0.05,
) -> ReconstructionResult:
    """CLEAN iterative PSF deconvolution for sparse point targets."""
    if ds.S is None or ds.frequencies is None:
        raise ValueError("CLEAN requires frequency-domain S and frequencies.")
    ch_S = ds.get_channel_S()
    assert ch_S is not None
    tx_pos, rx_pos = ds.get_tx_rx_positions()
    k = 2.0 * np.pi * ds.frequencies / float(ds.propagation_velocity)
    pts = domain.points
    r_tot = (
        np.linalg.norm(pts[:, None, :] - tx_pos[None, :, :], axis=-1)
        + np.linalg.norm(pts[:, None, :] - rx_pos[None, :, :], axis=-1)
    )  # [P, M]

    def bp(s_mat: np.ndarray) -> np.ndarray:
        acc = np.zeros(pts.shape[0], dtype=np.complex128)
        for m_i in range(s_mat.shape[0]):
            acc += np.exp(1j * r_tot[:, m_i : m_i + 1] * k[None, :]) @ s_mat[m_i, :]
        return acc

    clean_map = np.zeros(pts.shape[0], dtype=np.float64)
    n_f = k.size
    dk = (k[-1] - k[0]) / max(1, n_f - 1)
    uniform = bool(np.max(np.abs(k - (k[0] + dk * np.arange(n_f)))) * np.max(r_tot) < 1e-6)

    def atom_image(peak: int) -> np.ndarray:
        """Backprojection of a unit scatterer at pixel ``peak``: sum_m sum_n exp(j k_n (R_m(r) - R_m(peak)))."""
        delta = r_tot - r_tot[peak]
        if not uniform:
            return bp(np.exp(-1j * r_tot[peak, :, None] * k[None, :]))
        # Geometric series over evenly spaced k_n (Dirichlet kernel).
        half = 0.5 * dk * delta
        den = np.sin(half)
        near = np.abs(den) < 1e-9
        ratio = np.where(near, n_f * np.cos(n_f * half) / np.cos(half), np.sin(n_f * half) / np.where(near, 1.0, den))
        return np.sum(np.exp(1j * delta * (k[0] + 0.5 * (n_f - 1) * dk)) * ratio, axis=1)

    dirty = bp(ch_S)
    init_peak = float(np.max(np.abs(dirty))) + 1e-18
    atom_peak = float(ch_S.size)  # an atom focused at its own pixel adds one per channel and frequency

    for _ in range(max_components):
        peak_idx = int(np.argmax(np.abs(dirty)))
        peak_val = dirty[peak_idx]
        if abs(peak_val) < stop_ratio * init_peak:
            break
        # Subtract the image of a unit scatterer at peak_idx (backprojection is linear)
        alpha = loop_gain * peak_val / atom_peak
        dirty = dirty - alpha * atom_image(peak_idx)
        clean_map[peak_idx] += abs(alpha)

    # Smooth delta peaks lightly with Gaussian PSF core for visualization
    from scipy.ndimage import gaussian_filter
    clean_2d = gaussian_filter(clean_map.reshape(domain.grid_shape), sigma=1.0)
    return make_result(
        "clean",
        "CLEAN Deconvolution",
        domain,
        ds,
        clean_2d ** 2,
        {"max_components": max_components, "loop_gain": loop_gain},
    )


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    return run_clean(ds, domain, **params)
