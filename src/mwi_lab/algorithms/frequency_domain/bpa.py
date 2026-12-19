"""#5 Backprojection Algorithm (BPA).

Lane: Complex spectrum S(f) | Role: Imaging (qualitative) | Output: Qualitative energy / focus map

Principle: I_BPA(r) = |sum_{m,n} S(f_n, r_m) exp(+j k_n (R_tx + R_rx))|^2

Exact frequency-domain matched filter unwinding propagation phase exp(+j*k*(R_tx+R_rx)).

Assumptions: Phase-coherent frequency data under exp(+jwt) convention; known antenna coordinates.
Failure modes: Missing carrier phase calibration or inaccurate antenna positions.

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
    algorithm_id="bpa",
    name="Backprojection Algorithm (BPA)",
    original_number=5,
    category="Frequency-Domain Reconstruction",
    implementation_status="implemented",
    requires_domain="frequency",
    input_lane="freq_complex",
    role="reconstruction",
    output_kind="qualitative_map",
    regularizer="none",
    regularization_param=None,
    psf_kind="linear",
    principle="I_BPA(r) = |sum_{m,n} S(f_n, r_m) exp(+j k_n (R_tx + R_rx))|^2",
    requires_complex_phase=True,
    compute_cost="medium",
    documentation={
        "physical_intuition": "Exact frequency-domain matched filter unwinding propagation phase exp(+j*k*(R_tx+R_rx)).",
        "math_summary": "I_BPA(r) = |sum_{m,n} S(f_n, r_m) exp(+j k_n (R_tx + R_rx))|^2",
        "symbols": "k_n = 2*pi*f_n / v",
        "assumptions": "Phase-coherent frequency data under exp(+jwt) convention; known antenna coordinates.",
        "pros_cons": "Pros: works on arbitrary 1D/2D/3D apertures without uniform grid. Cons: slower than FFT/RMA.",
        "complexity": "O(P * M * Nf)",
        "failure_modes": "Missing carrier phase calibration or inaccurate antenna positions.",
    },
)

PARAMS = [
    ParamSpec("chunk_size", "int", 2048, min=64, max=65536, step=256, unit="px", help="Pixels processed per block (memory vs speed)."),
]


def run_bpa(
    ds: MWIDataset,
    domain: ImagingDomain,
    chunk_size: int = 2048,
) -> ReconstructionResult:
    """Algorithm #5: Exact Frequency-Domain Backprojection Algorithm (BPA).

    I_BPA(r) = | sum_{m,n} S(f_n, r_m) * exp(+j * k_n * (R_tx + R_rx)) |^2
    Works on arbitrary 1D/2D/3D apertures and non-uniform frequency grids.
    """
    if ds.S is None or ds.frequencies is None:
        raise ValueError("BPA requires complex frequency-domain S and frequencies.")
    ch_S = ds.get_channel_S()  # [M, Nf]
    assert ch_S is not None
    tx_pos, rx_pos = ds.get_tx_rx_positions()  # [M, 3]
    k = 2.0 * np.pi * ds.frequencies / float(ds.propagation_velocity)  # [Nf]
    pts = domain.points  # [P, 3]
    n_pix = pts.shape[0]
    img_complex = np.zeros(n_pix, dtype=np.complex128)

    for start in range(0, n_pix, chunk_size):
        end = min(start + chunk_size, n_pix)
        p_c = pts[start:end]  # [Pc, 3]
        r_tot = (
            np.linalg.norm(p_c[:, None, :] - tx_pos[None, :, :], axis=-1)
            + np.linalg.norm(p_c[:, None, :] - rx_pos[None, :, :], axis=-1)
        )  # [Pc, M]
        # Sum over channels and frequencies: sum_n sum_m S[m, n] * exp(+j * k[n] * r_tot[p, m])
        # Compute per-channel sum efficiently: for each freq n or vectorized [Pc, M, Nf] in small chunks
        pc = end - start
        acc = np.zeros(pc, dtype=np.complex128)
        for m_idx in range(ch_S.shape[0]):
            # phase: [Pc, Nf]
            phase = np.exp(1j * r_tot[:, m_idx : m_idx + 1] * k[None, :])
            acc += phase @ ch_S[m_idx, :]
        img_complex[start:end] = acc

    intensity = np.abs(img_complex) ** 2
    return make_result(
        "bpa",
        "Backprojection Algorithm (BPA)",
        domain,
        ds,
        intensity,
        {"chunk_size": chunk_size},
        complex_image=img_complex,
    )


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    return run_bpa(ds, domain, **params)
