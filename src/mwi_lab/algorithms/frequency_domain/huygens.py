"""#15 Huygens' Principle (HP) Based Reconstruction.

Lane: Complex spectrum S(f) | Role: Imaging (qualitative) | Output: Qualitative energy / focus map

Principle: E_HP(r) = sum_{m,f} S_m(f) * conj((-j/4) H0^(2)(k_b |r - r_m|))

Re-radiates measured surface fields backwards using the conjugate 2D Green's function.

Assumptions: Closed/cylindrical observation surface and known background permittivity.
Failure modes: Inaccurate background permittivity or sparse open aperture.

How to edit: change the math in the kernel / ``run()`` below; add or change a knob in ``PARAMS``
(the GUI form updates itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.synthetic.forward_2d import hankel2_0
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.algorithms._core.results import make_result

KIND = "image"

SPEC = AlgorithmManifest(
    algorithm_id="huygens",
    name="Huygens' Principle (HP) Based Reconstruction",
    original_number=15,
    category="Tomographic Reconstruction",
    implementation_status="implemented",
    requires_domain="frequency",
    input_lane="freq_complex",
    role="reconstruction",
    output_kind="qualitative_map",
    regularizer="none",
    regularization_param=None,
    psf_kind="linear",
    principle="E_HP(r) = sum_{m,f} S_m(f) * conj((-j/4) H0^(2)(k_b |r - r_m|))",
    requires_complex_phase=True,
    compute_cost="medium",
    documentation={
        "physical_intuition": "Re-radiates measured surface fields backwards using the conjugate 2D Green's function.",
        "math_summary": "E_HP(r) = sum_{m,f} S_m(f) * conj((-j/4) H0^(2)(k_b |r - r_m|))",
        "symbols": "H0^(2): Hankel function of second kind, k_b: background wavenumber",
        "assumptions": "Closed/cylindrical observation surface and known background permittivity.",
        "pros_cons": "Pros: no matrix inversion needed, ~lambda/4 diffraction resolution. Cons: qualitative only.",
        "complexity": "O(P * M * Nf)",
        "failure_modes": "Inaccurate background permittivity or sparse open aperture.",
    },
)

PARAMS = [
    ParamSpec("freq_stride", "int", 2, min=1, max=64, step=1, help="Use every k-th frequency (speed vs SNR)."),
]


def run_huygens_principle(
    ds: MWIDataset,
    domain: ImagingDomain,
    freq_stride: int = 1,
) -> ReconstructionResult:
    """Algorithm #15: Huygens' Principle (HP) Based Reconstruction.

    Superposes secondary fields re-radiated backwards with conjugate 2D Green's function:
        E_HP(r) = sum_{m, f} S_m(f) * conj( (-j/4) * H0^(2)(k_b * |r - r_m|) )
    """
    if ds.S is None or ds.frequencies is None or ds.antenna_positions is None:
        raise ValueError("Huygens' Principle reconstruction requires S, frequencies, and antenna_positions.")
    ch_S = ds.get_channel_S()
    assert ch_S is not None
    tx_pos, rx_pos = ds.get_tx_rx_positions()
    pts = domain.points[:, :2]
    d_tx = np.maximum(np.linalg.norm(pts[:, None, :] - tx_pos[None, :, :2], axis=-1), 1e-5)  # [P, M]
    d_rx = np.maximum(np.linalg.norm(pts[:, None, :] - rx_pos[None, :, :2], axis=-1), 1e-5)  # [P, M]
    is_mono = ds.measurement_mode == "monostatic" or np.allclose(tx_pos, rx_pos)

    img_c = np.zeros(pts.shape[0], dtype=np.complex128)
    f_idx = np.arange(0, ds.n_freq, max(1, freq_stride))
    for fi in f_idx:
        k_b = 2.0 * np.pi * float(ds.frequencies[fi]) / float(ds.propagation_velocity)
        if is_mono:
            # Monostatic reflection carries round-trip phase 2 * k_b * R_m
            G_conj = np.conj((-1j / 4.0) * hankel2_0(2.0 * k_b * d_rx))
        else:
            # Bistatic/multistatic field equivalence backpropagates Tx-Rx Green's product
            G_conj = np.conj(((-1j / 4.0) * hankel2_0(k_b * d_tx)) * ((-1j / 4.0) * hankel2_0(k_b * d_rx)))
        img_c += G_conj @ ch_S[:, fi]

    return make_result(
        "huygens",
        "Huygens' Principle Reconstruction",
        domain,
        ds,
        np.abs(img_c) ** 2,
        {"freq_stride": freq_stride},
        complex_image=img_c,
    )


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    return run_huygens_principle(ds, domain, **params)
