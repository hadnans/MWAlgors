"""Dispersion-Aware BPA (tissue background).

Lane: Complex spectrum S(f) | Role: Imaging (qualitative) | Output: Qualitative energy / focus map

Principle: I(r) = |sum_{m,n} S_m(f_n) exp(+j beta(f_n) R_m) exp(+alpha(f_n) R_m)|^2, k = beta - j alpha = (w/c0) sqrt(eps*(f))

BPA whose matched filter uses the true complex wavenumber of a dispersive, lossy tissue
background, so phase velocity and attenuation vary with frequency exactly as in the medium.

Assumptions: Homogeneous dispersive background, single scattering, exp(+jwt). Loss gain capped (max_gain_db).
Failure modes: Background tissue not set / wrong; heterogeneous layers (skin, fat) are not modelled.

How to edit: change the math in the kernel / ``run()`` below; add or change a knob in ``PARAMS``
(the GUI form updates itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab import C0
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.algorithms._core.results import make_result

KIND = "image"

SPEC = AlgorithmManifest(
    algorithm_id="bpa_dispersive",
    name="Dispersion-Aware BPA (tissue background)",
    original_number=None,
    category="Frequency-Domain Reconstruction",
    implementation_status="implemented",
    requires_domain="frequency",
    input_lane="freq_complex",
    role="reconstruction",
    output_kind="qualitative_map",
    regularizer="none",
    regularization_param=None,
    psf_kind="linear",
    principle="I(r) = |sum_{m,n} S_m(f_n) exp(+j beta(f_n) R_m) exp(+alpha(f_n) R_m)|^2, k = beta - j alpha = (w/c0) sqrt(eps*(f))",
    requires_complex_phase=True,
    compute_cost="medium",
    documentation={
        "physical_intuition": "BPA whose matched filter uses the true complex wavenumber of a dispersive, lossy tissue background, so phase velocity and attenuation vary with frequency exactly as in the medium.",
        "math_summary": "I(r) = |sum_{m,n} S_m(f_n) exp(+j beta(f_n) R_m) exp(+alpha(f_n) R_m)|^2, k = beta - j alpha = (w/c0) sqrt(eps*(f))",
        "symbols": "eps*(f): Cole-Cole tissue model (Gabriel 1996 / Lazebnik 2007); alpha: attenuation (Np/m); R_m: round-trip path",
        "assumptions": "Homogeneous dispersive background, single scattering, exp(+jwt). Loss gain capped (max_gain_db).",
        "pros_cons": "Pros: removes dispersion blur and depth-dependent loss. Cons: amplifies noise at long paths; wrong tissue model biases depth.",
        "complexity": "O(P * M * Nf)",
        "failure_modes": "Background tissue not set / wrong; heterogeneous layers (skin, fat) are not modelled.",
    },
)

PARAMS = [
    ParamSpec("medium", "str", "", help="Background tissue name for dispersion; empty = dataset background medium."),
    ParamSpec("compensate_loss", "bool", True, help="Compensate propagation loss exp(+alpha R) (capped by max gain)."),
    ParamSpec("max_gain_db", "float", 40.0, min=0, max=120, step=1, unit="dB", help="Cap on the loss-compensation gain."),
    ParamSpec("chunk_size", "int", 2048, min=64, max=65536, step=256, unit="px", help="Pixels processed per block (memory vs speed)."),
]


def run_bpa_dispersive(
    ds: MWIDataset,
    domain: ImagingDomain,
    medium: Optional[str] = None,
    compensate_loss: bool = True,
    max_gain_db: float = 40.0,
    chunk_size: int = 2048,
) -> ReconstructionResult:
    """Exact per-pixel dispersion- and loss-aware BPA. ``medium`` defaults to the dataset background."""
    from mwi_lab.physics.tissue import complex_wavenumber, get_tissue
    from mwi_lab.preprocessing.propagation import background_model_of, is_dispersion_corrected, medium_permittivity

    if ds.S is None or ds.frequencies is None:
        raise ValueError("Dispersive BPA requires complex frequency-domain S and frequencies.")
    model = get_tissue(medium) if medium else background_model_of(ds)
    warnings: list[str] = []
    if is_dispersion_corrected(ds):
        # The data already behave as in a loss-free medium with the background velocity.
        eps = np.full(ds.frequencies.size, complex((C0 / ds.propagation_velocity) ** 2))
        warnings.append("The data were already corrected for dispersion, so a constant wave speed was used.")
    elif model is not None:
        eps = medium_permittivity(model, ds.frequencies)
    else:
        eps = np.full(ds.frequencies.size, complex(ds.permittivity_bg))
        warnings.append(
            f"No background tissue is set, so a constant εr = {ds.permittivity_bg:.3g} was used (same as plain BPA). "
            "Choose a tissue in Tissue & Physics to correct for dispersion."
        )
    k = complex_wavenumber(ds.frequencies, eps)
    beta, alpha = k.real, -k.imag
    max_np = max_gain_db / (20.0 * np.log10(np.e))
    ch_S = ds.get_channel_S()
    assert ch_S is not None
    tx_pos, rx_pos = ds.get_tx_rx_positions()
    pts = domain.points
    img = np.zeros(pts.shape[0], dtype=np.complex128)
    for start in range(0, pts.shape[0], chunk_size):
        p_c = pts[start : start + chunk_size]
        r_tot = (
            np.linalg.norm(p_c[:, None, :] - tx_pos[None, :, :], axis=-1)
            + np.linalg.norm(p_c[:, None, :] - rx_pos[None, :, :], axis=-1)
        )
        acc = np.zeros(p_c.shape[0], dtype=np.complex128)
        for m in range(ch_S.shape[0]):
            R = r_tot[:, m : m + 1]
            kern = np.exp(1j * R * beta[None, :])
            if compensate_loss:
                kern = kern * np.exp(np.minimum(R * alpha[None, :], max_np))
            acc += kern @ ch_S[m, :]
        img[start : start + chunk_size] = acc
    if compensate_loss and float(np.max(alpha)) * 0.3 > max_np:
        warnings.append(f"Loss compensation capped at {max_gain_db:.0f} dB for long paths.")
    return make_result(
        "bpa_dispersive",
        "Dispersion-Aware BPA",
        domain,
        ds,
        np.abs(img) ** 2,
        {"medium": model.name if model is not None else None, "compensate_loss": compensate_loss, "max_gain_db": max_gain_db, "chunk_size": chunk_size},
        complex_image=img,
        warnings=warnings,
    )


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    return run_bpa_dispersive(ds, domain, **params)
