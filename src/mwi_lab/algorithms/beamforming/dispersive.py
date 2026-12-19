"""Dispersion-aware frequency-domain backprojection (Feature 1).

I(r) = | sum_{m,n} S_m(f_n) * exp(+j beta(f_n) R_m(r)) * g(f_n, R_m(r)) |^2,
g = exp(+alpha(f_n) R_m(r)) capped at ``max_gain_db`` (loss compensation) or 1.

k(f) = beta - j alpha = (w / c0) sqrt(eps*_bg(f)) (exp(+jwt)); R_m = |r - r_tx| + |r - r_rx|.
Reduces to Algorithm #5 (BPA) for a lossless, non-dispersive background.
"""

from __future__ import annotations

from typing import Optional
import numpy as np

from mwi_lab.algorithms.beamforming.core_beamformers import _make_result
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain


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
    from mwi_lab.preprocessing.propagation import background_model_of

    if ds.S is None or ds.frequencies is None:
        raise ValueError("Dispersive BPA requires complex frequency-domain S and frequencies.")
    model = get_tissue(medium) if medium else background_model_of(ds)
    warnings: list[str] = []
    if model is None:
        raise ValueError("No background tissue: pass `medium` or set one in Tissue & Physics.")
    k = complex_wavenumber(ds.frequencies, model.complex_permittivity(ds.frequencies))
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
    return _make_result(
        "bpa_dispersive",
        "Dispersion-Aware BPA",
        domain,
        ds,
        np.abs(img) ** 2,
        {"medium": model.name, "compensate_loss": compensate_loss, "max_gain_db": max_gain_db, "chunk_size": chunk_size},
        complex_image=img,
        warnings=warnings,
    )
