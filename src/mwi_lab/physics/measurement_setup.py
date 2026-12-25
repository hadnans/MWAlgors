"""Measurement setup: cover layers between antennas and medium, and a sanity check of the medium.

Convention exp(+jwt): a path L in a medium contributes exp(-j k L).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from mwi_lab import C0
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.physics.tissue import Layer, complex_wavenumber, resolve_model

LAYER_MARK = "correct_cover_layers"


def correct_cover_layers(ds: MWIDataset, layers: Sequence[Layer]) -> MWIDataset:
    """Remove the extra delay of the layers (e.g. glass) that every path crosses twice.

    Imaging algorithms assume the background velocity v along the whole antenna-pixel path, so
    S is multiplied by exp(+j sum_i (beta_i - w/v) 2 d_i). Straight crossing (normal incidence);
    refraction, layer loss and reflections inside the layers are not corrected.
    Antenna positions must be the real ones, i.e. on the outside of the layers.
    """
    used = [la for la in layers if la.thickness_m > 0]
    if not used:
        return ds
    if ds.S is None or ds.frequencies is None:
        raise ValueError("The layer correction needs frequency-domain S-parameters.")
    if ds.time_signals is not None:
        raise ValueError("Apply the layer correction before the conversion to time signals (undo that step first).")
    if any(LAYER_MARK in h for h in ds.processing_history):
        raise ValueError("The layers were already corrected. Undo that step before applying new layers.")
    f = ds.frequencies
    phase = np.zeros(f.size)
    for la in used:
        beta = complex_wavenumber(f, resolve_model(la.medium).complex_permittivity(f)).real
        phase += (beta - 2.0 * np.pi * f / ds.propagation_velocity) * 2.0 * la.thickness_m
    if not np.all(np.isfinite(phase)):
        raise ValueError("A layer material has no data over the whole measured band.")
    h = np.exp(1j * phase)
    out = ds.copy()
    out.S = ds.S * h
    if ds.reference_S is not None:
        out.reference_S = ds.reference_S * h
    text = ", ".join(f"{resolve_model(la.medium).name} {la.thickness_m * 1e3:g} mm" for la in used)
    out.processing_history.append(f"{LAYER_MARK}({text})")
    return out


def estimate_medium(ds: MWIDataset) -> dict[str, Any]:
    """Effective permittivity from the direct antenna-to-antenna signals.

    Fits arrival time = t0 + distance / v over all Tx != Rx pairs. t0 absorbs whatever is the same
    for every pair (antenna delay, glass), so only the slope sets eps_eff = (c / v)^2.
    Uses the empty scan when there is one, because it holds the undisturbed direct signal.
    """
    from mwi_lab.preprocessing.reference import has_subtraction
    from mwi_lab.preprocessing.time_conversion import check_sweep

    if ds.S is None or ds.frequencies is None or ds.antenna_positions is None:
        raise ValueError("The check needs S-parameters and antenna positions.")
    if ds.reference_S is not None:
        S = ds.reference_S
    elif has_subtraction(ds):
        raise ValueError("The background was subtracted, so the direct signal is gone. Check before subtracting.")
    else:
        S = ds.S
    f = ds.frequencies
    if f.size > 1 and f[1] < f[0]:
        f, S = f[::-1], S[..., ::-1]
    df = check_sweep(f)
    pos = ds.antenna_positions
    n = min(S.shape[0], S.shape[1], len(pos))
    if S.shape[0] != S.shape[1]:
        raise ValueError("The check needs a full antenna-to-antenna (square) S-matrix.")
    i, j = np.nonzero(~np.eye(n, dtype=bool) & np.any(S[:n, :n] != 0, axis=2))
    dist = np.linalg.norm(pos[i] - pos[j], axis=1)
    if np.unique(np.round(dist, 4)).size < 3:
        raise ValueError("The check needs signals between antennas at three or more different distances.")
    n_fft = 16 * f.size
    env = np.abs(np.fft.ifft(S[i, j] * np.hanning(f.size + 2)[1:-1], n=n_fft, axis=1))
    delay = np.argmax(env, axis=1) / (n_fft * df)
    slope, t0 = np.polyfit(dist, delay, 1)
    var = float(np.sum((delay - delay.mean()) ** 2))
    r2 = 1.0 - float(np.sum((delay - (slope * dist + t0)) ** 2)) / var if var > 0 else 0.0
    eps = float((C0 * slope) ** 2) if slope > 0 else float("nan")
    return {"eps_eff": eps, "r2": r2, "offset_s": float(t0), "n_pairs": int(i.size),
            "reliable": bool(slope > 0 and r2 >= 0.9 and eps >= 0.9)}
