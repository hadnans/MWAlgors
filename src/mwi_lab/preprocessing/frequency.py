"""Frequency-domain preprocessing stages (independent, toggleable, provenance-logged)."""

from __future__ import annotations

from typing import Literal, Optional
import numpy as np
from scipy.signal import windows as sig_windows

from mwi_lab.core.dataset import MWIDataset

WindowType = Literal["none", "hann", "hamming", "kaiser", "tukey", "blackman"]


def crop_frequency_band(
    ds: MWIDataset,
    f_min_hz: Optional[float] = None,
    f_max_hz: Optional[float] = None,
) -> MWIDataset:
    """Crop S-parameters and frequency vector to [f_min_hz, f_max_hz]."""
    if ds.S is None or ds.frequencies is None:
        raise ValueError("Dataset requires S and frequencies for frequency cropping.")
    f = ds.frequencies
    mask = np.ones(f.size, dtype=bool)
    if f_min_hz is not None:
        mask &= f >= f_min_hz
    if f_max_hz is not None:
        mask &= f <= f_max_hz
    if not np.any(mask):
        raise ValueError("No frequency points fall within the requested crop range.")

    out = ds.copy()
    out.frequencies = f[mask].copy()
    out.S = out.S[:, :, mask].copy()
    if out.reference_S is not None:
        out.reference_S = out.reference_S[:, :, mask].copy()
    out.provenance = "derived"
    out.processing_history.append(
        f"crop_frequency_band({out.frequencies[0]/1e9:.3f}-{out.frequencies[-1]/1e9:.3f} GHz)"
    )
    return out


def resample_uniform_frequency(
    ds: MWIDataset,
    n_points: Optional[int] = None,
    f_min_hz: Optional[float] = None,
    f_max_hz: Optional[float] = None,
) -> tuple[MWIDataset, list[str]]:
    """Resample S-parameters onto a uniform ascending frequency grid (warns if extrapolating)."""
    if ds.S is None or ds.frequencies is None:
        raise ValueError("Dataset requires S and frequencies.")
    f_old = ds.frequencies
    f0 = float(f_old[0]) if f_min_hz is None else float(f_min_hz)
    f1 = float(f_old[-1]) if f_max_hz is None else float(f_max_hz)
    n_pts = int(f_old.size) if n_points is None else int(n_points)
    warnings: list[str] = []
    if f0 < f_old[0] - 1e-6 or f1 > f_old[-1] + 1e-6:
        warnings.append(
            f"Extrapolating frequency range beyond measured [{f_old[0]/1e9:.3f}, {f_old[-1]/1e9:.3f}] GHz!"
        )
    f_new = np.linspace(f0, f1, n_pts, dtype=np.float64)
    S_old = ds.S
    S_new = np.empty((S_old.shape[0], S_old.shape[1], n_pts), dtype=np.complex128)
    for i in range(S_old.shape[0]):
        for j in range(S_old.shape[1]):
            re_i = np.interp(f_new, f_old, S_old[i, j, :].real)
            im_i = np.interp(f_new, f_old, S_old[i, j, :].imag)
            S_new[i, j, :] = re_i + 1j * im_i

    out = ds.copy()
    out.frequencies = f_new
    out.S = S_new
    if out.reference_S is not None:
        ref_new = np.empty_like(S_new)
        for i in range(S_old.shape[0]):
            for j in range(S_old.shape[1]):
                ref_new[i, j, :] = np.interp(f_new, f_old, out.reference_S[i, j, :].real) + 1j * np.interp(
                    f_new, f_old, out.reference_S[i, j, :].imag
                )
        out.reference_S = ref_new
    out.provenance = "derived"
    out.processing_history.append(f"resample_uniform_frequency(n={n_pts})")
    return out, warnings


def build_spectral_window(
    n_freq: int,
    window: WindowType = "kaiser",
    beta: float = 6.0,
    tukey_alpha: float = 0.25,
) -> np.ndarray:
    """Construct a 1D spectral window array of length n_freq."""
    if window == "none":
        return np.ones(n_freq, dtype=np.float64)
    if window == "hann":
        return np.hanning(n_freq)
    if window == "hamming":
        return np.hamming(n_freq)
    if window == "kaiser":
        return np.kaiser(n_freq, beta)
    if window == "tukey":
        return sig_windows.tukey(n_freq, alpha=tukey_alpha)
    if window == "blackman":
        return np.blackman(n_freq)
    raise ValueError(f"Unknown window type: {window}")


def apply_frequency_window(
    ds: MWIDataset,
    window: WindowType = "kaiser",
    beta: float = 6.0,
    tukey_alpha: float = 0.25,
) -> MWIDataset:
    """Apply spectral windowing to S(f) with double-windowing guard."""
    if ds.S is None:
        raise ValueError("Dataset has no S-parameters to window.")
    if any("apply_frequency_window" in h for h in ds.processing_history):
        raise ValueError(
            "Spectral window was already applied in processing_history (avoid double windowing)."
        )
    w = build_spectral_window(ds.S.shape[2], window=window, beta=beta, tukey_alpha=tukey_alpha)
    out = ds.copy()
    out.S = out.S * w[None, None, :]
    out.provenance = "derived"
    out.processing_history.append(f"apply_frequency_window({window})")
    return out


def subtract_frequency_reference(
    ds: MWIDataset,
    mode: Literal["empty_reference", "spatial_average", "rotational_differential"] = "empty_reference",
    step_shift: int = 1,
) -> MWIDataset:
    """Remove static background/clutter in the frequency domain."""
    if ds.S is None:
        raise ValueError("Dataset requires S-parameters.")
    out = ds.copy()
    if mode == "empty_reference":
        if ds.reference_S is None:
            raise ValueError("reference_S is not attached to dataset for empty_reference subtraction.")
        if ds.reference_S.shape != ds.S.shape:
            raise ValueError(f"reference_S shape {ds.reference_S.shape} != S shape {ds.S.shape}.")
        out.S = ds.S - ds.reference_S
    elif mode == "spatial_average":
        # Subtract mean across measurement channels while preserving S shape
        if ds.measurement_mode == "monostatic" or ds.S.shape[0] == 1:
            mean_s = np.mean(ds.S, axis=(0, 1), keepdims=True)
            out.S = ds.S - mean_s
        else:
            # Subtract mean across Tx-Rx channels or per Tx-Rx offset
            mean_s = np.mean(ds.S, axis=(0, 1), keepdims=True)
            out.S = ds.S - mean_s
    elif mode == "rotational_differential":
        if ds.S.shape[0] == ds.S.shape[1] and np.allclose(
            ds.S - np.diag(np.diagonal(ds.S, axis1=0, axis2=1)).transpose(0, 1, 2) if False else 0, 0
        ):
            pass
        # For monostatic channels stored on diagonal or (N, 1, Nf), roll along channel axis
        ch_S = ds.get_channel_S()
        assert ch_S is not None
        diff = ch_S - np.roll(ch_S, shift=step_shift, axis=0)
        S_new = np.zeros_like(ds.S)
        pairs = (
            ds.tx_rx_pairs
            if ds.tx_rx_pairs is not None
            else np.array([(i, j) for i in range(ds.n_tx) for j in range(ds.n_rx)], dtype=np.int64)
        )
        for k, (tx, rx) in enumerate(pairs):
            S_new[tx, rx, :] = diff[k]
        out.S = S_new
    else:
        raise ValueError(f"Unknown reference subtraction mode: {mode}")

    out.provenance = "derived"
    out.processing_history.append(f"subtract_frequency_reference({mode})")
    return out


def remove_frequency_outliers(ds: MWIDataset, z_thresh: float = 5.0) -> MWIDataset:
    """Replace narrowband RFI spikes in S(f) using median-filtered local MAD interpolation."""
    if ds.S is None:
        raise ValueError("Dataset requires S-parameters.")
    out = ds.copy()
    S = out.S.copy()
    mag = np.abs(S)
    med = np.median(mag, axis=-1, keepdims=True)
    mad = np.median(np.abs(mag - med), axis=-1, keepdims=True) + 1e-15
    outliers = np.abs(mag - med) > (z_thresh * 1.4826 * mad)
    nf = S.shape[-1]
    f_idx = np.arange(nf)
    for i in range(S.shape[0]):
        for j in range(S.shape[1]):
            bad = outliers[i, j]
            if np.any(bad) and not np.all(bad):
                good = ~bad
                S[i, j, bad] = np.interp(f_idx[bad], f_idx[good], S[i, j, good].real) + 1j * np.interp(
                    f_idx[bad], f_idx[good], S[i, j, good].imag
                )
    out.S = S
    out.provenance = "derived"
    out.processing_history.append(f"remove_frequency_outliers(z={z_thresh})")
    return out


def detrend_linear_phase(ds: MWIDataset) -> MWIDataset:
    """Estimate and remove average linear phase slope (time-zero equalization) per channel."""
    if ds.S is None or ds.frequencies is None:
        raise ValueError("Dataset requires S and frequencies.")
    out = ds.copy()
    f = ds.frequencies
    S = out.S.copy()
    for i in range(S.shape[0]):
        for j in range(S.shape[1]):
            if np.linalg.norm(S[i, j]) < 1e-15:
                continue
            unwrapped = np.unwrap(np.angle(S[i, j]))
            slope, _ = np.polyfit(f, unwrapped, 1)
            S[i, j] = S[i, j] * np.exp(-1j * slope * f)
    out.S = S
    out.provenance = "derived"
    out.processing_history.append("detrend_linear_phase")
    return out


def normalize_channel_amplitudes(ds: MWIDataset) -> MWIDataset:
    """Equalize RMS amplitude across measurement channels."""
    if ds.S is None:
        raise ValueError("Dataset requires S-parameters.")
    out = ds.copy()
    S = out.S.copy()
    rms = np.sqrt(np.mean(np.abs(S) ** 2, axis=-1, keepdims=True))
    rms = np.where(rms > 1e-15, rms, 1.0)
    out.S = S / rms
    out.provenance = "derived"
    out.processing_history.append("normalize_channel_amplitudes")
    return out
