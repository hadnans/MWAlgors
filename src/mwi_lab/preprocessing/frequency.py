"""Frequency-domain preprocessing stages (independent, toggleable, provenance-logged)."""

from __future__ import annotations

from typing import Literal, Optional
import numpy as np
from scipy.signal import windows as sig_windows

from mwi_lab.core.dataset import MWIDataset
from mwi_lab.preprocessing.reference import subtract_background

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
    from mwi_lab.preprocessing.conditioning import resample_trace

    up = np.argsort(f_old)  # a downward sweep comes out in the direction f0 -> f1 like before

    def _regrid(cube: np.ndarray) -> np.ndarray:
        """Straight lines between the points of a turning phasor would weaken late echoes."""
        flat = resample_trace(f_new, f_old[up], cube.reshape(-1, cube.shape[2])[:, up])
        return flat.reshape(cube.shape[0], cube.shape[1], n_pts)

    out = ds.copy()
    out.frequencies = f_new
    out.S = _regrid(ds.S)
    if ds.reference_S is not None:
        out.reference_S = _regrid(ds.reference_S)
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
    mode: Literal["empty_reference", "spatial_average", "rotational_differential", "mean_rotation"] = "empty_reference",
    step_shift: int = 1,
) -> MWIDataset:
    """Remove static background/clutter in the frequency domain (see preprocessing/reference.py)."""
    return subtract_background(ds, mode, step_shift, domain="frequency")


def remove_frequency_outliers(ds: MWIDataset, z_thresh: float = 5.0) -> MWIDataset:
    """Replace narrowband RFI spikes in S(f), found by comparing each point with its neighbours."""
    if ds.S is None or ds.frequencies is None:
        raise ValueError("Dataset requires S-parameters.")
    from mwi_lab.preprocessing.conditioning import remove_spikes

    out = ds.copy()
    for name in ("S", "reference_S"):
        cube = getattr(ds, name)
        if cube is not None:
            clean, _bad = remove_spikes(ds.frequencies, cube.reshape(-1, cube.shape[2]), z_thresh)
            setattr(out, name, clean.reshape(cube.shape))
    out.provenance = "derived"
    out.processing_history.append(f"remove_frequency_outliers(z={z_thresh})")
    return out


def detrend_linear_phase(ds: MWIDataset) -> MWIDataset:
    """Move the strongest echo of every channel to time zero. Distances are lost, so never before imaging."""
    if ds.S is None or ds.frequencies is None:
        raise ValueError("Dataset requires S and frequencies.")
    from mwi_lab.preprocessing.conditioning import trace_delays

    out = ds.copy()
    f = ds.frequencies
    flat = ds.S.reshape(-1, ds.S.shape[2])
    # The arrival time of the strongest echo; an unwrapped phase loses count as soon as there is noise.
    tau = trace_delays(f, flat) if f[-1] > f[0] else trace_delays(f[::-1], flat[:, ::-1])
    out.S = (flat * np.exp(2j * np.pi * tau[:, None] * f[None, :])).reshape(ds.S.shape)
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
