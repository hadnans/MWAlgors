"""Time-domain clutter removal, gating (#18, #22, #34), background subtraction (#37), and pulse compression (#19)."""

from __future__ import annotations

from typing import Literal, Optional
import numpy as np
from scipy.signal import windows as sig_windows

from mwi_lab.core.dataset import MWIDataset
from mwi_lab.preprocessing.reference import subtract_background


def build_time_gate(
    t: np.ndarray,
    t_start_s: float,
    t_stop_s: float,
    gate_type: Literal["bandpass", "notch"] = "bandpass",
    taper_fraction: float = 0.2,
    shape: Literal["tukey", "hard"] = "tukey",
) -> np.ndarray:
    """Build a 1D smooth or hard time-domain gate vector g(t) in [0, 1]."""
    g = np.zeros_like(t, dtype=np.float64)
    in_band = (t >= t_start_s) & (t <= t_stop_s)
    n_in = int(np.sum(in_band))
    if n_in == 0:
        return np.ones_like(t, dtype=np.float64) if gate_type == "notch" else g

    if shape == "hard" or taper_fraction <= 0.0:
        g[in_band] = 1.0
    else:
        g[in_band] = sig_windows.tukey(n_in, alpha=min(1.0, max(0.0, taper_fraction)))

    if gate_type == "notch":
        return 1.0 - g
    return g


def apply_time_gate(
    ds: MWIDataset,
    t_start_s: float,
    t_stop_s: float,
    gate_type: Literal["bandpass", "notch"] = "bandpass",
    taper_fraction: float = 0.25,
    shape: Literal["tukey", "hard"] = "tukey",
    return_gated_S: bool = False,
) -> MWIDataset:
    """Algorithm #18 / #22 / #34: Smooth or hard time-domain gating."""
    if ds.time_signals is None or ds.time is None:
        raise ValueError("apply_time_gate requires time_signals and time vector.")

    g = build_time_gate(
        ds.time,
        t_start_s=t_start_s,
        t_stop_s=t_stop_s,
        gate_type=gate_type,
        taper_fraction=taper_fraction,
        shape=shape,
    )
    out = ds.copy()
    out.time_signals = out.time_signals * g[None, :]
    if return_gated_S and out.frequencies is not None:
        # Project gated time traces back to frequency domain on measured frequencies
        t = out.time
        f = out.frequencies
        basis = np.exp(-1j * 2.0 * np.pi * t[:, None] * f[None, :])
        dt = float(np.mean(np.diff(t)))
        bw = float(f[-1] - f[0])
        scale = dt * bw * (f.size / max(1, f.size))
        S_gated_ch = (out.time_signals @ basis) * scale
        if out.S is not None:
            S_new = np.zeros_like(out.S)
            pairs = (
                out.tx_rx_pairs
                if out.tx_rx_pairs is not None
                else np.array([(i, j) for i in range(out.n_tx) for j in range(out.n_rx)], dtype=np.int64)
            )
            for k, (tx, rx) in enumerate(pairs):
                S_new[tx, rx, :] = S_gated_ch[k]
            out.S = S_new

    out.provenance = "derived"
    out.processing_history.append(
        f"apply_time_gate({gate_type}, [{t_start_s*1e9:.2f}, {t_stop_s*1e9:.2f}] ns, shape={shape})"
    )
    return out


def subtract_time_background(
    ds: MWIDataset,
    mode: Literal["spatial_average", "empty_reference", "rotational_differential", "mean_rotation"] = "spatial_average",
    step_shift: int = 1,
) -> MWIDataset:
    """Algorithm #37: Background / clutter subtraction of the time traces (see preprocessing/reference.py).

    An empty scan attached as reference_S is subtracted in frequency instead.
    """
    return subtract_background(ds, mode, step_shift, domain="time")


def zero_delay_pulse(trace: np.ndarray) -> np.ndarray:
    """The record rotated so that its strongest sample is at time zero (and has zero phase if complex)."""
    peak = int(np.argmax(np.abs(trace)))
    pulse = np.roll(trace, -peak)
    if np.iscomplexobj(pulse) and np.abs(pulse[0]) > 0:
        pulse = pulse * np.conj(pulse[0]) / np.abs(pulse[0])
    return pulse


def pulse_compression_matched_filter(
    ds: MWIDataset,
    reference_waveform: Optional[np.ndarray] = None,
    reference_channel: Optional[int] = None,
) -> MWIDataset:
    """Algorithm #19: Matched filtering / pulse compression y(t) = r(t) * conj(h(-t)).

    ``reference_waveform`` starts at its own time zero. Without one, the reference is the average of
    all channels (or only ``reference_channel``) after lining up their strongest echoes, so echoes keep their arrival times.
    """
    if ds.time_signals is None:
        raise ValueError("pulse_compression_matched_filter requires time_signals.")
    sig = ds.time_signals
    if reference_waveform is None:
        ref = np.mean([zero_delay_pulse(trace) for trace in (sig if reference_channel is None else sig[[reference_channel]])], axis=0)
    else:
        ref = np.asarray(reference_waveform)

    n_sig = sig.shape[-1]
    n_ref = ref.size
    n_fft = int(2 ** np.ceil(np.log2(n_sig + n_ref)))
    if reference_waveform is None:
        # Samples before the pulse peak were rotated to the end of the record: keep them at negative times.
        padded = np.zeros(n_fft, dtype=ref.dtype)
        half = n_ref // 2
        padded[: n_ref - half], padded[n_fft - half :] = ref[: n_ref - half], ref[n_ref - half :]
        ref = padded
    H_conj = np.conj(np.fft.fft(ref, n=n_fft))
    S_fft = np.fft.fft(sig, n=n_fft, axis=-1)
    corr = np.fft.ifft(S_fft * H_conj[None, :], axis=-1)[:, :n_sig]
    if not np.iscomplexobj(sig) and not np.iscomplexobj(ref):
        corr = corr.real

    out = ds.copy()
    out.time_signals = corr
    out.provenance = "derived"
    out.processing_history.append("pulse_compression_matched_filter")
    return out
