"""Frequency-to-Time Conversion, ICZT, Envelope, Group Delay & TDR (#17)."""

from __future__ import annotations

import re

from dataclasses import replace
from typing import Any, Literal
import numpy as np
from scipy.signal import hilbert

from mwi_lab.core.dataset import MWIDataset
from mwi_lab.preprocessing.frequency import WindowType, build_spectral_window

#: Time samples per cycle of the highest frequency in band-pass traces.
MIN_SAMPLES_PER_CYCLE = 8


def check_sweep(frequencies: np.ndarray) -> float:
    """Step of a uniform sweep (either direction). Raises ValueError when an inverse FFT is not possible."""
    diffs = np.diff(frequencies)
    if frequencies.size > 1 and np.all(diffs < 0):
        diffs = -diffs
    if frequencies.size < 2 or np.any(diffs <= 0):
        raise ValueError("Frequencies must be strictly ascending (>= 2 points).")
    df = float(np.mean(diffs))
    if (np.max(diffs) - np.min(diffs)) / df > 1e-3:
        raise ValueError("Non-uniform frequency grid: resample onto a uniform grid before IFFT.")
    return df


def check_harmonic_grid(frequencies: np.ndarray, tol: float = 1e-3) -> tuple[bool, float]:
    """Check if frequencies form a strictly uniform ascending harmonic grid f_n = k * df."""
    if frequencies.size < 2:
        return False, 0.0
    diffs = np.diff(frequencies)
    if np.any(diffs <= 0):
        return False, 0.0
    df = float(np.mean(diffs))
    if (np.max(diffs) - np.min(diffs)) / df > tol:
        return False, df
    n0 = frequencies[0] / df
    if abs(n0 - round(n0)) > tol:
        return False, df
    return True, df


def remake_time_signals(ds: MWIDataset, original: MWIDataset) -> MWIDataset:
    """Convert ``ds`` (changed S) to time signals the way ``original`` was converted."""
    if original.time_signals is None:
        return ds
    last = original.processing_history[-1] if original.processing_history else ""
    m = re.fullmatch(r"sparam_to_time\(mode=(\w+), pad=(\d+), window=(\w+)\)", last)
    if m is None:
        raise ValueError(
            "The time signals were edited after the conversion (gate, filter…) or made with a zoom, and making them again "
            "would lose that. Undo those time steps first."
        )
    ds = replace(ds, time_signals=None, time=None, time_signal_kind="none", reference_time_signals=None)
    return sparam_to_time(ds, mode=m[1], pad_factor=int(m[2]), window=m[3])  # type: ignore[arg-type]


def sparam_to_time(
    ds: MWIDataset,
    mode: Literal["bandpass", "lowpass_impulse", "lowpass_step"] = "bandpass",
    pad_factor: int = 8,
    window: WindowType = "kaiser",
    beta: float = 6.0,
    keep_complex: bool = True,
    t0_shift_s: float = 0.0,
) -> MWIDataset:
    """Convert S-parameters [n_tx, n_rx, n_freq] to time_signals [n_channels, n_time].

    Enforces frequency ordering/uniformity and strict harmonic-grid compliance
    before allowing lowpass modes. Explicitly documents native time spacing
    (1 / B) vs zero-padded interpolated time spacing.
    """
    if ds.S is None or ds.frequencies is None:
        raise ValueError("Dataset requires S and frequencies for frequency-to-time conversion.")
    if pad_factor < 1:
        raise ValueError("pad_factor must be >= 1.")

    if ds.frequencies.size > 1 and np.all(np.diff(ds.frequencies) < 0):  # swept downwards
        ds = replace(ds, S=ds.S[..., ::-1], frequencies=ds.frequencies[::-1])
    f = ds.frequencies
    df = check_sweep(f)

    is_harmonic, _ = check_harmonic_grid(f)
    if mode in ("lowpass_impulse", "lowpass_step") and not is_harmonic:
        raise ValueError(
            f"{mode} requires a harmonic grid f_n = n*df starting at a multiple of df "
            f"(got f0={f[0]:.3e} Hz, df={df:.3e} Hz). Use 'bandpass' mode or resample to a harmonic grid."
        )

    ch_S = ds.get_channel_S()
    assert ch_S is not None
    nf = f.size
    bw = float(f[-1] - f[0])
    native_dt = 1.0 / bw if bw > 0 else float("inf")
    unambiguous_window = 1.0 / df

    # Guard against accidental double windowing if already applied upstream
    if window != "none" and not any("apply_frequency_window" in h for h in ds.processing_history):
        if mode == "bandpass":
            w = build_spectral_window(nf, window=window, beta=beta)
        else:
            # The spectrum continues to negative frequencies, so its middle is DC: the window falls from there to
            # the highest frequency. A window centred on the sweep would remove DC and with it every step level.
            top = int(round(f[-1] / df))
            w = build_spectral_window(2 * top + 1, window=window, beta=beta)[top + int(round(f[0] / df)):]
        Sw = ch_S * w[None, :]
    else:
        Sw = ch_S

    if t0_shift_s != 0.0:
        Sw = Sw * np.exp(+1j * 2.0 * np.pi * f[None, :] * t0_shift_s)

    if mode == "bandpass":
        # Bandpass analytic impulse response preserving carrier phase
        # The trace keeps its carrier, so the time step must follow the highest frequency and not only the
        # bandwidth: beamformers interpolate linearly between samples, and with a narrow sweep (5-6 GHz)
        # pad_factor alone leaves about one sample per cycle, which moves targets by centimetres.
        n_fft = max(pad_factor * nf, int(np.ceil(MIN_SAMPLES_PER_CYCLE * f[-1] / df)))
        spec = np.zeros((ch_S.shape[0], n_fft), dtype=np.complex128)
        spec[:, :nf] = Sw
        # Frequency shift compensation: f0 offset gives carrier exp(j*2*pi*f0*t)
        s_bb = np.fft.ifft(spec, axis=-1) * (n_fft / nf)
        dt = 1.0 / (n_fft * df)
        t = np.arange(n_fft, dtype=np.float64) * dt
        s_rf = s_bb * np.exp(1j * 2.0 * np.pi * f[0] * t[None, :])
        if keep_complex:
            signals = s_rf
            kind = "complex_analytic"
        else:
            signals = np.abs(s_rf)
            kind = "envelope"
    else:
        # Lowpass impulse / step with Hermitian symmetry on harmonic grid
        n_start = int(round(f[0] / df))
        n_max_pos = n_start + nf - 1
        n_half = max(pad_factor * (n_max_pos + 1), 2 * nf)
        n_fft = 2 * n_half
        spec = np.zeros((ch_S.shape[0], n_fft), dtype=np.complex128)
        idx_pos = n_start + np.arange(nf)
        # Skip DC index 0 in negative conjugation
        pos_nonzero = idx_pos > 0
        spec[:, idx_pos[pos_nonzero]] = Sw[:, pos_nonzero]
        spec[:, n_fft - idx_pos[pos_nonzero]] = np.conj(Sw[:, pos_nonzero])
        if n_start == 0:
            spec[:, 0] = np.real(Sw[:, 0])
        else:
            # Extrapolate DC magnitude smoothly from lowest positive bin (real)
            spec[:, 0] = np.real(Sw[:, 0])

        s_real = np.fft.ifft(spec, axis=-1).real * (n_fft / (2.0 * nf))
        dt = 1.0 / (n_fft * df)
        t = np.arange(n_fft, dtype=np.float64) * dt
        if mode == "lowpass_step":
            signals = np.cumsum(s_real, axis=-1) * (2.0 * nf / n_fft)
        else:
            signals = s_real
        kind = "rf_real"

    out = ds.copy()
    out.time = t
    out.time_signals = signals
    out.time_signal_kind = kind  # type: ignore[assignment]
    out.provenance = "derived"
    out.metadata.update(
        {
            "time_conversion_mode": mode,
            "native_time_resolution_s": native_dt,
            "interpolated_dt_s": float(dt),
            "unambiguous_time_window_s": unambiguous_window,
            "pad_factor": pad_factor,
        }
    )
    out.processing_history.append(
        f"sparam_to_time(mode={mode}, pad={pad_factor}, window={window})"
    )
    return out


#: The conversion used whenever the app has to make time signals by itself. One place, so that a single
#: run, a comparison, a study, a batch run and a report all image the same traces.
AUTO_TIME_SETTINGS: dict[str, Any] = {"mode": "bandpass", "pad_factor": 4, "window": "hann", "keep_complex": True}


def auto_time(ds: MWIDataset) -> MWIDataset:
    """S(f) -> s(t) with the app's standard settings (`AUTO_TIME_SETTINGS`)."""
    return sparam_to_time(ds, **AUTO_TIME_SETTINGS)


def iczt_to_time(
    ds: MWIDataset,
    t_start_s: float,
    t_stop_s: float,
    n_time: int = 512,
    window: WindowType = "kaiser",
    beta: float = 6.0,
) -> MWIDataset:
    """Inverse Chirp-Z Transform (ICZT) zooming onto an arbitrary [t_start_s, t_stop_s] window.

    Provides dense interpolated time samples without changing physical resolution v/(2B).
    """
    if ds.S is None or ds.frequencies is None:
        raise ValueError("Dataset requires S and frequencies for ICZT.")
    f = ds.frequencies
    diffs = np.diff(f)
    if np.any(diffs <= 0):
        raise ValueError("Frequencies must be strictly ascending.")
    df = float(np.mean(diffs))
    if (np.max(diffs) - np.min(diffs)) / df > 1e-3:
        raise ValueError("ICZT requires a uniformly spaced frequency grid.")

    ch_S = ds.get_channel_S()
    assert ch_S is not None
    nf = f.size
    if window != "none" and not any("apply_frequency_window" in h for h in ds.processing_history):
        w = build_spectral_window(nf, window=window, beta=beta)
        Sw = ch_S * w[None, :]
    else:
        Sw = ch_S

    t = np.linspace(t_start_s, t_stop_s, n_time, dtype=np.float64)
    # Exact DFT-zoom evaluation: (1/Nf) * sum_n Sw[n] * exp(+j*2*pi*f_n*t)
    # Vectorized via matrix multiply (n_ch, Nf) @ (Nf, Nt)
    basis = np.exp(1j * 2.0 * np.pi * f[:, None] * t[None, :]) / nf
    signals = Sw @ basis

    bw = float(f[-1] - f[0])
    out = ds.copy()
    out.time = t
    out.time_signals = signals
    out.time_signal_kind = "complex_analytic"
    out.provenance = "derived"
    out.metadata.update(
        {
            "time_conversion_mode": "iczt_bandpass",
            "native_time_resolution_s": 1.0 / bw if bw > 0 else float("inf"),
            "interpolated_dt_s": float(t[1] - t[0]) if n_time > 1 else 0.0,
            "unambiguous_time_window_s": 1.0 / df,
        }
    )
    out.processing_history.append(
        f"iczt_to_time([{t_start_s*1e9:.2f}, {t_stop_s*1e9:.2f}] ns, N={n_time})"
    )
    return out


def compute_hilbert_envelope(ds: MWIDataset) -> MWIDataset:
    """Extract nonnegative magnitude envelope from time_signals (marks time_signal_kind='envelope')."""
    if ds.time_signals is None:
        raise ValueError("Dataset has no time_signals.")
    out = ds.copy()
    if np.iscomplexobj(out.time_signals):
        env = np.abs(out.time_signals)
    else:
        analytic = hilbert(out.time_signals, axis=-1)
        env = np.abs(analytic)
    out.time_signals = env.astype(np.float64)
    out.time_signal_kind = "envelope"
    out.provenance = "derived"
    out.processing_history.append("compute_hilbert_envelope")
    return out


def compute_group_delay(frequencies: np.ndarray, S_1d: np.ndarray) -> np.ndarray:
    """Compute group delay tau_g(f) = -(1 / 2pi) * d(phi)/df (seconds)."""
    phase = np.unwrap(np.angle(S_1d))
    return -np.gradient(phase, frequencies) / (2.0 * np.pi)


def run_tdr(
    ds: MWIDataset,
    step_mode: bool = False,
    pad_factor: int = 8,
    window: WindowType = "kaiser",
) -> dict[str, np.ndarray]:
    """Algorithm #17: Time-Domain Reflectometry (TDR) mapping distance d = v * t / 2."""
    if ds.S is None or ds.frequencies is None:
        raise ValueError("TDR requires frequency-domain S11 and frequencies.")
    is_harm, _ = check_harmonic_grid(ds.frequencies)
    if step_mode and not is_harm:
        raise ValueError("TDR step_mode requires a harmonic frequency grid.")
    mode = "lowpass_step" if step_mode else ("lowpass_impulse" if is_harm else "bandpass")
    t_ds = sparam_to_time(ds, mode=mode, pad_factor=pad_factor, window=window, keep_complex=True)
    assert t_ds.time is not None and t_ds.time_signals is not None
    distance_m = 0.5 * ds.propagation_velocity * t_ds.time
    trace = t_ds.time_signals[0]
    rho = trace.real if not np.iscomplexobj(trace) else np.abs(trace)
    return {
        "time_s": t_ds.time,
        "distance_m": distance_m,
        "response": trace,
        "magnitude": np.abs(trace),
        "reflection_profile": rho,
    }
