"""UWB pulse fidelity, shared by the DSP Toolbox and the lab report."""

from __future__ import annotations

import numpy as np


def compute_fidelity_pair(
    s_ref: np.ndarray, s_test: np.ndarray, dt_s: float
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """F = max_tau |corr(s_ref, s_test)| / (||s_ref|| ||s_test||), both mean-removed.

    Returns (F, tau_s, lags_s, correlation, s_test normalized and aligned to s_ref).
    """
    a = np.asarray(s_ref, dtype=np.float64).ravel()
    b = np.asarray(s_test, dtype=np.float64).ravel()
    n = min(a.size, b.size)
    if n < 2:
        return 0.0, 0.0, np.zeros(1), np.zeros(1), np.zeros(1)
    a = a[:n] - np.mean(a[:n])
    b = b[:n] - np.mean(b[:n])
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-15 or nb <= 1e-15:
        return 0.0, 0.0, np.zeros(n), np.zeros(n), np.zeros(n)
    a_n = a / na
    b_n = b / nb
    n_fft = 1 << int(np.ceil(np.log2(2 * n - 1)))
    xc = np.fft.irfft(np.fft.rfft(b_n, n=n_fft) * np.conj(np.fft.rfft(a_n, n=n_fft)), n=n_fft)
    xc_shift = np.fft.fftshift(xc)
    lags = (np.arange(n_fft) - n_fft // 2) * dt_s
    idx_max = int(np.argmax(np.abs(xc_shift)))
    f_val = float(np.clip(np.abs(xc_shift[idx_max]), 0.0, 1.0))
    tau_s = float(lags[idx_max])
    b_aligned = np.roll(b_n, -int(round(tau_s / max(dt_s, 1e-15))))
    if xc_shift[idx_max] < 0:
        b_aligned = -b_aligned
    return f_val, tau_s, lags, xc_shift, b_aligned


def spectral_fidelity(ref, test, freqs, window=None):
    """(F, F_envelope, delay_s) straight from spectra, without time-step error. Needs evenly spaced frequencies above 0 Hz."""
    f = np.asarray(freqs, dtype=np.float64)
    w = np.ones(f.size) if window is None else np.asarray(window, dtype=np.float64)
    a, b = np.broadcast_arrays(np.atleast_2d(ref) * w, np.atleast_2d(test) * w)
    df = float(np.mean(np.diff(f)))
    n = 1 << int(np.ceil(np.log2(32 * f[-1] / df)))
    tau = np.fft.fftfreq(n, d=df)
    c = np.fft.ifft(np.conj(a) * b, n, axis=-1) * n * np.exp(2j * np.pi * f[0] * tau)
    norm = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    norm = np.where(norm > 0, norm, np.inf)
    k = np.argmax(np.abs(c.real), axis=-1)
    real = np.abs(np.take_along_axis(c.real, k[:, None], -1)[:, 0]) / norm
    return np.minimum(real, 1.0), np.minimum(np.max(np.abs(c), axis=-1) / norm, 1.0), tau[k]


def fidelity_matrix(spectra, freqs, window=None, block=64):
    """F of every curve with every other curve."""
    x = np.atleast_2d(spectra)
    out = np.empty((len(x), len(x)))
    for i, row in enumerate(x):
        for s in range(0, len(x), block):
            out[i, s:s + block] = spectral_fidelity(row, x[s:s + block], freqs, window)[0]
    return out


def delay_spread(spectra, freqs):
    """(mean delay, standard deviation) of the group delay in seconds, weighted by strength."""
    x = np.atleast_2d(spectra)
    turn = x[:, 1:] * np.conj(x[:, :-1])
    w = np.abs(turn)
    gd = -np.angle(turn) / (2 * np.pi * np.diff(freqs))
    total = np.maximum(w.sum(1), 1e-300)
    mean = (w * gd).sum(1) / total
    return mean, np.sqrt((w * (gd - mean[:, None]) ** 2).sum(1) / total)
