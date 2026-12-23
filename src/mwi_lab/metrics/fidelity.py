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
