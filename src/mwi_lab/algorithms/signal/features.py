"""Phase 4 Signal Analysis, Feature Extraction, Wavelet, Cyclostationarity, RPCA, NMF & Self-Adaptive Filter.

Implements:
- #25 PCA (Unsupervised)
- #26 Kernel PCA (KPCA)
- #27 Wavelet Denoising (DWT soft-thresholding) & 1D Wavelet Scattering Transform
- #28 Cyclostationarity Analysis (Cyclic Autocorrelation & Spectral Correlation)
- #39 Self-Adaptive Filter (Wavelet reference + NLMS adaptive filter)
- Additions: STFT/Spectrogram, CWT, RPCA (Principal Component Pursuit), NMF, Statistical Features
"""

from __future__ import annotations

from typing import Any, Literal
import numpy as np
import pywt
from scipy.signal import stft
from sklearn.decomposition import NMF, PCA, KernelPCA

from mwi_lab.core.dataset import MWIDataset


def extract_pca_features(
    X: np.ndarray,
    n_components: int = 8,
    fit_pca: PCA | None = None,
) -> tuple[np.ndarray, PCA]:
    """Algorithm #25: Unsupervised Principal Component Analysis (PCA).

    Note: Pass `fit_pca` fitted strictly on training data during supervised CV to prevent leakage.
    """
    X_2d = np.asarray(X, dtype=np.float64)
    if X_2d.ndim > 2:
        X_2d = X_2d.reshape(X_2d.shape[0], -1)
    if fit_pca is None:
        k = min(n_components, X_2d.shape[0], X_2d.shape[1])
        fit_pca = PCA(n_components=k, random_state=42)
        Z = fit_pca.fit_transform(X_2d)
    else:
        Z = fit_pca.transform(X_2d)
    return Z, fit_pca


def extract_kpca_features(
    X: np.ndarray,
    n_components: int = 8,
    kernel: Literal["rbf", "poly", "cosine"] = "rbf",
    gamma: float | None = None,
    fit_kpca: KernelPCA | None = None,
) -> tuple[np.ndarray, KernelPCA]:
    """Algorithm #26: Unsupervised Kernel PCA for nonlinear manifold structure."""
    X_2d = np.asarray(X, dtype=np.float64)
    if X_2d.ndim > 2:
        X_2d = X_2d.reshape(X_2d.shape[0], -1)
    if fit_kpca is None:
        k = min(n_components, X_2d.shape[0], X_2d.shape[1])
        fit_kpca = KernelPCA(n_components=k, kernel=kernel, gamma=gamma, fit_inverse_transform=False)
        Z = fit_kpca.fit_transform(X_2d)
    else:
        Z = fit_kpca.transform(X_2d)
    return Z, fit_kpca


def wavelet_denoise_1d(
    signal_1d: np.ndarray,
    wavelet: str = "db4",
    level: int | None = None,
    threshold_mode: Literal["soft", "hard"] = "soft",
) -> np.ndarray:
    """Algorithm #27a: DWT Universal VisuShrink / BayesShrink Denoising."""
    x = np.asarray(signal_1d, dtype=np.float64)
    max_lvl = pywt.dwt_max_level(x.size, pywt.Wavelet(wavelet).dec_len)
    default_lvl = 2 if x.size < 512 else 3
    lvl = min(level, max_lvl) if level is not None else max(1, min(default_lvl, max_lvl))
    coeffs = pywt.wavedec(x, wavelet, level=lvl)
    # Robust MAD noise sigma estimate from finest detail band
    sigma = float(np.median(np.abs(coeffs[-1])) / 0.6745) + 1e-18
    uthresh = sigma * np.sqrt(2.0 * np.log(max(x.size, 2)))
    new_coeffs = [coeffs[0]] + [pywt.threshold(c, value=uthresh, mode=threshold_mode) for c in coeffs[1:]]
    rec = pywt.waverec(new_coeffs, wavelet)
    return rec[: x.size]


def wavelet_denoise_dataset(ds: MWIDataset, wavelet: str = "db4", level: int = 3) -> MWIDataset:
    """Apply DWT wavelet denoising across all time_signals channels in an MWIDataset."""
    if ds.time_signals is None:
        raise ValueError("wavelet_denoise_dataset requires time_signals.")
    out = ds.copy()
    sig = out.time_signals
    denoised = np.empty_like(sig)
    for ch in range(sig.shape[0]):
        if np.iscomplexobj(sig):
            denoised[ch] = wavelet_denoise_1d(sig[ch].real, wavelet, level) + 1j * wavelet_denoise_1d(
                sig[ch].imag, wavelet, level
            )
        else:
            denoised[ch] = wavelet_denoise_1d(sig[ch], wavelet, level)
    out.time_signals = denoised
    out.provenance = "derived"
    out.processing_history.append(f"wavelet_denoise({wavelet}, lvl={level})")
    return out


def wavelet_scattering_1d(
    signal_1d: np.ndarray,
    n_scales: int = 6,
    wavelet: str = "morl",
) -> np.ndarray:
    """Algorithm #27b: Fixed 2-layer Mallat-style 1D Wavelet Scattering features."""
    x = np.asarray(signal_1d, dtype=np.float64)
    scales = np.geomspace(1.0, max(2.0, x.size / 8.0), n_scales)
    cwt1, _ = pywt.cwt(x, scales, wavelet)
    u1 = np.abs(cwt1)  # [S, N]
    s0 = np.array([np.mean(x)], dtype=np.float64)
    s1 = np.mean(u1, axis=1)  # low-pass average per scale
    s2_list = []
    for i in range(n_scales):
        cwt2, _ = pywt.cwt(u1[i], scales[i:], wavelet)
        s2_list.append(np.mean(np.abs(cwt2), axis=1))
    s2 = np.concatenate(s2_list) if s2_list else np.empty(0)
    return np.log1p(np.concatenate([np.abs(s0), s1, s2]))


def compute_stft_spectrogram(
    signal_1d: np.ndarray,
    fs_hz: float,
    nperseg: int = 64,
) -> dict[str, np.ndarray]:
    """Compute STFT complex spectrogram and power spectral density."""
    f, t, Zxx = stft(signal_1d, fs=fs_hz, nperseg=min(nperseg, signal_1d.size), return_onesided=False)
    return {"frequencies_hz": f, "time_s": t, "Zxx": Zxx, "power": np.abs(Zxx) ** 2}


def compute_cwt_scalogram(
    signal_1d: np.ndarray,
    dt_s: float,
    n_scales: int = 32,
    wavelet: str = "cmor1.5-1.0",
) -> dict[str, np.ndarray]:
    """Compute Continuous Wavelet Transform (CWT) time-frequency scalogram."""
    scales = np.geomspace(1.0, max(2.0, signal_1d.size / 4.0), n_scales)
    coeffs, freqs = pywt.cwt(signal_1d, scales, wavelet, sampling_period=dt_s)
    return {"scales": scales, "frequencies_hz": freqs, "coeffs": coeffs, "scalogram": np.abs(coeffs) ** 2}


def cyclostationarity_analysis(
    signal_1d: np.ndarray,
    fs_hz: float,
    max_lag: int = 32,
    n_alpha: int = 32,
) -> dict[str, np.ndarray]:
    """Algorithm #28: Cyclic autocorrelation R_x^alpha(tau) & cyclic-domain profile."""
    x = np.asarray(signal_1d, dtype=np.complex128)
    n = x.size
    lags = np.arange(-max_lag, max_lag + 1)
    # A cyclic feature is only fs/N wide, so evaluate every FFT bin and then keep the strongest bin
    # of each of the n_alpha - 1 bands; a coarse grid of cycle frequencies would step over it.
    n_bins = n // 2 + 1
    R_all = np.zeros((n_bins, lags.size), dtype=np.complex128)
    for li, tau in enumerate(lags):
        k = abs(int(tau))
        if k >= n:
            continue
        prod = x[k:] * np.conj(x[: n - k]) if tau >= 0 else x[: n - k] * np.conj(x[k:])
        R_all[:, li] = np.fft.fft(prod, n=n)[:n_bins] / prod.size
    profile = np.max(np.abs(np.fft.fft(R_all, axis=1)), axis=1)
    edges = np.unique(np.linspace(1, n_bins, max(2, int(n_alpha))).round().astype(int))
    picks = np.array([0] + [a + int(np.argmax(profile[a:b])) for a, b in zip(edges[:-1], edges[1:])])
    alphas = picks * fs_hz / n
    R_alpha, cyclic_profile = R_all[picks], profile[picks]
    return {
        "cycle_frequencies_hz": alphas,
        "lags": lags,
        "cyclic_autocorrelation": R_alpha,
        "cyclic_profile": cyclic_profile,
    }


def self_adaptive_wavelet_lms(
    signal_1d: np.ndarray,
    filter_order: int = 8,
    step_mu: float = 0.2,
    wavelet: str = "db4",
) -> dict[str, np.ndarray]:
    """Algorithm #39: Self-Adaptive Filter combining DWT denoised reference + NLMS online filter."""
    x = np.asarray(signal_1d, dtype=np.float64)
    d = wavelet_denoise_1d(x, wavelet=wavelet)
    n = x.size
    w = np.zeros(filter_order, dtype=np.float64)
    y = np.zeros(n, dtype=np.float64)
    err = np.zeros(n, dtype=np.float64)

    for idx in range(filter_order, n):
        x_vec = x[idx - filter_order : idx][::-1]
        y[idx] = float(np.dot(w, x_vec))
        e = d[idx] - y[idx]
        err[idx] = e
        norm_sq = float(np.dot(x_vec, x_vec)) + 1e-8
        w = w + (step_mu / norm_sq) * e * x_vec

    return {"filtered": y, "reference": d, "error": err, "weights": w}


def rpca_clutter_separation(
    X: np.ndarray,
    lam: float | None = None,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Robust PCA via Inexact Augmented Lagrange Multiplier: X = L (clutter) + S (target)."""
    M = np.asarray(X, dtype=np.complex128)
    m, n = M.shape
    if lam is None:
        lam = 1.0 / np.sqrt(max(m, n))
    norm_two = float(np.linalg.norm(M, 2))
    norm_inf = float(np.max(np.abs(M))) / lam
    dual_norm = max(norm_two, norm_inf, 1e-12)
    Y = M / dual_norm
    mu = 1.25 / max(norm_two, 1e-12)
    mu_bar = mu * 1e7
    rho = 1.5
    d_norm = float(np.linalg.norm(M, "fro")) + 1e-15

    L = np.zeros_like(M)
    S = np.zeros_like(M)

    def _shrink(A: np.ndarray, thresh: float) -> np.ndarray:
        mag = np.abs(A)
        return A * np.maximum(1.0 - thresh / np.maximum(mag, 1e-18), 0.0)

    for _ in range(max_iter):
        # Singular value thresholding on (M - S + Y/mu)
        U, sv, Vh = np.linalg.svd(M - S + Y / mu, full_matrices=False)
        sv_thr = np.maximum(sv - 1.0 / mu, 0.0)
        L = (U * sv_thr[None, :]) @ Vh
        S = _shrink(M - L + Y / mu, lam / mu)
        Z = M - L - S
        Y = Y + mu * Z
        mu = min(mu * rho, mu_bar)
        if np.linalg.norm(Z, "fro") / d_norm < tol:
            break
    return L, S


def nmf_feature_decomposition(
    X_nonneg: np.ndarray,
    n_components: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Non-negative Matrix Factorization (NMF) on magnitude/intensity matrices."""
    X_pos = np.maximum(np.asarray(X_nonneg, dtype=np.float64), 0.0)
    nmf = NMF(n_components=min(n_components, min(X_pos.shape)), init="nndsvda", random_state=42, max_iter=300)
    W = nmf.fit_transform(X_pos)
    H = nmf.components_
    return W, H


def extract_statistical_features(signals: np.ndarray) -> np.ndarray:
    """Extract standard time/magnitude statistical descriptors per sample [N, 8]."""
    arr = np.abs(signals)
    mean = np.mean(arr, axis=-1)
    std = np.std(arr, axis=-1)
    mx = np.max(arr, axis=-1)
    rms = np.sqrt(np.mean(arr ** 2, axis=-1))
    energy = np.sum(arr ** 2, axis=-1)
    crest = mx / (rms + 1e-18)
    centered = arr - mean[..., None]
    skew = np.mean(centered ** 3, axis=-1) / ((std + 1e-18) ** 3)
    kurt = np.mean(centered ** 4, axis=-1) / ((std + 1e-18) ** 4)
    return np.column_stack([mean, std, mx, rms, energy, crest, skew, kurt])
