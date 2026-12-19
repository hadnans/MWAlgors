"""Phase 4 Gate 4 Tests: Registry Completeness (1-39), Signal Processing & ML/DL Lab."""

from __future__ import annotations

import numpy as np
import pytest

from mwi_lab import HAS_TORCH
from mwi_lab.algorithms.ml.lab import (
    run_supervised_classifier,
    run_unsupervised_learning,
    select_diffusion_candidate_by_forward_model,
)
from mwi_lab.algorithms.registry import build_algorithm_registry
from mwi_lab.algorithms.signal.features import (
    compute_cwt_scalogram,
    compute_stft_spectrogram,
    cyclostationarity_analysis,
    extract_kpca_features,
    extract_pca_features,
    extract_statistical_features,
    nmf_feature_decomposition,
    rpca_clutter_separation,
    self_adaptive_wavelet_lms,
    wavelet_denoise_1d,
    wavelet_scattering_1d,
)


def test_all_39_qwen_algorithms_registered():
    reg = build_algorithm_registry()
    numbers = {entry.manifest.original_number for entry in reg.values() if entry.manifest.original_number is not None}
    missing = set(range(1, 40)) - numbers
    assert not missing, f"Missing original Qwen algorithm numbers: {sorted(missing)}"


def test_signal_processing_and_clutter_features():
    rng = np.random.default_rng(7)
    fs = 1e9
    t = np.arange(128) / fs
    clean = np.sin(2 * np.pi * 50e6 * t) * np.exp(-((t - 60e-9) ** 2) / (2 * (12e-9) ** 2))
    noisy = clean + 0.1 * rng.standard_normal(t.size)

    den = wavelet_denoise_1d(noisy)
    assert np.linalg.norm(den - clean) < np.linalg.norm(noisy - clean)

    scat = wavelet_scattering_1d(clean)
    assert scat.ndim == 1 and scat.size > 5

    stft_out = compute_stft_spectrogram(clean, fs_hz=fs, nperseg=32)
    assert stft_out["power"].ndim == 2

    cwt_out = compute_cwt_scalogram(clean, dt_s=1.0 / fs, n_scales=12)
    assert cwt_out["scalogram"].shape[0] == 12

    cyc = cyclostationarity_analysis(np.cos(2 * np.pi * 100e6 * t), fs_hz=fs, max_lag=8, n_alpha=16)
    assert cyc["cyclic_profile"].shape == (16,)

    lms = self_adaptive_wavelet_lms(noisy, filter_order=6)
    assert lms["filtered"].shape == noisy.shape

    # RPCA separation on rank-1 clutter + sparse anomaly matrix
    clutter = np.outer(np.ones(12), np.sin(np.linspace(0, 3, 20)))
    sparse_true = np.zeros_like(clutter)
    sparse_true[3, 10] = 5.0
    L, S = rpca_clutter_separation(clutter + sparse_true)
    assert abs(S[3, 10]) > 2.0

    W, H = nmf_feature_decomposition(np.abs(clutter) + 0.1, n_components=2)
    assert W.shape == (12, 2) and H.shape == (2, 20)


def test_ml_leakage_prevention_and_unsupervised_and_diffusion_selection():
    rng = np.random.default_rng(42)
    # 60 samples across 6 distinct subjects/phantoms
    groups = np.repeat(np.arange(6), 10)
    y = (groups % 2).astype(int)
    X = rng.normal(0.0, 0.5, size=(60, 12))
    X[y == 1, :3] += 2.5

    # Must block single-group data to prevent leakage
    with pytest.raises(ValueError, match="leakage"):
        run_supervised_classifier(X, y, np.zeros(60), model_type="svm")

    # PCA & KPCA
    z_pca, _ = extract_pca_features(X, n_components=4)
    z_kpca, _ = extract_kpca_features(X, n_components=4)
    assert z_pca.shape == (60, 4) and z_kpca.shape == (60, 4)

    feats = extract_statistical_features(X)
    assert feats.shape == (60, 8)

    res_svm = run_supervised_classifier(X, y, groups, model_type="svm")
    assert res_svm.accuracy >= 0.85
    res_rf = run_supervised_classifier(X, y, groups, model_type="random_forest")
    assert res_rf.accuracy >= 0.85

    unsup = run_unsupervised_learning(X, method="kmeans", n_clusters=2)
    assert unsup["labels"].shape == (60,)
    iso = run_unsupervised_learning(X, method="isolation_forest")
    assert iso["labels"].shape == (60,)

    # Physics-informed diffusion candidate selector (#32)
    A = rng.standard_normal((8, 4)) + 1j * rng.standard_normal((8, 4))
    true_chi = np.array([1.0, 0.0, 0.5, 0.0])
    f_meas = A @ true_chi
    cands = np.array([np.zeros(4), true_chi, np.ones(4)])
    best_i, best_cand, res_arr = select_diffusion_candidate_by_forward_model(cands, f_meas, lambda c: A @ c)
    assert best_i == 1 and np.allclose(best_cand, true_chi)

    if not HAS_TORCH:
        from mwi_lab.algorithms.ml.lab import build_ann_direct_inversion
        with pytest.raises(ImportError, match="PyTorch"):
            build_ann_direct_inversion(16, 16)
