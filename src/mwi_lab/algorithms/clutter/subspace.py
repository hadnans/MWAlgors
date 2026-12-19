"""Subspace Clutter Suppression & TR-MUSIC Super-Resolution Localization (#35)."""

from __future__ import annotations

from typing import Optional
import numpy as np
from scipy.special import hankel2

from mwi_lab import C0
from mwi_lab.algorithms.beamforming.core_beamformers import _make_result
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain


def svd_clutter_projection(
    ds: MWIDataset,
    n_clutter_components: int = 1,
    domain_target: str = "time",
) -> MWIDataset:
    """Algorithm #35a: SVD Subspace Clutter Suppression X_clean = (I - sum_{i<=k} u_i u_i^H) X."""
    out = ds.copy()
    if domain_target == "time":
        if ds.time_signals is None:
            raise ValueError("SVD time clutter suppression requires time_signals.")
        X = ds.time_signals
        U, _, _ = np.linalg.svd(X, full_matrices=False)
        k = min(n_clutter_components, U.shape[1])
        U_k = U[:, :k]
        X_clean = X - U_k @ (U_k.conj().T @ X)
        out.time_signals = X_clean
    elif domain_target == "frequency":
        if ds.S is None:
            raise ValueError("SVD frequency clutter suppression requires S.")
        ch_S = ds.get_channel_S()
        assert ch_S is not None
        U, _, _ = np.linalg.svd(ch_S, full_matrices=False)
        k = min(n_clutter_components, U.shape[1])
        U_k = U[:, :k]
        X_clean = ch_S - U_k @ (U_k.conj().T @ ch_S)
        S_new = np.zeros_like(ds.S)
        pairs = (
            ds.tx_rx_pairs
            if ds.tx_rx_pairs is not None
            else np.array([(i, j) for i in range(ds.n_tx) for j in range(ds.n_rx)], dtype=np.int64)
        )
        for idx, (tx, rx) in enumerate(pairs):
            S_new[tx, rx, :] = X_clean[idx]
        out.S = S_new
    else:
        raise ValueError(f"domain_target must be 'time' or 'frequency', got {domain_target!r}.")

    out.provenance = "derived"
    out.processing_history.append(f"svd_clutter_projection(k={n_clutter_components}, {domain_target})")
    return out


def run_tr_music(
    ds: MWIDataset,
    domain: ImagingDomain,
    n_scatterers: Optional[int] = None,
    energy_threshold: float = 0.90,
    freq_stride: int = 4,
) -> ReconstructionResult:
    """Algorithm #35b: Time-Reversal MUSIC (TR-MUSIC) super-resolution localization.

    Builds the multistatic response matrix K(f) [n_rx, n_tx], eigendecomposes
    the time-reversal operator T = K K^H, isolates the noise subspace U_noise,
    and evaluates P_MUSIC(r) = 1 / sum_{n>L} |u_n^H g(r)|^2 across selected frequencies.
    """
    if ds.S is None or ds.frequencies is None:
        raise ValueError("TR-MUSIC requires frequency-domain multistatic S and frequencies.")
    if not ds.is_multistatic:
        raise ValueError("TR-MUSIC requires a multistatic S[n_tx, n_rx, n_freq] matrix (n_tx>1, n_rx>1).")
    if ds.antenna_positions is None:
        raise ValueError("TR-MUSIC requires antenna_positions.")

    pos = ds.antenna_positions[:, :2]
    pts = domain.points[:, :2]
    dists = np.maximum(np.linalg.norm(pos[:, None, :] - pts[None, :, :], axis=-1), 1e-5)  # [M, P]
    n_rx = ds.S.shape[1]
    if pos.shape[0] != n_rx:
        raise ValueError(
            f"TR-MUSIC expects antenna_positions ({pos.shape[0]}) to match Rx matrix size ({n_rx})."
        )

    f_indices = np.arange(0, ds.frequencies.size, max(1, freq_stride))
    pseudo_accum = np.zeros(pts.shape[0], dtype=np.float64)

    for fi in f_indices:
        freq = float(ds.frequencies[fi])
        k_b = 2.0 * np.pi * freq * np.sqrt(ds.permittivity_bg) / C0
        # K[rx, tx] = S[tx, rx, fi]
        K = ds.S[:, :, fi].T
        TRO = K @ K.conj().T
        eigvals, eigvecs = np.linalg.eigh(TRO)
        # Sort descending
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order].real, 0.0)
        eigvecs = eigvecs[:, order]

        if n_scatterers is not None:
            L = min(max(1, n_scatterers), eigvecs.shape[1] - 1)
        else:
            cum = np.cumsum(eigvals) / (np.sum(eigvals) + 1e-18)
            L = int(np.searchsorted(cum, energy_threshold)) + 1
            L = min(max(1, L), eigvecs.shape[1] - 1)

        U_noise = eigvecs[:, L:]  # [M, M-L]
        # 2D Green's steering vector g(r) = (-j/4) H0^(2)(k_b * |r_m - r|), column-normalized
        G = (-1j / 4.0) * hankel2(0, k_b * dists)  # [M, P]
        G_norm = G / (np.linalg.norm(G, axis=0, keepdims=True) + 1e-18)
        proj = U_noise.conj().T @ G_norm  # [M-L, P]
        denom = np.sum(np.abs(proj) ** 2, axis=0)
        pseudo_accum += 1.0 / np.maximum(denom, 1e-12)

    pseudo_avg = pseudo_accum / max(1, f_indices.size)
    return _make_result(
        "tr_music",
        "TR-MUSIC Subspace Localization",
        domain,
        ds,
        pseudo_avg,
        {
            "n_scatterers": n_scatterers,
            "energy_threshold": energy_threshold,
            "freq_stride": freq_stride,
        },
    )
