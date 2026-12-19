"""Shared geometry helpers: bistatic round-trip delays and trace interpolation at delays."""

from __future__ import annotations

import numpy as np

from mwi_lab.core.dataset import MWIDataset
from mwi_lab.geometry.grid import ImagingDomain


def compute_bistatic_delays(
    ds: MWIDataset,
    domain: ImagingDomain,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute round-trip travel times tau [P, M] and distances (R_tx, R_rx) [P, M]."""
    tx_pos, rx_pos = ds.get_tx_rx_positions()  # [M, 3]
    pts = domain.points  # [P, 3]
    r_tx = np.linalg.norm(pts[:, None, :] - tx_pos[None, :, :], axis=-1)
    r_rx = np.linalg.norm(pts[:, None, :] - rx_pos[None, :, :], axis=-1)
    tau = (r_tx + r_rx) / float(ds.propagation_velocity)
    return tau, r_tx, r_rx


def interpolate_traces_at_delays(
    traces: np.ndarray,
    t: np.ndarray,
    tau: np.ndarray,
    chunk_size: int = 8192,
) -> np.ndarray:
    """Linearly interpolate time-domain traces [M, Nt] at delays tau [P, M].

    Masks out-of-range delays strictly to zero (never wraps or extrapolates).
    Processed in pixel chunks to guard peak memory on large grids.
    """
    n_pix, n_ch = tau.shape
    n_t = t.size
    out = np.zeros((n_pix, n_ch), dtype=traces.dtype)
    t0 = float(t[0])
    dt = float(t[1] - t[0]) if n_t > 1 else 1.0
    ch_idx = np.arange(n_ch, dtype=np.int64)[None, :]

    for start in range(0, n_pix, chunk_size):
        end = min(start + chunk_size, n_pix)
        tau_c = tau[start:end]
        valid = (tau_c >= t[0]) & (tau_c <= t[-1])
        idx_f = np.clip((tau_c - t0) / dt, 0.0, float(n_t - 1))
        i0 = np.floor(idx_f).astype(np.int64)
        frac = idx_f - i0
        i1 = np.minimum(i0 + 1, n_t - 1)
        vals = traces[ch_idx, i0] * (1.0 - frac) + traces[ch_idx, i1] * frac
        vals[~valid] = 0.0
        out[start:end] = vals
    return out
