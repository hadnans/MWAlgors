"""Phase 5.3 test: drift-aware background subtraction."""

from __future__ import annotations

import numpy as np

from mwi_lab.core.dataset import MWIDataset
from mwi_lab.preprocessing.reference import subtract_background


def test_drift_aware_subtraction_removes_gain_and_delay_drift():
    rng = np.random.default_rng(0)
    freqs = np.linspace(2e9, 6e9, 61)
    n_ant = 8
    pairs = np.array([(0, j) for j in range(1, n_ant)], dtype=np.int64)  # 7 paths
    tau0 = 1.2e-9
    D = np.exp(-1j * 2.0 * np.pi * freqs * tau0) * (1.0 + 0.2 * np.sin(2.0 * np.pi * freqs / 4e9))
    # Pure gain + tiny delay drift (0.005 ns)
    drift_dt = 5e-12
    S_drift = 1.08 * D * np.exp(-1j * 2.0 * np.pi * freqs * drift_dt)

    S = np.zeros((n_ant, n_ant, freqs.size), dtype=np.complex128)
    ref_S = np.zeros_like(S)
    for t, r in pairs:
        ref_S[t, r, :] = D
        S[t, r, :] = S_drift + 1e-4 * (rng.standard_normal(freqs.size) + 1j * rng.standard_normal(freqs.size))

    ds = MWIDataset(S=S, reference_S=ref_S, frequencies=freqs, tx_rx_pairs=pairs, measurement_mode="bistatic")
    out = subtract_background(ds, "drift_aware")
    rep = out.metadata["subtraction_report"]
    assert rep["drift_removed_frac"] > 0.80
    assert rep["drift_applied"] is True
    # Residual energy should be far smaller than plain difference energy
    plain_e = np.sum(np.abs(S[pairs[:, 0], pairs[:, 1], :] - ref_S[pairs[:, 0], pairs[:, 1], :]) ** 2)
    proj_e = np.sum(np.abs(out.S[pairs[:, 0], pairs[:, 1], :]) ** 2)
    assert proj_e < 0.05 * plain_e
