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


def test_autofocus_eps_r_confirmed_and_search():
    from mwi_lab.geometry.grid import ImagingDomain
    from mwi_lab.preprocessing.propagation import autofocus_eps_r
    from mwi_lab.preprocessing.reference import subtract_background
    from mwi_lab.synthetic.hard_cases import HardCase, simulate

    pair = simulate(HardCase(noise=0.01, n_freq=31), seed=3, targets=[(0.02, 0.01, 1.0)])
    ds = subtract_background(pair.target, "empty_reference")
    domain = ImagingDomain(x_range=(-0.05, 0.05), y_range=(-0.05, 0.05), nx=25, ny=25, phantom_radius_m=0.047)

    conf = autofocus_eps_r(ds, domain, eps_confidence="confirmed")
    assert len(conf["eps_values"]) == 1
    assert np.isclose(conf["best_eps_r"], ds.permittivity_bg)

    search = autofocus_eps_r(ds, domain, eps_confidence="unsure", n_steps=9)
    assert len(search["eps_values"]) == 9
    assert search["best_eps_r"] >= 1.0


def test_include_reflection_paths_adds_diagonal_pairs():
    from mwi_lab.io.multi_s2p import include_reflection_paths

    freqs = np.linspace(2e9, 4e9, 11)
    S = np.zeros((3, 3, freqs.size), dtype=np.complex128)
    S[0, 1, :] = 0.2
    S11 = np.zeros_like(S)
    S11[0, 1, :] = 0.5
    S22 = np.zeros_like(S)
    S22[0, 1, :] = 0.6
    ds = MWIDataset(
        S=S,
        frequencies=freqs,
        tx_rx_pairs=np.array([[0, 1]], dtype=np.int64),
        metadata={"S11_matrix": S11, "S22_matrix": S22},
    )
    out = include_reflection_paths(ds)
    pairs = {tuple(p) for p in out.tx_rx_pairs}
    assert (0, 0) in pairs and (1, 1) in pairs
    assert np.allclose(out.S[0, 0, :], 0.5)
    assert np.allclose(out.S[1, 1, :], 0.6)


def test_auto_lambda_runs_in_fista_and_tv():
    from mwi_lab.algorithms.registry import build_algorithm_registry, execute_algorithm
    from mwi_lab.geometry.grid import ImagingDomain
    from mwi_lab.synthetic.forward_2d import simulate_2d_dielectric_phantom

    domain = ImagingDomain(x_range=(-0.04, 0.04), y_range=(-0.04, 0.04), nx=13, ny=13, phantom_radius_m=0.038)
    ds, _, _ = simulate_2d_dielectric_phantom(
        domain=domain,
        n_antennas=12,
        radius_m=0.08,
        frequencies_hz=np.array([2.5e9, 3.5e9]),
        inclusion_center=(0.01, -0.01),
        inclusion_radius_m=0.01,
        inclusion_chi=0.4 - 0.05j,
        snr_db=35.0,
    )
    reg = build_algorithm_registry()
    for algo_id in ("fista", "tv_regularization"):
        res = execute_algorithm(reg, algo_id, ds, domain, params={"lambda_rule": "gcv", "n_iter": 4})
        assert np.all(np.isfinite(res.intensity))

