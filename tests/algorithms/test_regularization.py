"""Automatic lambda rules (L-curve, GCV, discrepancy) on a synthetic ill-posed problem."""

from __future__ import annotations

import numpy as np
import pytest

from mwi_lab.algorithms._core.regularization import choose_lambda


@pytest.fixture(scope="module")
def problem():
    rng = np.random.default_rng(0)
    n = 60
    U, _ = np.linalg.qr(rng.standard_normal((n, n)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    s = np.logspace(0, -6, n)  # severely ill-conditioned
    A = U @ np.diag(s) @ V.T
    x = V[:, :8] @ rng.standard_normal(8)
    d0 = A @ x
    noise = 0.01 * np.linalg.norm(d0) / np.sqrt(n) * rng.standard_normal(n)
    return A, x, d0 + noise, 0.01


def _err(A, d, x, lam_rel):
    scale = np.sum(np.linalg.svd(A, compute_uv=False) ** 2) / A.shape[1]
    xs = np.linalg.solve(A.T @ A + lam_rel * scale * np.eye(A.shape[1]), A.T @ d)
    return np.linalg.norm(xs - x) / np.linalg.norm(x)


@pytest.mark.parametrize("rule", ["l_curve", "gcv", "discrepancy"])
def test_auto_lambda_beats_extremes(problem, rule):
    A, x, d, nl = problem
    ch = choose_lambda(A, d, rule=rule, noise_level=nl)
    e = _err(A, d, x, ch.lam_rel)
    assert e < _err(A, d, x, 1e-8)   # under-regularized: noise blows up
    assert e < _err(A, d, x, 1e2)    # over-regularized: everything damped
    assert ch.residual_norm.size == ch.lambdas_rel.size


def test_discrepancy_needs_noise_level(problem):
    A, _, d, _ = problem
    with pytest.raises(ValueError, match="noise_level"):
        choose_lambda(A, d, rule="discrepancy")


def test_born_tikhonov_records_auto_lambda():
    from mwi_lab.algorithms.registry import build_algorithm_registry, execute_algorithm
    from mwi_lab.geometry.grid import ImagingDomain
    from mwi_lab.synthetic.forward_2d import simulate_2d_dielectric_phantom

    dom = ImagingDomain(x_range=(-0.04, 0.04), y_range=(-0.04, 0.04), nx=11, ny=11)
    ds, _, _ = simulate_2d_dielectric_phantom(domain=dom, n_antennas=10, snr_db=30.0)
    reg = build_algorithm_registry()
    res = execute_algorithm(reg, "born_tikhonov", ds, dom, {"lambda_rule": "gcv"})
    sel = res.config["lambda_selection"]
    assert sel["rule"] == "gcv" and sel["lambda_rel"] > 0
