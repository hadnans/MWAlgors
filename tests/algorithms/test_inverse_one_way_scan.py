"""Inverse solvers on a default 81 x 81 grid and on scans with unmeasured directions."""

from __future__ import annotations

import time

import numpy as np
import pytest
from scipy import sparse

from mwi_lab.algorithms._core.operators import build_linear_system, difference_operators, solve_data_plus_sparse
from mwi_lab.algorithms.registry import build_algorithm_registry, execute_algorithm
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.synthetic.forward_2d import simulate_2d_dielectric_phantom

AREA = {"x_range": (-0.04, 0.04), "y_range": (-0.04, 0.04)}


@pytest.fixture(scope="module")
def one_way():
    ds, _, _ = simulate_2d_dielectric_phantom(n_antennas=8, snr_db=None)
    i, j = np.triu_indices(8, 1)
    S = np.zeros_like(ds.S)
    S[i, j] = ds.S[i, j]
    ds.S, ds.tx_rx_pairs = S, np.column_stack([i, j])
    return ds


@pytest.fixture(scope="module")
def reg():
    return build_algorithm_registry()


def test_unmeasured_pairs_are_left_out_of_the_fit(one_way):
    A, d = build_linear_system(one_way, ImagingDomain(**AREA, nx=9, ny=9))
    assert A.shape[0] == d.size == 28
    assert np.all(d != 0)


@pytest.mark.parametrize("aid", ["born_tikhonov", "tv_regularization", "fista", "csi"])
def test_target_is_found_from_one_way_data(reg, one_way, aid):
    dom = ImagingDomain(**AREA, nx=17, ny=17)
    params = {"freq_index": 1} if aid == "csi" else {"n_freqs": 3}
    img = execute_algorithm(reg, aid, one_way, dom, params).magnitude
    peak = dom.points[int(np.argmax(img)), :2]
    assert np.linalg.norm(peak - (0.015, -0.01)) <= 0.0125


@pytest.mark.parametrize("aid", ["born_tikhonov", "tv_regularization", "mr_gni"])
def test_default_grid_finishes(reg, one_way, aid):
    dom = ImagingDomain(**AREA)
    start = time.perf_counter()
    res = execute_algorithm(reg, aid, one_way, dom, {"n_iter": 2} if aid == "mr_gni" else {})
    assert time.perf_counter() - start < 90
    assert res.image_shape == (81, 81) and np.isfinite(res.normalized_image).all()
    assert any("interpolated" in w for w in res.warnings) == (aid == "mr_gni")


def test_small_solve_equals_the_dense_one():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((6, 30)) + 1j * rng.standard_normal((6, 30))
    b = rng.standard_normal(30) + 0j
    Dx, Dy = difference_operators(5, 6)
    R = Dx.T @ Dx + Dy.T @ Dy + 0.1 * sparse.eye(30)
    assert np.allclose(solve_data_plus_sparse(A, R, b), np.linalg.solve(A.conj().T @ A + R.toarray(), b))
