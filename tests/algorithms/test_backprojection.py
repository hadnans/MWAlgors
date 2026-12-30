"""The fast back-projection gives the picture of the plain double sum."""

import time

import numpy as np
import pytest

from mwi_lab.algorithms._core.backprojection import backproject, backproject_channels, path_delays
from mwi_lab.algorithms.registry import build_algorithm_registry, execute_algorithm
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.synthetic.hard_cases import HardCase, simulate

DOMAIN = ImagingDomain(x_range=(-0.06, 0.06), y_range=(-0.06, 0.06), nx=61, ny=61)


def direct_sum(ds, points):
    """The formula as written: one term per pixel, channel and frequency."""
    s = ds.get_channel_S()
    tx, rx = ds.get_tx_rx_positions()
    k = 2.0 * np.pi * ds.frequencies / ds.propagation_velocity
    out = np.zeros(len(points), dtype=complex)
    for m in range(len(s)):
        r = np.linalg.norm(points - tx[m], axis=1) + np.linalg.norm(points - rx[m], axis=1)
        out += np.exp(1j * r[:, None] * k[None, :]) @ s[m]
    return out


@pytest.mark.parametrize("n_freq", [3, 60, 61, 201])
def test_equals_the_direct_sum(n_freq):
    ds = simulate(HardCase(n_freq=n_freq), seed=1).target
    want = direct_sum(ds, DOMAIN.points)
    tx, rx = ds.get_tx_rx_positions()
    delays = path_delays(DOMAIN.points, tx, rx, ds.propagation_velocity)
    got = backproject(ds.get_channel_S(), ds.frequencies, delays)
    assert np.max(np.abs(got - want)) < 1e-3 * np.max(np.abs(want))
    each = backproject_channels(ds.get_channel_S(), ds.frequencies, delays)
    assert np.allclose(each.sum(axis=1), got, rtol=0, atol=1e-9 * np.max(np.abs(want)))


def test_uneven_frequencies_use_the_direct_sum():
    ds = simulate("clean", seed=1).target
    keep = np.r_[0:20, 25:61]
    ds.S, ds.frequencies, ds.reference_S = ds.S[:, :, keep], ds.frequencies[keep], None
    want = direct_sum(ds, DOMAIN.points)
    tx, rx = ds.get_tx_rx_positions()
    got = backproject(ds.get_channel_S(), ds.frequencies, path_delays(DOMAIN.points, tx, rx, ds.propagation_velocity))
    assert np.allclose(got, want, rtol=0, atol=1e-9 * np.max(np.abs(want)))


def test_wrong_shapes_are_refused():
    with pytest.raises(ValueError, match="frequencies"):
        backproject(np.ones((2, 5)), np.arange(4.0), np.ones((3, 2)))
    with pytest.raises(ValueError, match="channels"):
        backproject(np.ones((2, 5)), np.arange(5.0), np.ones((3, 4)))


def test_bpa_and_holography_show_the_direct_sum():
    registry = build_algorithm_registry()
    ds = simulate("clean", seed=2).target
    want = np.abs(direct_sum(ds, DOMAIN.points)).reshape(DOMAIN.grid_shape) ** 2
    for algorithm in ("bpa", "holography"):
        image = execute_algorithm(registry, algorithm, ds, DOMAIN).normalized_image
        assert np.max(np.abs(image - want / want.max())) < 5e-3, algorithm


def test_much_faster_than_the_direct_sum():
    ds = simulate("clean", seed=1).target
    tx, rx = ds.get_tx_rx_positions()

    def best(run):
        times = []
        for _ in range(3):
            t = time.perf_counter()
            run()
            times.append(time.perf_counter() - t)
        return min(times)

    fast = best(
        lambda: backproject(
            ds.get_channel_S(), ds.frequencies, path_delays(DOMAIN.points, tx, rx, ds.propagation_velocity)
        )
    )
    assert best(lambda: direct_sum(ds, DOMAIN.points)) > 3.0 * fast  # about 15 times on a quiet computer
