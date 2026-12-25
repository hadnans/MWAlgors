"""The hard-case simulator: repeatable, reciprocal, and right where the field is known."""

import numpy as np
import pytest
from scipy.special import jv, yv

from mwi_lab.core.dataset import validate_dataset_shapes
from mwi_lab.synthetic.hard_cases import CASES, HardCase, green, simulate, wavenumber


@pytest.mark.parametrize("name", CASES)
def test_case_is_repeatable_and_complete(name):
    a, b, other = simulate(name, seed=3), simulate(name, seed=3), simulate(name, seed=4)
    for one, two, three in zip(a, b, other):
        validate_dataset_shapes(one)
        assert np.array_equal(one.S, two.S)
        assert not np.allclose(one.S, three.S)
        assert np.isfinite(one.S).all()
    case = CASES[name]
    assert (a.target.reference_S is not None) == case.has_reference
    assert len(a.target.ground_truth["targets"]) == case.n_targets
    assert a.empty.ground_truth == a.repeat.ground_truth == {"targets": []}
    assert not np.allclose(a.empty.S, a.repeat.S)  # two empty scans never agree exactly


def test_both_directions_are_one_path():
    s = simulate(HardCase(paths="both", drift=1.0, changed_echoes=1.0), seed=1).target.S
    assert np.max(np.abs(s - s.transpose(1, 0, 2))) <= 1e-12 * np.max(np.abs(s))


def test_field_is_the_analytic_one():
    freqs = np.array([1e9, 3e9, 6e9])
    k = wavenumber(freqs, 10.0, 0.3)
    assert (k.imag < 0).all()  # a wave in a lossy medium decays
    r = np.array([0.01, 0.05, 0.15])
    z = np.outer(r, k)
    assert np.allclose(green(k, r), -0.25j * (jv(0, z) - 1j * yv(0, z)), rtol=1e-10)

    quiet = HardCase(noise=0.0, direct=0.0, static_echoes=0.0)
    scan = simulate(quiet, seed=0, targets=[(0.02, -0.01, 1.0), (-0.015, 0.02, 0.5)]).target
    p, k = scan.antenna_positions[:, :2], wavenumber(scan.frequencies, 10.0, 0.3)
    expected = sum(
        a * green(k, [np.hypot(*(p[2] - q))])[0] * green(k, [np.hypot(*(p[5] - q))])[0]
        for q, a in ((np.array([0.02, -0.01]), 1.0), (np.array([-0.015, 0.02]), 0.5))
    )
    assert np.allclose(scan.S[2, 5], expected, rtol=1e-10)


def test_levels_are_relative_to_the_target():
    def rms(x):
        return np.sqrt(np.mean(np.abs(x) ** 2))

    target = [(0.0, 0.02, 1.0)]
    quiet = simulate(HardCase(noise=0.0), seed=5, targets=target).target
    unit = rms((quiet.S - quiet.reference_S)[tuple(quiet.tx_rx_pairs.T)])
    for field in ("drift", "changed_echoes", "late_common"):
        scan = simulate(HardCase(noise=0.0, **{field: 3.0}), seed=5, targets=target)
        d = (scan.target.S - scan.target.reference_S - (quiet.S - quiet.reference_S))[tuple(quiet.tx_rx_pairs.T)]
        assert rms(d) == pytest.approx(3.0 * unit, rel=1e-6), field


def test_wrong_values_are_wrong_only_in_what_is_stated():
    scan = simulate("all_hard", seed=2).target
    case = CASES["all_hard"]
    assert scan.permittivity_bg == pytest.approx(case.eps_r * case.assumed_eps_ratio)
    off = np.linalg.norm(scan.antenna_positions[:, :2], axis=1) - case.radius_m
    assert 0.0 < np.max(np.abs(off)) < 0.005
