"""PSF tab harness: measured PSF agrees with the RF/time theory (Qwen §0.6)."""

from __future__ import annotations

import numpy as np
import pytest

from mwi_lab.algorithms._core.psf import compute_psf
from mwi_lab.algorithms.registry import build_algorithm_registry
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers


@pytest.fixture(scope="module")
def setup():
    reg = build_algorithm_registry()
    tmpl = simulate_point_scatterers(
        [PointScatterer(0.0, 0.0)], aperture_type="linear", n_antennas=32, radius_or_length_m=0.2, n_freq=101
    )
    dom = ImagingDomain(x_range=(-0.08, 0.08), y_range=(-0.08, 0.08), nx=81, ny=81)
    return reg, tmpl, dom


@pytest.mark.parametrize("window", ["none", "hann"])
def test_das_axial_fwhm_matches_bandwidth_theory(setup, window):
    reg, tmpl, dom = setup
    r = compute_psf(reg, "das", dom, tmpl, (0.0, 0.0), window=window)
    ratio = r.measured["axial_fwhm_m"] / r.theory["axial_fwhm_m"]
    assert 0.75 <= ratio <= 1.25, f"axial FWHM ratio {ratio:.2f}"
    assert r.measured["peak_error_m"] < 0.005
    assert r.pulse_env.size and r.measured["pulse_width_s"] > 0


def test_window_trades_mainlobe_for_sidelobes(setup):
    reg, tmpl, dom = setup
    rect = compute_psf(reg, "das", dom, tmpl, (0.0, 0.0), window="none")
    hann = compute_psf(reg, "das", dom, tmpl, (0.0, 0.0), window="hann")
    assert hann.measured["axial_fwhm_m"] > rect.measured["axial_fwhm_m"]
    assert hann.measured["psl_axial_db"] < rect.measured["psl_axial_db"] - 10.0


def test_tikhonov_resolution_kernel_widens_with_lambda(setup):
    reg, _, _ = setup
    dom = ImagingDomain(x_range=(-0.04, 0.04), y_range=(-0.04, 0.04), nx=13, ny=13)
    small = compute_psf(reg, "born_tikhonov", dom, None, (0.0, 0.0), params={"reg_lambda": 1e-4})
    large = compute_psf(reg, "born_tikhonov", dom, None, (0.0, 0.0), params={"reg_lambda": 1.0})
    assert small.psf_kind == "resolution_kernel"
    assert np.all(np.diff(small.filter_factors["filter_factors"]) <= 1e-12)  # sigma sorted desc -> F desc
    assert np.sum(large.filter_factors["filter_factors"]) < np.sum(small.filter_factors["filter_factors"])
    assert large.measured["axial_fwhm_m"] >= small.measured["axial_fwhm_m"]


def test_psf_refuses_algorithms_without_psf(setup):
    reg, tmpl, dom = setup
    with pytest.raises(ValueError, match="no meaningful PSF"):
        compute_psf(reg, "csi", dom, tmpl, (0.0, 0.0))


# ---------------------------------------------------------------- widths from the real antenna positions
def _ring(mode="monostatic", n=16):
    return simulate_point_scatterers([PointScatterer(0.0, 0.0)], n_antennas=n, n_freq=51, measurement_mode=mode)


@pytest.mark.parametrize("mode,theory", [("monostatic", 0.179), ("multistatic", 0.25)])
def test_ring_width_follows_the_wavelength_and_not_the_straight_array_formula(setup, mode, theory):
    reg = setup[0]
    r = compute_psf(reg, "das", ImagingDomain(nx=41, ny=41), _ring(mode, 12), (0.0, 0.0), window="none")
    lam = r.theory["lambda_c_m"]
    assert r.theory["axial_fwhm_m"] / lam == pytest.approx(theory, rel=0.08)
    for q in ("axial_fwhm_m", "cross_fwhm_m"):
        assert r.measured[q] == pytest.approx(r.theory[q], rel=0.08)  # measured on the fine image, not in 4 mm pixels


def test_expected_width_of_a_straight_array_is_the_textbook_one(setup):
    _, tmpl, _ = setup
    from mwi_lab.algorithms._core.psf import ideal_width

    along, across = ideal_width(tmpl, (0.0, 0.0), "none", np.array([[0.0, 1.0], [1.0, 0.0]]))
    v, bw = tmpl.propagation_velocity, np.ptp(tmpl.frequencies)
    assert along == pytest.approx(0.886 * v / (2 * bw), rel=0.12)
    assert across < 0.5 * v / np.mean(tmpl.frequencies)


def test_two_targets_separate_only_beyond_the_spot_width(setup):
    from mwi_lab.algorithms._core.psf import separate_two_targets

    reg = setup[0]
    out = separate_two_targets(reg, "das", _ring(), (0.0, 0.0), "cross")
    spot = compute_psf(reg, "das", ImagingDomain(nx=41, ny=41), _ring(), (0.0, 0.0)).measured["cross_fwhm_m"]
    assert out.dip_db[0] < 1.0 and out.dip_db[-1] > 10.0
    assert spot < out.smallest_m < 2.5 * spot
    with pytest.raises(ValueError, match="two-target"):
        separate_two_targets(reg, "born_tikhonov", None)


def test_resolution_map_is_best_inside_the_ring():
    from mwi_lab.algorithms._core.psf import resolution_map

    x, y, w = resolution_map(_ring(), ImagingDomain(), n=5)
    assert w.shape == (5, 5) and w[2, 2] == np.min(w) and w[0, 0] > 1.5 * w[2, 2]
