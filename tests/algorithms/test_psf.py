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
