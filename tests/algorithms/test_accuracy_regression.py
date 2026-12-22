"""Quantitative accuracy regression tests for fixed/upgraded algorithms and 3D volume viewing."""

from __future__ import annotations

import numpy as np

from mwi_lab.algorithms.registry import build_algorithm_registry, execute_algorithm, run_entry
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.gui.volume_viewer import build_volume_3d_figure
from mwi_lab.synthetic.forward_2d import simulate_2d_dielectric_phantom
from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers


def _peak_err_mm(img: np.ndarray, domain: ImagingDomain, target_xy: tuple[float, float]) -> float:
    iy, ix = np.unravel_index(np.argmax(np.abs(img)), img.shape)
    return float(np.hypot(domain.x[ix] - target_xy[0], domain.y[iy] - target_xy[1]) * 1e3)


def test_mom_inverse_solvers_localize_and_recover_contrast() -> None:
    reg = build_algorithm_registry()
    domain = ImagingDomain(x_range=(-0.06, 0.06), y_range=(-0.06, 0.06), nx=21, ny=21)
    tx, ty = 0.020, -0.015
    ds_mom, _chi_true, _ = simulate_2d_dielectric_phantom(
        domain=domain, n_antennas=16, radius_m=0.08,
        frequencies_hz=np.linspace(1e9, 3e9, 7),
        inclusion_center=(tx, ty), inclusion_radius_m=0.012,
        inclusion_chi=0.8 - 0.1j, snr_db=35.0,
    )

    for aid, params in [
        ("rytov", {}),
        ("tv_regularization", {}),
        ("csi", {"n_freqs_hop": 3, "n_iter": 15}),
        ("mr_gni", {"n_freqs_hop": 2, "n_iter": 6}),
        ("level_set", {"n_freqs_hop": 3, "n_iter": 12}),
    ]:
        res = execute_algorithm(reg, aid, ds_mom, domain, params=params)
        if aid == "level_set":
            mask = np.abs(res.magnitude) > 0.5 * np.max(np.abs(res.magnitude))
            iy, ix = np.nonzero(mask)
            err = float(np.hypot(np.mean(domain.x[ix]) - tx, np.mean(domain.y[iy]) - ty) * 1e3)
        else:
            err = _peak_err_mm(res.magnitude, domain, (tx, ty))
        assert err <= 15.0, f"{aid} localization error too high: {err:.1f} mm"
        if aid == "mr_gni":
            assert float(np.max(np.abs(res.magnitude))) >= 0.30, "mr_gni contrast collapsed"


def test_cs_freq_subsample_l1_supports_monostatic() -> None:
    reg = build_algorithm_registry()
    domain = ImagingDomain(x_range=(-0.06, 0.06), y_range=(-0.06, 0.06), nx=25, ny=25)
    tx, ty = 0.025, -0.020
    ds_mono = simulate_point_scatterers(
        targets=[PointScatterer(x=tx, y=ty, z=0.0, reflectivity=1.0)],
        n_antennas=24, radius_or_length_m=0.10, f_min_hz=1e9, f_max_hz=6e9, n_freq=61,
        measurement_mode="monostatic", snr_db=30.0,
    )
    res = execute_algorithm(reg, "cs_freq_subsample_l1", ds_mono, domain)
    assert _peak_err_mm(res.magnitude, domain, (tx, ty)) <= 10.0


def test_holography_near_field_planar_array() -> None:
    reg = build_algorithm_registry()
    tx, ty = 0.020, -0.015
    ds_planar = simulate_point_scatterers(
        targets=[PointScatterer(x=tx, y=ty, z=0.050, reflectivity=1.0)],
        aperture_type="planar", n_antennas=64, radius_or_length_m=0.16,
        f_min_hz=2e9, f_max_hz=6e9, n_freq=21, measurement_mode="monostatic", snr_db=30.0,
    )
    domain = ImagingDomain(x_range=(-0.06, 0.06), y_range=(-0.06, 0.06), z_range=(0.05, 0.05), nx=25, ny=25)
    res = execute_algorithm(reg, "holography", ds_planar, domain, params={"mode": "auto"})
    assert _peak_err_mm(res.magnitude, domain, (tx, ty)) <= 10.0


def test_sol_1port_calibration_exact_recovery() -> None:
    reg = build_algorithm_registry()
    freqs = np.linspace(1e9, 6e9, 41)
    e00 = 0.05 * np.exp(1j * 0.4)
    e11 = 0.08 * np.exp(-1j * 0.7)
    e10e01 = 0.92 * np.exp(-1j * 2 * np.pi * freqs * 0.2e-9)

    def apply_err(g):
        return e00 + (e10e01 * g) / (1.0 - e11 * g)

    gamma_true = 0.4 * np.exp(-1j * 2 * np.pi * freqs * 0.5e-9)
    ds = MWIDataset(
        name="sol_1port_test",
        frequencies=freqs,
        S=apply_err(gamma_true)[None, None, :],
        calibration_info={
            "measured_short": (freqs, apply_err(-1.0 + 0j)),
            "measured_open": (freqs, apply_err(1.0 + 0j)),
            "measured_load": (freqs, apply_err(0.0 + 0j)),
        },
    )
    ds_cal = run_entry(reg, "solt", ds)
    assert np.max(np.abs(ds_cal.S[0, 0, :] - gamma_true)) < 1e-10


def test_plotly_3d_volume_figure_builds_with_sphere() -> None:
    gx = np.linspace(-0.05, 0.05, 9)
    gy = np.linspace(-0.05, 0.05, 9)
    gz = np.linspace(-0.05, 0.05, 9)
    X, Y, Z = np.meshgrid(gx, gy, gz, indexing="xy")
    vol = np.exp(-((X - 0.01) ** 2 + Y ** 2 + (Z + 0.01) ** 2) / (2 * 0.015 ** 2))
    fig = build_volume_3d_figure(vol, gx, gy, gz, sphere_radius_m=0.045)
    assert len(fig.data) >= 4
