"""Phase 1.5 physics checks: analytical dielectric cylinder series and mismatched-grid inverse tests."""

from __future__ import annotations

import numpy as np
from scipy.special import hankel2, h2vp, jv, jvp

from mwi_lab import C0
from mwi_lab.algorithms.registry import build_algorithm_registry
from mwi_lab.experiments.manager import ExperimentManager
from mwi_lab.geometry.arrays import make_circular_array
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.synthetic.forward_2d import Forward2DTMOperator, simulate_2d_dielectric_phantom


def _exact_dielectric_cylinder_scat(
    sensor_xy: np.ndarray,
    freq_hz: float,
    radius_m: float,
    eps_r: complex,
    n_modes: int = 18,
) -> np.ndarray:
    """Exact 2D TM scattered field matrix [M_rx, M_tx] from a centered dielectric cylinder.

    Incident field matches Forward2DTMOperator: E_inc = (-j/4) H0^(2)(k0 |r - r_s|) under exp(+jwt).
    """
    k0 = 2.0 * np.pi * freq_hz / C0
    k1 = k0 * np.sqrt(complex(eps_r))
    rho = np.linalg.norm(sensor_xy, axis=1)  # [M]
    phi = np.arctan2(sensor_xy[:, 1], sensor_xy[:, 0])  # [M]

    # Mode coefficients a_n for TMz dielectric cylinder illuminated by plane wave / line source
    # Using addition theorem: H0^(2)(k0 |r - r_s|) = sum_n Hn^(2)(k0 rho_s) Jn(k0 rho) e^{jn(phi - phi_s)}
    # Scattered field: E_s = (-j/4) sum_n c_n Hn^(2)(k0 rho_s) Hn^(2)(k0 rho_r) e^{jn(phi_r - phi_s)}
    orders = np.arange(-n_modes, n_modes + 1)
    c_n = np.empty(orders.size, dtype=np.complex128)
    for idx, n in enumerate(orders):
        j0_a = jv(n, k0 * radius_m)
        j0p_a = jvp(n, k0 * radius_m)
        j1_a = jv(n, k1 * radius_m)
        j1p_a = jvp(n, k1 * radius_m)
        h0_a = hankel2(n, k0 * radius_m)
        h0p_a = h2vp(n, k0 * radius_m)
        num = -(k0 * j0p_a * j1_a - k1 * j0_a * j1p_a)
        den = k0 * h0p_a * j1_a - k1 * h0_a * j1p_a
        c_n[idx] = num / den

    # Evaluate [M_rx, M_tx]
    dphi = phi[:, None] - phi[None, :]
    F = np.zeros((sensor_xy.shape[0], sensor_xy.shape[0]), dtype=np.complex128)
    for idx, n in enumerate(orders):
        h_n = hankel2(n, k0 * rho)
        F += c_n[idx] * (h_n[:, None] * h_n[None, :]) * np.exp(1j * n * dphi)
    return (-1j / 4.0) * F


def test_mom_matches_exact_dielectric_cylinder_series():
    """Forward2DTMOperator must agree with the exact Bessel series within 4 % at 41x41 across 30 mm."""
    freq = 3.0e9
    radius = 0.012
    eps_r = 1.6 - 0.1j
    chi_val = eps_r - 1.0

    domain = ImagingDomain(x_range=(-0.015, 0.015), y_range=(-0.015, 0.015), nx=41, ny=41, phantom_radius_m=0.015)
    sensors = make_circular_array(n_antennas=16, radius_m=0.08)
    op = Forward2DTMOperator(domain=domain, sensor_positions=sensors, frequency_hz=freq, permittivity_bg=1.0)

    r_cells = np.linalg.norm(domain.points[:, :2], axis=1)
    chi = np.where(r_cells <= radius, chi_val, 0.0 + 0.0j)
    _, F_mom = op.forward_exact(chi)
    F_exact = _exact_dielectric_cylinder_scat(sensors[:, :2], freq_hz=freq, radius_m=radius, eps_r=eps_r)

    rel_err = float(np.linalg.norm(F_mom - F_exact) / np.linalg.norm(F_exact))
    assert rel_err < 0.04, f"MoM vs exact cylinder relative error {rel_err:.4f} >= 0.04"


def test_mr_gni_recovers_contrast_without_inverse_crime():
    """MR-GNI recovers inclusion from data simulated on a finer, different grid than the solver uses."""
    data_domain = ImagingDomain(x_range=(-0.04, 0.04), y_range=(-0.04, 0.04), nx=25, ny=25, phantom_radius_m=0.038)
    solver_domain = ImagingDomain(x_range=(-0.04, 0.04), y_range=(-0.04, 0.04), nx=15, ny=15, phantom_radius_m=0.038)

    ds, _, _ = simulate_2d_dielectric_phantom(
        domain=data_domain,
        n_antennas=16,
        radius_m=0.08,
        frequencies_hz=np.array([2.5e9, 3.5e9]),
        inclusion_center=(0.012, -0.010),
        inclusion_radius_m=0.010,
        inclusion_chi=0.5 - 0.05j,
        snr_db=40.0,
    )
    reg = build_algorithm_registry()
    mgr = ExperimentManager(reg)
    rec = mgr.run_and_record(ds, solver_domain, "mr_gni", context={"has_forward_model": True})
    assert rec.result.permittivity_map is not None
    assert rec.metrics["localization_error_m"] <= 0.012
