"""Phase 3 Gate 3 Tests: Iterative/Fourier Radar, Inverse Scattering & Parameter Optimization."""

from __future__ import annotations

import numpy as np
import pytest

from mwi_lab.algorithms.registry import build_algorithm_registry
from mwi_lab.core.compatibility import check_algorithm_compatibility
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.experiments.manager import ExperimentManager
from mwi_lab.geometry.arrays import make_planar_array
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.optimization.sweeps import run_parameter_sweep
from mwi_lab.preprocessing.time_conversion import sparam_to_time
from mwi_lab.synthetic.forward_2d import simulate_2d_dielectric_phantom
from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers


def test_phase3_compatibility_gating():
    reg = build_algorithm_registry()
    ds_circ = simulate_point_scatterers([PointScatterer(0.01, 0.01)], n_antennas=16, measurement_mode="multistatic")

    # CSI / MR-GNI / Level Set MUST be blocked when has_forward_model=False
    for aid in ("csi", "mr_gni", "level_set", "born_tikhonov", "tsvd"):
        c = check_algorithm_compatibility(reg[aid].manifest, ds_circ, context={"has_forward_model": False})
        assert not c.can_run, f"{aid} should be gated when forward model is absent"
        c_ok = check_algorithm_compatibility(reg[aid].manifest, ds_circ, context={"has_forward_model": True})
        assert c_ok.can_run

    # RMA MUST be blocked on circular array, allowed on uniform planar grid
    assert not check_algorithm_compatibility(reg["rma"].manifest, ds_circ).can_run
    planar_pos = make_planar_array(8, 8, 0.14, 0.14, z_m=-0.08)
    ds_planar = simulate_point_scatterers(
        [PointScatterer(0.01, -0.01, 0.0)],
        antenna_positions=planar_pos,
        measurement_mode="monostatic",
    )
    assert check_algorithm_compatibility(reg["rma"].manifest, ds_planar).can_run


@pytest.mark.parametrize("algo_id", ["itdas", "itdmas", "huygens", "clean"])
def test_phase3_radar_and_huygens_localization(algo_id: str):
    true_x, true_y = 0.015, -0.015
    ds = simulate_point_scatterers(
        [PointScatterer(true_x, true_y)],
        n_antennas=36,
        radius_or_length_m=0.10,
        f_min_hz=2.0e9,
        f_max_hz=6.0e9,
        n_freq=81,
        snr_db=35.0,
    )
    reg = build_algorithm_registry()
    if reg[algo_id].manifest.requires_domain == "time":
        ds = sparam_to_time(ds, mode="bandpass", pad_factor=8, keep_complex=True)
    domain = ImagingDomain(x_range=(-0.05, 0.05), y_range=(-0.05, 0.05), nx=51, ny=51, phantom_radius_m=0.048)
    mgr = ExperimentManager(reg)
    rec = mgr.run_and_record(ds, domain, algo_id)
    assert rec.metrics["localization_error_m"] <= 0.008


def test_rma_planar_and_holography():
    reg = build_algorithm_registry()
    planar_pos = make_planar_array(11, 11, 0.20, 0.20, z_m=-0.10)
    ds_planar = simulate_point_scatterers(
        [PointScatterer(0.02, -0.02, 0.0)],
        antenna_positions=planar_pos,
        f_min_hz=3.0e9,
        f_max_hz=7.0e9,
        n_freq=51,
        measurement_mode="monostatic",
    )
    domain = ImagingDomain(x_range=(-0.08, 0.08), y_range=(-0.08, 0.08), z_range=(0.0, 0.0), nx=49, ny=49, phantom_radius_m=0.075)
    mgr = ExperimentManager(reg)
    rec_rma = mgr.run_and_record(ds_planar, domain, "rma")
    assert rec_rma.metrics["localization_error_m"] <= 0.012

    rec_holo = mgr.run_and_record(ds_planar, domain, "holography")
    assert "surface_error_m" in rec_holo.result.metadata


@pytest.mark.parametrize(
    "algo_id",
    [
        "adjoint",
        "tsvd",
        "born_tikhonov",
        "rytov",
        "ista",
        "fista",
        "omp",
        "tv_regularization",
        "wiener_deconvolution",
        "csi",
        "mr_gni",
        "level_set",
    ],
)
def test_phase3_inverse_scattering_2d_mom_recovery(algo_id: str):
    """Verify all inverse scattering & regularized solvers localize & reconstruct the 2D MoM inclusion."""
    domain = ImagingDomain(x_range=(-0.04, 0.04), y_range=(-0.04, 0.04), nx=15, ny=15, phantom_radius_m=0.038)
    ds, chi_true, _ = simulate_2d_dielectric_phantom(
        domain=domain,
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
    rec = mgr.run_and_record(ds, domain, algo_id, context={"has_forward_model": True})
    assert rec.result.permittivity_map is not None
    assert rec.metrics["localization_error_m"] <= 0.012
    if algo_id in ("csi", "mr_gni", "born_tikhonov", "tv_regularization"):
        # Quantitative permittivity map must positively correlate with ground truth
        assert rec.metrics["CORR_er"] > 0.35


def test_parameter_optimization_sweeps():
    reg = build_algorithm_registry()
    ds = simulate_point_scatterers([PointScatterer(0.015, 0.015)], n_antennas=24, f_min_hz=2e9, f_max_hz=6e9, n_freq=61)
    ds = sparam_to_time(ds, mode="bandpass", pad_factor=8, keep_complex=True)
    domain = ImagingDomain(x_range=(-0.05, 0.05), y_range=(-0.05, 0.05), nx=41, ny=41, phantom_radius_m=0.045)

    df_grid, best_g = run_parameter_sweep(
        ds, domain, reg, "mvdr", {"diagonal_loading": [0.01, 0.05, 0.2]}, strategy="grid"
    )
    assert len(df_grid) == 3 and "objective_value" in best_g

    df_gp, best_gp = run_parameter_sweep(
        ds,
        domain,
        reg,
        "mvdr",
        {"diagonal_loading": [0.005, 0.01, 0.05, 0.1, 0.3]},
        strategy="bayesian_gp",
        n_trials=4,
    )
    assert len(df_gp) == 4 and best_gp is not None
