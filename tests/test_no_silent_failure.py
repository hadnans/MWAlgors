"""No wrong, blank or mislabelled result without a word."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from mwi_lab.algorithms._core.operators import MAX_UNEXPLAINED
from mwi_lab.algorithms._core.results import finalize_chi_result, make_result
from mwi_lab.algorithms.registry import build_algorithm_registry, execute_algorithm
from mwi_lab.experiments.benchmark import CONTEXT, bench_domain
from mwi_lab.experiments.manager import ExperimentManager
from mwi_lab.optimization.sweeps import run_parameter_sweep
from mwi_lab.pipelines.quick import choose_algorithm, prepare, quick_image
from mwi_lab.synthetic.hard_cases import HardCase, simulate

REG = build_algorithm_registry()


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _run(algorithm, scan):
    ds, _ = prepare(scan, REG[algorithm].manifest)
    return ExperimentManager(REG).run_and_record(ds, bench_domain(), algorithm, context=dict(CONTEXT))


@pytest.mark.parametrize("algorithm", ["dmas", "f_dmas", "ds_dmas_cf", "micf_dmas"])
def test_dmas_finds_the_target_at_every_signal_phase(algorithm):
    for phase in range(0, 360, 30):
        scan = simulate("clean", 5).target
        turn = np.exp(1j * np.deg2rad(phase))
        scan.S, scan.reference_S = scan.S * turn, scan.reference_S * turn
        assert _run(algorithm, scan).metrics["localization_error_m"] <= 0.002, phase


def _painted(where):
    """DAS with a painted picture instead of its own."""
    def paint(ds, domain, **_):
        img = np.zeros(domain.grid_shape)
        for (row, col), value in where.items():
            img[row, col] = value
        return make_result("das", "DAS", domain, ds, img.ravel(), {})
    return {"das": dataclasses.replace(REG["das"], runner=paint)}


@pytest.mark.parametrize("where, failed, word", [
    ({}, True, "blank"), ({(20, 2): 1.0}, True, "only at its edge"),
    ({(20, 2): 1.0, (20, 20): 0.8}, False, "touches the edge"), ({(20, 20): 1.0}, False, None),
])
def test_a_picture_that_shows_nothing_says_so(where, failed, word):
    ds, _ = prepare(simulate("clean", 5).target, REG["das"].manifest)
    result = execute_algorithm(_painted(where), "das", ds, bench_domain())
    assert bool(result.metadata.get("failed_reason")) is failed
    assert any(word in w for w in result.warnings) if word else not result.warnings


def test_level_set_no_longer_shrinks_to_nothing():
    record = _run("level_set", simulate("clean", 1001).target)  # was blank
    assert record.metrics["localization_error_m"] <= 0.010
    assert record.result.metadata["unexplained"] < MAX_UNEXPLAINED


def test_mr_gni_warns_when_it_does_not_fit_the_scan():
    record = _run("mr_gni", simulate("drifted", 1000).target)  # 55 mm off without a word
    assert record.result.metadata["failed_reason"] in record.result.warnings


@pytest.mark.parametrize("strategy", ["grid", "random", "bayesian_gp"])
def test_sweep_survives_bad_settings_and_words(strategy):
    ds, _ = prepare(simulate("clean", 5).target, REG["das"].manifest)
    df, best = run_parameter_sweep(ds, bench_domain(), REG, "das", {"weighting": ["uniform", "nonsense", "hann_apodized"]}, strategy=strategy)
    assert len(df) == 3 and df["error"].notna().sum() == 1 and best["weighting"] in ("uniform", "hann_apodized")
    df, best = run_parameter_sweep(ds, bench_domain(), REG, "das", {"weighting": ["nonsense"]}, strategy=strategy)
    assert best == {} and df["error"].notna().all()


def test_hann_weighting_keeps_all_of_three_paths():
    ds, _ = prepare(simulate("three_paths", 5).target, REG["das"].manifest)
    plain, hann = (execute_algorithm(REG, "das", ds, bench_domain(), {"weighting": w}) for w in ("uniform", "hann_apodized"))
    assert np.allclose(plain.intensity, hann.intensity) and "at least 8 paths" in hann.warnings[0]


def test_conductivity_is_in_siemens_per_metre():
    ds, domain = simulate("clean", 5).target, bench_domain()
    chi = np.full(domain.nx * domain.ny, -0.1j)
    result = finalize_chi_result("x", "x", chi, ds, domain, {"freq_index": 0})
    expected = 2 * np.pi * ds.frequencies[0] * 8.8542e-12 * 0.1 * ds.permittivity_bg
    assert np.allclose(result.conductivity_map, expected, rtol=1e-3)


def test_validation_page_shows_the_pair_that_was_asked_for(qapp):
    from mwi_lab.gui.panels.validation_panel import ValidationPanel

    panel, ds, seen = ValidationPanel(), simulate("clean", 5).target, []
    panel.plot_diag.plot_curve = lambda x, y, name, **_: seen.append((y, name))
    panel._plot_channel(ds, pair=(2, 5), spectrum=True)
    assert np.allclose(seen[0][0], np.abs(ds.S[2, 5])) and "antenna 3 to 6" in seen[0][1]


def test_quick_image_chooses_by_the_number_of_paths():
    few, many = simulate("three_paths", 5).target, simulate("clean", 5).target
    assert choose_algorithm(few) == "robust_image" and choose_algorithm(many) == "bpa"
    timed, _ = prepare(many.copy(), REG["das"].manifest)
    timed.S = None
    assert choose_algorithm(timed) == "das"
    _, record, notes = quick_image(few, REG, ExperimentManager(REG), bench_domain(), dict(CONTEXT))
    assert record.algorithm_id == "robust_image" and "3 antenna paths" in notes[-1]


def test_robust_image_beats_das_with_few_paths_and_drift():
    case, hits = HardCase(paths="7", drift=2.0, changed_echoes=0.5), {"das": 0, "robust_image": 0}
    for seed in range(20):
        for name in hits:
            hits[name] += _run(name, simulate(case, seed).target).metrics.get("localization_error_m", 1.0) <= 0.010
    assert hits["robust_image"] > hits["das"]
