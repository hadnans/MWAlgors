"""Measurement setup (layers, DAK import, medium check) and the bandwidth bar."""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from mwi_lab import C0
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.physics.measurement_setup import correct_cover_layers, estimate_medium
from mwi_lab.physics.tissue import ConstantModel, Layer, TabulatedModel, load_dielectric_csv
from mwi_lab.preprocessing.propagation import background_model_of, compensate_dispersion, set_propagation_medium_from_tissue

F = np.linspace(2e9, 6e9, 201)
GEL = ConstantModel("gel_test", 16.0, 0.0)
GLASS = ConstantModel("glass_test", 4.0, 0.0)


def _array(direct: bool, glass_m: float = 0.0) -> MWIDataset:
    """8 antennas on a circle in gel; direct signals or one scatterer, each path crossing glass twice."""
    a = np.arange(8) * np.pi / 4
    pos = np.c_[0.07 * np.cos(a), 0.07 * np.sin(a), 0 * a]
    pairs = np.array([(i, j) for i in range(8) for j in range(8) if i != j])
    S = np.zeros((8, 8, F.size), complex)
    t = np.array([0.02, 0.01, 0.0])
    for i, j in pairs:
        L = np.linalg.norm(pos[i] - pos[j]) if direct else np.linalg.norm(pos[i] - t) + np.linalg.norm(pos[j] - t)
        delay = ((L - 2 * glass_m) * 4 + 2 * glass_m * 2) / C0
        S[i, j] = np.exp(-2j * np.pi * F * delay)
    ds = MWIDataset(name="setup", S=S, frequencies=F, antenna_positions=pos, tx_rx_pairs=pairs, measurement_mode="multistatic")
    ds.ground_truth = {"targets": [{"x": 0.02, "y": 0.01}]}
    return ds


def test_layer_correction_restores_gel_only_data():
    ds = set_propagation_medium_from_tissue(_array(False, 0.005), GEL)
    out = correct_cover_layers(ds, [Layer(GLASS, 0.005)])
    np.testing.assert_allclose(out.S, _array(False).S, atol=1e-9)
    with pytest.raises(ValueError, match="already"):
        correct_cover_layers(out, [Layer(GLASS, 0.005)])


@pytest.mark.parametrize("glass", [0.0, 0.005])
def test_medium_estimate_ignores_glass(glass):
    est = estimate_medium(_array(True, glass))
    assert est["reliable"] and est["eps_eff"] == pytest.approx(16.0, rel=0.03)


@pytest.mark.parametrize("text", [
    "DAK export\nProbe: DAK-3.5\nFrequency (MHz)\te'\te''\tsigma (S/m)\n2000\t40\t10\t1.1\n4000\t38\t12\t2.7\n",
    "f [GHz];\u03b5';\u03b5''\n2,0;40,0;10,0\n4,0;38,0;12,0\n",
    "Frequency (MHz) e' e''\n2000 40 10\n4000 38 12\n",
    "Frequency (Hz),eps',tan delta\n2e9,40,0.25\n4e9,38,0.315789\n",
    "2000 40 10\n4000 38 12\n",
])
def test_dak_formats(tmp_path, text):
    p = tmp_path / "gel.txt"
    p.write_text(text, encoding="utf-8")
    m = load_dielectric_csv(p, register=False)
    np.testing.assert_allclose(m.f_hz, [2e9, 4e9])
    np.testing.assert_allclose(m.eps_real, [40, 38])
    np.testing.assert_allclose(m.eps_imag, [10, 12], rtol=1e-4)


def test_measured_medium_band_and_persistence():
    short = TabulatedModel("dak_not_registered", np.array([2e9, 5e9]), np.array([40.0, 38.0]), np.array([10.0, 12.0]))
    ds = set_propagation_medium_from_tissue(_array(False), short)
    assert background_model_of(ds).name == "dak_not_registered"  # survives without the session library
    with pytest.raises(ValueError, match="Narrow the bandwidth"):
        compensate_dispersion(ds, medium=short)


def test_gui_setup_and_bandwidth():
    from PySide6.QtWidgets import QApplication

    from mwi_lab.gui.app import MWILabMainWindow

    app = QApplication.instance() or QApplication([])
    win = MWILabMainWindow()
    errors: list[str] = []
    win._show_error = lambda *a, **k: errors.append(str(a))
    runs = []
    win._run_async = lambda task, done, *a, **k: (runs.append(1), done(task()), "t")[2]
    win.state.set_dataset(_array(False, 0.005))
    card = win.tissue_panel.setup
    assert card.sp_count.value() == 1
    card.medium.eps.setValue(16.0)
    card.medium.sigma.setValue(0.0)
    row, mm = card.rows[0]
    row.cb.setCurrentIndex(0)  # custom
    row.eps.setValue(4.0)
    row.sigma.setValue(0.0)
    mm.setValue(5.0)
    card.sp_count.setValue(3)
    assert len(card.layers()) == 3
    card.sp_count.setValue(1)
    card.check()
    assert "reflect" in card.lbl.text()
    card.apply()
    assert not errors and card.lbl.text().startswith("Applied")
    np.testing.assert_allclose(win.dataset.S, _array(False).S, atol=1e-6)

    panel = win.algorithms_panel
    panel.cb_algo.setCurrentIndex(panel.cb_algo.findData("das"))
    win._on_run_algorithm()
    assert not errors and win.last_result is not None
    full = win.last_result.normalized_image.copy()
    panel.bandwidth.set_band(3e9, 4e9)
    panel.bandwidth.band_changed.emit()
    assert not errors and len(runs) == 2
    assert win.last_result.metadata["dataset_hash"] == win.state.dataset_hash()
    assert win.dataset.frequencies.size == F.size  # data untouched
    assert (win.last_result.normalized_image > 0.5).sum() > (full > 0.5).sum()  # less bandwidth, wider spot
    panel.bandwidth.reset()
    np.testing.assert_allclose(win.last_result.normalized_image, full)
    win.close()
    app.processEvents()


def _touch(folder, names):
    for n in names:
        (folder / f"{n}.s2p").write_text("# HZ S RI R 50\n")


def test_folder_with_several_scans_is_split_by_name(tmp_path):
    from mwi_lab.io.scan_folder import split_scan_folder

    pairs = ("T1_R2", "T1_R3", "T1_R4")
    _touch(tmp_path, [f"{s}_{p}" for s in ("EmptyBeakerA", "Phantom_Beaker", "Phantom_Metal") for p in pairs])
    _touch(tmp_path, ["EmptyBeakerA_T1_R3_v2", "AntennaLinearReflection1", "AntennaLinearReflection2"])
    s = split_scan_folder(tmp_path)
    assert set(s["groups"]) == {"EmptyBeakerA", "EmptyBeakerA v2", "Phantom_Beaker", "Phantom_Metal", "AntennaLinearReflection"}
    assert s["group"] == "Phantom_Metal" and s["empty_group"] == "Phantom_Beaker" and len(s["target"]) == 3


def test_one_scan_in_a_folder_is_not_split(tmp_path):
    from mwi_lab.io.scan_folder import split_scan_folder

    _touch(tmp_path, ["a_T1_R2", "b_T1_R3", "a_T2_R3"])
    s = split_scan_folder(tmp_path)
    assert list(s["groups"]) == ["."] and len(s["target"]) == 3


def test_scan_check():
    from mwi_lab.core.scan_check import check_scan, common_arrival

    ds = _array(False)
    assert common_arrival(ds) is None
    levels = dict((text.split()[0], lv) for lv, text in check_scan(ds))
    assert levels["28"] == "ok" and levels["No"] == "warn"
    late = ds.copy()
    late.S = ds.S + np.exp(-2j * np.pi * F * 6e-9)
    assert common_arrival(late) == pytest.approx(6e-9, abs=0.05e-9)
    few = ds.copy()
    few.tx_rx_pairs = ds.tx_rx_pairs[:3]
    few.reference_S = ds.S * 0.5
    text = " ".join(t for _, t in check_scan(few))
    assert "Only 3 signal paths" in text and "100 %" in text


# ---- automatic dispersion correction ----
def _lossy_scan(target=(0.015, 0.01)):
    """Point target in strongly dispersive gel, simulated with the full eps*(f)."""
    from mwi_lab.physics.tissue import ColeColeModel, ColeColeTerm, complex_wavenumber

    gel = ColeColeModel("gel_dispersive", 5.0, (ColeColeTerm(35.0, 40e-12, 0.0),), sigma_i=0.1)
    a = np.arange(16) * np.pi / 8
    pos = np.c_[0.07 * np.cos(a), 0.07 * np.sin(a), 0 * a]
    k = complex_wavenumber(F, gel.complex_permittivity(F))
    r = np.linalg.norm(pos - np.array([*target, 0.0]), axis=1)
    pairs = np.array([(i, j) for i in range(16) for j in range(16) if i != j])
    S = np.zeros((16, 16, F.size), complex)
    for i, j in pairs:
        S[i, j] = np.exp(-1j * k * (r[i] + r[j]))
    ds = MWIDataset(name="disp", S=S, frequencies=F, antenna_positions=pos, tx_rx_pairs=pairs, measurement_mode="multistatic")
    return set_propagation_medium_from_tissue(ds, gel)


def _error_mm(rec, dom, target):
    im = np.squeeze(rec.result.normalized_image).ravel()
    return float(np.linalg.norm(dom.points[int(np.argmax(im))][:2] - np.array(target)) * 1e3)


def test_dispersion_correction_places_an_off_centre_target():
    from mwi_lab.algorithms.registry import build_algorithm_registry
    from mwi_lab.experiments.manager import ExperimentManager
    from mwi_lab.geometry.grid import ImagingDomain
    from mwi_lab.preprocessing.propagation import dispersion_input
    from mwi_lab.preprocessing.time_conversion import sparam_to_time

    target = (0.03, -0.015)
    ds = _lossy_scan(target)
    dom = ImagingDomain(x_range=(-0.045, 0.045), y_range=(-0.045, 0.045), nx=46, ny=46)
    mgr = ExperimentManager(build_algorithm_registry())
    timed = sparam_to_time(ds, mode="bandpass", pad_factor=4, window="hann")
    for aid, data in (("das", timed), ("dmas", timed), ("bpa", ds)):
        mgr.prepare = None
        before = _error_mm(mgr.run_and_record(data, dom, aid), dom, target)
        mgr.prepare = lambda d, i: dispersion_input(d, i, 40.0)
        rec = mgr.run_and_record(data, dom, aid)
        assert before > 3.0 and _error_mm(rec, dom, target) < 1.5  # 2 mm pixels
        assert "Dispersion corrected" in " ".join(rec.result.warnings)
    rec = mgr.run_and_record(ds, dom, "bpa_dispersive")
    assert "dispersion" not in rec.result.metadata  # it uses the curve itself
    once = dispersion_input(ds, "bpa", 40.0)
    assert dispersion_input(once, "bpa", 40.0) is once
    gated = timed.copy()
    gated.processing_history.append("apply_time_gate")
    with pytest.raises(ValueError, match="Undo those time steps"):
        dispersion_input(gated, "das", 40.0)


def test_dispersion_switch_in_the_window():
    from PySide6.QtWidgets import QApplication

    from mwi_lab.gui.app import MWILabMainWindow

    app = QApplication.instance() or QApplication([])
    win = MWILabMainWindow()
    errors: list[str] = []
    win._show_error = lambda *a, **k: errors.append(str(a))
    win._run_async = lambda task, done, *a, **k: (done(task()), "t")[1]
    bar, panel = win.algorithms_panel.bandwidth, win.algorithms_panel
    win.state.set_dataset(_array(False))
    assert not bar.chk_dispersion.isEnabled() and "medium" in bar.chk_dispersion.toolTip()
    win.state.set_dataset(_lossy_scan())
    assert bar.chk_dispersion.isEnabled()
    panel.cb_algo.setCurrentIndex(panel.cb_algo.findData("das"))
    win._on_run_algorithm()
    plain, history = win.last_result.normalized_image.copy(), list(win.dataset.processing_history)
    bar.chk_dispersion.setChecked(True)  # updates the image at once
    corrected = win.last_result.normalized_image.copy()
    assert not errors and not np.allclose(plain, corrected)
    assert win.dataset.processing_history == history
    assert win.last_result.metadata["dataset_hash"] == win.state.dataset_hash()
    bar.set_band(3e9, 5e9)
    bar.band_changed.emit()
    assert not errors and "dispersion" in win.last_result.metadata and win.last_result.metadata["band_hz"]
    bar.reset()
    bar.chk_dispersion.setChecked(False)
    np.testing.assert_allclose(win.last_result.normalized_image, plain)
    bar.chk_dispersion.setChecked(True)
    win._on_quick_image()
    assert not errors and "dispersion" in win.last_result.metadata
    win.close()
    app.processEvents()


def test_tissue_button_uses_the_accurate_method():
    from PySide6.QtWidgets import QApplication

    from mwi_lab.geometry.grid import ImagingDomain
    from mwi_lab.gui.app import MWILabMainWindow
    from mwi_lab.preprocessing.reference import attach_reference

    app = QApplication.instance() or QApplication([])
    win = MWILabMainWindow()
    errors: list[str] = []
    win._show_error = lambda *a, **k: errors.append(str(a))
    target = (0.03, -0.015)
    raw = _lossy_scan(target)
    win.state.set_dataset(raw)
    win.tissue_panel.btn_compensate.click()
    ds = win.dataset
    assert "remap_dispersion" in ds.processing_history[-1]
    dom = ImagingDomain(x_range=(-0.045, 0.045), y_range=(-0.045, 0.045), nx=46, ny=46)
    win.experiment_mgr.prepare = None
    assert _error_mm(win.experiment_mgr.run_and_record(ds, dom, "bpa"), dom, target) < 1.5
    bar = win.algorithms_panel.bandwidth
    assert not bar.chk_dispersion.isEnabled() and "already" in bar.chk_dispersion.toolTip()
    win.tissue_panel.btn_compensate.click()  # refused: would count twice
    assert win.dataset is ds
    win._on_use_background_medium("fat", 4e9)
    assert errors and win.dataset is ds
    with pytest.raises(ValueError, match="Only one of the two scans"):
        attach_reference(ds, raw)
    win._on_undo_step()
    np.testing.assert_array_equal(win.dataset.S, raw.S)
    assert bar.chk_dispersion.isEnabled()
    win.close()
    app.processEvents()
