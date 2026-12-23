"""End-to-end VNA workflow on a demo scan written to disk (subtraction, imaging, windows, report)."""

from __future__ import annotations

import json
import os
import re

import numpy as np
import pytest
import skrf as rf

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

from mwi_lab.algorithms.registry import build_algorithm_registry, run_entry
from mwi_lab.core.channels import expand_channels
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.core.setup_ops import antenna_labels, remap_pairs, subset_antennas
from mwi_lab.experiments.manager import ExperimentManager
from mwi_lab.export.lab_report import _sparameter_curves, generate_lab_report
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.io.channel_diagnostics import diagnose_files
from mwi_lab.io.multi_s2p import assemble_multi_s2p
from mwi_lab.io.setup_preset import apply_preset, load_preset, save_preset
from mwi_lab.pipelines.builder import (
    HybridPipeline,
    PipelineStage,
    execute_pipeline,
    get_multistatic_presets,
    get_preset_pipelines,
    validate_pipeline,
)
from mwi_lab.pipelines.chain import ChainSession
from mwi_lab.preprocessing.calibration import apply_solt_calibration
from mwi_lab.preprocessing.reference import NO_ROTATION_MESSAGE, attach_reference, subtract_background
from mwi_lab.preprocessing.time_conversion import sparam_to_time
from mwi_lab.synthetic.demo_vna import TARGET_XY_M, write_demo_scan
from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers

DOMAIN = ImagingDomain(x_range=(-0.06, 0.06), y_range=(-0.06, 0.06), nx=25, ny=25)
VOLUME = ImagingDomain(x_range=(-0.05, 0.05), y_range=(-0.05, 0.05), z_range=(-0.02, 0.02), nx=11, ny=11, nz=5)


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def main_window(qapp):
    from mwi_lab.gui.app import MWILabMainWindow

    win = MWILabMainWindow(initial_theme="dark")
    yield win
    win.close()


@pytest.fixture(autouse=True)
def _no_dialogs(monkeypatch):
    from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox

    monkeypatch.setattr(QDialog, "exec", lambda self: 0)
    for name in ("getOpenFileName", "getSaveFileName"):
        monkeypatch.setattr(QFileDialog, name, staticmethod(lambda *a, **k: ("", "")))
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", staticmethod(lambda *a, **k: ([], "")))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: ""))
    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok))


@pytest.fixture(scope="module")
def scan(tmp_path_factory):
    folder = write_demo_scan(tmp_path_factory.mktemp("demo"))
    target, rep = assemble_multi_s2p(folder / "target", coord_path=folder / "coords.csv")
    empty, _ = assemble_multi_s2p(folder / "empty", coord_path=folder / "coords.csv")
    assert all(r.cable_status == "OK" for r in rep.records)
    return folder, attach_reference(target, empty), empty


@pytest.fixture(scope="module")
def registry():
    return build_algorithm_registry()


def _wait(qapp, win):
    for _ in range(20):
        win.tasks.wait_all(timeout_s=60.0)
        qapp.processEvents()
        if not win.tasks.active_count():
            break
    qapp.processEvents()


def _grid(win, domain):
    g = win.geometry_panel
    g.sp_nx.setValue(domain.nx)
    g.sp_ny.setValue(domain.ny)
    g.sp_nz.setValue(domain.nz)


def _clean():
    return simulate_point_scatterers(
        [PointScatterer(*TARGET_XY_M, reflectivity=0.6)], n_antennas=8, radius_or_length_m=0.10,
        f_min_hz=1e9, f_max_hz=6e9, n_freq=51, measurement_mode="multistatic",
    )


def _peak_error(result, domain):
    iy, ix = np.unravel_index(int(np.argmax(result.normalized_image)), result.normalized_image.shape)
    return float(np.hypot(result.grid_x[ix] - TARGET_XY_M[0], result.grid_y[iy] - TARGET_XY_M[1]))


# ---- data and subtraction ----
def test_empty_subtraction_recovers_the_target(scan, registry):
    folder, ds, _ = scan
    expected = json.loads((folder / "expected.json").read_text())
    out = subtract_background(sparam_to_time(ds), "empty_reference")  # time data loaded
    pairs = out.tx_rx_pairs
    clean = _clean().S[pairs[:, 0], pairs[:, 1]]
    np.testing.assert_allclose(out.S[pairs[:, 0], pairs[:, 1]], clean, atol=1e-6)
    assert out.time_signals is None
    with pytest.raises(ValueError, match="already subtracted"):
        subtract_background(out, "empty_reference")
    result = run_entry(registry, "das", sparam_to_time(out, pad_factor=4), DOMAIN, {})
    assert _peak_error(result, DOMAIN) <= expected["tolerance_m"]


def test_empty_reference_refuses_missing_pairs_and_band(scan):
    _, ds, empty = scan
    partial = empty.copy()
    partial.tx_rx_pairs = empty.tx_rx_pairs[:2]
    with pytest.raises(ValueError, match="missing 26 of 28"):
        attach_reference(ds, partial)
    narrow = empty.copy()
    narrow.S = empty.S[:, :, 10:30]
    narrow.frequencies = empty.frequencies[10:30]
    with pytest.raises(ValueError, match="not the data band"):
        attach_reference(ds, narrow)


def test_rotation_pairs_equal_spacings_only(scan):
    ds = _clean()
    out = subtract_background(ds, "rotational_differential", 1)
    np.testing.assert_allclose(out.S[1, 3], ds.S[1, 3] - ds.S[2, 4])
    np.testing.assert_allclose(out.S[7, 0], ds.S[7, 0] - ds.S[0, 1])
    timed = sparam_to_time(ds, pad_factor=2)
    rows = subtract_background(timed, "rotational_differential", -2).time_signals
    pairs = [tuple(p) for p in timed.tx_rx_pairs]
    np.testing.assert_allclose(
        rows[pairs.index((0, 1))], timed.time_signals[pairs.index((0, 1))] - timed.time_signals[pairs.index((6, 7))]
    )
    one_tx = ds.copy()
    one_tx.tx_rx_pairs = np.array([(0, 1), (0, 2), (0, 3)])
    for mode in ("rotational_differential", "mean_rotation"):
        with pytest.raises(ValueError, match=re.escape(NO_ROTATION_MESSAGE)):
            subtract_background(one_tx, mode, 2)
    one_tx.S = np.zeros_like(ds.S)
    one_tx.S[0, 1:4] = ds.S[0, 1:4]
    average = subtract_background(one_tx, "spatial_average")
    assert not np.any(average.S[1:]) and not np.any(average.S[0, 4:])


def test_antenna_subset_with_time_data_keeps_labels(scan):
    _, ds, _ = scan
    out = subset_antennas(sparam_to_time(ds, pad_factor=2), [0, 2, 4, 6])
    assert out.time_signals.shape[0] == len(out.tx_rx_pairs) == 6
    assert antenna_labels(out) == [1, 3, 5, 7]
    assert out.reference_S.shape == out.S.shape


def test_dataset_hash_sees_geometry_pairs_and_reference(scan, main_window):
    _, ds, _ = scan
    seen = {main_window.state.dataset_hash(ds)}
    for change in ("antenna_positions", "tx_rx_pairs", "reference_S"):
        other = ds.copy()
        setattr(other, change, getattr(other, change)[::-1].copy())
        seen.add(main_window.state.dataset_hash(other))
    assert len(seen) == 4


def test_cable_diagnostics():
    f = np.linspace(1e9, 6e9, 51)
    clean = 0.2 * np.exp(-2j * np.pi * f * 5e-9)
    rng = np.random.default_rng(1)
    noise = rng.standard_normal(51) + 1j * rng.standard_normal(51)
    refl = 0.18 * np.exp(-2j * np.pi * f * 0.4e-9)
    status = diagnose_files(
        [refl, refl, refl, refl, np.ones(51, complex), refl],
        [clean, np.zeros(51, complex), 1e-3 * noise, 1e-5 * noise, clean, clean],
    )
    assert status[0] == status[5] == "OK"
    assert "dead" in status[1] and "noisy" in status[2] and "dead" in status[3] and "open" in status[4]


def test_extra_channels_and_setup_preset(scan, tmp_path):
    _, ds, empty = scan
    raw, _ = assemble_multi_s2p(scan[0] / "target", coord_path=scan[0] / "coords.csv")
    more = expand_channels(raw)
    np.testing.assert_allclose(more.S[1, 0], raw.metadata["S12_matrix"][0, 1])
    np.testing.assert_allclose(more.S[0, 0], raw.metadata["S11_matrix"][0, 1])

    records = [dict(r, old_tx_idx=r["tx_idx"], old_rx_idx=r["rx_idx"]) for r in raw.metadata["file_records"]]
    records[0].update(tx_idx=2, rx_idx=0)  # T1_R2 really is Tx 3 -> Rx 1
    moved = remap_pairs(raw, records)
    path = tmp_path / "setup.json"
    subset = subset_antennas(moved, [0, 1, 2, 3])
    save_preset(path, subset, subset.antenna_positions, [0, 1, 2, 3], subset.metadata["file_records"])
    preset = load_preset(path)
    assert preset["schema"] == "mwi_setup/1" and len(preset["antenna_positions"]) == 8
    out, _notes = apply_preset(raw, preset)
    first = next(r for r in out.metadata["file_records"] if r["filename"] == records[0]["filename"])
    assert (first["tx_idx"], first["rx_idx"]) == (2, 0)
    assert antenna_labels(out) == [1, 2, 3, 4]


def test_per_pair_calibration_with_ideal_standards(scan):
    raw, _ = assemble_multi_s2p(scan[0] / "target", coord_path=scan[0] / "coords.csv")
    freq = rf.Frequency.from_f(raw.frequencies, unit="hz")
    n = raw.frequencies.size

    def two_port(matrix):
        return rf.Network(frequency=freq, s=np.ones((n, 1, 1)) * np.asarray(matrix, complex)[None])

    out = apply_solt_calibration(raw, two_port(-np.eye(2)), two_port(np.eye(2)), two_port(np.zeros((2, 2))))
    assert out.calibration_status == "SOLT_calibrated"
    np.testing.assert_allclose(out.S, raw.S, atol=1e-8)


def test_sol_dialog_and_2x_thru_shortcut(main_window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QDialog, QTabWidget

    from mwi_lab.gui.dialogs import CalibrationDialog

    mono = simulate_point_scatterers([PointScatterer(0.02, 0.0)], n_antennas=6, n_freq=21)
    applied = []
    dlg = CalibrationDialog(mono, applied.append)
    freq = rf.Frequency.from_f(mono.frequencies, unit="hz")
    for edit, value in ((dlg.ed_sol1_s, -1.0), (dlg.ed_sol1_o, 1.0), (dlg.ed_sol1_l, 0.0)):
        name = f"std{int(value)}"
        rf.Network(frequency=freq, s=np.full((21, 1, 1), value, complex)).write_touchstone(
            filename=name, dir=str(tmp_path)
        )
        edit.setText(str(tmp_path / f"{name}.s1p"))
    dlg._run_sol_1port()
    assert applied and applied[0].S.shape == mono.S.shape
    np.testing.assert_allclose(applied[0].S, mono.S, atol=1e-8)

    tabs = []
    monkeypatch.setattr(QDialog, "exec", lambda self: tabs.append(self.findChild(QTabWidget).currentIndex()))
    main_window._set_dataset(mono)
    main_window._run_non_image_algorithm("2x_thru", {})
    assert tabs == [3]


# ---- imaging ----
def test_inverse_solvers_allowed_on_measured_data(scan, main_window):
    main_window._set_dataset(scan[1])
    assert main_window.context_flags["has_forward_model"] is True


def test_postprocess_plugins_return_grid_shape(registry):
    ds = sparam_to_time(_clean(), pad_factor=2)
    for domain in (ImagingDomain(x_range=(-0.05, 0.05), y_range=(-0.05, 0.05), nx=17, ny=17), VOLUME):
        image = run_entry(registry, "das", ds, domain, {})
        for aid in ("richardson_lucy_clean", "cfar_2d_ca_os"):
            out = run_entry(registry, aid, ds, domain, {}, last_result=image)
            assert out.normalized_image.shape == domain.grid_shape


def test_all_presets_and_chain(scan, registry):
    ds = subtract_background(scan[1], "empty_reference")
    for name, pipeline in {**get_preset_pipelines(), **get_multistatic_presets()}.items():
        fused, _branches, _rep = execute_pipeline(pipeline, ds, DOMAIN, registry)
        assert fused.normalized_image.shape == DOMAIN.grid_shape, name

    chain = ChainSession(registry, scan[1], DOMAIN)
    chain.run_step("background_subtraction", {"mode": "empty_reference"})
    chain.run_step("das")
    chain.run_step("adaptive_otsu")
    pipeline = chain.to_pipeline()
    assert [s.op_name for s in pipeline.reconstruction_branches] == ["das"]
    again, _, _ = execute_pipeline(pipeline, scan[1], DOMAIN, registry)
    np.testing.assert_allclose(again.normalized_image, chain.result.normalized_image)


def test_unknown_stages_and_failed_algorithms_are_reported(scan, registry, main_window):
    bad = HybridPipeline(
        name="bad",
        reconstruction_branches=[PipelineStage("reconstruction", "das", {})],
        postprocess_stages=[PipelineStage("postprocessing", "no_such_stage", {})],
    )
    assert not validate_pipeline(bad, scan[1], registry).is_valid
    with pytest.raises(ValueError):
        execute_pipeline(bad, scan[1], DOMAIN, registry)
    out = ExperimentManager(registry).run_many(sparam_to_time(scan[1], pad_factor=2), DOMAIN, ["das", "no_such"])
    assert out[0][1] is not None and not out[0][2]
    assert out[1][1] is None and out[1][2]

    panel = main_window.pipelines_panel
    main_window.state.clear_dataset()
    panel.refresh(None)
    assert "Load a dataset to check" in panel.lbl_chain_guide.text()


def test_demo_button_subtract_and_windows(qapp, main_window):
    from PySide6.QtCore import QEvent

    win = main_window
    win._on_load_demo_scan()
    _wait(qapp, win)
    assert win.dataset is not None and win.dataset.reference_S is not None
    win.preprocessing_panel.btn_sub_empty.click()
    assert any("empty_reference" in h for h in win.dataset.processing_history)
    _grid(win, DOMAIN)

    win.algorithms_panel.txt_params.setPlainText("{}")
    cards = []
    for aid in ("das", "dmas"):
        win._selected_algo_id = lambda a=aid: a
        win._on_run_algorithm()
        _wait(qapp, win)
        cards.append((win.last_result, win._on_popout_result_window()))
    del win._selected_algo_id
    assert _peak_error(cards[0][0], DOMAIN) <= 0.01

    first_result, first = cards[0]
    first._on_refresh()
    assert first._result is first_result
    assert first.windowTitle() != cards[1][1].windowTitle()
    win._push_dataset_step(subtract_background(win.dataset, "spatial_average"))
    assert not first.lbl_stale.isHidden()
    for _, window in cards:
        window.close()
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()
    assert win._result_windows == []


def test_3d_run_and_comparison(qapp, main_window, scan, monkeypatch):
    import webbrowser

    monkeypatch.setattr(webbrowser, "open", lambda *a, **k: True)
    win = main_window
    win._set_dataset(subtract_background(scan[1], "empty_reference"))
    _grid(win, VOLUME)
    win._selected_algo_id = lambda: "das"
    win._on_run_algorithm()
    _wait(qapp, win)
    del win._selected_algo_id
    assert win.last_result.normalized_image.ndim == 3
    assert "slice_z_m" in win.state.last_metrics
    popup = win._on_popout_result_window()
    popup._on_open_montage()
    popup.close()

    win.comparison_panel.selected_multi_algorithms = lambda: ["das", "dmas"]
    win._on_run_multi_compare()
    _wait(qapp, win)
    del win.comparison_panel.selected_multi_algorithms
    assert len(win.comparison_panel._last_multi_records) == 2
    _grid(win, DOMAIN)


# ---- report and tutorial ----
def test_lab_report(scan, registry, tmp_path):
    ds = sparam_to_time(scan[1], pad_factor=2)
    ds.name = "<script>alert(1)</script>"
    ds.processing_history += [f"step_{i}" for i in range(9)]
    manager = ExperimentManager(registry)
    flat = manager.run_and_record(ds, DOMAIN, "das")
    volume = manager.run_and_record(ds, VOLUME, "das")
    flat.result.metadata["dataset_hash"] = "another"
    html_path, pdf_path = generate_lab_report(
        ds, [flat.result, volume.result], [flat.metrics, volume.metrics], tmp_path
    )
    page = html_path.read_text(encoding="utf-8")
    assert "<script>alert" not in page and "&lt;script&gt;" in page
    assert not re.search(r"<script[^>]*\ssrc\s*=", page.split("</head>")[0])
    assert not re.search(r"<script\s+src\s*=\s*[\"']https?:", page)
    for text in ("Time-Domain Pulses", "Fidelity", "plotly", "step_0", "different dataset state"):
        assert text in page, text
    reflection, transmission = _sparameter_curves(ds)
    assert len(reflection) == 8 and all(np.abs(trace).min() > 0.1 for _, trace in reflection)
    assert len(transmission) == 28
    assert len(re.findall(rb"/Type /Page\b", pdf_path.read_bytes())) >= 8


def test_report_export_runs_from_the_window(qapp, main_window, scan, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(tmp_path)))
    main_window._set_dataset(scan[1])
    main_window._on_export_lab_report()
    _wait(qapp, main_window)
    assert (tmp_path / "LAB_REPORT.html").exists() and (tmp_path / "LAB_REPORT.pdf").exists()


def test_tutorial_is_reachable(qapp, main_window):
    from mwi_lab.gui.shell.actions import DEFAULT_ACTIONS as ACTION_SPECS
    from mwi_lab.gui.tutorial_dialog import TUTORIAL_STEPS

    win = main_window
    spec = next(s for s in ACTION_SPECS if s.id == "help.tutorial")
    assert spec.handler == "_on_open_tutorial"
    assert all(hasattr(win, s.handler) for s in ACTION_SPECS)
    assert win.home_page.btn_tutorial is not None and win.command_bar.btn_tutorial is not None
    win.command_bar.btn_tutorial.click()
    dialog = win._tutorial_dlg
    assert not dialog.btn_demo.isHidden()
    for i, (_title, tab, _text) in enumerate(TUTORIAL_STEPS):
        dialog._idx = i
        dialog._render_step()
        win.tabs.setCurrentIndex(14 if tab != "export" else 0)
        before = win.tabs.currentIndex()
        dialog._jump()
        assert win.tabs.currentIndex() != before, tab
    dialog.close()


def test_cache_key_guide_errors_and_failure_card(qapp, main_window, scan):
    from PySide6.QtWidgets import QLabel

    win = main_window
    win._set_dataset(sparam_to_time(scan[1], pad_factor=2))
    win._selected_algo_id = lambda: "das"
    shapes = []
    for domain in (DOMAIN, ImagingDomain(x_range=(-0.05, 0.05), y_range=(-0.05, 0.05), nx=25, ny=25, nz=5)):
        _grid(win, domain)  # only nz differs, so a cache key without it would return the 2D image
        win._on_run_algorithm()
        _wait(qapp, win)
        shapes.append(win.last_result.normalized_image.ndim)
    del win._selected_algo_id
    assert shapes == [2, 3]
    _grid(win, DOMAIN)

    win._set_dataset(simulate_point_scatterers([PointScatterer(0.02, 0.0)], n_antennas=8, n_freq=21))
    panel = win.pipelines_panel
    panel.set_pipeline(next(iter(get_multistatic_presets().values())))
    assert "Error:" in panel.lbl_chain_guide.text()

    win.comparison_panel.show_multi_comparison([], failures=[("csi", "needs multistatic data")])
    texts = " ".join(label.text() for label in win.comparison_panel.findChildren(QLabel))
    assert "needs multistatic data" in texts
