"""Usability layer: one import path, recent scans, grid fit, Quick Image, next step, errors, sessions."""

from __future__ import annotations

import io
import json
import os
import shutil
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

from mwi_lab.geometry.grid import suggest_domain
from mwi_lab.geometry.lengths import array_positions, parse_length_mm
from mwi_lab.gui.errors import explain_error
from mwi_lab.io.multi_s2p import assemble_multi_s2p
from mwi_lab.pipelines.guidance import next_step
from mwi_lab.preprocessing.reference import attach_reference
from mwi_lab.synthetic.demo_vna import write_demo_scan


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


def _wait(qapp, win):
    for _ in range(20):
        win.tasks.wait_all(timeout_s=60.0)
        qapp.processEvents()
        if not win.tasks.active_count():
            break
    qapp.processEvents()


def _import(qapp, win, folder):
    win._import_paths([str(folder)])
    _wait(qapp, win)
    return win.dataset


def _summary(win):
    lines = win.data_panel.txt_data_info.toPlainText().splitlines()
    return [ln for ln in lines if not ln.startswith("Assembled ")]


def _grid_25(win):
    win.geometry_panel.sp_nx.setValue(25)
    win.geometry_panel.sp_ny.setValue(25)


def test_every_import_route_gives_the_same_scan(qapp, main_window, scan, monkeypatch, tmp_path_factory):
    from PySide6.QtCore import QMimeData, QUrl
    from PySide6.QtWidgets import QFileDialog

    win, (folder, _, _) = main_window, scan
    target = folder / "target"
    files = sorted(str(p) for p in target.glob("*.s2p"))
    zpath = folder / "target.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        for f in files:
            zf.write(f, os.path.basename(f))
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", staticmethod(lambda *a, **k: (files, "")))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(target)))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(zpath), "")))
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(target))])
    routes = [
        win._on_load_single_file,
        win._on_select_multi_touchstone,
        win._on_assemble_s2p_folder,
        win._on_assemble_s2p_zip,
        lambda: win.dropEvent(SimpleNamespace(mimeData=lambda: mime)),
        lambda: win._open_path(str(target)),
    ]
    summaries = []
    for route in routes:
        win.state.set_dataset(None)
        route()
        _wait(qapp, win)
        assert win.dataset.n_channels == 28
        assert win.dataset.antenna_positions is not None
        summaries.append(_summary(win))
    assert all(s == summaries[0] for s in summaries)

    ds = _import(qapp, win, folder)
    assert len(ds.metadata["file_records"]) == 28
    assert ds.reference_S is not None
    assert not win.state.undo_stack


def test_parse_length_mm():
    assert parse_length_mm("80") == parse_length_mm("80.0") == parse_length_mm("80,0") == 80.0
    for bad in ("abc", "", "1,000.5", "nan"):
        with pytest.raises(ValueError):
            parse_length_mm(bad)


def test_coordinate_dialog_rejects_bad_cells(qapp):
    from mwi_lab.gui.controllers.data import AntennaCoordinatesDialog

    dlg = AntennaCoordinatesDialog(4)
    assert dlg.coordinates()[0, 0] == pytest.approx(0.080)
    dlg.tbl.item(0, 1).setText("0,08")
    assert dlg.coordinates()[0, 0] == pytest.approx(0.00008)
    dlg.tbl.item(0, 1).setText("x")
    assert not dlg._btn_apply.isEnabled()


def test_import_dialog_values(qapp, scan):
    from mwi_lab.gui.import_dialog import ImportScanDialog
    from mwi_lab.io.scan_folder import split_scan_folder

    folder = scan[0]
    split = split_scan_folder(folder)
    assert split["group"] == "target" and split["empty_group"] == "empty" and not split["choose"]
    dlg = ImportScanDialog(
        split["groups"], group="target", target=split["target"], empty_group="empty",
        coords_path=str(folder / "coords.csv"),
    )
    values = dlg.values()
    assert values["layout"] == "csv" and len(values["positions"]) == 8
    assert values["empty_group"] == "empty" and values["pairs"] is None
    dlg.cb_layout.setCurrentIndex(dlg.cb_layout.findData("ring"))
    dlg.ed_size.setText("abc")
    assert not dlg.btn_ok.isEnabled()
    dlg.ed_size.setText("100,0")
    assert np.linalg.norm(dlg.values()["positions"][0]) == pytest.approx(0.1)


def test_recent_scan_reopens_without_questions(qapp, main_window, scan):
    win, folder = main_window, scan[0]
    _import(qapp, win, folder / "target")
    key = win.state.recent_files[0]
    assert key.endswith("(28 files)") and key in win.state.recent_sets
    win.state.set_dataset(None)
    win._open_path(key)
    _wait(qapp, win)
    assert win.dataset.n_channels == 28 and win.dataset.antenna_positions is not None


def test_grid_fits_the_array_and_keeps_user_edits(qapp, main_window, scan):
    for radius in (0.030, 0.080, 0.250):
        dom = suggest_domain(array_positions("ring", 8, radius), 299_792_458.0, 6e9)
        assert dom.x_range[1] == pytest.approx(0.75 * radius, abs=1e-3)
        assert dom.phantom_radius_m == pytest.approx(0.9 * 0.75 * radius, abs=1e-3)
        assert 41 <= dom.nx <= 121
    line = suggest_domain(array_positions("line", 8, 0.2), 299_792_458.0, 6e9)
    assert line.x_range == (-0.1, 0.1) and line.y_range[0] > 0

    win, g = main_window, main_window.geometry_panel
    g.domain_user_edited = False
    ds = scan[1].copy()
    ds.antenna_positions = array_positions("ring", 8, 0.250)
    win._set_dataset(ds)
    assert g.sp_xmax.value() == pytest.approx(0.1875, abs=1e-3)
    g.sp_xmin.setValue(-0.020)
    win._set_dataset(scan[1].copy())
    assert g.sp_xmin.value() == pytest.approx(-0.020)
    g.fit_to_array()
    half = 0.75 * np.linalg.norm(scan[1].antenna_positions[0, :2])
    assert g.sp_xmin.value() == pytest.approx(-half, abs=1e-3)


def test_permittivity_box_follows_dataset(main_window, scan):
    ds = scan[1].copy()
    ds.permittivity_bg = 9.0
    main_window._set_dataset(ds)
    assert main_window.preprocessing_panel.sp_er_bg.value() == pytest.approx(9.0)


def test_quick_image_finds_the_target_in_one_step(qapp, main_window, scan):
    win, folder = main_window, scan[0]
    expected = json.loads((folder / "expected.json").read_text(encoding="utf-8"))["target_m"]
    win.geometry_panel.domain_user_edited = False
    win._set_dataset(scan[1].copy())
    _grid_25(win)
    win._on_quick_image()
    _wait(qapp, win)
    peak = win.last_result.target_localization["primary_location"]
    assert np.hypot(peak["x"] - expected[0], peak["y"] - expected[1]) <= 0.010
    assert len(win.state.undo_stack) == 1
    assert "Subtracted the empty scan" in win.algorithms_panel.lbl_run_notes.text()
    assert win.tabs.currentIndex() == win.stack.indexOf(win.algorithms_panel)

    win._set_dataset(scan[1].copy())
    assert win.last_result is None and win.algorithms_panel.img_view._data is None


def test_next_step_states(scan):
    ds = scan[1]
    done = ds.copy()
    done.processing_history.append("subtract_background(empty_reference)")

    def step(dataset, has_array=True, bad=(), result=None):
        return next_step(SimpleNamespace(dataset=dataset, last_result=result), has_array, "", list(bad))[2]

    assert step(None) == "_on_load_single_file"
    assert step(ds, bad=["a.s2p"]) == "imaging.geometry"
    assert step(ds, has_array=False) == "imaging.geometry"
    assert step(ds) == "_on_subtract_empty"
    assert step(done) == "_on_quick_image"
    assert step(done, result=object()) == "studies.comparison"


def test_blocked_run_changes_nothing(qapp, main_window, scan, monkeypatch):
    win = main_window
    ds, _ = assemble_multi_s2p(scan[0] / "target")
    win._set_dataset(ds)
    seen = []
    monkeypatch.setattr(win, "_show_error", lambda title, msg: seen.append(msg))
    win.algorithms_panel.cb_algo.setCurrentIndex(win.algorithms_panel.cb_algo.findData("das"))
    win._on_run_algorithm()
    _wait(qapp, win)
    assert not win.state.undo_stack and win.dataset.time_signals is None
    assert seen and "Traceback" not in seen[0]
    assert explain_error(seen[0])[2] == "imaging.geometry"
    assert explain_error("boom\nTraceback (most recent call last):\n  File x\nKeyError: 'k'")[1] == "KeyError: 'k'"


def test_session_round_trip(qapp, main_window, scan, tmp_path):
    from mwi_lab.gui.session import save_session

    win = main_window
    win.geometry_panel.domain_user_edited = False
    _import(qapp, win, scan[0])
    _grid_25(win)
    win._on_quick_image()
    _wait(qapp, win)
    before, raw = win.dataset.copy(), win.state.raw_dataset.copy()
    image = win.last_result.intensity.copy()
    domain = win._session_extra()["domain"]
    path = save_session(tmp_path / "s.mwisession", win.state, win._all_marker_plots(), extra=win._session_extra())

    win._set_dataset(scan[1].copy())
    win.geometry_panel.sp_nx.setValue(41)
    win._open_path(str(path))
    ds = win.dataset
    assert ds.metadata["file_records"] == before.metadata["file_records"]
    for key in ("S11_matrix", "S21_matrix", "S12_matrix", "S22_matrix"):
        np.testing.assert_array_equal(ds.metadata[key], before.metadata[key])
    assert win._session_extra()["domain"] == domain
    np.testing.assert_allclose(win.last_result.intensity, image)
    assert win.state.reset_to_raw()
    assert win.dataset.processing_history == raw.processing_history
    np.testing.assert_array_equal(win.dataset.S, raw.S)

    old = tmp_path / "old.mwisession"
    buf = io.BytesIO()
    np.savez_compressed(buf, S=raw.S, frequencies=raw.frequencies)
    with zipfile.ZipFile(old, "w") as zf:
        zf.writestr("session.json", json.dumps({"recent_files": []}))
        zf.writestr("dataset_meta.json", json.dumps({"name": "old"}))
        zf.writestr("dataset_arrays.npz", buf.getvalue())
    shutil.copy(old, tmp_path / "old_copy.mwisession")
    win._open_path(str(old))
    assert win.dataset.name == "old" and win.state.raw_dataset is not None


def test_dragging_the_legend_makes_it_a_lone_box(qapp):
    from PySide6.QtCore import QPoint, QPointF, Qt

    from mwi_lab.gui.plotting import MarkerPlotWidget

    plot = MarkerPlotWidget(title="S11")
    plot.resize(900, 500)
    plot.plot_curve(np.arange(10.0), np.arange(10.0), "T1_R2 S11")
    plot.show()
    qapp.processEvents()
    start = QPoint(400, 200)

    def drag(to, first=False):
        return SimpleNamespace(
            button=lambda: Qt.MouseButton.LeftButton, accept=lambda: None, screenPos=lambda: QPointF(to),
            buttonDownScreenPos=lambda: QPointF(start), isStart=lambda: first, isFinish=lambda: not first,
        )

    plot.legend.mouseDragEvent(drag(start, first=True))
    box = plot._floating_legend
    at = QPoint(box.pos())
    plot.legend.mouseDragEvent(drag(start + QPoint(120, 60)))
    assert box.isWindow() and box.isVisible() and not plot.legend.isVisible()
    assert box.pos() - at == QPoint(120, 60)
    plot.hide()
    assert not box.isVisible()
    plot.dock_legend()
    assert plot._floating_legend is None
    plot.close()
