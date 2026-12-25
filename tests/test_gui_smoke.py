"""Comprehensive Phase 0-4 GUI stability, safety-net, marker, DSP, and regression tests."""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture()
def log_file(tmp_path: Path) -> Path:
    from mwi_lab.logging_config import configure_logging

    return configure_logging(tmp_path / "logs")


def _log_text(p: Path) -> str:
    for h in logging.getLogger("mwi_lab").handlers:
        h.flush()
    return p.read_text(encoding="utf-8") if p.exists() else ""


# ---------------------------------------------------------------------------
# Phase 0.1 & 0.2: Error hooks, faulthandler, thread safety, stale guard
# ---------------------------------------------------------------------------
def test_dispatcher_delivers_on_gui_thread_and_handles_errors_and_cancel(qapp, log_file):
    from PySide6.QtWidgets import QPushButton
    from mwi_lab.gui.workers import TaskDispatcher

    disp = TaskDispatcher()
    main = threading.main_thread()
    seen: dict[str, object] = {}
    btn = QPushButton("Trigger")
    assert btn.isEnabled()

    def _work() -> int:
        seen["worker_thread"] = threading.current_thread()
        return 41 + 1

    disp.submit(
        _work,
        on_done=lambda r: seen.update(done=r, done_thread=threading.current_thread()),
        trigger_widgets=[btn],
    )
    assert not btn.isEnabled(), "Triggering button must be disabled while task runs"
    assert disp.wait_all(10)
    assert btn.isEnabled(), "Triggering button must be re-enabled on finish"
    assert seen["done"] == 42
    assert seen["done_thread"] is main, "on_done must run on the GUI thread"
    assert seen["worker_thread"] is not main

    def _boom() -> None:
        raise ValueError("deliberate failure")

    disp.submit(_boom, on_error=lambda m: seen.update(err=m, err_thread=threading.current_thread()), trigger_widgets=[btn])
    assert disp.wait_all(10)
    assert btn.isEnabled()
    assert "deliberate failure" in str(seen["err"])
    assert seen["err_thread"] is main
    assert "deliberate failure" in _log_text(log_file)

    # Stale generation guard: newer dataset generation discards older task result
    gen = {"v": 1}
    stale_called = []

    def _slow_old() -> str:
        time.sleep(0.05)
        return "old_result"

    disp.submit(
        _slow_old,
        on_done=stale_called.append,
        generation_fn=lambda: gen["v"],
        expected_generation=1,
    )
    gen["v"] = 2
    assert disp.wait_all(10)
    assert stale_called == [], "Stale result from older generation must be discarded"

    # Cancellation
    started = threading.Event()

    def _long(task_context) -> None:  # noqa: ANN001
        started.set()
        for i in range(2000):
            task_context.progress(i // 20, "looping")
            task_context.check_cancelled()
            threading.Event().wait(0.002)

    tid = disp.submit(_long, on_error=lambda m: seen.update(cancel=m))
    assert started.wait(5)
    disp.cancel(tid)
    assert disp.wait_all(10)
    assert disp.records[tid].status == "cancelled"
    assert "Cancelled" in str(seen["cancel"])


def test_global_excepthook_and_faulthandler(qapp, log_file, tmp_path: Path):
    from mwi_lab.gui import errors

    crash_p = errors.enable_faulthandler(tmp_path / "logs")
    assert crash_p.exists()

    shown: list[str] = []
    errors.install_global_excepthook(dialog_hook=shown.append)
    try:
        raise RuntimeError("uncaught smoke")
    except RuntimeError:
        sys.excepthook(*sys.exc_info())
    assert "uncaught smoke" in _log_text(log_file)
    assert shown and "uncaught smoke" in shown[-1]


# ---------------------------------------------------------------------------
# Phase 0.5 & Phase 2: Mnemonic safe_text + MarkerPlotWidget unit tests
# ---------------------------------------------------------------------------
def test_safe_text_mnemonic_escaping():
    from mwi_lab.gui.widgets import safe_text

    assert safe_text("Data & Multi-S2P") == "Data && Multi-S2P"
    assert safe_text("Already && Escaped") == "Already && Escaped"
    assert safe_text("A & B & C") == "A && B && C"


def test_marker_plot_widget_readout_nudge_bw_and_decimation(qapp, tmp_path: Path):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeyEvent
    from mwi_lab.gui.plotting import MarkerPlotWidget, MarkerTableWidget, decimate_minmax

    # Decimation preserves extrema on >1e6 samples
    big_x = np.linspace(0.0, 100.0, 1_200_000)
    big_y = np.sin(big_x)
    big_y[500_000] = 42.0
    dx, dy = decimate_minmax(big_x, big_y, max_points=4000)
    assert dx.size <= 4000
    assert np.max(dy) == pytest.approx(42.0)

    w = MarkerPlotWidget(title="t", x_label="f", x_unit="GHz", y_unit="dB")
    x = np.linspace(1.0, 5.0, 401)
    # Synthetic Lorentzian resonance peak centered at 3.0 GHz, FWHM = 0.4 GHz (Q = 7.5)
    lorentz = 1.0 / (1.0 + ((x - 3.0) / 0.2) ** 2)
    lorentz_db = 10.0 * np.log10(lorentz)
    w.plot_curve(x, 2.0 * x, "lin")
    w.plot_curve(x, -((x - 3.0) ** 2), "parab")

    tbl = MarkerTableWidget()
    tbl.track(w, "t")
    m = w.add_marker(2.5)
    rows = [r for r in w.marker_readout() if r["curve"] == "lin"]
    assert rows[0]["y"] == pytest.approx(5.0)
    pk = w.add_peak_marker("parab", kind="max")
    assert pk is not None and pk.x == pytest.approx(3.0)
    w.set_delta_reference(m.marker_id)
    d = [r for r in w.marker_readout() if r["marker"] == f"M{pk.marker_id}" and r["curve"] == "lin"][0]
    assert d["dx"] == pytest.approx(0.5) and d["dy"] == pytest.approx(1.0)
    assert "equiv" in d  # 1/dx equivalent time delay for GHz frequency plot
    assert tbl.rowCount() == 4

    # Arrow-key nudging
    old_x = pk.x
    ev_r = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier)
    w.keyPressEvent(ev_r)
    assert pk.x > old_x

    # Session export/import of markers
    state_dump = w.export_markers_state()
    assert len(state_dump) == 2
    w.remove_markers()
    assert w.marker_readout() == []
    w.import_markers_state(state_dump)
    assert len(w.markers) == 2

    # Lorentzian -3 dB bandwidth & Q check
    w_res = MarkerPlotWidget(title="res", x_label="f", x_unit="GHz", y_unit="dB")
    w_res.plot_curve(x, lorentz_db, "Lorentz")
    bw_res = w_res.auto_3db_bandwidth("Lorentz", resonance_notch=False)
    assert bw_res["center_x"] == pytest.approx(3.0, abs=0.02)
    assert bw_res["bandwidth"] == pytest.approx(0.4, abs=0.03)
    assert bw_res["Q"] == pytest.approx(7.5, abs=0.6)

    # Region selection stats
    w_res.enable_region_selection(True)
    st = w_res.region_stats()
    assert st["count"] > 0 and "rms" in st and "mean" in st


# ---------------------------------------------------------------------------
# Phase 0.3 & 0.6: Generic exhaustive widget clicker + edge-case datasets
# ---------------------------------------------------------------------------
def _click_all_enabled_controls(panel, qapp, monkeypatch, extra_skip: set[str] | None = None):
    """Generically iterate enabled buttons/checkboxes/combos in a panel without blocking dialogs."""
    from PySide6.QtWidgets import QCheckBox, QComboBox, QFileDialog, QMessageBox, QPushButton

    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: ("", "")))
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", staticmethod(lambda *a, **k: ([], "")))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: ("", "")))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: ""))
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok))
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok))

    for cb in panel.findChildren(QComboBox):
        if cb.isEnabled() and cb.count() > 1:
            orig = cb.currentIndex()
            for idx in range(min(3, cb.count())):
                model_it = cb.model().item(idx) if hasattr(cb.model(), "item") else None
                if model_it is not None and not model_it.isEnabled():
                    continue
                cb.setCurrentIndex(idx)
                qapp.processEvents()
            cb.setCurrentIndex(orig)
            qapp.processEvents()

    for chk in panel.findChildren(QCheckBox):
        if chk.isEnabled():
            chk.toggle()
            qapp.processEvents()
            chk.toggle()
            qapp.processEvents()

    skip_names = {
        "Run Validation Suite (pytest)",
        "VNA Calibration...",
        "Run Parameter Sweep",
        "Generate 2D MoM Phantom",
        "Generate Dispersive Tissue Phantom",
        "Run Channel Reduction Study",
        "Execute Pipeline",
        "Run Selected Algorithm",
        "Run Selected Recommendation",
    } | (extra_skip or set())
    views = getattr(panel, "center_tabs", None)  # a page with several views: click the buttons of each
    for view in range(views.count() if views is not None else 1):
        if views is not None:
            views.setCurrentIndex(view)
            qapp.processEvents()
        for btn in panel.findChildren(QPushButton):
            txt = btn.text().replace("&&", "&")
            if btn.isEnabled() and txt not in skip_names and btn.isVisible():
                btn.click()
                qapp.processEvents()


def test_main_window_exhaustive_smoke_and_edge_datasets(qapp, log_file, tmp_path: Path, monkeypatch):
    from mwi_lab.core.dataset import MWIDataset
    from mwi_lab.gui import errors
    from mwi_lab.gui.app import MWILabMainWindow
    from mwi_lab.gui.session import load_session, save_session
    from mwi_lab.io.loader import load_dataset

    errors.clear_captured_errors()
    errors.install_global_excepthook(dialog_hook=errors._captured_errors.append)

    win = MWILabMainWindow()
    win.resize(1380, 860)
    win.show()

    # 1. No dataset loaded: visit every panel and click enabled controls
    for idx in range(win.tabs.count()):
        win.tabs.setCurrentIndex(idx)
        qapp.processEvents()
        _click_all_enabled_controls(
            win.stack.widget(idx), qapp, monkeypatch, extra_skip={"Generate Point Scatterers"}
        )
    assert win.dataset is None
    assert win.tasks.wait_all(30)

    # 2. Corrupt / empty file load must raise cleanly without crashing app
    bad_file = tmp_path / "corrupt.s2p"
    bad_file.write_text("NOT A VALID TOUCHSTONE FILE !!!\n", encoding="utf-8")
    with pytest.raises(Exception):
        load_dataset(bad_file)

    # 3. Edge-case datasets (1-freq, 1-port, monostatic, envelope-only, NaN/Inf)
    edge_cases = [
        MWIDataset(
            name="single_freq_1port",
            S=np.array([[[0.5 + 0.1j]]], dtype=np.complex128),
            frequencies=np.array([2.4e9]),
            measurement_mode="single_port",
        ),
        MWIDataset(
            name="envelope_only",
            time_signals=np.abs(np.random.default_rng(0).standard_normal((4, 64))),
            time=np.linspace(0.0, 5e-9, 64),
            time_signal_kind="envelope",
            measurement_mode="monostatic",
        ),
        MWIDataset(
            name="nan_inf_case",
            S=np.array([[[1.0 + 0.0j, np.nan + 0j, np.inf + 0j, 0.2 - 0.1j]]], dtype=np.complex128),
            frequencies=np.linspace(1e9, 4e9, 4),
            measurement_mode="single_port",
        ),
    ]
    for eds in edge_cases:
        win._set_dataset(eds)
        for idx in range(win.tabs.count()):
            win.tabs.setCurrentIndex(idx)
            qapp.processEvents()

    # 4. Full synthetic dataset + real worker button paths + generic clicker across all 14 panels
    win.data_panel.sp_nant.setValue(16)
    win._on_generate_point_scatterer()
    assert win.tasks.wait_all(60)
    assert win.dataset is not None and win.state.dataset is win.dataset
    assert win.algorithms_panel.btn_run.isEnabled()

    # Preprocessing round-trip: apply 3 steps, undo 3 steps -> bit-identical to raw
    raw_S = win.raw_dataset.S.copy()
    win._on_set_medium()
    win._on_apply_window()
    win._on_freq_to_time()
    assert len(win.dataset_undo_stack) == 3
    win._on_undo_step()
    win._on_undo_step()
    win._on_undo_step()
    assert win.dataset.time_signals is None
    assert np.array_equal(win.dataset.S, raw_S)

    # DSP Toolbox: Apply to Active Dataset + Time-Frequency tabs
    win._goto_page("signal.dsp")  # a page takes over the data when it is opened
    win.dsp_panel.chk_gate.setChecked(True)
    win.dsp_panel.recompute()
    for tf_idx in range(win.dsp_panel.cb_tf_mode.count()):
        win.dsp_panel.cb_tf_mode.setCurrentIndex(tf_idx)
        win.dsp_panel._recompute_tf()
    win.dsp_panel._on_commit()
    assert win.dataset.time_signals is not None

    # Run BPA through worker + dispatcher
    idx = win.algorithms_panel.cb_algo.findData("bpa")
    win.algorithms_panel.cb_algo.setCurrentIndex(idx)
    win._on_algo_changed()
    win._on_run_algorithm()
    assert win.tasks.wait_all(120)
    assert win.last_result is not None and win.last_result.algorithm_id == "bpa"

    # Generic clicker on every panel with active dataset & result
    for idx in range(win.tabs.count()):
        win.tabs.setCurrentIndex(idx)
        qapp.processEvents()
        _click_all_enabled_controls(
            win.stack.widget(idx), qapp, monkeypatch, extra_skip={"Generate Point Scatterers"}
        )
    assert win.tasks.wait_all(60)

    # Session save + restore with markers
    win.sparam_panel.plot_s11.add_marker(2.5)
    sess_path = tmp_path / "test_project.mwisession"
    save_session(sess_path, win.state, win._all_marker_plots())
    win.sparam_panel.plot_s11.remove_markers()
    load_session(sess_path, win.state, win._all_marker_plots())
    assert len(win.sparam_panel.plot_s11.markers) == 1

    # Export Report Builder (REPORT.md + REPORT.pdf + markers.csv)
    rep_dir = tmp_path / "report_out"
    monkeypatch.setattr(
        "PySide6.QtWidgets.QFileDialog.getExistingDirectory",
        staticmethod(lambda *a, **k: str(rep_dir)),
    )
    win._on_build_report()
    assert (rep_dir / "REPORT.md").exists()
    assert (rep_dir / "REPORT.pdf").exists()

    win._on_toggle_theme()
    win._on_toggle_theme()
    win.close()

    assert errors.get_captured_errors() == []
    text = _log_text(log_file)
    assert "Uncaught" not in text and "ERROR" not in text, text


def test_phase1_to_4_panel_capabilities(qapp, log_file, tmp_path: Path):
    from mwi_lab.gui.app import MWILabMainWindow
    from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers

    win = MWILabMainWindow()
    win.resize(1380, 860)

    # 1. Geometry array builder
    win.geometry_panel.cb_array_type.setCurrentText("Circular 2D Ring")
    win.geometry_panel.sp_arr_n.setValue(16)
    win.geometry_panel._preview_built_array()
    assert "Sampling OK" in win.geometry_panel.lbl_sampling_warn.text() or "Aperture" in win.geometry_panel.lbl_sampling_warn.text()

    # Load dataset & attach built array
    ds = simulate_point_scatterers([PointScatterer(0.02, -0.01)], n_antennas=16)
    win._set_dataset(ds)
    win.geometry_panel._commit_built_array()
    assert "attach_antenna_array" in win.dataset.processing_history[-1]

    # 2. Validation clickable row jumps/plots without crash
    assert win.validation_panel.tbl_validation.rowCount() > 0
    it = win.validation_panel.tbl_validation.item(0, 0)
    win.validation_panel._on_row_clicked(it)

    # 3. Optimization sweep + Apply Best to Algorithms
    win.optimization_panel.cb_opt_algo.setCurrentText("cf_das")
    win.optimization_panel.ed_opt_grid.setText('{"generalized_radius": [0, 1]}')
    win._on_run_opt()
    assert win.tasks.wait_all(60)
    assert win.optimization_panel.btn_apply_best.isEnabled()
    win.optimization_panel._handle_apply_best()
    assert win.algorithms_panel.cb_algo.currentData() == "cf_das"

    # 4. Recommender one-click Run Selected Recommendation
    win._on_recommend()
    assert win.recommender_panel.tbl_rec.rowCount() > 0
    assert win.recommender_panel.btn_run_this.isEnabled()
    win.recommender_panel._handle_run_selected()
    assert win.tasks.wait_all(60)
    assert win.last_result is not None

    # 5. ML/DL all enabled modes
    for i in range(4):
        win.mldl_panel.cb_ml_mode.setCurrentIndex(i)
        win._on_run_ml_demo()
        assert len(win.mldl_panel.txt_ml_out.toPlainText()) > 0

    # 6. Visual Pipeline add stage + validate
    n_before = win.pipelines_panel.lst_stages.count()
    win.pipelines_panel._add_stage()
    assert win.pipelines_panel.lst_stages.count() == n_before + 1
    win._on_validate_pipeline()
    assert "Trace:" in win.pipelines_panel.txt_pipeline_log.toPlainText()

    win.close()
    text = _log_text(log_file)
    assert "Uncaught" not in text and "ERROR" not in text, text


def test_multi_select_s2p_upload(qapp, log_file, tmp_path: Path, monkeypatch):
    import skrf as rf
    from PySide6.QtWidgets import QDialog, QFileDialog
    from mwi_lab.gui.app import MWILabMainWindow
    from mwi_lab.gui.dialogs import MultiFilePairDialog

    f = np.linspace(1e9, 4e9, 11)
    s = np.zeros((11, 2, 2), dtype=complex)
    s[:, 0, 0] = 0.2 * np.exp(-1j * 2 * np.pi * f * 0.5e-9)
    s[:, 1, 0] = 0.4 * np.exp(-1j * 2 * np.pi * f * 1.2e-9)
    s[:, 0, 1] = s[:, 1, 0]
    s[:, 1, 1] = 0.15

    # 1. Multi-select .s2p files with standard tx/rx names
    p1 = tmp_path / "tx1_rx2.s2p"
    p2 = tmp_path / "tx1_rx3.s2p"
    p3 = tmp_path / "tx2_rx3.s2p"
    for p in (p1, p2, p3):
        rf.Network(f=f, s=s, f_unit="hz").write_touchstone(str(p))

    win = MWILabMainWindow()
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", staticmethod(lambda *a, **k: ([str(p1), str(p2), str(p3)], "")))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: ("", "")))

    win._on_select_multi_touchstone()
    assert win.tasks.wait_all(30)
    assert win.dataset is not None
    assert win.dataset.n_channels == 3
    assert len(win.sparam_panel.entries) == 3

    # 2. Multi-select .s2p files with arbitrary filenames -> MultiFilePairDialog
    u1 = tmp_path / "alpha.s2p"
    u2 = tmp_path / "beta.s2p"
    for p in (u1, u2):
        rf.Network(f=f, s=s, f_unit="hz").write_touchstone(str(p))

    monkeypatch.setattr(QFileDialog, "getOpenFileNames", staticmethod(lambda *a, **k: ([str(u1), str(u2)], "")))
    monkeypatch.setattr(MultiFilePairDialog, "exec", lambda self: int(QDialog.DialogCode.Accepted))

    win._on_load_single_file()
    assert win.tasks.wait_all(30)
    assert win.dataset is not None
    assert win.dataset.n_channels == 2
    assert len(win.sparam_panel.entries) == 2

    win.close()
    text = _log_text(log_file)
    assert "Uncaught" not in text and "ERROR" not in text, text


def test_plot_pop_out_fullscreen_and_dock_back(qapp, log_file):
    from mwi_lab.gui.app import MWILabMainWindow
    from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers

    win = MWILabMainWindow()
    win.resize(1380, 860)
    win.show()
    ds = simulate_point_scatterers([PointScatterer(0.02, -0.01)], n_antennas=16)
    win._set_dataset(ds)

    # 1. MarkerPlotWidget inside QBoxLayout card (DSP Toolbox Time plot)
    win.tabs.setCurrentIndex(win.stack.indexOf(win.dsp_panel))
    win.dsp_panel.recompute()
    plt = win.dsp_panel.plot_time
    orig_parent = plt.parentWidget()
    assert not plt.is_detached()

    plt.pop_out()
    qapp.processEvents()
    assert plt.is_detached()
    assert plt._detach._floating is not None
    # Toggling fullscreen works while detached
    plt.toggle_fullscreen()
    qapp.processEvents()
    assert plt._detach._floating.isFullScreen()
    plt.toggle_fullscreen()
    qapp.processEvents()
    assert not plt._detach._floating.isFullScreen()

    # Markers & recompute still work while popped out
    plt.add_marker(1.0)
    assert len(plt.markers) == 1

    # Docking back restores original parent layout
    plt.dock_back()
    qapp.processEvents()
    assert not plt.is_detached()
    assert plt.parentWidget() is orig_parent

    # 2. MarkerPlotWidget inside QGridLayout (TissuePanel spectra)
    win.tabs.setCurrentIndex(win.stack.indexOf(win.tissue_panel))
    tp_plt = win.tissue_panel.plot_eps
    tp_parent = tp_plt.parentWidget()
    tp_plt.pop_out(fullscreen=True)
    qapp.processEvents()
    assert tp_plt.is_detached()
    tp_plt._detach._floating.close()
    qapp.processEvents()
    assert not tp_plt.is_detached()
    assert tp_plt.parentWidget() is tp_parent

    # 3. ImageMarkerWidget (AlgorithmsPanel)
    img_w = win.algorithms_panel.img_view
    img_parent = img_w.parentWidget()
    img_w._detach.pop_out()
    qapp.processEvents()
    assert img_w._detach.is_detached()
    img_w._detach.dock_back()
    qapp.processEvents()
    assert not img_w._detach.is_detached()
    assert img_w.parentWidget() is img_parent

    win.close()
    text = _log_text(log_file)
    assert "Uncaught" not in text and "ERROR" not in text, text



