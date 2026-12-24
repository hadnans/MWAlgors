"""GUI: task-oriented algorithm browser, all algorithm kinds, legend/markers, PSF tab."""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture()
def win(qapp):
    from mwi_lab.gui.app import MWILabMainWindow
    from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers

    w = MWILabMainWindow()
    w._set_dataset(simulate_point_scatterers([PointScatterer(0.01, 0.02)], n_antennas=16, n_freq=64))
    yield w
    w.close()


def test_format_si_engineering_units():
    from mwi_lab.gui.plotting import format_si

    assert format_si(8.74e-11, "s") == "87.4 ps"
    assert format_si(2.45, "GHz") == "2.45 GHz"
    assert format_si(-18.6, "dB") == "-18.60 dB"
    assert format_si(float("nan"), "m") == "—"


def test_legend_click_toggles_curve(qapp):
    from mwi_lab.gui.plotting import MarkerPlotWidget

    p = MarkerPlotWidget(x_unit="GHz", y_unit="dB")
    x = np.linspace(1, 3, 50)
    for i in range(6):
        p.plot_curve(x, x * i, f"c{i}")
    assert p.legend.columnCount == 2  # auto columns for >4 curves
    item = p._curves["c0"].item
    item.setVisible(False)
    p._on_legend_sample_clicked(item)
    assert p._curves["c0"].visible is False
    p.show_all_curves()
    assert all(c.visible for c in p._curves.values())
    # marker chips never overlap: two markers at the same x go to different rows
    a = p.add_marker(2.0)
    b = p.add_marker(2.0)
    assert a.label.pos().y() != b.label.pos().y()


def test_browser_groups_by_role_and_filters_by_lane(win):
    ap = win.algorithms_panel
    ap.cb_task.setCurrentIndex(ap.cb_task.findText("All algorithms"))
    roles = [ap.tree_algos.topLevelItem(i).text(0) for i in range(ap.tree_algos.topLevelItemCount())]
    assert any(r.startswith("Imaging") for r in roles) and any(r.startswith("Regularized") for r in roles)
    ap.cb_category.setCurrentIndex(ap.cb_category.findData("time_traces"))
    lanes = {
        ap.tree_algos.topLevelItem(i).child(j).text(1)
        for i in range(ap.tree_algos.topLevelItemCount())
        for j in range(ap.tree_algos.topLevelItem(i).childCount())
    }
    assert lanes == {"Time traces s(t)"}
    ap.cb_category.setCurrentIndex(0)
    # selecting shows ParamSpec-typed widgets with units and the badge strip
    ap.cb_algo.setCurrentIndex(ap.cb_algo.findData("dmas"))
    assert "complex_mode" in ap._param_widgets
    assert "Input: Time traces" in ap.lbl_badges.text()


def test_transform_and_analysis_kinds_run_from_gui(win):
    ap = win.algorithms_panel
    win._on_freq_to_time()  # background subtraction reads time traces s(t)
    n0 = len(win.dataset.processing_history)
    ap.cb_algo.setCurrentIndex(ap.cb_algo.findData("background_subtraction"))
    win._on_run_algorithm()
    assert win.tasks.wait_all(60)
    assert len(win.dataset.processing_history) == n0 + 1

    ap.cb_algo.setCurrentIndex(ap.cb_algo.findData("tdr"))
    win._on_run_algorithm()
    assert win.tasks.wait_all(60)
    assert ap.result_stack.currentWidget() is ap.plot_analysis
    assert ap.plot_analysis.curve_names()


def test_psf_tab_computes_theory_table(win, qapp):
    pp = win.psf_panel
    pp._run_async = None  # synchronous for the test
    pp.select("bpa")
    pp.compute()
    assert pp.last is not None and pp.last.algorithm_id == "bpa"
    assert pp.tbl.rowCount() >= 5
    assert np.isfinite(pp.last.measured["axial_fwhm_m"])
    assert "Linear PSF" in pp.lbl_banner.text()
