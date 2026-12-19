"""Compatibility surface test for MWILabMainWindow (GUI Redesign Section 3)."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")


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


PANEL_ATTRS = (
    "data_panel",
    "sparam_panel",
    "validation_panel",
    "tissue_panel",
    "preprocessing_panel",
    "dsp_panel",
    "geometry_panel",
    "algorithms_panel",
    "psf_panel",
    "pipelines_panel",
    "comparison_panel",
    "optimization_panel",
    "mldl_panel",
    "recommender_panel",
    "export_panel",
)

STATE_ATTRS = (
    "state",
    "dataset",
    "raw_dataset",
    "last_result",
    "tasks",
    "current_theme",
)

HANDLER_ATTRS = (
    "_on_run_algorithm",
    "_on_algo_changed",
    "_on_undo_step",
    "_on_toggle_theme",
    "_on_freq_to_time",
    "_on_apply_window",
    "_on_generate_point_scatterer",
    "_on_validate_pipeline",
    "_on_recommend",
    "_set_dataset",
    "_all_marker_plots",
)

WIDGET_ALIAS_ATTRS = (
    "tbl_validation",
    "txt_edu",
    "txt_pipeline_log",
    "txt_rec",
)


def test_compat_surface_navigation(main_window):
    win = main_window
    assert win.tabs.count() == 15
    assert callable(win.tabs.currentIndex)
    assert callable(win.tabs.setCurrentIndex)
    assert callable(win.stack.indexOf)
    assert callable(win.stack.widget)

    for idx, attr in enumerate(PANEL_ATTRS):
        panel = getattr(win, attr)
        assert win.stack.widget(idx) is panel
        assert win.stack.indexOf(panel) == idx


def test_compat_surface_panels_and_children(main_window):
    win = main_window
    for attr in PANEL_ATTRS:
        assert hasattr(win, attr), f"Missing panel attribute: {attr}"

    assert hasattr(win.algorithms_panel, "cb_algo")
    assert hasattr(win.algorithms_panel, "btn_run")
    assert hasattr(win.dsp_panel, "chk_gate")
    assert hasattr(win.geometry_panel, "sp_nx")


def test_compat_surface_tabs_select_workspace(main_window):
    win = main_window
    win.tabs.setCurrentIndex(7)
    assert win.stack.widget(7) is win.algorithms_panel
    assert win.shell.current_workspace == "imaging"


def test_compat_surface_state_handlers_and_aliases(main_window):
    win = main_window
    for attr in STATE_ATTRS:
        assert hasattr(win, attr), f"Missing state attribute: {attr}"

    for attr in HANDLER_ATTRS:
        assert callable(getattr(win, attr, None)), f"Missing callable handler: {attr}"

    for attr in WIDGET_ALIAS_ATTRS:
        assert hasattr(win, attr), f"Missing compatibility alias: {attr}"
