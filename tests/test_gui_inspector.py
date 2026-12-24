"""Phase 5: properties inspector hosts the active page's parameter form."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")


@pytest.fixture(scope="module")
def win():
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    from mwi_lab.gui.app import MWILabMainWindow

    w = MWILabMainWindow(initial_theme="dark")
    yield w
    w.close()


def _is_inside(widget, dock) -> bool:
    p = widget
    while p is not None:
        if p is dock:
            return True
        p = p.parentWidget()
    return False


def test_algorithms_page_keeps_run_and_settings_on_the_page(win):
    """Settings and Run stay next to the list; the dock only explains the algorithm."""
    ap = win.algorithms_panel
    win.tabs.setCurrentIndex(win.stack.indexOf(ap))
    for widget in (ap.btn_run, ap.btn_cancel, ap.param_form_host, ap.txt_params):
        assert _is_inside(widget, ap) and not _is_inside(widget, win.dock_properties)
    assert _is_inside(ap.txt_edu, win.dock_properties)
    assert win.property_inspector.current_widget() is ap.properties_widget()


@pytest.mark.parametrize("attr", ["preprocessing_panel", "dsp_panel", "psf_panel", "geometry_panel"])
def test_other_panels_provide_properties(win, attr):
    panel = getattr(win, attr)
    win.tabs.setCurrentIndex(win.stack.indexOf(panel))
    assert panel.properties_widget() is not None
    assert win.property_inspector.current_widget() is panel.properties_widget()


def test_page_without_properties_shows_summary(win):
    win.tabs.setCurrentIndex(win.stack.indexOf(win.export_panel))
    assert win.property_inspector.current_widget() is win.property_inspector._summary_page


def test_form_row_builds_label_unit_and_help():
    from PySide6.QtWidgets import QApplication, QDoubleSpinBox, QFormLayout, QWidget

    QApplication.instance() or QApplication([])
    from mwi_lab.gui.widgets import add_form_row

    host = QWidget()
    form = QFormLayout(host)
    sp = QDoubleSpinBox()
    row = add_form_row(form, "Gate & Start", sp, unit="ns", help="Start of gate")
    assert row.label.text() == "Gate && Start:"
    assert sp.toolTip() == "Start of gate"
