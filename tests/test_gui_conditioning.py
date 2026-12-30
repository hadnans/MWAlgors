"""'Clean and calibrate' tab of the Preprocessing page."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication
from test_sparam_conditioning import _ring

from mwi_lab.gui.app import MWILabMainWindow
from mwi_lab.preprocessing.reference import subtract_background


@pytest.fixture(scope="module")
def win():
    app = QApplication.instance() or QApplication([])
    w = MWILabMainWindow()
    w.show()
    yield w
    w.tasks.wait_all(10)
    w.close()
    app.processEvents()


def _settle(w) -> None:
    for _ in range(3):
        w.tasks.wait_all(60)
        QApplication.processEvents()


def _load(w, ds):
    w.state.set_dataset(ds)
    w.tabs.setCurrentIndex(4)
    view = w.preprocessing_panel.conditioning
    w.preprocessing_panel.center_tabs.setCurrentWidget(view)
    _settle(w)
    return view


def test_preview_does_not_change_the_data_and_apply_is_one_undo_step(win) -> None:
    ds, _ = _ring(noise=0.002)
    view = _load(win, ds)
    assert {s.op for s in view.chosen()} == {"system_cal", "keep_delays"}
    assert "true time" in view.findings.text()
    np.testing.assert_array_equal(win.dataset.S, ds.S)
    depth = len(win.dataset_undo_stack)
    view.btn_apply.click()
    _settle(win)
    assert any(h.startswith("calibrate_system") for h in win.dataset.processing_history)
    assert len(win.dataset_undo_stack) == depth + 1
    np.testing.assert_array_equal(win.raw_dataset.S, ds.S)
    win._on_undo_step()
    _settle(win)
    np.testing.assert_array_equal(win.dataset.S, ds.S)


def test_ticks_update_the_preview(win) -> None:
    ds, _ = _ring(noise=0.002)
    view = _load(win, ds)
    for box, s in view.checks:
        if s.op == "system_cal":
            box.setChecked(False)
    _settle(win)
    assert "true time" not in view.findings.text()
    assert [s.op for s in view.chosen()] == ["keep_delays"]


def test_steps_go_before_a_time_conversion_that_is_already_there(win) -> None:
    from mwi_lab.pipelines.recipe import Step

    ds, _ = _ring(noise=0.002)
    view = _load(win, ds)
    win._apply_steps(Step("to_time", {}))
    _settle(win)
    view.btn_apply.click()
    _settle(win)
    ops = [s.op for s in win.state.recipe()]
    assert ops.index("system_cal") < ops.index("to_time") and ops.index("keep_delays") < ops.index("to_time")
    assert win.dataset.time_signals is not None


def test_scan_without_an_empty_scan_says_what_is_missing(win) -> None:
    ds, _ = _ring()
    ds.reference_S = None
    view = _load(win, ds)
    box = next(b for b, s in view.checks if s.op == "system_cal")
    assert not box.isEnabled() and not view.chk_object.isEnabled()
    assert not view.chk_object.isChecked()
