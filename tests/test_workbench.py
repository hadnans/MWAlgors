"""The Workbench page: the recipe on screen, edits, refusals, the shared image and the signal preview."""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from mwi_lab.gui.panels.workbench_panel import IMAGE, NEW, STEP
from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers


@pytest.fixture(scope="module")
def shared():
    app = QApplication.instance() or QApplication([])
    from mwi_lab.gui.app import MWILabMainWindow

    w = MWILabMainWindow(initial_theme="dark")
    w.geometry_panel.sp_nx.setValue(21)
    w.geometry_panel.sp_ny.setValue(21)
    w._test_app = app
    yield w
    w.setWindowModified(False)
    w.close()


@pytest.fixture()
def win(shared):
    shared._goto_page("workbench.recipe")
    shared.workbench_panel.chk_live.setChecked(False)
    shared.workbench_panel.tabs.setCurrentIndex(0)
    shared._on_workbench_algorithm("das")
    shared._set_dataset(simulate_point_scatterers([PointScatterer(0.02, -0.01)], n_antennas=8, n_freq=64))
    return shared


def _wait(w):
    for _ in range(20):
        w.tasks.wait_all(timeout_s=60.0)
        w._test_app.processEvents()
        if not w.tasks.active_count():
            break
    w._test_app.processEvents()


def _add(w, op, **values):
    wb = w.workbench_panel
    wb.start_new_step(op)
    assert wb._selected_key()[0] == NEW
    for k, v in values.items():
        field = wb.form.widget(k)
        getattr(field, "setValue", getattr(field, "setCurrentText", getattr(field, "setText", None)))(v)
    wb._apply()
    _wait(w)


def _ops(w):
    return [s.op for s in w.state.recipe()]


def _rows(w):
    lst = w.workbench_panel.lst
    return [lst.item(i).text().split("\n")[0] for i in range(lst.count())]


def test_steps_are_added_where_they_belong_and_listed(win):
    _add(win, "to_time")
    _add(win, "medium", er=2.0)
    _add(win, "gate", t_start_ns=0.3, t_stop_ns=4.0)
    assert _ops(win) == ["medium", "to_time", "gate"]
    assert _rows(win) == ["Scan", "Medium", "To time", "Time gate", "Image"]
    assert win.workbench_panel._selected_key()[0] == STEP
    assert win.dataset.permittivity_bg == 2.0
    assert win.raw_dataset.permittivity_bg == 1.0


def test_edit_switch_off_move_remove_and_undo(win):
    wb = win.workbench_panel
    _add(win, "medium", er=2.0)
    _add(win, "normalize")
    uid = win.state.recipe()[0].uid
    wb.select_step(uid)
    assert not wb.btn_apply.isEnabled()
    wb.form.widget("er").setValue(5.0)
    assert wb.btn_apply.isEnabled()
    wb._apply()
    _wait(win)
    assert win.dataset.permittivity_bg == 5.0
    assert wb._selected_key() == (STEP, uid)  # the selection survives the edit

    wb.lst.item(2).setCheckState(Qt.CheckState.Unchecked)
    _wait(win)
    assert [s.enabled for s in win.state.recipe()] == [True, False]
    assert not any("normalize" in h for h in win.dataset.processing_history)
    wb.select_step(uid)
    wb._move(1)
    _wait(win)
    assert _ops(win) == ["normalize", "medium"]
    wb._remove()
    _wait(win)
    assert _ops(win) == ["normalize"] and win.dataset.permittivity_bg == 1.0
    win._on_undo_step()
    assert _ops(win) == ["normalize", "medium"] == [s.op for s in wb._steps]


def test_a_change_that_cannot_run_is_refused_with_a_reason(win):
    wb = win.workbench_panel
    before = win.state.dataset_hash()
    _add(win, "gate")  # there are no time signals yet
    assert _ops(win) == [] and win.state.dataset_hash() == before
    assert not wb.lbl_error.isHidden() and wb.lbl_error.text().startswith("Not changed. Time gate:")
    assert wb._selected_key()[0] == NEW  # what was typed is still there
    assert wb.lst.isEnabled()
    wb._discard()
    assert NEW not in [wb.lst.item(i).data(Qt.ItemDataRole.UserRole)[0] for i in range(wb.lst.count())]

    _add(win, "to_time")
    _add(win, "gate", t_start_ns=0.3, t_stop_ns=4.0)
    wb.lst.item(1).setCheckState(Qt.CheckState.Unchecked)  # the gate needs it
    _wait(win)
    assert [s.enabled for s in win.state.recipe()] == [True, True]
    assert wb.lst.item(1).checkState() == Qt.CheckState.Checked


def test_a_step_kept_from_another_page_locks_the_ones_before_it(win):
    wb = win.workbench_panel
    _add(win, "medium", er=2.0)
    changed = win.dataset.copy()
    changed.S = changed.S * 0.5
    changed.processing_history.append("my_calibration()")
    win._push_dataset_step(changed)
    wb.select_step(win.state.recipe()[0].uid)
    assert not wb.form.isEnabled() and not wb.btn_remove.isEnabled()
    assert not wb.lst.item(1).flags() & Qt.ItemFlag.ItemIsUserCheckable
    wb.select_step(win.state.recipe()[1].uid)
    assert wb.btn_remove.isEnabled() and not wb.btn_up.isEnabled()
    _add(win, "normalize")
    assert [s.op for s in win.state.recipe()] == ["medium", "fixed", "normalize"]


def test_image_is_shared_with_the_algorithms_page_and_marked_when_old(win):
    wb = win.workbench_panel
    wb._fill_list((IMAGE, ""))
    wb.btn_run.click()
    _wait(win)
    assert win.shell.current_workspace == "workbench"  # Run stays on this page
    assert _ops(win) == ["to_time"]  # the automatic conversion is visible as a step
    np.testing.assert_array_equal(wb.img_view._data, win.algorithms_panel.img_view._data)
    assert "Position error" in wb.lbl_metrics.text() and wb.lbl_stale.isHidden()

    _add(win, "medium", er=3.0)
    assert not wb.lbl_stale.isHidden()
    wb.btn_run.click()
    _wait(win)
    assert wb.lbl_stale.isHidden()
    wb.sp_floor.setValue(-20.0)
    assert win.algorithms_panel.sp_db_floor.value() == -20.0
    wb.sp_floor.setValue(-35.0)

    win._on_workbench_algorithm("dmas")
    assert win.algorithms_panel.current_id() == "dmas" and not wb.lbl_stale.isHidden()
    win._refresh_stepper()
    assert not wb.lbl_stale.isHidden()


def test_changes_make_the_image_again_when_switched_on(win):
    wb = win.workbench_panel
    win._on_run_algorithm()
    _wait(win)
    old = win.last_result
    wb.chk_live.setChecked(True)
    _add(win, "medium", er=3.0)
    # On a busy computer the 50 ms can be over already; then the run has started, and the signal below does nothing.
    assert wb._live.isActive() or win._algorithm_running() or win.last_result is not old
    wb._live.stop()
    wb._live.timeout.emit()
    _wait(win)
    assert win.last_result is not old and not win.state.result_is_stale()
    win._goto_page("data.import")
    win._on_undo_step()
    assert not wb._live.isActive()  # only while the page is open


def test_signals_before_and_after_a_step(win):
    wb = win.workbench_panel
    _add(win, "to_time")
    _add(win, "gate", t_start_ns=0.3, t_stop_ns=1.0)
    wb.tabs.setCurrentIndex(1)
    _wait(win)
    assert wb.plot.curve_names() == ["Before", "After"]
    wb.select_step(win.state.recipe()[0].uid)
    _wait(win)
    assert wb.plot.curve_names() == ["Signal"]  # frequency before, time after
    wb.sp_channel.setValue(3)
    assert wb.plot.curve_names() == ["Signal"]


def test_the_page_makes_room_and_gives_the_bars_back(win):
    assert win.stepper_toolbar.isHidden() and win.dock_properties.isHidden()
    win._goto_page("data.import")
    assert not win.stepper_toolbar.isHidden() and not win.next_step_toolbar.isHidden()
    assert not win.dock_properties.isHidden()
    win._goto_page("imaging.algorithms")  # the picture first: this page puts them away too
    assert win.stepper_toolbar.isHidden() and win.dock_properties.isHidden()
    assert win.tabs.count() == 15


def test_closing_a_scan_shows_the_start_message(win):
    _add(win, "medium", er=2.0)
    win._on_clear_uploaded_file()
    assert not win.workbench_panel.empty.isHidden() and win.workbench_panel.split.isHidden()
    win._on_undo_step()
    assert _ops(win) == ["medium"] and win.workbench_panel.empty.isHidden()
