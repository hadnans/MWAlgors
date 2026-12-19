"""Status bar, toasts and long-task UX (GUI Redesign Phase 8)."""

from __future__ import annotations

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture()
def win(qapp):
    from mwi_lab.gui.app import MWILabMainWindow

    w = MWILabMainWindow()
    w.show()
    yield w
    w.close()


def test_status_bar_attributes_and_led(win):
    sb = win.status_bar
    for name in ("lbl_status_msg", "lbl_sb_cursor", "lbl_sb_dataset", "progress_bar"):
        assert getattr(win, name) is getattr(sb, name)
    assert (sb.progress_bar.minimum(), sb.progress_bar.maximum()) == (0, 100)
    sb.set_state("busy")
    assert sb.led.property("state") == "busy"
    sb.set_state("bogus")
    assert sb.led.property("state") == "ready"


def test_real_progress_and_led_during_task(win):
    seen = []

    def work(task_context):
        task_context.progress(40, "half")
        time.sleep(0.05)
        return 1

    win._run_async(work, lambda r: None, label="t")
    assert win.status_bar.led.property("state") == "busy"
    win.tasks.task_progress.connect(lambda _t, p, _m: seen.append(win.progress_bar.value()))
    assert win.tasks.wait_all(5.0)
    assert win.status_bar.led.property("state") == "ready"
    assert not win.progress_bar.isVisible()


def test_error_sets_led_red(win, monkeypatch):
    monkeypatch.setattr(win, "_show_error", lambda *a: None)

    def boom():
        raise RuntimeError("x")

    win._run_async(boom, lambda r: None, label="boom")
    assert win.tasks.wait_all(5.0)
    assert win.status_bar.led.property("state") == "error"


def test_toast_auto_closes_and_action(win):
    from mwi_lab.gui.shell import Toast

    hit = []
    t = Toast.show_toast(win, "done", "Show log", lambda: hit.append(1), timeout_ms=50)
    assert t.isVisible() and t.btn_action is not None
    t.btn_action.click()
    assert hit == [1]
    t2 = Toast.show_toast(win, "again", timeout_ms=50)
    assert t2.isVisible()
    deadline = time.time() + 2
    from PySide6.QtCore import QCoreApplication

    while getattr(win, "_active_toast", None) is not None and time.time() < deadline:
        QCoreApplication.processEvents()
        time.sleep(0.01)
    assert getattr(win, "_active_toast", None) is None


def test_slow_task_shows_toast_and_task_row(win):
    win._run_async(lambda: time.sleep(2.2), lambda r: None, label="slow task...")
    assert win.tasks.wait_all(10.0)
    assert getattr(win, "_active_toast", None) is not None
    assert "slow task" in win._active_toast.lbl.text()
    assert win.tbl_tasks.columnCount() == 6
    assert win.tbl_tasks.item(0, 4).text().endswith(" s")
    assert win.tbl_tasks.cellWidget(0, 5) is not None


def test_window_title_and_modified(win):
    assert "[*]" in win.windowTitle() and win.windowTitle().startswith("mwi_lab")
    win._on_generate_point_scatterer()
    win.tasks.wait_all(30.0)
    assert win.dataset is not None
    assert win.dataset.name in win.windowTitle()
    assert win.isWindowModified()
