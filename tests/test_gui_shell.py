"""Tests for the Phase 3 shell: activity bar, workspaces, document area, docks."""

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


def test_ctrl_1_to_7_switch_workspaces(main_window):
    from mwi_lab.gui.shell import WORKSPACES

    win = main_window
    for ws in WORKSPACES:
        win.shell.activity_bar.workspace_requested.emit(ws.id)
        assert win.shell.current_workspace == ws.id
        assert win.shell.workspace_stack.currentWidget() is win.shell.tab_widgets[ws.id]


def test_every_legacy_page_is_reachable(main_window):
    win = main_window
    for idx in range(win.tabs.count()):
        win.tabs.setCurrentIndex(idx)
        assert win.tabs.currentIndex() == idx
        panel = win.stack.widget(idx)
        assert panel is not None
        workspace_id, tab_index = win.shell.tab_location_by_legacy_index[idx]
        tabs = win.shell.tab_widgets[workspace_id]
        assert tabs.currentIndex() == tab_index
        assert tabs.widget(tab_index) is panel


def test_reset_layout_restores_visible_docks(main_window):
    # The window is never shown in this offscreen fixture, so `isVisible()`
    # is always False regardless of `setVisible`; `isHidden()` reflects the
    # widget's own explicit hidden flag instead of ancestor visibility.
    win = main_window
    win.dock_project.setVisible(False)
    win.dock_properties.setVisible(False)
    win.dock_console.setVisible(False)

    win._on_reset_layout()

    assert not win.dock_project.isHidden()
    assert not win.dock_properties.isHidden()
    assert not win.dock_console.isHidden()


def test_activity_bar_has_one_button_per_workspace(main_window):
    from mwi_lab.gui.shell import WORKSPACES

    win = main_window
    assert len(win.shell.activity_bar._buttons) == len(WORKSPACES)


def test_geometry_step_is_green_only_with_positions_from_a_file_or_the_user():
    """The program never guesses a ring, so a scan without positions leaves the step open."""
    from types import SimpleNamespace

    from mwi_lab.gui.shell.stepper import compute_steps

    ds = SimpleNamespace(name="scan", antenna_positions=None, time_signals=None, reference_S=None)
    state = SimpleNamespace(dataset=ds, last_result=None, undo_stack=[])
    step = next(s for s in compute_steps(state, False, 0, "Valid") if s.id == "geometry")
    assert step.state != "done"
    step = next(s for s in compute_steps(state, True, 0, "Valid") if s.id == "geometry")
    assert step.state == "done" and "entered by you" in step.tooltip
