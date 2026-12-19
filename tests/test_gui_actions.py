"""Tests for the action registry (GUI Redesign Phase 2)."""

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


def test_action_ids_are_unique():
    from mwi_lab.gui.shell import DEFAULT_ACTIONS

    ids = [spec.id for spec in DEFAULT_ACTIONS]
    assert len(ids) == len(set(ids))


def test_every_handler_exists_on_window(main_window):
    from mwi_lab.gui.shell import DEFAULT_ACTIONS

    for spec in DEFAULT_ACTIONS:
        assert hasattr(main_window, spec.handler), f"{spec.id}: no handler {spec.handler!r} on window"
        assert callable(getattr(main_window, spec.handler))


def test_no_duplicate_shortcuts():
    from mwi_lab.gui.shell import DEFAULT_ACTIONS

    shortcuts = [spec.shortcut for spec in DEFAULT_ACTIONS if spec.shortcut]
    assert len(shortcuts) == len(set(shortcuts)), f"Duplicate shortcuts: {shortcuts}"


def test_imaging_run_gated_by_dataset(main_window, qapp):
    registry = main_window.action_registry
    registry.refresh_enabled(main_window._capability_flags())
    assert registry.qaction("imaging.run").isEnabled() is False

    main_window._on_generate_point_scatterer()
    assert main_window.tasks.wait_all(60)
    assert registry.qaction("imaging.run").isEnabled() is True


def test_registry_qaction_and_all(main_window):
    registry = main_window.action_registry
    spec, action = next(iter(registry.all()))
    assert registry.qaction(spec.id) is action
    assert registry.spec(spec.id) is spec


def test_by_category_matches_default_actions(main_window):
    from mwi_lab.gui.shell import DEFAULT_ACTIONS

    registry = main_window.action_registry
    for category in {spec.category for spec in DEFAULT_ACTIONS}:
        expected = [spec.id for spec in DEFAULT_ACTIONS if spec.category == category]
        actual_texts = [a.text() for a in registry.by_category(category)]
        assert len(actual_texts) == len(expected)
