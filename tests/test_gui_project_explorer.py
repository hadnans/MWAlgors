"""Tests for the Phase 4 project explorer, History and Problems views."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture()
def win(qapp):
    from mwi_lab.gui.app import MWILabMainWindow

    w = MWILabMainWindow(initial_theme="dark")
    yield w
    w.close()


def _group(model, title):
    for i in range(model.rowCount()):
        it = model.item(i)
        if it.text() == title:
            return it
    raise AssertionError(title)


def _load_demo(win):
    from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers

    ds = simulate_point_scatterers([PointScatterer(x=0.01, y=0.02)], n_antennas=8, measurement_mode="monostatic", snr_db=40)
    win._set_dataset(ds)
    return ds


def test_tree_tracks_steps_revert_and_results(win):
    model = win.project_model
    _load_demo(win)
    raw = _group(model, "Datasets").child(0)
    assert raw is not None
    n0 = raw.rowCount()

    win._on_apply_window()
    win._on_freq_to_time()
    raw = _group(model, "Datasets").child(0)
    assert raw.rowCount() == n0 + 2
    assert win.history_view.table.rowCount() == n0 + 2

    aid = next(k for k in win.registry if "das" in k.lower())
    rec = win.experiment_mgr.run_and_record(win.dataset, win._current_domain(), aid, context=dict(win.context_flags))
    win._apply_algo_record(rec, win.dataset)
    assert _group(model, "Results").rowCount() == 1

    assert win.state.revert_to(1)
    raw = _group(model, "Datasets").child(0)
    assert raw.rowCount() == n0 + 1
    assert win.state.redo_stack  # revert is redoable
    assert not win.state.revert_to(5)
    assert _group(model, "Results").rowCount() == 1

    win._on_delete_project_result(rec)
    model.rebuild()
    assert _group(model, "Results").rowCount() == 0


def test_explorer_revert_row_and_problems(win):
    _load_demo(win)
    win._on_apply_window()
    win._on_freq_to_time()
    n = len(win.dataset.processing_history)
    first_step_row = n - 2
    assert win.project_explorer.revert_to_row(first_step_row, ask=False)
    assert len(win.dataset.processing_history) == n - 1
    assert win.problems_view.table.rowCount() == len(win.validation_panel._checks)
