"""A data change redraws the visible page only, and undo of large scans does not fill the memory."""

import os
import re

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import mwi_lab.gui.state as state_module  # noqa: E402
from mwi_lab.core.fingerprint import dataset_fingerprint  # noqa: E402
from mwi_lab.gui.state import dataset_bytes  # noqa: E402
from mwi_lab.pipelines.recipe import Step  # noqa: E402
from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def win(qapp):
    from mwi_lab.gui.app import MWILabMainWindow
    from mwi_lab.gui.shell.layout_store import LayoutStore

    LayoutStore().clear()
    w = MWILabMainWindow()
    yield w
    w.tasks.wait_all(timeout_s=30.0)
    w.setWindowModified(False)
    w.close()


def scan(x=0.02):
    return simulate_point_scatterers([PointScatterer(x, -0.015)], n_antennas=8, n_freq=51, measurement_mode="multistatic")


def test_other_pages_follow_when_they_are_shown(qapp, win):
    win.show()
    win._goto_page("imaging.algorithms")
    qapp.processEvents()
    win._set_dataset(scan())
    win._set_dataset(scan(0.03))
    qapp.processEvents()
    assert win.sparam_panel in win._stale_pages and win.algorithms_panel not in win._stale_pages
    assert win.geometry_panel._last_dataset is win.dataset  # runs use the area that fits the new data
    assert win.sparam_panel.dataset is not win.dataset

    win.tabs.setCurrentIndex(win.stack.indexOf(win.sparam_panel))
    qapp.processEvents()
    assert win.sparam_panel.isVisible() and win.sparam_panel not in win._stale_pages
    assert win.sparam_panel.dataset is win.dataset
    win._refresh_hidden_pages()
    assert not win._stale_pages and win.dsp_panel.dataset is win.dataset


def test_a_hidden_window_updates_every_page_at_once(win):
    win._set_dataset(scan())
    assert not win._stale_pages and win.dsp_panel.dataset is win.dataset


def test_the_data_are_hashed_once_per_change(win, monkeypatch):
    calls = []
    monkeypatch.setattr(state_module, "dataset_fingerprint", lambda ds: calls.append(1) or dataset_fingerprint(ds))
    win._set_dataset(scan())
    first = win.state.dataset_hash()
    before = len(calls)
    assert win.state.dataset_hash() == first and len(calls) == before
    win._apply_steps(Step("crop", {"f_min_ghz": 2.0, "f_max_ghz": 5.0}))
    assert win.state.dataset_hash() != first


def test_old_undo_steps_of_a_large_scan_are_rebuilt_exactly(win, monkeypatch):
    win._set_dataset(scan())
    one = dataset_bytes(win.dataset)
    monkeypatch.setattr(state_module, "UNDO_BYTES", 4 * one)  # this small scan now counts as a large one
    prints = [win.state.dataset_hash()]
    for i in range(8):
        win._apply_steps(Step("medium", {"er": 1.5 + i}))
        prints.append(win.state.dataset_hash())
    copies = [dataset_bytes(ds) for ds in win.state.undo_stack]
    assert sum(copies) <= 4 * one and all(copies[-3:]) and not any(copies[:4])
    for expected in reversed(prints[:-1]):
        assert win.state.undo()
        assert win.state.dataset_hash() == expected and win.dataset.S is not None
    for expected in prints[1:]:
        assert win.state.redo()
        assert win.state.dataset_hash() == expected
    assert win.state.revert_to(1) and win.state.dataset_hash() == prints[1]
    assert np.isfinite(win.dataset.S).all()


def test_markers_survive_the_late_refresh(qapp, win):
    win._set_dataset(scan())
    win.show()
    win._goto_page("imaging.algorithms")
    qapp.processEvents()
    plot = win.sparam_panel.plot_s21
    plot.add_marker(3e9)
    kept = len(plot.markers)
    assert kept == 1
    win._stale_pages.add(win.sparam_panel)
    win.tabs.setCurrentIndex(win.stack.indexOf(win.sparam_panel))
    qapp.processEvents()
    assert win.sparam_panel not in win._stale_pages and len(plot.markers) == kept


def marker_rows(w):
    QTest.qWait(150)  # the list follows the plots 20 times a second
    t = w.marker_table
    rows = [[t.item(r, c).text() if t.item(r, c) else "" for c in range(t.columnCount())] for r in range(t.rowCount())]
    return [re.sub(r"\bM\d+\b", "M", " | ".join(row)) for row in rows]


def test_markers_of_a_closed_page_follow_the_data_and_a_session(qapp, win, tmp_path):
    from mwi_lab.gui.session import save_session

    win._set_dataset(scan())
    win.show()
    win._goto_page("data.sparams")
    qapp.processEvents()
    plot = win.sparam_panel.plot_s21
    plot.add_marker(float(next(iter(plot._curves.values())).x[10]))
    before = marker_rows(win)
    win._goto_page("imaging.algorithms")
    win._on_apply_window()  # the page is closed, but the list at the side still shows its marker
    closed = marker_rows(win)
    assert closed != before and len(closed) == len(before)
    win._goto_page("data.sparams")
    qapp.processEvents()
    assert marker_rows(win) == closed

    path = save_session(tmp_path / "a.mwisession", win.state, win._all_marker_plots(), extra=win._session_extra())
    win._goto_page("imaging.algorithms")
    plot.remove_markers()
    win._set_dataset(scan(x=-0.03))
    win._open_session_file(path)
    assert marker_rows(win) == closed


def test_a_plot_in_its_own_window_follows_the_data(qapp, win):
    win._set_dataset(scan())
    win.show()
    win._goto_page("data.sparams")
    qapp.processEvents()
    plot = win.sparam_panel.plot_s21
    plot.pop_out()
    win._goto_page("imaging.geometry")
    win.geometry_panel.plot_geom._detach_ctrl.pop_out()
    win._goto_page("imaging.algorithms")
    qapp.processEvents()
    assert plot.isVisible() and not win.sparam_panel.isVisible()
    old = next(iter(plot._curves.values())).y.copy()
    win._on_apply_window()
    assert not np.array_equal(next(iter(plot._curves.values())).y, old)
    assert win.geometry_panel not in win._stale_pages and win.dsp_panel in win._stale_pages


def test_the_inputs_of_preprocessing_follow_at_once(qapp, win):
    win._set_dataset(scan())
    win.show()
    win._goto_page("imaging.algorithms")
    qapp.processEvents()
    win._apply_steps(Step("medium", {"er": 7.0}))
    assert win.preprocessing_panel.sp_er_bg.value() == pytest.approx(7.0)
