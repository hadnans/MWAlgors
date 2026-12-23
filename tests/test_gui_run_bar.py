"""The Algorithms page has its own Run button that says what it will do and why it cannot run."""

from __future__ import annotations

import os
import threading

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def win(tmp_path_factory):
    from PySide6.QtWidgets import QApplication

    from mwi_lab.gui.app import MWILabMainWindow

    app = QApplication.instance() or QApplication([])
    w = MWILabMainWindow()
    w.show()
    w._goto_page("imaging.algorithms")
    app.processEvents()
    yield w
    w.close()


@pytest.fixture()
def scan(win, tmp_path):
    """Three antennas, each pair measured one way."""
    from mwi_lab.io.multi_s2p import assemble_multi_s2p
    from mwi_lab.synthetic.demo_vna import write_demo_scan

    write_demo_scan(tmp_path, n=3, n_freq=21)
    ds = assemble_multi_s2p(tmp_path / "target", coord_path=tmp_path / "coords.csv")[0]
    win._set_dataset(ds)
    return ds


def _pick(win, aid):
    panel = win.algorithms_panel
    panel.cb_algo.setCurrentIndex(panel.cb_algo.findData(aid))
    return panel


def test_without_data_the_bar_offers_to_load_some(win):
    win.state.clear_dataset()
    panel = _pick(win, "das")
    assert not panel.btn_run_main.isEnabled()
    assert "Load a dataset" in panel.lbl_run_state.text()
    assert panel.btn_run_fix.isVisible() and panel.btn_run_fix.text() == "Load data"


def test_run_button_is_visible_without_the_properties_dock_and_makes_an_image(win, scan):
    win.apply_layout_preset("focus")
    panel = _pick(win, "das")
    assert panel.btn_run_main.isVisible() and panel.btn_run_main.isEnabled()
    panel.btn_run_main.click()
    assert panel.btn_cancel_main.isVisible() and not panel.btn_run_main.isVisible()
    assert win.tasks.wait_all(60)
    assert win.last_result.algorithm_id == "das"
    assert panel.btn_run_main.isVisible() and panel.btn_run_main.isEnabled()


@pytest.mark.parametrize(
    ("aid", "words"),
    [("tr_music", "at least 4 channels"), ("insitu_mutual_coupling_cal", "at least 4 antennas"), ("cnn", "trained model")],
)
def test_blocked_algorithms_say_why(win, scan, aid, words):
    panel = _pick(win, aid)
    assert not panel.btn_run_main.isEnabled()
    assert words in panel.lbl_run_state.text()


def test_missing_positions_offer_geometry(win, scan):
    ds = scan.copy()
    ds.antenna_positions = None
    win._set_dataset(ds)
    panel = _pick(win, "das")
    assert not panel.btn_run_main.isEnabled()
    panel.btn_run_fix.click()
    assert win.shell.tab_widgets["imaging"].currentWidget() is win.geometry_panel
    win._goto_page("imaging.algorithms")


def test_cancelled_run_does_not_show_its_result(win, scan):
    panel = _pick(win, "dmas")  # not run before, so not cached
    release, before = threading.Event(), win.last_result
    original = win.experiment_mgr.run_and_record
    win.experiment_mgr.run_and_record = lambda *a, **k: (release.wait(30), original(*a, **k))[1]
    try:
        panel.btn_run_main.click()
        panel.btn_cancel_main.click()
        release.set()
        assert win.tasks.wait_all(60)
    finally:
        win.experiment_mgr.run_and_record = original
    assert win.last_result is before
    assert panel.btn_run_main.isEnabled()


def test_next_step_menu_runs_the_chosen_algorithm(win, scan):
    menu = win.algorithms_panel.btn_next_step.menu()
    menu.aboutToShow.emit()
    name = win.registry["bpa"].manifest.name
    next(a for a in menu.actions() if name in a.text()).trigger()
    assert win.tasks.wait_all(60)
    assert win.last_result.algorithm_id == "bpa"
