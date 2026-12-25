"""Quick Image on an empty window: choose the files, confirm the layout, see the picture."""

import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QDialog, QFileDialog  # noqa: E402

from mwi_lab.core.dataset import MWIDataset  # noqa: E402
from mwi_lab.geometry.lengths import array_positions, parse_places  # noqa: E402
from mwi_lab.gui.import_dialog import ImportScanDialog  # noqa: E402
from mwi_lab.metrics.evidence import search_permittivity  # noqa: E402
from mwi_lab.synthetic.demo_vna import write_demo_scan  # noqa: E402
from mwi_lab.synthetic.hard_cases import HardCase, simulate  # noqa: E402

REAL = Path(__file__).resolve().parents[1] / "Test_data" / "VNA_measurement 3 Dec"


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def win(qapp, monkeypatch, tmp_path):
    from mwi_lab.gui.app import MWILabMainWindow
    from mwi_lab.gui.shell.layout_store import LayoutStore

    LayoutStore().clear()
    w = MWILabMainWindow()
    w.state.last_layout = None
    w.geometry_panel.sp_nx.setValue(31)
    w.geometry_panel.sp_ny.setValue(31)
    yield w
    w.tasks.wait_all(timeout_s=30.0)
    w.setWindowModified(False)
    w.close()


def wait(qapp, w):
    for _ in range(20):
        w.tasks.wait_all(timeout_s=60.0)
        qapp.processEvents()
        if not w.tasks.active_count():
            break
    qapp.processEvents()


def choose(monkeypatch, files):
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", staticmethod(lambda *a, **k: ([str(f) for f in files], "")))


def test_one_press_from_files_to_picture(qapp, win, monkeypatch, tmp_path):
    folder = write_demo_scan(tmp_path)
    choose(monkeypatch, sorted((folder / "target").glob("*.s2p")))
    win._on_quick_image()
    wait(qapp, win)
    assert win.last_result is not None and win.last_result.normalized_image.max() == pytest.approx(1.0)
    assert not win.state.undo_stack  # no empty scan and no conversion needed: the data are as they were loaded
    assert win.algorithms_panel.lbl_run_notes.text()


def test_cancel_and_failure_leave_nothing_behind(qapp, win, monkeypatch, tmp_path):
    choose(monkeypatch, [])
    win._on_quick_image()
    assert not win._picture_after_import
    bad = [tmp_path / f"scan_T1_R{r}.s2p" for r in (2, 3)]
    for f in bad:
        f.write_text("not a scan")
    choose(monkeypatch, bad)
    monkeypatch.setattr(win, "_show_error", lambda *a, **k: None)
    win._on_quick_image()
    wait(qapp, win)
    assert win.dataset is None and not win._picture_after_import
    win._on_load_demo_scan()  # a later import must not start an image by itself
    wait(qapp, win)
    assert win.dataset is not None and win.last_result is None


def test_import_waits_for_radius_and_medium(qapp, tmp_path):
    folder = write_demo_scan(tmp_path)
    files = [str(folder / "target" / f"target_T1_R{r}.s2p") for r in (2, 3, 4)]
    if not all(Path(f).is_file() for f in files):
        files = sorted(str(p) for p in (folder / "target").glob("*.s2p"))[:3]
    dlg = ImportScanDialog({"target": files}, group="target", target=files)
    assert not dlg.btn_ok.isEnabled() and "radius" in dlg.lbl_problem.text().lower()
    dlg.ed_size.setText("80")
    assert not dlg.btn_ok.isEnabled() and "around the object" in dlg.lbl_problem.text()
    dlg.cb_medium.setCurrentIndex(dlg.cb_medium.findData("own"))
    assert not dlg.btn_ok.isEnabled()  # chosen, but no value typed
    dlg.sp_eps.setValue(12.5)
    assert dlg.btn_ok.isEnabled() and dlg.values()["eps_r"] == 12.5
    dlg.cb_medium.setCurrentIndex(dlg.cb_medium.findData("search"))
    assert dlg.btn_ok.isEnabled() and dlg.values()["eps_r"] is None and dlg.values()["medium"] == "search"

    n = dlg.n_antennas()
    dlg.sp_places.setValue(8)
    assert np.allclose(dlg.values()["positions"], array_positions("ring", 8, 0.08)[:n])
    dlg.ed_places.setText(", ".join(str(2 * i + 1) for i in range(n)))
    assert np.allclose(dlg.values()["positions"], array_positions("ring", 8, 0.08)[: 2 * n : 2])
    dlg.ed_places.setText("1")
    assert not dlg.btn_ok.isEnabled()
    dlg.close()


def test_same_as_last_time_is_a_button_not_an_assumption(qapp):
    ring = array_positions("ring", 4, 0.05)
    dlg = ImportScanDialog({"a": []}, target=["x_T1_R2.s2p", "x_T1_R3.s2p", "x_T1_R4.s2p"], last_positions=ring, eps_r=9.0)
    assert not dlg.btn_ok.isEnabled()
    dlg.btn_last.click()
    assert dlg.btn_ok.isEnabled()
    assert dlg.values()["eps_r"] == 9.0 and np.allclose(dlg.values()["positions"], ring)
    dlg.close()


def test_places_as_people_write_them():
    assert parse_places("1-4", 8) == parse_places("1 – 4", 8) == parse_places("1,2, 3 4", 8) == [1, 2, 3, 4]
    assert parse_places("4-2, 8", 8) == [4, 3, 2, 8]
    for bad in ("0-3", "7-9", "1,1", "a", ""):
        with pytest.raises(ValueError):
            parse_places(bad, 8)


def test_unknown_medium_is_found():
    for eps in (1.0, 6.0, 20.0):
        ds = simulate(HardCase(eps_r=eps, assumed_eps_ratio=1.0 / eps, f_max=4e9), seed=3).target
        assert ds.permittivity_bg == pytest.approx(1.0)
        found = search_permittivity(ds)
        assert found.grade == "supported" and found.eps_r == pytest.approx(eps, rel=0.15)
    assert search_permittivity(MWIDataset()) is None


@pytest.mark.skipif(not REAL.is_dir(), reason="the measured scan is not on this computer")
def test_measured_files_with_one_press_and_one_window(qapp, win, monkeypatch):
    import mwi_lab.gui.controllers.data as data

    windows = []

    def fill(dlg):
        windows.append(dlg)
        assert not dlg.btn_ok.isEnabled()
        dlg.ed_size.setText("80")
        dlg.sp_places.setValue(8)
        dlg.cb_medium.setCurrentIndex(dlg.cb_medium.findData("air"))
        dlg._add_empty("beaker", [str(REAL / f"Phantom_Beaker_T1_R{r}.s2p") for r in (2, 3, 4)])
        assert dlg.btn_ok.isEnabled()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(data, "os_headless", lambda: False)
    monkeypatch.setattr(ImportScanDialog, "exec", fill)
    choose(monkeypatch, [REAL / f"Phantom_Metal_T1_R{r}.s2p" for r in (2, 3, 4)])
    win._on_quick_image()
    wait(qapp, win)
    assert len(windows) == 1 and win.last_result is not None
    assert np.allclose(win.dataset.antenna_positions, array_positions("ring", 8, 0.08)[:4])
    assert win.last_result.metadata["evidence"]["grade"] == "not supported"
    assert win.algorithms_panel.lbl_run_notes.text().startswith("Not supported")
    assert "Only 3 signal paths" in win.next_step_bar.label.text()
