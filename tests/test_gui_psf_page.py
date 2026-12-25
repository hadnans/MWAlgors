"""PSF Explorer: tiles, close-up, comparison, two targets and map."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from mwi_lab.algorithms.registry import build_algorithm_registry
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.gui.panels.psf_panel import PSFPanel
from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers


@pytest.fixture(scope="module")
def panel():
    app = QApplication.instance() or QApplication([])
    reg = build_algorithm_registry()
    ds = simulate_point_scatterers([PointScatterer(0.0, 0.0)], n_antennas=12, n_freq=51)
    p = PSFPanel(lambda: (reg, ds, ImagingDomain(nx=41, ny=41)))
    p.populate_registry(reg)
    p.resize(1000, 700)
    p.show()
    p.compute()
    yield p
    p.close()
    app.processEvents()


def test_result_in_words_and_close_up(panel) -> None:
    assert panel.tiles.values[0].text().endswith("mm") and panel.tiles.notes[0].text().startswith("possible")
    assert "A point is drawn" in panel.lbl_banner.text()
    wide = np.ptp(panel.img._gx)
    panel.chk_zoom.setChecked(True)
    assert np.ptp(panel.img._gx) < 0.7 * wide


def test_compare_sorts_by_value_and_opens_a_method(panel) -> None:
    panel.compute_compare()
    t = panel.tbl_compare
    side = [t.item(i, 3).number for i in range(t.rowCount())]
    assert t.rowCount() >= 8 and side == sorted(side)
    aid = t.item(0, 0).data(0x0100)
    panel._open_compared(0, 0)
    assert panel.last.algorithm_id == aid and panel.view_tabs.currentIndex() == 0
    panel.select("das")
    panel.compute()


def test_two_targets_and_map(panel) -> None:
    panel.compute_separation()
    assert "show as two from" in panel.lbl_separation.text()
    panel.compute_map()
    assert "smallest possible spot" in panel.lbl_map.text()
    panel.select("born_tikhonov")
    panel.compute_separation()
    assert "two-target test" in panel.lbl_separation.text()
    panel.select("das")


def test_save_all_plots_holds_both_views(panel, tmp_path) -> None:
    from PySide6.QtGui import QImage

    img = QImage(panel.export_full_psf_view(str(tmp_path / "all.png")))
    views = (panel._plots_widget, panel._signal_widget)
    assert img.height() >= sum(max(300, v.minimumSizeHint().height()) for v in views)


def test_answer_to_old_settings_is_dropped(panel) -> None:
    waiting = []
    panel._run_async = lambda job, done, *a, **k: waiting.append((job, done))
    panel.compute()
    panel.sp_x.setValue(20.0)
    panel.compute()
    (job1, done1), (job2, done2) = waiting
    done2(job2())
    done1(job1())
    assert panel.last.r0[0] == pytest.approx(0.02)
    panel._run_async = None
