"""The Analysis tab of the S11 / S21 page."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from mwi_lab.core.dataset import MWIDataset
from mwi_lab.gui.panels.sparam_panel import FileCurveEntry, SParamCurvesPanel

F = np.linspace(1e9, 4e9, 601)


def _notch(f0: float, q: float = 12.0) -> np.ndarray:
    y = 1.0 + 1j * q * (F / f0 - f0 / F)
    return (1 - y) / (1 + y) * 0.98 + 0.01


@pytest.fixture
def panel():
    QApplication.instance() or QApplication([])
    p = SParamCurvesPanel()
    s = np.stack([_notch(2.0e9), _notch(1.9e9)]).reshape(1, 2, -1)
    p.refresh(MWIDataset(S=s, frequencies=F))
    s21 = 0.1 * np.exp(-2j * np.pi * F * 1e-9)
    p.entries = [FileCurveEntry("empty", 0, 0, _notch(2.0e9), s21, None, None), FileCurveEntry("filled", 0, 1, _notch(1.9e9), None, None, None)]
    p.tbl_files.selectAll()
    p._replot()
    p.plot_tabs.setCurrentWidget(p.analysis)
    p._analysis_stale = True
    p._refresh_analysis()
    yield p
    p.close()


def test_table_shows_resonance_and_shift(panel, tmp_path) -> None:
    view = panel.analysis
    assert [round(f / 1e9, 2) for _n, f in view.main_resonances()] == [2.0, 1.9]
    assert view.tbl.item(0, 7).text() == "reference"
    assert "-100 MHz" in view.tbl.item(1, 7).text()
    assert view.tiles.values[0].text().startswith("2.00")
    assert "Main resonance at 2.000 GHz" in view.findings.text()
    table = pd.read_csv(view.export_csv(str(tmp_path / "r.csv")))
    assert table["resonance_hz"].tolist() == pytest.approx([2.0e9, 1.9e9], rel=1e-3)


def test_curve_without_s21_and_other_displays(panel) -> None:
    view = panel.analysis
    view.cb_curve.setCurrentIndex(1)
    assert view.tiles.notes[6].text() == "not measured"
    for i in range(view.cb_lower.count()):
        view.cb_lower.setCurrentIndex(i)
    view.cb_level.setCurrentIndex(1)
    assert view.reflection(0).level_db == -6.0
    for metric in ("VSWR", "Impedance R & X (Ω)"):
        panel.cb_metric.setCurrentText(metric)
        assert panel.cb_metric.currentText() == metric


def test_mark_resonances_puts_a_marker_on_each_curve(panel) -> None:
    panel.mark_resonances()
    assert panel.plot_tabs.currentIndex() == 0
    assert sorted(round(m.x, 1) for m in panel.plot_s11.markers) == [1.9, 2.0]


def test_processed_scan_gets_a_warning() -> None:
    ds = MWIDataset(S=_notch(2e9).reshape(1, 1, -1), frequencies=F)
    assert SParamCurvesPanel._processed_note(ds) == ""
    ds.processing_history.append("background_subtraction")
    assert "raw scan" in SParamCurvesPanel._processed_note(ds)
