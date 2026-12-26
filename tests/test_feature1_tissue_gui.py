"""Feature 1 GUI path, executed end to end offscreen (Tissue and Physics panel)."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

SHOT_DIR = Path(__file__).resolve().parents[1] / "docs" / "screenshots"


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _select(panel, names):
    from PySide6.QtCore import Qt

    panel.list_tissues.clearSelection()
    for n in names:
        for it in [panel.list_tissues.item(i) for i in range(panel.list_tissues.count()) if panel.list_tissues.item(i).data(Qt.ItemDataRole.UserRole) == n]:
            it.setSelected(True)


def test_tissue_panel_end_to_end(qapp, tmp_path: Path):
    from mwi_lab.gui.app import MWILabMainWindow
    from mwi_lab.logging_config import configure_logging
    from mwi_lab.physics.tissue import tissue_properties

    log_path = configure_logging(tmp_path / "logs")
    win = MWILabMainWindow()
    win.resize(1440, 900)
    win.show()
    tp = win.tissue_panel
    win.tabs.setCurrentIndex(win.stack.indexOf(tp))
    qapp.processEvents()

    # Spectra + markers read out the engine values
    _select(tp, ["breast_tumor", "breast_glandular", "breast_adipose"])
    assert set(tp.plot_eps.curve_names()) == {"breast_tumor", "breast_glandular", "breast_adipose"}
    tp.sp_fref.setValue(3.0)
    tp._markers_at_fref()
    rows = {r["curve"]: r["y"] for r in tp.plot_eps.marker_readout()}
    ref = tissue_properties("breast_tumor", 3e9).eps_real[0]
    assert rows["breast_tumor"] == pytest.approx(ref, rel=2e-3)
    assert tp.tbl_markers.rowCount() >= 3
    assert "breast_tumor" in tp.txt_readout.toPlainText()
    tp.chk_log.setChecked(True)
    rows_log = {r["curve"]: r["y"] for r in tp.plot_eps.marker_readout()}
    assert rows_log["breast_tumor"] == pytest.approx(ref, rel=2e-3)
    tp.chk_log.setChecked(False)

    # Search filter
    from PySide6.QtCore import Qt

    tp.ed_search.setText("brain")
    assert {tp.list_tissues.item(i).data(Qt.ItemDataRole.UserRole) for i in range(tp.list_tissues.count())} == {"brain_grey", "brain_white"}
    tp.ed_search.clear()

    # Custom, CSV, mixture, temperature
    tp.ed_cus_name.setText("gel_coupling")
    tp.cb_cus_kind.setCurrentIndex(1)
    tp._add_custom()
    assert "gel_coupling" in tp.selected_tissues()
    csv = tmp_path / "phantom.csv"
    csv.write_text("frequency_ghz,eps_real,eps_imag\n1,40,12\n3,38,11\n6,35,13\n")
    tp._import_csv(str(csv))
    assert "phantom" in tp.selected_tissues()
    tp.cb_mix_host.setCurrentText("breast_adipose")
    tp.cb_mix_incl.setCurrentText("breast_glandular")
    tp._add_mixture()
    assert any(n.startswith("mix_breast_adipose") for n in tp.selected_tissues())
    _select(tp, ["muscle"])
    tp.sp_c_sig.setValue(0.02)
    tp.sp_temp.setValue(39.0)
    tp._add_temperature()
    assert "muscle_T39.0C" in tp.selected_tissues()

    # Layered media: echo markers sit at predicted echo times
    tp.tabs.setCurrentIndex(2)
    tp.compute_layers()
    assert len(tp.last_echoes) == 3
    xs = sorted(m.x for m in tp.plot_echo.markers)
    assert xs == pytest.approx(sorted(float(r["time_s"]) for r in tp.last_echoes), abs=1e-15)
    assert tp.plot_gamma.curve_names() == ["|Gamma|"]
    qapp.processEvents()
    SHOT_DIR.mkdir(parents=True, exist_ok=True)
    win.grab().save(str(SHOT_DIR / "feature1_layers_dark.png"))
    tp.tabs.setCurrentIndex(1)

    # Background medium -> AppState -> dataset step -> other panels
    win.data_panel.sp_nant.setValue(16)
    win._on_generate_point_scatterer()
    assert win.tasks.wait_all(60)
    er0 = win.dataset.permittivity_bg
    _select(tp, ["breast_adipose"])
    tp.btn_use_bg.click()
    assert win.state.background_medium is not None and win.state.background_medium.name == "breast_adipose"
    assert win.dataset.permittivity_bg != er0
    assert win.dataset.metadata["background_medium"]["name"] == "breast_adipose"
    assert "breast_adipose" in tp.lbl_bg.text()
    assert win.preprocessing_panel.sp_er_bg.value() == pytest.approx(win.dataset.permittivity_bg, abs=0.01)
    import json

    win._goto_page("imaging.geometry")  # a page takes over the data when it is opened
    geo = json.loads(win.geometry_panel.txt_geom_checks.toPlainText())
    win._goto_page("signal.tissue")
    assert geo["velocity_m_s"] == pytest.approx(win.dataset.propagation_velocity)

    tp.btn_compensate.click()
    assert "remap_dispersion" in win.dataset.processing_history[-1]
    win._on_undo_step()
    assert "set_propagation_medium_from_tissue" in win.dataset.processing_history[-1]

    idx = win.algorithms_panel.cb_algo.findData("bpa_dispersive")
    assert idx >= 0
    win.algorithms_panel.cb_algo.setCurrentIndex(idx)
    win._on_algo_changed()
    assert "Can run" in win.algorithms_panel.lbl_compat.text()
    win.geometry_panel.sp_nx.setValue(41)
    win.geometry_panel.sp_ny.setValue(41)
    win._on_run_algorithm()
    assert win.tasks.wait_all(120)
    assert win.last_result is not None and win.last_result.algorithm_id == "bpa_dispersive"

    win._on_undo_step()
    assert win.dataset.permittivity_bg == pytest.approx(er0)

    # Screenshots (both themes)
    win.tabs.setCurrentIndex(win.stack.indexOf(tp))
    _select(tp, ["breast_tumor", "breast_glandular", "breast_adipose", "skin_wet"])
    tp._markers_at_fref()
    qapp.processEvents()
    win.grab().save(str(SHOT_DIR / "feature1_tissue_dark.png"))
    win._on_toggle_theme()
    qapp.processEvents()
    win.grab().save(str(SHOT_DIR / "feature1_tissue_light.png"))
    win._on_toggle_theme()
    win.close()

    for h in logging.getLogger("mwi_lab").handlers:
        h.flush()
    text = log_path.read_text(encoding="utf-8")
    assert "ERROR" not in text and "Uncaught" not in text, text
