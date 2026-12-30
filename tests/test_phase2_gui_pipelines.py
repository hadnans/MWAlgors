"""Phase 2 Gate 2 Tests: Hybrid Pipelines, Recommender, and PySide6 Desktop GUI."""

from __future__ import annotations

import os
from pathlib import Path
import pytest

from mwi_lab.algorithms.registry import build_algorithm_registry
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.pipelines.builder import (
    HybridPipeline,
    PipelineStage,
    execute_pipeline,
    get_preset_pipelines,
    load_pipeline,
    save_pipeline,
    validate_pipeline,
)
from mwi_lab.recommender.assistant import RecommenderQuery, recommend_algorithms
from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers


def test_hybrid_pipeline_presets_and_guards(tmp_path: Path):
    reg = build_algorithm_registry()
    ds = simulate_point_scatterers([PointScatterer(0.02, -0.01)], n_antennas=24, f_min_hz=2e9, f_max_hz=6e9, n_freq=81)
    domain = ImagingDomain(x_range=(-0.06, 0.06), y_range=(-0.06, 0.06), nx=49, ny=49, phantom_radius_m=0.055)

    presets = get_preset_pipelines()
    for name, pipe in presets.items():
        fused, branches, rep = execute_pipeline(pipe, ds, domain, reg)
        assert rep.is_valid, f"Preset {name} invalid: {rep.errors}"
        assert fused.intensity is not None and fused.intensity.shape == domain.grid_shape

    # Guard: stripping phase via hilbert_envelope before DMAS must be blocked
    bad_pipe = HybridPipeline(
        name="Bad_Env_DMAS",
        preprocess_stages=[
            PipelineStage("preprocessing", "sparam_to_time", {"mode": "bandpass"}),
            PipelineStage("preprocessing", "hilbert_envelope", {}),
        ],
        reconstruction_branches=[PipelineStage("reconstruction", "dmas", {})],
    )
    rep_bad = validate_pipeline(bad_pipe, ds, reg)
    assert not rep_bad.is_valid
    assert any("phase" in e.lower() or "envelope" in e.lower() for e in rep_bad.errors)

    # Guard: double spectral windowing blocked
    dbl_win = HybridPipeline(
        name="Double_Win",
        preprocess_stages=[
            PipelineStage("preprocessing", "frequency_window", {"window": "hann"}),
            PipelineStage("preprocessing", "frequency_window", {"window": "kaiser"}),
            PipelineStage("preprocessing", "sparam_to_time", {"mode": "bandpass"}),
        ],
        reconstruction_branches=[PipelineStage("reconstruction", "das", {})],
    )
    rep_dbl = validate_pipeline(dbl_win, ds, reg)
    assert not rep_dbl.is_valid

    # Save / Load JSON & YAML roundtrip
    sample = presets["DAS + DMAS Weighted Fusion"]
    for ext in (".json", ".yaml"):
        p_out = save_pipeline(sample, tmp_path / f"pipe{ext}")
        loaded = load_pipeline(p_out)
        assert loaded.name == sample.name
        assert loaded.fusion_method == sample.fusion_method
        assert len(loaded.reconstruction_branches) == 2


def test_recommender_assistant():
    reg = build_algorithm_registry()
    ds = simulate_point_scatterers([PointScatterer(0.01, 0.01)], n_antennas=16)
    recs = recommend_algorithms(reg, ds, RecommenderQuery(objective="localize_target", speed_priority="real_time"))
    assert len(recs) >= 1
    assert any(r.algorithm_id == "bpa" for r in recs)


def test_pyside6_gui_launches_and_operates_offscreen():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication
    from mwi_lab.gui.app import MWILabMainWindow

    app = QApplication.instance() or QApplication([])
    win = MWILabMainWindow()
    assert win.tabs.count() == 15  # + Tissue & Physics (Feature 1) + PSF Explorer

    # Verify dataset-dependent buttons are disabled before a dataset is loaded
    assert not win.preprocessing_panel.btn_ifft.isEnabled()
    assert not win.algorithms_panel.btn_run.isEnabled()

    # Visit all 11 sidebar pages cleanly without error
    for idx in range(win.tabs.count()):
        win.tabs.setCurrentIndex(idx)
        app.processEvents()
        assert win.tabs.currentIndex() == idx

    # Set a synthetic dataset directly via engine and trigger GUI view updates
    ds = simulate_point_scatterers([PointScatterer(0.02, -0.01)], n_antennas=24)
    win._set_dataset(ds)
    assert win.dataset is not None
    assert win.tbl_validation.rowCount() > 0
    assert win.preprocessing_panel.btn_ifft.isEnabled()
    assert win.algorithms_panel.btn_run.isEnabled()

    # Verify preprocessing step + Undo + Reset history stack
    win._on_freq_to_time()
    assert win.dataset.time_signals is not None
    assert win.preprocessing_panel.btn_undo.isEnabled()
    win._on_undo_step()
    assert win.dataset.time_signals is None
    win._on_apply_window()
    win._on_reset_raw()
    assert len(win.dataset.processing_history) == len(win.raw_dataset.processing_history)

    # Verify Dark -> Light -> Dark theme toggle
    assert win.current_theme == "dark"
    win._on_toggle_theme()
    assert win.current_theme == "light"
    win._on_toggle_theme()
    assert win.current_theme == "dark"

    # Verify Educational Panel populates when selecting an algorithm
    win._on_algo_changed()
    chosen = win.registry[win.algorithms_panel.current_id()].manifest
    assert chosen.documentation["physical_intuition"] in win.txt_edu.toPlainText()

    # Validate preset pipeline in GUI
    win._on_validate_pipeline()
    assert "Valid: True" in win.txt_pipeline_log.toPlainText()

    # Verify S11/S21 File Curves & DSP Toolbox panels populate and recompute cleanly
    assert len(win.sparam_panel.entries) == 24
    win.sparam_panel.cb_metric.setCurrentText("Phase (deg, unwrapped)")
    win.sparam_panel._replot()
    assert win.dsp_panel.cb_channel.count() == 24
    win.dsp_panel.chk_gate.setChecked(True)
    win.dsp_panel.recompute()
    assert "time_s" in win.dsp_panel._last_dsp

    # Run Recommender tab
    win._on_recommend()
    assert len(win.txt_rec.toPlainText()) > 0
    win.close()


def test_sxp_simulation_upload_and_multi_format_exports(tmp_path: Path):
    import numpy as np
    import pandas as pd
    import skrf as rf
    from mwi_lab.io.loader import load_dataset
    from mwi_lab.io.multi_s2p import assemble_multi_s2p
    from mwi_lab.export.writers import export_dataset, export_reconstruction_output
    from mwi_lab.algorithms.registry import build_algorithm_registry, execute_algorithm
    from mwi_lab.preprocessing.time_conversion import sparam_to_time

    # 1. Multiport simulation .s6p + literal .sxp
    f = np.linspace(1e9, 4e9, 11)
    s6 = np.zeros((11, 6, 6), dtype=complex)
    s6[:, 1, 0] = 0.25 * np.exp(-1j * 2 * np.pi * f * 1e-9)
    ntwk6 = rf.Network(f=f, s=s6, f_unit="hz")
    p_s6p = tmp_path / "cst_array.s6p"
    ntwk6.write_touchstone(str(p_s6p))

    p_sxp = tmp_path / "hfss_array.sxp"
    p_sxp.write_text(p_s6p.read_text(encoding="utf-8"), encoding="utf-8")

    ds_6 = load_dataset(p_s6p)
    assert ds_6.S is not None and ds_6.S.shape == (6, 6, 11)
    assert ds_6.measurement_mode == "multistatic"

    ds_x = load_dataset(p_sxp)
    assert ds_x.S is not None and ds_x.S.shape == (6, 6, 11)
    assert np.allclose(ds_x.S, ds_6.S)

    # Assemble folder containing .s1p monostatic scan files
    s1p_dir = tmp_path / "mono_s1p"
    s1p_dir.mkdir()
    for i in range(1, 5):
        s1 = np.full((11, 1, 1), 0.1 * i, dtype=complex)
        rf.Network(f=f, s=s1, f_unit="hz").write_touchstone(str(s1p_dir / f"scan_{i}.s1p"))
    ds_1p, rep_1p = assemble_multi_s2p(s1p_dir)
    assert ds_1p.S is not None and ds_1p.S.shape == (4, 4, 11)
    assert ds_1p.measurement_mode == "monostatic"

    # 2. Direct Dataset Export to CSV (+ NPZ/MAT/HDF5)
    csv_ds = export_dataset(ds_x, tmp_path / "sim_signals.csv")
    df_sig = pd.read_csv(csv_ds)
    assert {"tx", "rx", "freq_hz", "s_real", "s_imag", "s_mag", "s_mag_db", "s_phase_rad"}.issubset(df_sig.columns)
    assert len(df_sig) == 6 * 6 * 11

    # 3. Direct Reconstruction Output Export to PNG, SVG, PDF, HTML, CSV, NPZ, MAT, H5
    ds_pt = sparam_to_time(simulate_point_scatterers([PointScatterer(0.02, -0.01)], n_antennas=24), mode="bandpass")
    dom = ImagingDomain(x_range=(-0.05, 0.05), y_range=(-0.05, 0.05), nx=33, ny=33)
    res = execute_algorithm(build_algorithm_registry(), "das", ds_pt, dom)

    for ext in (".png", ".svg", ".pdf", ".html", ".csv", ".npz", ".mat", ".h5"):
        out_f = export_reconstruction_output(res, tmp_path / f"out{ext}")
        assert out_f.exists() and out_f.stat().st_size > 0
