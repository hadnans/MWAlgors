# `mwi_lab` GUI Feature Matrix & Engine Coverage

> **Verification Policy:** A control or capability is marked **PASS** or **FIXED** only after its engine tests pass and its GUI path is executed end-to-end offscreen (`QT_QPA_PLATFORM=offscreen`, `QT_QPA_FONTDIR=C:\Windows\Fonts`).

---

## Phase 0 — Stability & Safety Nets

| Area | Control / Mechanism | Expected Behaviour | Engine / GUI Location | Status | Evidence |
|---|---|---|---|---|---|
| Crash Handling | `faulthandler.enable()` -> `logs/crash.log` | Captures fatal native crashes to `logs/crash.log` | `run_app.py`, `gui/errors.py` | FIXED | `test_global_excepthook_and_faulthandler` |
| Error Hooks | `sys.excepthook`, `threading.excepthook`, `qInstallMessageHandler` | Non-blocking error window in plain words (`explain_error`), with Show details / Copy details, & rotating `logs/mwi_lab.log` | `gui/errors.py` | FIXED | `test_global_excepthook_and_faulthandler` |
| Thread Safety | `TaskDispatcher` + `TaskWorker` | Workers never touch widgets; buttons disabled during run; cancel + stale-generation discard | `gui/workers.py` | FIXED | `test_dispatcher_delivers_on_gui_thread_and_handles_errors_and_cancel` |
| Central State | `AppState` (`dataset_changed`, `result_changed`, `generation`, undo/redo) | Single source of truth; panels subscribe cleanly | `gui/state.py` | FIXED | `test_main_window_exhaustive_smoke_and_edge_datasets` |
| Plot / Memory | `decimate_minmax` + `PlotDataItem.setData` reuse | >1e6 sample curves decimate cleanly without memory leaks | `gui/plotting.py` | FIXED | `test_marker_plot_widget_readout_nudge_bw_and_decimation` |
| Mnemonic Safety | `safe_text()` escaping `&` -> `&&` | No `&` eaten as mnemonic in labels/tabs/buttons/cards | `gui/widgets.py` | FIXED | `test_safe_text_mnemonic_escaping` |
| Edge Datasets | Empty, 1-freq, 1-port, monostatic, envelope-only, NaN/Inf, corrupt file | Graceful empty states & guards; zero uncaught exceptions | `tests/test_gui_smoke.py` | FIXED | `test_main_window_exhaustive_smoke_and_edge_datasets` |

---

## Phase 1 — Panel-by-Panel Control Matrix

> Panels are grouped as *workspace › page* (activity bar → document tab). Page order in `win.tabs` is unchanged.

| Panel | Control | Expected Behaviour | Engine Function Called | Status | Evidence |
|---|---|---|---|---|---|
| Data › 1. Data & Multi-S2P | `Generate Point Scatterers` | Simulates synthetic target & sets `AppState` | `simulate_point_scatterers` | PASS | `test_main_window_exhaustive_smoke_and_edge_datasets` |
| Data › 1. Data & Multi-S2P | `Generate 2D MoM Phantom` | Solves 2D TM MoM phantom (`has_forward_model=True`) | `simulate_2d_dielectric_phantom` | PASS | `test_phase3_inverse.py`, `app.py` |
| Data › 1. Data & Multi-S2P | `Generate Dispersive Tissue Phantom` | Simulates 2D Cole-Cole breast tissue phantom | `simulate_tissue_phantom` | FIXED | `data_panel.py`, `app.py` |
| Data › 1. Data & Multi-S2P | `Open File(s)...` / `Select Multiple .s2p / .s1p Files...` / Drag-and-Drop / Recent Files | Loads 1 file (`.s1p..sNp`, literal `.sxp`, CSV, NPZ/MAT/HDF5, `.mwisession`) or multi-selects many Touchstone files (with `MultiFilePairDialog` fallback for custom filenames) | `load_dataset`, `assemble_multi_s2p`, `load_session` | FIXED | `test_sxp_simulation_upload_and_multi_format_exports`, `test_multi_select_s2p_upload` |
| Data › 1. Data & Multi-S2P | `Assemble Touchstone Folder...` / `ZIP...` | Assembles multi-file `.s1p/.s2p` directory or ZIP with summary & reciprocity error | `assemble_multi_s2p` | PASS | `test_phase1_core.py`, `test_phase2_gui_pipelines.py` |
| Data › 2. S11 / S21 Curves | Pair table, `S11/S21/S12/S22`, Display metric, `Smith Chart / Polar`, `Export CSV/PNG` | Multi-pair overlays on `MarkerPlotWidget`, 1-freq safe `compute_group_delay`, Smith chart grid, CSV/PNG export | `compute_group_delay` | FIXED | `test_phase2_gui_pipelines.py`, `test_gui_smoke.py` |
| Data › 2b. S11 / S21 › Analysis | `Analysis` tab, `Mark resonances`, table export | Resonance, Q, bandwidth, impedance, cable ripple, delay, coupling and noise per file, and the shift against the empty scan | `physics/sparam_analysis.py` | NEW | `test_sparam_analysis.py`, `test_gui_sparam_analysis.py` |
| Data › 3. Validation | Diagnostic table (`Valid/Warning/Critical`) + Clickable row jump | Color-coded severity badges; clicking row highlights offending channel/frequency or jumps to Geometry/S-Params | `validate_dataset` | FIXED | `test_phase1_core.py`, `test_phase1_to_4_panel_capabilities` |
| Signal › 4. Tissue & Physics | Tissue library, Spectra (`MarkerPlotWidget`), Layered Media, `Use as Background Medium`, `Apply Dispersion Compensation` | Computes Cole-Cole properties, multilayer Fresnel/echoes, pushes dispersive background to `AppState` | `tissue_properties`, `multilayer_reflection`, `layered_impulse_response`, `compensate_dispersion` | PASS | `test_feature1_tissue_gui.py` |
| Signal › 5. Preprocessing | 5 core cards + Conditioning operator + `VNA Calibration / De-embed...` + `Undo / Redo / Reset` | Live `MarkerPlotWidget` preview; 3-step apply + 3-step undo restores bit-identical raw `S` | `set_propagation_medium`, `apply_frequency_window`, `subtract_*`, `sparam_to_time`, `iczt_to_time`, `apply_time_gate`, `apply_solt/trl/2x_thru/afr` | FIXED | `test_main_window_exhaustive_smoke_and_edge_datasets` |
| Signal › 5b. Preprocessing › Clean and calibrate | Suggested steps to tick, before / after plots, `Check again`, `Apply` | Suggests only what this scan needs; shows the effect in S(f) and s(t) before anything is applied; one undo takes all of it back | `preprocessing/conditioning.py` | NEW | `test_sparam_conditioning.py`, `test_gui_conditioning.py` |
| All windows | Calibration, import, CSV columns, antenna pairs, welcome, shortcuts, about, command palette (Ctrl+K), result window, all slices | Files and entries are checked while they are chosen; the accept button waits until they fit | `dialog_kit.py`, `dialogs.py`, `import_dialog.py`, `command_palette.py`, `result_window.py` | NEW | `test_gui_dialogs.py` |
| Signal › 6. DSP Toolbox | Band crop, RFI outlier removal, Linear phase detrend, Ref-plane shift, Windows + sinc ref, IFFT/ICZT/TDR (incl. `Z(d)`), Time gate + region gate/crop, DWT/NLMS/Pulse-Comp/SVD/RPCA, STFT/CWT/Cyclo/Group-Delay, `Apply to Active Dataset` | Live debounced preview + Time-Frequency tab; commits chain to `AppState` | `crop_frequency_band`, `remove_frequency_outliers`, `detrend_linear_phase`, `apply_reference_plane_extension`, `sparam_to_time`, `iczt_to_time`, `run_tdr`, `apply_time_gate`, `wavelet_denoise_1d`, `self_adaptive_wavelet_lms`, `pulse_compression_matched_filter`, `compute_stft_spectrogram`, `compute_cwt_scalogram`, `cyclostationarity_analysis`, `rpca_clutter_separation` | FIXED | `test_main_window_exhaustive_smoke_and_edge_datasets` |
| Imaging › 7. Geometry | Array Builder (`Circular/Linear/Planar/Cylindrical`), Domain bounds, Grid Nx/Ny, `lambda_min/2` & range-res banner | Live 2D array + domain + phantom + GT plot; inline sampling warnings; attach built array to dataset | `make_*_array`, `ImagingDomain`, `check_aperture_and_sampling` | FIXED | `test_phase1_to_4_panel_capabilities` |
| Workbench (Ctrl+8) | Step list (tick, move, add, remove), Make image, Update by itself, Image / Signals tabs, settings of the selected step or algorithm | Every step from scan to image is editable; an edit reruns only the changed step and later ones, and is refused with a reason when it cannot run | `RecipeRunner`, `ExperimentManager.run_and_record` | FIXED | `test_recipe.py`, `test_workbench.py` |
| Imaging › 8. Algorithms | Workflow bar (role filter), tree browser grouped by role with input-lane chips + status dots, lane filter, Runnable only, ParamSpec-typed form (JSON under Advanced), Properties tabs How it works / Needs / PSF, `Run` (F5), `Cancel`, image or analysis result, metric cards | Runs every KIND: image -> result, transform -> new dataset step, analysis -> curves, postprocess -> last image; unavailable explains what is needed | `build_algorithm_registry`, `check_algorithm_compatibility`, `ExperimentManager.run_and_record`, `run_entry` | FIXED | `test_gui_algorithms_psf.py`, `test_main_window_exhaustive_smoke_and_edge_datasets` |
| Imaging › 8b. PSF Explorer | Algorithm + comparison list, window W(f), target x/y, Use loaded geometry, `Compute PSF`, two targets, sharpness map, `Depth sweep` | 2D PSF with cuts, width against theory, smallest separation, map of the spot size, filter factors, conclusions in words | `compute_psf`, `separate_two_targets`, `resolution_map`, `psf_vs_depth` | NEW | `test_psf.py`, `test_gui_psf_page.py`, `test_gui_algorithms_psf.py` |
| Imaging › 9. Hybrid Pipelines | Preset selector, drag-to-reorder stages, Add/Remove branches, Fusion selector, `Load/Save YAML/JSON`, `Validate`, `Execute Pipeline` | Visual stage reordering, compatibility & double-op guards, parallel fusion | `validate_pipeline`, `execute_pipeline`, `save_pipeline`, `load_pipeline` | FIXED | `test_phase1_to_4_panel_capabilities`, `test_phase2_gui_pipelines.py` |
| Studies › 10. Comparison | Sortable metrics table, `Fairness-Check All Runs`, `Run Channel Reduction Study`, Synced Side-by-Side/Diff images, Raw vs Active dataset diff | Compares runs with synced zoom and Fairness Guard; compares raw vs processed curves | `ExperimentManager.compare_records`, `run_channel_reduction_study` | FIXED | `test_main_window_exhaustive_smoke_and_edge_datasets` |
| Studies › 11. Optimization | Algorithm/Strategy (`grid`/`random`/`bayesian_gp`), `Run`, `Stop`, Convergence `MarkerPlotWidget`, Sensitivity printout, `Apply Best to Algorithms` | Sweeps hyperparameters, plots convergence, transfers winning config to Algorithms panel | `run_parameter_sweep` | FIXED | `test_phase1_to_4_panel_capabilities` |
| ML Lab › 12. Machine Learning | Channel check, channel groups, detectability study, training on labelled scans; feature views and the disabled torch / xgb hints as before | Scores are cross-validated by position and compared with shuffled labels, so a lucky result is called one | `check_channels`, `group_channels`, `detectability_study`, `cross_validate`, `load_scan_table` | FIXED | `test_ml_studies.py`, `test_gui_ml_page.py` |
| Studies › 13. Recommender | Objective & speed selectors, Ranked table + rationale, `Run Selected Recommendation` | Ranks compatible algorithms and launches selected algorithm in 1 click | `recommend_algorithms` | FIXED | `test_phase1_to_4_panel_capabilities` |
| Report › 14. Export & Tests | `Export Dataset As...`, `Export Image / Plot As...` (DPI selector), `Export Full Bundle Folder...`, `Build Report (MD + PDF)...`, `Batch-Run Folder...`, `Open Folder`, `Run Validation Suite` | Writes all formats (`CSV/NPZ/MAT/HDF5/PNG/SVG/PDF/HTML/REPORT.md/REPORT.pdf/markers.csv`), batch-processes folder, opens folder | `export_dataset`, `export_reconstruction_output`, `export_reconstruction_bundle` | FIXED | `test_main_window_exhaustive_smoke_and_edge_datasets` |

---

## Phase 2 — Curve & Image Markers

| Feature | GUI Location | Status | Evidence |
|---|---|---|---|
| Snapping Crosshair + Readout Chip (toggle `C`) | `MarkerPlotWidget` across all 1D plots + Status Bar | FIXED | `gui/plotting.py` |
| Persistent Draggable Markers `M1..M10` (`M`/double-click, sample dot, arrow-key nudge, right-click menu) | `MarkerPlotWidget` | FIXED | `test_marker_plot_widget_readout_nudge_bw_and_decimation` |
| Delta Markers (`dX`, `dY`, `slope`, `1/dX` delay, `0.5*v*dX` distance) | `MarkerPlotWidget` + `MarkerTableWidget` | FIXED | `test_marker_plot_widget_readout_nudge_bw_and_decimation` |
| Sortable Dockable Marker Table + Copy/Export CSV | `MWILabMainWindow.dock_properties` › Markers tab (`MarkerTableWidget`; `dock_inspector` is an alias) | FIXED | `test_marker_plot_widget_readout_nudge_bw_and_decimation` |
| Auto Markers (Peak N, Min N, -3 dB BW, Resonance Q, First Arrival) | `MarkerPlotWidget` context menu & DSP toolbar | FIXED | `test_marker_plot_widget_readout_nudge_bw_and_decimation` |
| Cross-Plot X-Axis & Marker Linking | `SParamCurvesPanel` & `MarkerPlotWidget.link_x_to` | FIXED | `sparam_panel.py` |
| 2D Image Marker + X/Y Profile Cuts + dB Floor + GT vs Peak | `ImageMarkerWidget` in `AlgorithmsPanel` | FIXED | `algorithms_panel.py`, `test_gui_smoke.py` |
| Shaded Region Selection (`mean/max/RMS` + Use as Gate/Crop) | `MarkerPlotWidget.enable_region_selection` + `DSPToolboxPanel` | FIXED | `test_marker_plot_widget_readout_nudge_bw_and_decimation` |
| Session Persistence (`.mwisession`) | `gui/session.py` (`File -> Save/Load Session`) | FIXED | `test_main_window_exhaustive_smoke_and_edge_datasets` |
| Pop-Out / Drag-Out & Fullscreen (`F11`) on every 1D/2D plot | `gui/plotting.py::PlotDetachController`, `FloatingPlotWindow` | FIXED | `test_plot_pop_out_fullscreen_and_dock_back` |

---

## Phase 4 — Engine-to-GUI Capability Coverage

| Engine Module / Capability | GUI Location |
|---|---|
| `algorithms/registry.py` (all 39 Qwen + extensions) | `AlgorithmsPanel` manifest-driven browser + `PipelinesPanel` |
| `preprocessing/frequency.py` (crop, resample, window, ref-sub, RFI outliers, linear phase detrend, amp norm) | `PreprocessingPanel` + `DSPToolboxPanel` |
| `preprocessing/time_conversion.py` (`sparam_to_time`, `iczt_to_time`, `compute_hilbert_envelope`, `compute_group_delay`, `run_tdr`) | `PreprocessingPanel` + `DSPToolboxPanel` + `SParamCurvesPanel` |
| `preprocessing/conditioning.py` (spikes, system calibration, possible delays, points down to 0 Hz, time quality) | `PreprocessingPanel -> Clean and calibrate` (`ConditioningView`) |
| `physics/sparam_analysis.py` (resonance, Q, bands, ripple, delay, noise) | `SParamCurvesPanel -> Analysis` (`SParamAnalysisView`) |
| `preprocessing/time_domain.py` (`apply_time_gate`, `subtract_time_background`, `pulse_compression_matched_filter`) | `PreprocessingPanel` + `DSPToolboxPanel` |
| `preprocessing/calibration.py` (`apply_solt_calibration`, `apply_trl_calibration`, `apply_2x_thru_deembedding`, `apply_afr_deembedding`, `apply_reference_plane_extension`) | `PreprocessingPanel -> VNA Calibration / De-embed...` (`CalibrationDialog`) + `DSPToolboxPanel` (Ref Plane Shift) |
| `preprocessing/propagation.py` (`set_propagation_medium`, `set_propagation_medium_from_tissue`, `remap_dispersion`) | `PreprocessingPanel` + `TissuePanel` |
| `physics/tissue.py` (Cole-Cole library, mixtures, temperature, CSV, Fresnel, multilayer, echoes) | `TissuePanel` |
| `geometry/arrays.py` & `grid.py` (`make_linear/circular/planar/cylindrical_array`, `ImagingDomain`, `check_aperture_and_sampling`) | `GeometryPanel` |
| `synthetic/generator.py` & `forward_2d.py` (`simulate_point_scatterers`, `simulate_2d_dielectric_phantom`, `simulate_tissue_phantom`) | `DataPanel` |
| `algorithms/preprocessing/svd_clutter.py` (`svd_clutter_projection`), `algorithms/multistatic/tr_music.py` | `DSPToolboxPanel`, `PipelinesPanel`, `AlgorithmsPanel` |
| `algorithms/signal/features.py` (PCA, KPCA, DWT denoise, Wavelet scattering, STFT, CWT, Cyclostationarity, Wavelet+NLMS, RPCA) | `DSPToolboxPanel` + `MLDLPanel` |
| `algorithms/ml/studies.py` and `lab.py` (channel check, groups, detectability, cross-validation, optional torch/xgb guards) | `MLDLPanel` |
| `metrics/evaluation.py` & `experiments/manager.py` (SMR, SCR, CR, CNR, FWHM, loc err, NRMSE, Fairness Guard, Channel Reduction) | `AlgorithmsPanel` + `ComparisonPanel` |
| `optimization/sweeps.py` (`run_parameter_sweep` grid/random/bayesian_gp) | `OptimizationPanel` |
| `recommender/assistant.py` (`recommend_algorithms`) | `RecommenderPanel` |
| `export/writers.py` (`export_dataset`, `export_reconstruction_output`, `export_reconstruction_bundle`, `REPORT.md`) | `ExportPanel` (+ `REPORT.pdf`, Batch-Run, Open Folder) |
| `cli/main.py` (`list-algorithms`, `run-synthetic`, `validate`, `channel-reduction`) | All equivalent workflows available via `AlgorithmsPanel`, `DataPanel`, `ValidationPanel`, `ComparisonPanel`, and `ExportPanel` (Batch-Run) |
