# Changelog

## Unreleased

### Algorithms page rebuilt
- One page: choose, settings, Run. It opens on six recommended algorithms with a line on when to use each; the task list and the search reach the rest.
- The main settings are shown first with everyday names; "All settings" adds the others and the JSON. Algorithms that do not fit the data are hidden until asked for.
- Removed the second Run button, status line and picker. Principle, requirements and PSF are under "Learn more"; colours and scale under "Display".
- New default layout with more room (older saved panel layouts are reset once). Problems in the data are explained before Run.

### Algorithm audit against known answers
**Wrong results fixed**
- Narrow sweeps (for example 5-6 GHz): every time-domain image was off by about 70 mm because S(f) -> s(t) used too few samples per cycle. The time step now follows the highest frequency.
- NaN or all-zero data stops with an explanation instead of giving a blank or wrong image; downward sweeps are sorted; unstable solves say which setting to change.
- RMA: every depth of a 3D image showed the same slice; it now focuses each depth.
- Holography: works on ring and multistatic scans. F-DMAS: no edge artefacts. itDAS/itDMAS: pulse width in the model and a coherent start.
- MR-GNI: step control; recovers the simulated contrast. Pulse compression no longer shifts arrival times. HAR Wiener filter corrected for complex traces.
- Single-line TRL is exact. SOLT without a measured thru stops with an error unless the ports are already ideal.
- Antenna self-calibration rewritten: one gain per antenna, point-target scene; needs antenna positions.
- GO/SO-CFAR and the Weibull, K and Rayleigh thresholds meet the requested false-alarm rate. Cyclostationarity finds narrow cycle frequencies.
- `freq_index = -1` means the last frequency in CSI, MR-GNI and level set. The S-parameter audit no longer edits the dataset history.

**Changed defaults (old images will differ)**
- `n_freqs` 1 -> 8 for adjoint, Born-Tikhonov, TSVD, FISTA, ISTA, OMP and Wiener, 1 -> 3 for TV: one frequency gave ghost targets.
- `reg_lambda` 0.01 -> 0.1 (Born-Tikhonov, Rytov), 0.02 -> 0.1 (TV). `n_freqs_hop` 1 -> 3 (CSI, level set).

**Limits now stated**
- CSI, MR-GNI, level set and TV refuse a 3D grid. CSI, MR-GNI, level set and Rytov rescale data without an absolute calibration and warn that contrast is only relative.
- MVDR, Robust Capon and EIBMV need far less time and memory on multistatic data.
- Tests: `tests/algorithms/test_known_answers.py`.

### Usability: from `.s2p` files to an image
- One import path and one dialog (Tx/Rx, antenna layout in mm, empty scan, εr); `target/` + `empty/` folders are sorted automatically; recent scans reopen as they were and survive restarts.
- **Quick Image** (F6), a next-step bar, a grid that fits the array, and εr that follows the data.
- Plain-language errors; a blocked run no longer changes the data. New data clears the old image.
- Sessions keep the raw data, matrices, grid, algorithm and result; close prompt and autosave.
- Simpler Preprocessing and Algorithms pages; `Start MWI Lab.bat`. Tests: `tests/test_usability.py`.

### VNA workflow: fixes and completion
- Fixed: 3D runs crashed; stale cached images after geometry or reference changes; antenna subset with time data; 1-port SOL; CLEAN/CFAR image shapes; setup presets ignoring the file mapping.
- Subtraction: one implementation. Rotation pairs only equal Tx–Rx spacings (new `mean_rotation`); the empty scan is matched by antenna pair and band, with a "Subtract Empty" button.
- Cable check flags dead, noisy, open and non-physical traces. S11/S22/S12 can be used as extra channels. SOLT/TRL/2x-Thru work per file pair.
- Result windows keep their own image; guided chaining; `ml_contrast_enhancer` renamed `contrast_enhance` (display only).
- Comparison survives a failed algorithm. The lab report is escaped, has pulses, 3D views and PDF tables. Tutorial is reachable and has a demo VNA scan.
- Tests: `tests/test_vna_workflow.py`; `tools/run_tests.py` runs the files in parallel.

### Algorithm plugins, PSF Explorer and GUI overhaul
**Structure**
- Every algorithm is now one file in a folder named for the data it reads: `algorithms/time_domain/`, `frequency_domain/`, `multistatic/`, `regularized_inverse/`, `nonlinear_inverse/`, `calibration/`, `preprocessing/`, `features/`, `postprocessing/`, `learned/`. Each file defines `SPEC`, `PARAMS` (typed `ParamSpec`), `KIND` and its entry function.
- `registry.py` (previously about 1,050 hand-written lines) now discovers the plugins automatically and validates lane, role and status. The old modules `beamforming/*`, `inverse/solvers.py` and `clutter/subspace.py` only re-export from the new files, so existing imports still work.
- `AlgorithmManifest` gained `input_lane`, `role`, `output_kind`, `regularizer`, `regularization_param`, `principle` and `psf_kind`.
- New shared helpers in `algorithms/_core/`: `spec`, `delays`, `operators` (including `build_linear_system` with multi-frequency stacking), `results`, `regularization` and `psf`.

**Features**
- `_core/psf.py` plus a new **PSF Explorer** page (sidebar page 9; 15 pages in total). It images a point target and shows the f spectrum with its window, the t pulse, the 2D PSF and its cuts, and a theory-vs-measured table (axial k_w·v/(2B), cross-range, PSL, pulse width, R_max). Regularized inverses show their filter factors instead of the pulse.
- Born-Tikhonov **Auto λ**: `lambda_rule` = `l_curve` / `gcv` / `discrepancy`, implemented in `_core/regularization.py`.
- Linear solvers can stack frequencies with `n_freqs`. DMAS has a `complex_mode` (`real_rf` or `phasor`). MVDR / Robust Capon solve in batches (`chunk_pixels`).
- CLI: `mwi-lab list-algorithms --lane/--role` and `mwi-lab psf <id>`.

**GUI**
- Algorithms page:
  - Workflow bar and a browser grouped by role, with input-lane chips and status dots.
  - The parameter form is built from `PARAMS` (ranges, units, choices, tooltips); raw JSON moved under *Advanced*.
  - Inspector tabs Principle / Requirements / PSF, and metric cards.
  - Run now handles every kind: transforms push a dataset step, analyses plot curves, post-processing works on the last image.
- Legend: themed background, automatic columns, click a swatch to hide a curve, hidden while the plot is empty.
- Markers:
  - Readouts in engineering units (`format_si`).
  - Chips no longer overlap each other or the legend, and repeated curve-name prefixes are dropped.
  - The marker table is grouped by plot and has no horizontal scroll.
- Shortcuts F5 (run) and Ctrl+F (find algorithm). Qt `registerTimer` noise is filtered out of the log.

**Controllers split**
- `gui/app.py` went from 1,977 to about 740 lines. Its handlers now live in `gui/controllers/` (`data`, `preprocessing`, `algorithms`, `studies`, `export`) as mixins of `MWILabMainWindow`, with the same method names and signal wiring.
- Fixed the pytest runner's project-root path after the move.

**Fixes**
- Wiener deconvolution results were labelled `born_tikhonov`.
- `app.py` imported a non-existent `svd_clutter_removal`.
- Pipeline-panel stages `time_background_sub` / `svd_clutter` silently did nothing; unknown stages now raise `ValueError`.
- The self-adaptive filter wrote an invalid `time_signal_kind`.
- Registry entries were marked "implemented" without a runner.

**Behaviour changes**
- `freq_index` accepts negative values: -1 is the last frequency. CSI and MR-GNI default to -1 and previously clamped it to index 0.
- CLEAN stays in the frequency lane with role *postprocessing*, because it consumes S(f).

**Docs and tests**
- New docs: a README in every algorithm folder and in `gui/`, `gui/panels/`, `core/`, `io/`, `physics/` and `preprocessing/`; `algorithms/README.md`, `_TEMPLATE.py`, `CONTRIBUTING_ALGORITHMS.md` and `docs/ALGORITHM_CATALOG.md`.
- `tools/gen_algorithm_docs.py` regenerates the folder tables; a test fails when they are stale.
- New tests: `tests/algorithms/` (principles, PSF, regularization) and `tests/test_gui_algorithms_psf.py`.

### Stability gate
- Added `gui/state.py::AppState`; the main window's `dataset`, `raw_dataset`, `dataset_undo_stack`, `last_result`, `last_metrics` and `context_flags` are now properties backed by it, so the old API still works.
- Fixed worker thread safety: `_run_async` connected worker signals to plain Python closures, which PySide6 can run on the pool thread and which then touched widgets. A main-thread `TaskDispatcher` now delivers results, errors and progress on the GUI thread through queued slots. It also adds cancel, progress and a task registry (the basis for the G6 Task Center) and keeps workers alive until they finish.
- Added a global `sys.excepthook` / `threading.excepthook` and rotating file logging to `logs/mwi_lab.log` (overridable with `MWI_LAB_LOG_DIR`).
- Offscreen runs no longer open modal error dialogs; errors go to the log instead.
- Added `gui/plotting.py::MarkerPlotWidget` and `MarkerTableWidget`.
- Added `tests/test_gui_smoke.py`.
- Theme switching now restyles every `PlotWidget` in the window, including legend text colour.

### Feature 1 — Tissue dielectric library and dispersion-aware physics
- New `mwi_lab.physics.tissue`: Cole-Cole / Debye / constant / tabulated (CSV) / mixture / temperature models; a library of 17 media; derived quantities; Fresnel TE/TM; planar multilayer reflection; echo prediction.
- `preprocessing/propagation.py`: `set_propagation_medium_from_tissue`, `compensate_dispersion`, `dispersion_compensation_filter`.
- New algorithm `bpa_dispersive`, with an `AlgorithmManifest`, gated by the compatibility engine.
- `simulate_point_scatterers(background_medium=…)` and `PointScatterer.tissue`; `simulate_tissue_phantom` and `breast_phantom_regions`. `Forward2DTMOperator` now accepts a complex (lossy) background permittivity; real inputs behave as before.
- New GUI page "Tissue & Physics" (page 4). `tests/test_phase2_gui_pipelines.py` page count changed from 13 to 14.

### Conservative decisions (per the "pick the most conservative option" rule)
- Tabulated (CSV) models return NaN outside the measured range instead of extrapolating.
- No default temperature coefficients are shipped.
- The background-medium velocity is the **phase velocity at the band centre**, not c/√ε′.
- Loss compensation is capped at 40 dB by default.
- The tissue phantom keeps `ds.permittivity_bg` real at the band centre. The existing inverse solvers assume one real background, and this mismatch is recorded in `physical_assumptions`.
