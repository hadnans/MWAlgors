# Changelog

## Unreleased

### Picture first, plain words, trust at a glance (`ENHANCEMENT_PLAN.md`)
- 9.1 Algorithms page: the picture is the main thing, numbers in a second tab; Quick Image opens the Workbench.
- 9.11 Methods, tissues and antennas are shown by their plain names; errors open in a readable box.
- 9.12 Page repairs: empty plots say what to do, "Empty scan" card, parameter sweep fields, more table rows.
- 9.3 Every picture says Supported, Weak or Not supported, with a ring at a trusted spot and grey below chance. The Geometry step is green only for positions from a file or entered by you.
- 9.8 One bar for steps and next step, "All tools" switch (simple at first start), Home with one large button.
- Squeezed number boxes, plot buttons and tab arrows widened.
- 9.7 "Why?" beside a weak grade lists the reasons with a fix each; the next-step bar shows the first.
- 9.4 Antennas and phantom outline on the picture, 2 mm pixels when fast, tabs for spots, paths at a spot and focus.
- 9.14 "Report" beside the picture writes HTML and PDF with grade and reasons; sessions keep the last 20 runs.
- 9.6 Comparison page: pictures first on one colour scale, strip of last pictures with pins, "Where do they agree".

### Antenna fidelity, honest benchmark statistics, depth estimate (`SONNET_IMPROVEMENT_PLAN.md`: A1, A2, A3, C1, D1)
- A1 Fidelity straight from spectra, a fidelity matrix and the delay spread (`metrics/fidelity.py`).
- A2 Compare the antennas of a loaded scan (`metrics/antenna_fidelity.py`); no window yet.
- A3 Read single-antenna `.s2p` files and compare them.
- C1 95 % ranges, paired tests and a ranking with shared ranks (`experiments/benchmark_stats.py`).
- D1 Depth budget and exposure estimate (`physics/link_budget.py`), new tab "How Deep" on the tissue page.
- A4 Window "Compare antennas" (View menu, and a button on the S-parameter Analysis tab).
- B1 PSF tab: one row of settings, the rest under "More settings", a larger picture.
- C2 Benchmark runs fast methods on 20 scans and can write a report; new command `mwi-lab benchmark`.
- D2 Compare two scans of the same thing (`metrics/repeatability.py`); not shown in the program yet.
- A5 Fidelity tab: compares with the most typical curve or an ideal pulse with the scan's band, correct path difference, antennas counted from 1; the lab report uses the same numbers.
- A6: `mwi-lab antennas FOLDER_OR_FILES` compares antennas on the command line.
- B2-B4: the PSF picture names its false echo, the cuts show the possible curve, one list of numbers.
- B5: Compare on the PSF tab shows names, a spot-against-false-echo plot and "Show together".
- B6: PSF can send the wave through a tissue and use the measured antenna response.
- B7: PSF uses theme colours, empty plots say what to press, CSV save, old results are cleared.
- C3: `experiments/benchmark_sweep.py` finds where a method breaks.
- C4: Comparison page has a Benchmark tab.
- D3: `experiments/detectability.py` gives the smallest target that can be found.
- D4: `experiments/antenna_study.py` compares two antenna sets position by position.
- D5: "Measure medium" also says which tissues the phantom is like.
- A7: `tools/study_fidelity.py` relates antenna likeness to picture quality.
- E1: import page has a measurement checklist.
- E2: Enter starts computations, Esc stops background ones, comparison pictures come first, plainer DSP labels and error windows.

### Repaired DMAS, no silent failures, better Quick Image (`ENHANCEMENT_PLAN.md`: 0.1, 2.1, 2.4, 2.6, 5.1)
- 0.1 All open work saved on the branch `enhance/phase-1`; measured scans are left out.
- 2.1 DMAS, F-DMAS, DS-DMAS and MICF-DMAS use the whole signal, not only its real part: at most 1.4 mm off at 12 signal phases (before: 63 mm). Targets found of 60: 23 → 51, 23 → 52, 17 → 45, 38 → 42. MICF-DMAS no longer depends on the file order; on lossy and all-hard scans it finds fewer than before. The old way is `complex_mode = real_rf` (not in MICF-DMAS).
- 2.4 A blank picture, or one that is bright only at its edge, says so (`metadata["failed_reason"]`). Level Set no longer shrinks to nothing. MR-GNI starts at the lowest frequency; it is still wrong when the empty scan drifted, but both methods now warn when their picture does not explain the scan at a frequency they were not fitted to. MR-GNI now takes about 10 s per picture instead of 4 s.
- 2.6 Sweeps go on after a failed setting, name no best one when none is valid, accept words in the Bayesian search and compare by peak over background, which also replaces SCR in comparison, report and exports. Hann weighting is ignored below 8 paths. Conductivity is in S/m (CSV column `conductivity_S_per_m`). Validation shows the right antenna pair, counted from 1.
- 2.6 The picture now counts up to 75 % of the ring radius (before 67.5 %), not the planned 90 %: that cost up to 23 points of hits with few paths and strong drift.
- 5.1 New algorithm Robust Image. Quick Image uses it for up to 7 antenna paths and BPA above, instead of DAS. On 1,800 fresh simulated scans the brightest spot is right in 70 % (DAS 51 %), false spots per picture 1.9 (3.0), in no kind of scan more than 1 point worse.

### Pictures that say how far to trust them (`ENHANCEMENT_PLAN.md`: 1.1–1.4, 3.1, 4.1, 9.0, 9.2, 9.9)
**Wrong results fixed**
- The permittivity typed in the import window changed only the label: pictures were still made with the speed of air. It now sets the wave speed.
- RMA took channel i for antenna i, so a scan stored in another order gave a wrong image without a warning. Channels are now sorted by the place of their antenna; a scan without the reflection of every antenna is refused.

**New**
- 1.1 `synthetic/hard_cases.py`: 12 hard scans (noise, wrong εr, drift, no empty scan, loss, 3 paths, two targets, empty …), made with the exact 2D wave instead of the ray model that the algorithms themselves use.
- 1.2 Numbers that count: targets missed, false spots, the error of every target, peak over background. "SCR" stays in the comparison history, the lab report, the exports and the sweeps.
- 1.3 `tests/test_image_invariance.py`: phase, gain, channel order and antenna numbers must not change a picture, and it must turn with the array. 35 algorithms × 5 changes: 157 pass; 18 known faults are listed in the file.
- 1.4 `tools/run_benchmark.py` and `benchmarks/baseline.json` (1,929 pictures). das, bpa, clean and eight others find 51 of 60 targets, dmas 23, tr_music 4. On scans without a target das and bpa mark 5 spots per picture: that is what the grade is for.
- 3.1 Fast back-projection for BPA, CLEAN and holography: 18 to 50 times faster, image equal to 0.001 %.
- 4.1 Every Quick Image is graded *Supported*, *Weak* or *Not supported*, with the reason under the picture. Check: `tools/check_evidence.py`. Of 1,000 simulated empty scans 12 came out as supported; of 169 supported spots from 7 or more paths 98.8 % were right.
- 9.0 `tools/gui_audit.py`: text check of the window in half a minute; today's list is `docs/gui_test/audit_baseline.txt`. The note under the picture no longer overlaps it.
- 9.2 From files to a picture with one press and one window. The import window asks for radius, places on the ring and medium ("Same as last time", "search"), and Import stays off until they are given. What the scan check finds comes first in the next-step bar.
- 9.9 The window no longer freezes: only the visible page is refreshed, the others when they are opened. Preprocessing, pages with markers and plots in their own window still follow at once. Two older tests that read a page without opening it now open it first. Quick Image blocks it for 169 ms on 256 channels × 801 points (before 1,560) and 45 ms on 64 × 51 (before 360). 20 undo steps of the large scan take 96 MB instead of 33 MB each.

**Changed default**: BPA `chunk_size` 2048 -> 16384 (speed only).
**Tests**: `test_hard_cases`, `test_truthful_metrics`, `test_image_invariance`, `test_benchmark`, `test_backprojection`, `test_evidence`, `test_one_press`, `test_gui_refresh`, `test_gui_audit`.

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
