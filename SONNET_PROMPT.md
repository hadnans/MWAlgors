# mwi_lab: 3-phase implementation prompt

You are implementing features in `mwi_lab`, a PySide6 + pyqtgraph microwave-imaging desktop app (`src/mwi_lab`, Python 3.12, `.venv`). The design below is decided and was checked against the code. Follow it; do not re-plan or survey the repo. Do Phase 0 → 1 → 2 → 3 → Final test, in order.

## Rules

**Tokens**
- Open only the files named in the step, and only the relevant part (`grep -n "def name"`, then read that range). `gui/plotting.py`, `dsp_panel.py`, `algorithms_panel.py` and `app.py` are large; never read them whole.
- No screenshots, no launching the app, no subagents, no knowledge-base or skill lookups, no new docs except the CHANGELOG lines at the end. The user checks the GUI by eye.
- No tests during phases. After each phase run only an import check:
  `$env:QT_QPA_PLATFORM='offscreen'; .venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'src'); import mwi_lab.gui.app"`
- Between phases write at most 5 lines: what was done, any deviation. Then continue without asking.

**Code**
- Numerics go in Qt-free modules (`core/`, `io/`, `preprocessing/`, `pipelines/`, `metrics/`, `export/`). Panels only build widgets and call callbacks. Handlers go in the `gui/controllers/*.py` mixins. Wiring goes in `gui/app.py::_build_panels`.
- Change the dataset only through `self._push_dataset_step(new_ds)`, one call per user action so Ctrl+Z undoes it in one step. Never mutate `self.dataset`; use `.copy()`.
- Slow work goes through `self._run_async(task, done, msg, trigger_widgets=[...], guard_dataset=True)`. Never touch widgets inside `task`.
- Guard every modal dialog with `os_headless()` (`gui/controllers/_common.py`), or offscreen tests hang.
- Reuse `gui/widgets.py` (`make_card`, `make_primary_button`, `make_secondary_button`, `right_aligned_row`, `add_form_row`, `constrain_input`, `safe_text`). Icons: only names in `gui/resources/icons`.
- Keep existing public names, handler names and widget attributes (tests use them). New constructor callbacks are optional and go last. Do not add pages: a test requires `win.tabs.count() == 15`.
- Menu commands are one `ActionSpec` in `gui/shell/actions.py`; ids and shortcuts must be unique and the handler must exist on the window.
- No new dependencies. Do not commit or push. Do not weaken an existing test to make it pass.

**Data conventions**
- `S[tx, rx, f]`, 0-based inside, 1-based in every label, table and JSON file. `time_signals` rows are **channels** (rows of `tx_rx_pairs`), not antennas.
- For file `T{i}_R{j}.s2p`: `S11` = reflection at antenna i, `S22` = reflection at antenna j, `S21` = i→j, `S12` = j→i. The raw four are in `ds.metadata["S11_matrix"]`, `["S21_matrix"]`, `["S12_matrix"]`, `["S22_matrix"]`, each indexed `[tx, rx, f]` by file. `ds.metadata["file_records"]` holds filename, `tx_idx`, `rx_idx`.

---

## Phase 0: fix these confirmed bugs first (later phases depend on them)

1. **Every 3D run fails (Nz > 1).** `postprocessing/blobs.py::detect_targets` indexes `norm[iy, ix]` on a 3D array, so `metrics/evaluation.py::evaluate_reconstruction` raises TypeError. Add to `blobs.py` `peak_slice(result, domain) -> (result2d, domain2d, iz)`: take the z-slice holding the intensity maximum inside the phantom mask, slice `intensity`, `magnitude`, `normalized_image`, `log_image_db`, set `permittivity_map=None`, and use `dataclasses.replace(domain, z_range=(z, z), nz=1)`. For 3D input both functions work on that slice, report the true `z`, set `result.target_localization` on the original result, and add `metrics["slice_z_m"]`. For 3D, localization error includes z.
2. **Stale cached images.** `gui/state.py::dataset_hash` ignores antenna positions; add `antenna_positions`, `tx_rx_pairs`, `reference_S`. The `cache_key` in `controllers/algorithms.py::_on_run_algorithm` ignores `nz` and `z_range`; add both.
3. **Antenna subset crashes after IFFT.** `_on_apply_antenna_subset` slices `time_signals` by antenna index instead of channel. Create `core/setup_ops.py` with pure functions and make the controller handlers thin callers:
   - `subset_antennas(ds, idx)`: slice positions, `S`, `reference_S` and the four `S**_matrix` by antenna; slice `time_signals` and `reference_time_signals` by the kept-channel mask; remap pairs and `file_records`; reset `active_channel_indices`. Raise ValueError if no channel survives. Store `metadata["antenna_labels"]` (original 1-based numbers) and, first time only, `metadata["pre_subset"] = {antenna_positions, file_records}`.
   - `remap_pairs(ds, records)`: also move `reference_S` and the four matrices, drop time signals and `reference_time_signals`, and raise if two rows map to the same (Tx, Rx) or an index exceeds the coordinate table.
   - `set_positions(ds, pos)`.
   - Every antenna label in the GUI uses `antenna_labels` when present, so antenna 5 stays "5" after subsetting.
4. **Frequency-domain subtraction is wrong for multistatic data** (`preprocessing/frequency.py::subtract_frequency_reference`). `spatial_average` averages over unmeasured zero cells and writes values into them: use measured pairs only. `rotational_differential` rolls through the flat pair list and mixes different Tx–Rx spacings: replaced in Phase 1.3. Delete the dead `if ... if False else 0` block.
5. **Stale time data.** When frequency-domain subtraction runs while `time_signals` exists, set `time_signals`, `time` and `reference_time_signals` to None and `time_signal_kind="none"`. Auto-IFFT rebuilds them on the next time-domain run.
6. **1-port SOL destroys arrays.** `preprocessing/calibration.py::apply_sol_1port_calibration` calibrates `S[0,0]` only and returns a 1×1 matrix. Calibrate every measured Tx==Rx channel, leave transmissions untouched, keep the shape. Vectorize with `np.linalg.solve(A[nf,3,3], b[nf,3,1])`. The exact-recovery test must still pass.
7. **Mapping table is empty without coordinates.** `geometry_panel.py::refresh` returns before `_populate_file_mapping_table`; call it before that return.
8. **Inverse solvers are always blocked on real data.** Only the MoM and tissue demos set `has_forward_model`. In `AppState.set_dataset`, `push_step`, `undo`, `redo`, `revert_to` and `reset_to_raw`, set it True when the caller passed `forward_available` for this dataset, or when `S`, `frequencies` and `antenna_positions` all exist (the Born solvers use an analytic homogeneous-background Green's function). In the second case also set `context_flags["forward_model_kind"]="homogeneous"`, and have `check_algorithm_compatibility` add the warning "Assumes a homogeneous background, εr = …; set it in Preprocessing". An explicit `has_forward_model: False` context must still block (existing test).

---

## Phase 1: VNA data, subtraction, geometry, calibration

**1.1 Channel identification.** New `core/channels.py`:
- `describe_record(rec)` → `S11: reflection @ Ant i`, `S21: transmission i→j`, and so on. For Tx==Rx files the imaging channel is S11 (reflection).
- Show it as one new read-only last column "Channels" in `geometry_panel.tbl_file_map`, and as a file table (File, Tx, Rx, Reflection, Transmission, Status) in `data_panel.refresh_summary`. Colour reflection and transmission differently and always include the word.
- `expand_channels(ds, reflections=True, reverse=True)`: opt-in, never automatic. Adds S11→(i,i), S22→(j,j), S12→(j,i) as real channels. Never overwrite a measured pair; if several files give the same reflection, keep the first and record the spread in metadata. Allow it only on raw data: raise if the history contains a subtraction, calibration, window or gate, because the raw matrices do not contain those steps. Set `measurement_mode="multistatic"` and clear time signals. Button on the mapping tab: "Use S11/S22/S12 as extra channels".

**1.2 Import diagnostics.** New `io/channel_diagnostics.py::diagnose(ds) -> list[ChannelDiagnostic]` (filename, tx, rx, severity, message), per file on S11 and S21. Thresholds are module constants:
- dead: all zero, non-finite, or median |S21| < −90 dB
- noisy: lag-1 coherence `|Σ conj(x[k])·x[k+1]| / Σ|x|²` < 0.5 (do not use differences of S: cable delay rotates phase and gives false alarms)
- unplugged/open: median |S11| > −1 dB with < 0.3 dB standard deviation
- non-physical: |S11| or |S21| > 1.05
- weak: median |S21| more than 30 dB below the median of the other transmission files

Skip S21 checks for 1-port or Tx==Rx files. `controllers/data.py` has three near-identical `_done` functions (multi-select, folder, zip): replace them with one `_report_assembly(ds, rep, source)` that runs `diagnose`, stores the result in `ds.metadata["channel_diagnostics"]`, writes a summary at the top of `txt_data_info` ("3 of 28 files need attention: …") and emits a status message. No modal popup.

**1.3 Reference and rotation subtraction.** New `preprocessing/reference.py`:
- `attach_reference(ds, ref_ds)`: match by (Tx, Rx) through `antenna_labels`; the reference must cover every measured pair, otherwise raise listing the missing pairs. If the grids differ, interpolate real and imaginary parts, but raise if the reference band does not cover the data band. If the target was expanded, expand the reference the same way. Warn if the target was already calibrated, windowed or gated.
- Empty subtraction: `S − reference_S`. Raise if that history entry already exists (double subtraction).
- `rotation_subtract(ds, mode, shift)` with `rotational_differential` and new `mean_rotation`. Group channels by bistatic offset `d = (rx − tx) mod N`. Differential: channel (t, r) minus channel ((t−Δ) mod N, (r−Δ) mod N); allow negative Δ. Mean: channel minus its group mean. Work on `S` when present, otherwise on `time_signals` rows, using the same grouping helper.
- Differential mode drops channels with no partner and reports the count. If any group used by mean mode has one member, drop it too. If nothing is left, raise: "Rotation subtraction needs the same Tx–Rx spacing measured at several positions. T1→R2, T1→R3, T1→R4 alone cannot be rotation-subtracted; use an empty scan." This is a real case for this user.
- Warn when antennas are not evenly spaced on a circle or not numbered around it. Status text after success: differential mode leaves a negative ghost rotated by Δ; mean mode removes a centred target.
- Route all three existing entry points through this module: `subtract_frequency_reference`, `subtract_time_background`, and plugin `algorithms/preprocessing/background_subtraction.py` (add the new mode to its `PARAMS`; the pipeline ops then inherit it). In `_on_bg_sub`, `empty_reference` always uses the frequency path when `reference_S` exists, even if time signals are loaded.
- UI, in the clutter card of `preprocessing_panel.py`: buttons "Load Empty/Reference Scan…" (files or folder; same loader and pair dialog as import) and "Subtract Empty (Target − Empty)", a label with the attached reference name, `mean_rotation` in `cb_bg_mode`, and a Δ spin box enabled only for the differential mode.

**1.4 Geometry plot.** In `geometry_panel._render_geometry` (it receives only positions; read pairs and labels from `self._last_dataset`):
- One `pg.TextItem` per antenna with its number, pushed slightly outward from the array centre.
- Links: draw all lines and arrowheads as **one** `PlotDataItem` with `connect="pairs"`, arrowheads being two short segments in data coordinates near the Rx end. Do not use one item per link. A Tx==Rx channel is a ring round the antenna.
- Controls above the plot: "Numbers", "Tx→Rx links", and a "Tx: All / 1 / 2 …" selector. Default to Tx 1 when there are more than 64 links. Unchecked antennas hide their links live.
- If the preview array size differs from the dataset, draw numbers only.

**1.5 Setup presets.** New `io/setup_preset.py`: `save_preset(path, ds, domain)`, `load_preset(path)`, `apply_preset(ds, preset) -> (ds, notes)`. JSON: `{"schema": "mwi_setup/1", "antenna_positions_m": …, "active_antennas": […], "file_pairs": {"T1_R2.s2p": [1, 2]}, "background": {eps_r, sigma}, "domain": {…}}`. Save the full array from `metadata["pre_subset"]` when a subset is active. Apply order: remap → positions → background → subset, as **one** undo step. Match files by basename and report the unmatched ones. Validate fully before changing anything. Buttons "Save setup…" / "Load setup…" on the Geometry page plus two File menu actions.

**1.6 Calibration.**
- At the top of `_on_run_algorithm`, before any IFFT: if `entry.manifest.requires_calibration_standards`, call `self._on_open_calibration_dialog(algorithm_id=aid)` and return. This covers `solt`, `trl`, `2x_thru` and `afr`. Give `CalibrationDialog` a `select_tab(algorithm_id)`. Show these entries as "opens calibration dialog" instead of blocked in `update_compatibility`. The existing slot is wired to a clicked signal, so make sure the emitted bool is not taken as the id.
- New tab "1-Port SOL (S11)": Short, Open, Load as `.s1p` or `.s2p`, a port 1/2 choice for `.s2p`, and a note that one SOL set is valid only for channels measured through the same VNA port and cable.
- SOLT, TRL and 2x-Thru need a 2×2 matrix, so they always fail on an assembled multi-antenna set. Add `calibrate_file_pairs(ds, fn)`: for each file record with Tx≠Rx build the 2-port from its four matrices, calibrate it, write the four matrices back, and refresh `S` from S21 or S12 according to `primary_transmission`. Use it automatically when `S` is larger than 2×2 and the matrices exist. Copy Tx==Rx channels unchanged and say so. Refuse if the data was already subtracted.
- Interpolate standards to the data grid, and raise if they do not cover the band.

---

## Phase 2: algorithms, chaining, result windows

**2.1 Browser layout** (`algorithms_panel.py`). Remove the legend `QLabel`; put its HTML as the tooltip of a small "?" `QToolButton` in `prep_row`. Column 0: stretch, at least 240 px. Input column: a short code (`s(t)`, `S(f)`, `K(f)`, `Image`, `Any`) with the full text as tooltip. "#" column: narrow. Full name in the column 0 tooltip. `left_inner` minimum 400, splitter `[460, 640]`.

**2.2 Shared result view.** New `gui/result_view.py::ResultView(QWidget)`: move the scale/floor/colormap bar, slice bar, 3D button, `ImageMarkerWidget`, `redraw_image`, `_on_slice_axis_changed` and `_on_open_3d_view` out of `AlgorithmsPanel`. The panel hosts one `ResultView` and re-exposes the old names (`cb_scale`, `sp_db_floor`, `cb_cmap`, `slice_bar`, `cb_slice_axis`, `sl_slice`, `lbl_slice_pos`, `btn_open_3d`, `img_view`, `redraw_image`). Give the slice slider mouse-wheel and arrow-key stepping. Pass the domain's `phantom_radius_m` and the antenna positions to the 3D viewer (neither arrives today), and in `volume_viewer.open_volume_3d_html` use `include_plotlyjs=True`, because lab PCs may be offline.

**2.3 Multiple windows.** `ResultWindow(QMainWindow)` in the same file: a `ResultView`, metric cards, and a title with algorithm, key parameters and time. It owns its result, metrics and settings, so later runs do not change it. Button "Open Result in New Window" beside the result title. Keep the windows in `self._result_windows`, use `WA_DeleteOnClose`, remove on close, close all in the main `closeEvent`, and follow theme changes. Also offer it on double-click in the Comparison history table; that table is sortable, so look the record up by run ID, not row.

**2.4 Refresh (↻).** Add the button in `gui/shell/plot_toolbar.py` through the existing `_add`. It calls `plot.refresh_callback` when set and is hidden otherwise. Wire it to each panel's existing refresh or replot method for S-parameters, DSP, geometry and results. It must never run an algorithm, and must keep zoom and markers. Store the dataset hash in `result.metadata` when a run is recorded; if the active dataset has changed since, refresh shows "Image is from an earlier dataset state; re-run to update".

**2.5 Guided chain.** Correct one idea in the original request: Tikhonov, TSVD, CSI and similar output an **image**, so they cannot feed DAS or DMAS. The valid order is:
`calibrate / subtract / filter (0..n, dataset→dataset) → ONE image former (beamformer OR regularized/nonlinear inverse) → image post-processing (0..n) → end`. Combining two images is fusion, which the existing Hybrid Pipeline already does.
- New Qt-free `pipelines/chain.py::ChainSession(registry, dataset, domain, context)`: `options()` returns steps grouped by stage with status and reason; `run_step(aid, params)`; `undo()`; `to_pipeline()`.
- Classify by `entry.kind`, not role: `transform` returns a dataset, `image` returns an image, `postprocess` needs an image, `analysis` is a side result that does not advance the chain, `unavailable` is listed disabled with its reason (all 7 learned models need training data or torch; do not fake them). `clean` has role postprocessing but kind `image`, so it is an image former.
- Compute compatibility on the **actual current intermediate dataset** with `check_algorithm_compatibility`, so only truly runnable next steps are enabled. Insert the bandpass IFFT automatically before time-domain steps and show it as a step. Run image steps through `ExperimentManager.run_and_record` so they reach Comparison.
- In `pipelines/builder.py`: `execute_pipeline` silently ignores every post stage except `detect_targets`; make it run any `postprocess` plugin through `run_entry(..., last_result=fused)` and raise on unknown names. `validate_pipeline` must resolve `_STAGE_ALIASES` too.
- UI: put a `QTabWidget` in `pipelines_panel.py`: "Guided chain" first, existing editor second. Guided tab: finished steps with ✓, next-step choices by stage, parameters, "Run step", "Undo step", "Apply data steps to dataset" (one undo step), "Save as pipeline". Reuse the parameter-form code from `AlgorithmsPanel` by moving it to a small shared widget, not by copying it. Add a "Next step ▸" menu beside the result title that opens the chain at the current result. A new or changed dataset resets the chain with a message.

---

## Phase 3: comparison, report, tutorial

**3.1 Multi-algorithm comparison.** `ExperimentManager.run_many(ds, domain, ids, params_by_id, context, progress, cancelled) -> list[RunOutcome]` (record or error per id). Run one at a time in one worker so runtimes are comparable; one failure must not stop the rest. Prepare the time-domain copy once up front, and give every algorithm the same dataset. For progress and cancel give the worker function a parameter named exactly `task_context` (`TaskWorker` injects it; it has `.progress(pct, msg)` and `.check_cancelled()`).
UI: new first tab "Compare algorithms" in `comparison_panel.py`: a checklist of `kind == "image"` entries (blocked ones disabled with the reason), a 2–5 limit that disables Run, preset "DAS, DMAS, CF-DAS, Tikhonov, CSI" (ids `das`, `dmas`, `cf_das`, `born_tikhonov`, `csi`), and Run / Cancel. Results are a grid of `ResultView`s with one shared scale, floor, colormap and slice, a card each for SCR, CNR, SMR, FWHM x/y and runtime, and "Open in window". Show "—" for missing values and the error text for failed runs. Label each card "qualitative" or "quantitative" from `output_kind`, and show "estimated, no ground truth" when `reference_status == "reference_free_only"`. Do not declare a winner.

**3.2 Lab report.** Move the maths of `DSPToolboxPanel._compute_fidelity_pair` to `metrics/fidelity.py` and keep the old method as a wrapper. New Qt-free `export/lab_report.py::build_lab_report(ctx: ReportContext, out_dir, html=True, pdf=True)`.
- Sections: dataset and processing history; channel diagnostics; S-parameter curves (reflection and transmission separately); time-domain pulses; fidelity table (state the reference channel); antenna map with numbers and Tx→Rx links; comparison metrics table; 2D images on one dB scale; for 3D the three orthogonal slices, plus the interactive Plotly figure in HTML only; settings and warnings.
- One figure-builder set feeds both outputs: HTML is one offline file with base64 PNGs, PDF uses matplotlib `PdfPages`. Use `matplotlib.figure.Figure` objects, never `pyplot` (this runs in a worker thread). `html.escape` every filename and label. Cap curves at 16 per plot and say how many were left out. Skip a missing section with one line of explanation; never fail the report for it. Compute pulses on a copy when no time data exists.
- Make "Build report" on the Export page call this through `_run_async`, and keep producing the existing bundle and marker table. For 3D results the bundle currently writes no image; use `peak_slice`.

**3.3 Tutorial.** New `synthetic/demo_vna.py::write_demo_scan(folder, n=8)`: writes `target/T{i}_R{j}.s2p`, `empty/T{i}_R{j}.s2p`, `coords.csv` and an `expected.json` target position, using `simulate_point_scatterers` with `static_clutter_amp > 0`, with realistic S11 and S22 (about −15 dB, frequency-dependent). New `gui/shell/tutorial.py`: a non-modal `TutorialDialog` driven by a list of steps (title, text, page_id, optional handler name, `is_done(window)`), with Back, Next, "Take me there" (`self._goto_page(page_id)`) and "Do it for me" on the demo scan. Steps: import → check diagnostics → coordinates and active antennas → empty/rotation subtraction → DSP and Fidelity → chain → comparison and windows → 2D/3D slices → report. Open it from a Help action `help.tutorial` and a Home button. Page ids are in `gui/shell/workspace.py`.

---

## Final: one test pass

1. Write one file, `tests/test_vna_workflow.py`, using `write_demo_scan` into `tmp_path_factory` and **one** module-scoped main window (building it is slow). Small sizes: 8 antennas, ≤ 51 frequencies, grids ≤ 25×25 (3D 11×11×5). Monkeypatch `QFileDialog`; never open a modal dialog. Follow the fixture style in `tests/test_gui_compat_surface.py`. Assert behaviour, not just "no exception":
   - Phase 0: 3D run gives metrics and the right z; the hash changes with positions; subset works with time signals and undoes in one step; unmeasured cells stay zero; SOL recovers known S11 on a multi-channel set.
   - Phase 1: labels for S11/S21/S12/S22; expansion puts S12 at (j,i); diagnostics flag an injected zero file and a noise file but not clean files with 5 ns cable delay; empty subtraction equals the clutter-free simulation; rotation pairs only equal offsets; single-Tx data raises the explanatory error; preset round trip; running `solt` calls the dialog opener (monkeypatch it); per-pair calibration with ideal standards returns the input.
   - Phase 2: a chain of subtraction → DAS → Otsu works, a second image former is not offered after an image, and it round-trips to a pipeline; two result windows keep different results; refresh adds no experiment record.
   - Phase 3: `run_many` with one failing id still returns the others; after empty subtraction the DAS peak is within 10 mm of `expected.json`; the HTML has no `http` script source and escapes a hostile filename; the PDF starts with `%PDF`; every tutorial page_id and handler exists.
2. Write `tools/run_tests.py`: runs each test file in its own process, 6 at a time, with `QT_QPA_PLATFORM=offscreen`, `MPLBACKEND=Agg`, `OMP_NUM_THREADS=2`, a temporary `MWI_LAB_LOG_DIR` and a 300 s limit per file. It prints one line per file and the last 30 lines only for failures.
3. Run `.venv\Scripts\python.exe -m pytest tests/test_vna_workflow.py -q -o addopts= -x`, fix, and repeat until green. Then run `tools/run_tests.py` once in the background. Baseline before your work: 20 files, 169 passed, 0 failed; the slowest file takes about 2 minutes. If something fails, fix the code and re-run only the failing files, then run the full set one last time.
4. The tissue GUI test rewrites three tracked images. Restore only those afterwards: `git checkout -- docs/screenshots/feature1_layers_dark.png docs/screenshots/feature1_tissue_dark.png docs/screenshots/feature1_tissue_light.png`
5. Add up to 15 lines to `CHANGELOG.md` under Unreleased, including the changed subtraction maths, and log that change in `docs/REFERENCE_AUDIT.md`.

**Finish with:** the pass/fail counts, files added, any deviation or unfinished item stated plainly, and a checklist of at most 10 things for the user to check by eye in the app.
