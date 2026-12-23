# mwi_lab: fix and finish the 3-phase work

`mwi_lab` is a PySide6 + pyqtgraph microwave-imaging desktop app (`src/mwi_lab`, Python 3.12, `.venv`). A first version of all three phases is **already in the code (commit `102a811`)**. Most of the UI exists, but much of it is wrong underneath. Every fault below marked ✗ was reproduced by running the code. Repair and complete what is there; do not rebuild it, re-plan it or survey the repo. Work in order: A → B → C → D → Final.

## Rules

**Tokens**
- Open only the files named in a step, and only the relevant range (`grep -n "def name"`, then read that part). Never read `gui/plotting.py`, `dsp_panel.py`, `algorithms_panel.py`, `geometry_panel.py` or `app.py` whole.
- To see the existing new work in one file: `git diff 073bfe3 -- <file>`. New files: `gui/result_window.py`, `gui/tutorial_dialog.py`, `export/lab_report.py`.
- No screenshots, no launching the app, no subagents, no knowledge-base or skill lookups. The user checks the GUI by eye.
- No tests until Final. After each part run only:
  `$env:QT_QPA_PLATFORM='offscreen'; .venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'src'); import mwi_lab.gui.app"`
- Between parts write at most 5 lines, then continue without asking.

**Code**
- Do not commit or push. Do not run `git checkout`, `restore`, `stash`, `reset` or `clean` on source files; the user may be editing too.
- Numerics go in Qt-free modules; panels build widgets; handlers live in `gui/controllers/*.py`; wiring in `gui/app.py::_build_panels`.
- Change data only through `self._push_dataset_step(new_ds)`, once per user action so one Ctrl+Z undoes it. Never mutate `self.dataset`.
- Slow work goes through `self._run_async(task, done, msg, trigger_widgets=[...], guard_dataset=True)`. No widgets inside `task`. A task that takes a parameter named exactly `task_context` receives `.progress(pct, msg)` and `.check_cancelled()`.
- Guard every modal dialog with `os_headless()` (`gui/controllers/_common.py`).
- Keep existing public names, handlers and widget attributes, including the new ones. New callbacks are optional keyword arguments. Do not add pages: a test needs `win.tabs.count() == 15`.
- Menu commands are `ActionSpec`s in `gui/shell/actions.py` (unique id and shortcut, handler must exist on the window).
- No new dependencies. Do not weaken a test to make it pass.

**Data conventions**
- `S[tx, rx, f]`, 0-based inside, 1-based in every label. `time_signals` is always 2D and its rows are **channels** (rows of `tx_rx_pairs`), never antennas. `S` is always 3D. Delete the new branches that handle other shapes; `validate_dataset_shapes` forbids them.
- For `T{i}_R{j}.s2p`: `S11` = reflection at antenna i, `S22` = reflection at j, `S21` = i→j, `S12` = j→i. The raw four are in `ds.metadata["S11_matrix"]` … `["S22_matrix"]`, indexed `[tx, rx, f]` by file; `ds.metadata["file_records"]` lists the files.

---

## Part A: core faults (do these first; everything else sits on them)

1. ✗ **Every 3D run (Nz > 1) crashes**, including the new comparison, 2D montage and 3D buttons, so they can never be reached. `postprocessing/blobs.py::detect_targets` indexes a 3D array as 2D. Add `peak_slice(result, domain) -> (result2d, domain2d, iz)` there: take the z-slice holding the maximum inside the phantom mask, slice `intensity`, `magnitude`, `normalized_image`, `log_image_db`, set `permittivity_map=None`, use `dataclasses.replace(domain, z_range=(z, z), nz=1)`. For 3D input, `detect_targets` and `metrics/evaluation.py::evaluate_reconstruction` work on that slice, report the true z, set `target_localization` on the original result, and add `metrics["slice_z_m"]`. 3D localization error includes z.
2. ✗ **Old images are returned from cache.** `gui/state.py::dataset_hash` ignores `antenna_positions`, `tx_rx_pairs` and `reference_S`; the `cache_key` in `controllers/algorithms.py` ignores `nz` and `z_range`. Add them all.
3. ✗ **Antenna subset crashes once time data exists**: it slices channel rows by antenna index. Create `core/setup_ops.py` with pure functions, and make the handlers thin callers:
   - `subset_antennas(ds, idx)`: slice positions, `S`, `reference_S` and the four matrices by antenna; slice time arrays by kept-channel mask; remap pairs and `file_records`; reset `active_channel_indices`; raise if no channel survives. Store `metadata["antenna_labels"]` (original 1-based numbers) and, first time only, `metadata["pre_subset"]` (positions, file_records).
   - `remap_pairs(ds, records)`: also move `reference_S` and the four matrices, clear time arrays, regenerate the `reflection_channels` / `transmission_channels` text, raise on duplicate (Tx, Rx) or an index outside the coordinate table.
   - `set_positions(ds, pos)`.
   - All antenna labels use `antenna_labels` when present, so antenna 5 stays "5".
4. ✗ **Inverse solvers are blocked on real data on the Algorithms page but allowed in Pipelines and Comparison**, which force `has_forward_model=True`. Put the rule in one place, `AppState`: True when the caller passed `forward_available`, or when `S`, `frequencies` and `antenna_positions` all exist (the solvers use an analytic homogeneous-background Green's function). Re-evaluate in `set_dataset`, `push_step`, `undo`, `redo`, `revert_to`, `reset_to_raw`. Set `context_flags["forward_model_kind"]="homogeneous"` and have `check_algorithm_compatibility` add the warning "Assumes a homogeneous background, εr = …; set it in Preprocessing". Then remove the two local overrides (`pipelines/builder.py::validate_pipeline`, `studies.py::_on_run_multi_compare`). An explicit False must still block (existing test).
5. ✗ **Post-processing plugins return bad shapes.** `richardson_lucy_clean` and `cfar_2d_ca_os` return a flat `(289,)` image instead of `(17, 17)`, so the new "SVD → CF-DAS → CLEAN" preset cannot be displayed; both also fail on 3D. Return `domain.grid_shape`, and process 3D slice by slice along z with one global normalization. Make `run_entry` raise if a postprocess result has the wrong shape.
6. ✗ **1-port SOL.** The new dialog tab always fails: `_run_sol_1port` passes arrays, but `apply_sol_1port_calibration` needs `rf.Network`. Pass the networks. Also fix the function: it calibrates `S[0,0]` only and returns a 1×1 matrix. Calibrate every measured Tx==Rx channel, leave the rest untouched, keep the shape, vectorize with `np.linalg.solve(A[nf,3,3], b[nf,3,1])`, and interpolate standards to the data grid (raise if they do not cover the band). `test_sol_1port_calibration_exact_recovery` must still pass.

---

## Part B: VNA data, subtraction, geometry, calibration

**B1. Subtraction** (most important for image quality). Create `preprocessing/reference.py` and route `subtract_frequency_reference`, `subtract_time_background`, the `background_subtraction` plugin and `_on_bg_sub` through it. Delete the `np.roll` code in `_on_bg_sub`.
- ✗ Rotation: with shift 2 on T1→R2, R3, R4 nothing is subtracted, unmeasured cells get written, and no error appears. In the time path all 64 of 64 channels are paired with a different Tx–Rx spacing. Correct rule: group channels by `d = (rx − tx) mod N`; channel (t, r) minus channel ((t+Δ) mod N, (r+Δ) mod N), which matches the tooltip `S_k − S_{k+Δ}`. Use one grouping helper for `S` and for time rows, at every Δ including 1. Allow negative Δ.
- Add the missing mode `mean_rotation`: channel minus the mean of its own group. Add it to `cb_bg_mode` and to the plugin `PARAMS`. Enable `sp_rot_shift` only for the differential mode.
- Drop channels with no partner (or, in mean mode, alone in their group) and report the count. If none remain, raise: "Rotation subtraction needs the same Tx–Rx spacing measured at several positions. T1→R2, T1→R3, T1→R4 alone cannot be rotation-subtracted; use an empty scan." The user has exactly this kind of data.
- Warn if antennas are not evenly spaced and numbered around a circle. After success say: differential leaves a negative ghost rotated by Δ; mean removes a centred target.
- `spatial_average` in frequency: use and write measured pairs only (today it averages in zeros and fills empty cells).
- After any frequency-domain subtraction clear `time_signals`, `time`, `reference_time_signals` and set `time_signal_kind="none"`; auto-IFFT rebuilds them.
- ✗ Empty scan: loading a reference with 2 of 64 pairs covering 2–3 GHz is accepted silently; 62 pairs become zero and the band is extrapolated. When the shapes match, the frequency grids are not compared at all. Replace the body of `_on_load_empty_reference_s2p` with `attach_reference(ds, ref_ds)`: match by (Tx, Rx) through `antenna_labels`, raise listing missing pairs, interpolate only inside the band and raise otherwise, warn if the target is already calibrated, windowed or gated. Use the same pair dialog as normal import when filenames cannot be parsed, and accept a folder.
- ✗ With time data loaded, "empty_reference" does nothing. It must always use the frequency path when `reference_S` exists. Refuse a second empty subtraction. Add a one-click "Subtract Empty" button and a label showing the attached reference.

**B2. Cable check** (`io/multi_s2p.py`). ✗ Only an exactly flat or zero trace is flagged; pure noise at −60 and −100 dB and an open cable (|S11| ≈ 1) all show "OK". Move the checks to `io/channel_diagnostics.py` with module constants, keeping the `cable_status` field and the "WARN" prefix:
- dead: non-finite, zero, or median |S21| < −90 dB
- noisy: lag-1 coherence `|Σ conj(x[k])·x[k+1]| / Σ|x|²` < 0.5 (do not use differences of S; cable delay rotates phase and gives false alarms)
- open/unplugged: median |S11| > −1 dB with < 0.3 dB standard deviation
- non-physical: |S11| or |S21| > 1.05
- weak: median |S21| more than 30 dB below the median of the other transmission files

A constant-magnitude trace alone is not a fault; remove that rule. In `controllers/data.py` replace the three near-identical `_done` functions with one `_report_assembly(ds, rep, source)` that puts "3 of 28 files need attention: …" at the top of `txt_data_info`. Show the same file table (Reflection, Transmission, Cable Check) on the Data page; today only Geometry has it.

**B3. Extra channels.** Files hold S11, S22 and S12, but imaging uses only S21. Add `core/channels.py::expand_channels(ds, reflections=True, reverse=True)`, off by default, with a button on the mapping tab "Use S11/S22/S12 as extra channels": S11→(i,i), S22→(j,j), S12→(j,i). Never overwrite a measured pair. Allow it only before any subtraction, calibration, window or gate. Clear time data. `attach_reference` expands the reference the same way.

**B4. Setup presets.** ✗ Loading ignores the saved file mapping (saved Tx 3, still Tx 1 after load), only ticks the active antennas without applying them, and after a subset saves 4 of 8 antennas. Move the logic to `io/setup_preset.py` (`save_preset`, `load_preset`, `apply_preset(ds, preset) -> (ds, notes)`) and keep the two buttons. Save the full array from `pre_subset`. Apply mapping → positions → subset as **one** undo step, match files by basename, report unmatched files, validate before changing anything, write a `"schema": "mwi_setup/1"` key, and still read the current key names. Show errors in a message, not an exception.

**B5. Geometry plot.** Numbers and arrows work, and the arrow angle is correct; keep them. Fix: labels must use `antenna_labels`; numbers are taken after non-finite rows are removed, so they can shift; above 64 links nothing is drawn. Add toggles "Numbers" and "Links" and a "Tx: All / 1 / 2 …" selector that defaults to Tx 1 above 64 links. Unticked antennas hide their links.

**B6. Calibration shortcuts.**
- ✗ Run on #23 does not open the dialog: the code checks `"two_x_thru"`, but the registry id is `2x_thru`. Fix it in `controllers/algorithms.py` and in the dialog's `tab_map`; drop `ref_plane_ext`, which is not an algorithm. Test `entry.manifest.requires_calibration_standards` instead of a list of names. Show these entries as "opens calibration dialog", not blocked.
- SOLT, TRL and 2x-Thru need a 2×2 matrix, so they always fail on an assembled multi-antenna scan. Add `calibrate_file_pairs(ds, fn)` in `preprocessing/calibration.py`: for each Tx≠Rx record build the 2-port from its four matrices, calibrate it, write the four back, and refresh `S` according to `primary_transmission`. Use it automatically when `S` is larger than 2×2 and the matrices exist. Refuse after a subtraction. State in the dialog that one standard set is valid only for the VNA ports and cables it was measured with.

---

## Part C: algorithms, chaining, windows

**C1. Browser.** The legend is still a word-wrapped label under the tree. Replace it with a small "?" `QToolButton` in `prep_row` carrying the same tooltip (keep the `lbl_legend` attribute pointing to it). In the Input column show short codes (`s(t)`, `S(f)`, `K(f)`, `Image`, `Any`) with the full text as tooltip, and shrink the column to fit.

**C2. Result windows** (`gui/result_window.py`).
- ✗ Refresh replaces a window's image with the newest run of the same algorithm, so two DAS windows become identical. A window must always keep its own result and metrics; refresh re-reads display settings and overlays only. Remove the result from `on_refresh_provider`.
- ✗ Closed windows stay in `_result_windows` forever. Use `WA_DeleteOnClose`, remove on close, close all in the main `closeEvent`.
- Put key parameters and time in the title so two DAS runs can be told apart. Store the dataset hash in `result.metadata`; if the active data has changed, show "Image is from an earlier dataset state".
- Start 3D views on the peak slice. Pass `phantom_radius_m` and antenna positions to the 3D viewer (neither arrives today), and use `include_plotlyjs=True` in `volume_viewer.py`, because lab PCs may be offline.
- Open a window on double-click in the Comparison history table; it is sortable, so look up by run ID.

**C3. Chaining** (`pipelines_panel.py`, `pipelines/builder.py`).
- ✗ **This breaks an existing test**, `test_phase2_gui_pipelines.py::test_hybrid_pipeline_presets_and_guards`: it runs every preset from `get_preset_pipelines()` on monostatic data, and the new Tikhonov and TV presets need multistatic data. Do not edit the test. Move those two presets to a new `get_multistatic_presets()`, list both sets in the preset box, and disable the multistatic ones with the reason when the loaded data is monostatic.
- ✗ An unknown post-processing stage validates as OK and is skipped silently. Validate post stages, and raise on unknown names.
- ✗ The guide prints "✓ Compatible Chain" without checking anything except the IFFT. Make it call `validate_pipeline` on the loaded dataset and show the real errors and warnings; with no dataset say "Load a dataset to check". Insert the IFFT automatically when a time-domain branch needs it, and show it as a stage.
- `ml_contrast_enhancer` is an unsharp mask plus a threshold; nothing is learned. The project's integrity rules forbid presenting it as ML. Rename it `contrast_enhance`, remove "ML" from the labels and the tutorial, keep the old name as a load alias, mark the result as display-only, and compute metrics on the image before it. The 7 learned models stay listed but disabled with their reason (they need torch and training data).
- Tikhonov, TV and CSI output an **image**, so they cannot feed DAS; the "Tikhonov + DAS" presets are parallel branches that are fused. Say this in the preset names ("fused with") and the tutorial.
- Add the guided part that is still missing: Qt-free `pipelines/chain.py::ChainSession(registry, dataset, domain, context)` with `options()`, `run_step(aid, params)`, `undo()`, `to_pipeline()`. Order: dataset steps (0..n) → one image former → image post-processing (0..n). Classify by `entry.kind`, not role (`clean` is kind `image`; `analysis` is a side result). Check compatibility on the **actual current intermediate data**, so only runnable next steps are enabled. Run image steps through `ExperimentManager.run_and_record`. UI: a "Next step ▸" menu beside the result title and a "Guided chain" tab in the Pipelines page, with the current editor as the second tab.
- The preprocessing list in the editor has 6 entries; fill it from registry `transform` entries plus the built-ins, excluding those that need calibration standards.

---

## Part D: comparison, report, tutorial

**D1. Comparison.**
- ✗ If one algorithm fails, all results are lost. Add `ExperimentManager.run_many(...)` returning a record or an error per id; run one at a time in one worker with progress and cancel. Show failed and skipped algorithms as a card with the reason.
- Offer every `kind == "image"` entry in a scrollable checklist (now 8 fixed ones), blocked ones disabled with the reason; keep the current 8 at the top. Disable Run outside 2–5. The default set should be the user's: DAS, DMAS, CF-DAS, Tikhonov, CSI.
- Draw with `ImageMarkerWidget` instead of small static pictures, with shared scale, floor and slice, axes in mm, FWHM x and y, "Open in window", "qualitative" or "quantitative" from `output_kind`, and "estimated, no ground truth" when `reference_status == "reference_free_only"`. Do not declare a winner.

**D2. Lab report** (`export/lab_report.py`, keep `generate_lab_report`).
- ✗ Names are not escaped: a dataset called `<script>…` ends up as live script. `html.escape` every inserted string.
- ✗ Missing although promised: time-domain pulse plot, interactive 3D figure, and the PDF has only 3 figure pages with no tables. Add the pulses; for 3D add three orthogonal slices at the peak plus the Plotly figure (HTML only, embedded, offline); put the summary, cable, fidelity and metrics tables in the PDF.
- It runs on the GUI thread with `pyplot`. Run it through `_run_async` and use `matplotlib.figure.Figure` objects.
- It takes the last 6 runs of any dataset. Use only runs whose stored dataset hash matches the active data, and otherwise say which dataset state each image came from.
- For assembled scans plot reflection from S11/S22 in the metadata; `S[i,i]` is empty there and draws a line at −240 dB. Never plot unmeasured channels. Say how many curves were left out.
- Move the fidelity maths to `metrics/fidelity.py` and use it from both the report and `DSPToolboxPanel._compute_fidelity_pair`, so the numbers agree.
- Show processing history in full, and all warnings.

**D3. Tutorial** (`gui/tutorial_dialog.py`).
- ✗ It is almost unreachable: `CommandBar` accepts `on_tutorial`, but `app.py` never passes it, and there is no Help entry. Pass it, add `ActionSpec` `help.tutorial`, and add a Home page button.
- Add `synthetic/demo_vna.py::write_demo_scan(folder, n=8)`: writes `target/T{i}_R{j}.s2p`, `empty/T{i}_R{j}.s2p`, `coords.csv` and `expected.json`, using `simulate_point_scatterers` with `static_clutter_amp > 0` and frequency-dependent S11/S22 near −15 dB. Add a "Load demo scan" button to step 1.
- Mark a step ✓ when it is really done (dataset loaded, geometry present, subtraction in history, result present, and so on). Update the texts to match the final button names and the C3 wording.

---

## Final: one test pass

1. Write one file, `tests/test_vna_workflow.py`, with `write_demo_scan` in a temporary folder and **one** module-scoped main window. Small sizes: 8 antennas, ≤ 51 frequencies, grids ≤ 25×25 (3D 11×11×5). Monkeypatch `QFileDialog` and `QDialog.exec`. Follow the fixtures in `tests/test_gui_compat_surface.py`. Cover **every ✗ above** with an assertion on the result, not just "no exception", plus:
   - empty subtraction equals the clutter-free simulation, and the DAS peak is then within 10 mm of `expected.json`
   - rotation pairs only equal spacings, and single-Tx data raises the explanation
   - diagnostics flag zero, noise and open-cable files, and pass a clean file with 5 ns delay
   - per-pair calibration with ideal standards returns the input
   - all preset pipelines, on data of the type they need, give images of `domain.grid_shape`
   - a chain of subtraction → DAS → Otsu works and round-trips to a pipeline
   - the HTML has no external script source, and every tutorial page and handler exists
2. Write `tools/run_tests.py`: each test file in its own process, 6 at a time, with `QT_QPA_PLATFORM=offscreen`, `MPLBACKEND=Agg`, `OMP_NUM_THREADS=2`, `PYTHONUTF8=1`, a temporary `MWI_LAB_LOG_DIR` and a 300 s limit per file. One line per file; the last 30 lines only for failures.
3. Run `.venv\Scripts\python.exe -m pytest tests/test_vna_workflow.py -q -o addopts= -x` and fix until green. Then run `tools/run_tests.py` once in the background. Baseline at `102a811`: 20 files, 168 passed, 1 failed (the preset test in C3, which you must fix). Target: 169 passed plus your new file. These tests do not cover the new features, so passing them alone proves little. Fix failures, re-run only those files, then run the full set one last time.
4. The tissue GUI test rewrites three tracked images. Restore only these: `git checkout -- docs/screenshots/feature1_layers_dark.png docs/screenshots/feature1_tissue_dark.png docs/screenshots/feature1_tissue_light.png`
5. Add up to 15 lines to `CHANGELOG.md` under Unreleased, and log the changed subtraction and SOL maths in `docs/REFERENCE_AUDIT.md`.

**Finish with:** pass/fail counts, files added, anything unfinished stated plainly, and at most 10 things for the user to check by eye in the app.
