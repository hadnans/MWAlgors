# Chat handoff: mwi_lab 3-phase work

Condensed context from a Claude Code session on 2026-12-23. Not a verbatim transcript. It records what was asked, found and decided, so a new session can continue without repeating the investigation. The full task list is in `SONNET_PROMPT.md`; this file is the background to it.

## Current state (2026-12-23, 16:38)

- `SONNET_PROMPT.md` appears to be **implemented already**, by a different session or by the user. The work is in the working tree, **uncommitted**, on top of `102a811`: 38 changed files, 10 new source files, `tests/test_vna_workflow.py` and `tools/run_tests.py`.
- Full test run on that code: **21 files, 188 passed, 0 failed**. This includes 19 new workflow tests, and the preset test that failed at `102a811`.
- Not done by the session that wrote this file: a line-by-line review of the new code against the prompt, a check of the GUI by eye, or a test on real VNA files.

## How to use it

In a new session in this folder, paste:

`Read CHAT_HANDOFF.md. Check git log and git status first, because the code may have moved on. Then wait for my question.`

Do not ask a session to implement `SONNET_PROMPT.md` from scratch again. Use it as the checklist to review against.

## What the user asked for

1. Review a 3-phase checklist against the code, improve it, and turn it into a prompt for Sonnet.
2. After editing the code: re-read the files and update the prompt.
3. This file.

Preferences:
- Use as few tokens as possible.
- No screenshots; the user opens the app and checks it by eye.
- Focus on writing, debugging and fixing code.
- One test pass at the end, not tests throughout.
- Be specific about files, functions and what links to what, so Sonnet has little left to decide.

The original phases:
- **Phase 1:** reflection/transmission labels per file, cable diagnostics on import, empty-scan and rotation subtraction, numbered antennas with Tx→Rx arrows, setup presets (JSON), calibration shortcuts and 1-port SOL.
- **Phase 2:** algorithm browser layout, guided chaining, multiple result windows, refresh button, 2D/3D slice viewing.
- **Phase 3:** comparison of 2–5 algorithms, HTML/PDF lab report, built-in tutorial.

## Timeline

| Step | State |
|---|---|
| Start | Commit `073bfe3`, clean tree, 169 tests passed |
| First prompt | Written as "build these features", with a Phase 0 of bug fixes |
| User's edits | A first version of all three phases, committed as `102a811` |
| Second prompt | `SONNET_PROMPT.md` rewritten as "fix and finish" (Parts A–D and Final) |
| Tests at `102a811` | 20 files: 168 passed, 1 failed |
| Prompt implemented | Outside this session, uncommitted |
| Tests on that code | 21 files: 188 passed, 0 failed |

Claude changed no application code in this session, only `SONNET_PROMPT.md` and this file.

The test that failed at `102a811` was `tests/test_phase2_gui_pipelines.py::test_hybrid_pipeline_presets_and_guards`. It runs every pipeline preset on monostatic data, and the new Tikhonov and TV presets needed multistatic data. They now live in `get_multistatic_presets()`, and the test passes.

## Faults found at `102a811` (history)

These were confirmed by running the code **before** the prompt was implemented. The new tests and `CHANGELOG.md` cover most of them, but this session did not re-run each check on the new code.

| Area | Result |
|---|---|
| 3D (Nz > 1) | Every imaging run crashes in `detect_targets` with a TypeError. 14 algorithms tried, all affected. Comparison fails too |
| Rotation, shift 2, T1→R2/R3/R4 | Nothing subtracted, 3 unmeasured cells written, no message |
| Rotation on time data | 64 of 64 channels paired with a different Tx–Rx spacing |
| Empty scan, 2 of 64 pairs, 2–3 GHz | Accepted; 62 pairs silently zero, band extrapolated |
| Empty subtraction with time data loaded | Not applied |
| Cable check | Noise at −60 and −100 dB and an open cable all show "OK"; only the zero file is flagged |
| 1-port SOL tab | Always fails: `'numpy.ndarray' object has no attribute 's'` |
| Run on 2x-Thru (#23) | Dialog does not open: code checks `two_x_thru`, the id is `2x_thru`. SOLT and AFR do open it |
| Tikhonov on the Algorithms page | Blocked (no forward model), while Pipelines and Comparison allow it |
| Setup JSON | File mapping not restored; after a subset only 4 of 8 antennas are saved |
| Result window refresh | Replaces its image with the newest run of the same algorithm |
| Closed result windows | Still held in `_result_windows` |
| Comparison with one failing algorithm | No results shown at all |
| Post-processing | `richardson_lucy_clean` and `cfar_2d_ca_os` return a flat `(289,)` image for a 17×17 grid, and fail on 3D |
| Unknown post-processing stage | Validates as OK and is skipped |
| Lab report | A dataset name containing `<script>` is not escaped; no pulse plot, no 3D figure, no tables in the PDF |
| Tutorial | Toolbar button never created, no Help entry; opens only from the command palette |

Also confirmed earlier, on `073bfe3`:
- `dataset_hash` ignores antenna positions, so an old image can come from the cache.
- Antenna subset crashes when time data exists.
- `spatial_average` in frequency writes into unmeasured cells.
- `apply_sol_1port_calibration` returns a 1×1 matrix.

Found by reading only, not run:
- SOLT, TRL and 2x-Thru need a 2×2 matrix, so they should fail on assembled multi-antenna scans.
- The cache key omits `nz` and `z_range`.
- The report runs on the GUI thread and mixes runs from different datasets.

## Decisions and why

- **Rotation subtraction needs the same Tx–Rx spacing at several positions.** T1→R2, T1→R3, T1→R4 alone has none, so the app must say so and suggest an empty scan. The user has this kind of data.
- **Tikhonov, TV and CSI output an image, not signals.** They cannot feed DAS or DMAS. Valid chain: dataset steps → one image former → image post-processing. Combining two images is fusion.
- **`ml_contrast_enhancer` is not machine learning.** It is an unsharp mask plus a threshold. `antigravity_master_prompt.md` forbids fake implementations, so it was renamed `contrast_enhance`; the old name still loads.
- **The 7 learned models stay disabled.** They need torch and training data; torch was not among the installed packages.
- **Extra channels (S11, S22, S12) are opt-in** and allowed only on raw data, because the stored raw matrices do not contain later processing.
- **Noise detection uses lag-1 coherence, not differences of S.** Cable delay rotates phase and would cause false alarms.
- **Inverse solvers become available on real data** with a warning that they assume a homogeneous background, because their Green's function is analytic.
- **No new pages:** a test fixes the count at 15.

## Code map

- Import: `src/mwi_lab/io/multi_s2p.py`, `gui/controllers/data.py`
- Dataset and state: `core/dataset.py`, `gui/state.py`, `core/compatibility.py`
- Subset, remap, extra channels, presets: `core/setup_ops.py`, `core/channels.py`, `io/setup_preset.py`
- Cable check: `io/channel_diagnostics.py`
- Result stamping and cache identity: `core/fingerprint.py`
- Demo scan: `synthetic/demo_vna.py`
- Subtraction: `preprocessing/reference.py`, `preprocessing/frequency.py`, `preprocessing/time_domain.py`, `gui/controllers/preprocessing.py`
- Calibration: `preprocessing/calibration.py`, `gui/dialogs.py`
- Geometry: `gui/panels/geometry_panel.py`
- Algorithms: `algorithms/registry.py` (66 entries: 35 image, 15 transform, 5 analysis, 4 postprocess, 7 unavailable), `gui/panels/algorithms_panel.py`, `gui/controllers/algorithms.py`
- Result windows: `gui/result_window.py`
- Chaining: `pipelines/chain.py`, `pipelines/builder.py`, `gui/panels/pipelines_panel.py`
- Comparison: `experiments/manager.py`, `gui/panels/comparison_panel.py`, `gui/controllers/studies.py`
- Report: `export/lab_report.py`, `metrics/fidelity.py`, `gui/controllers/export.py`
- Tutorial: `gui/tutorial_dialog.py`, `gui/shell/command_bar.py`, `gui/shell/actions.py`

Data conventions: `S[tx, rx, f]`, 0-based inside and 1-based in labels. `time_signals` rows are channels, not antennas. For `T{i}_R{j}.s2p`: S11 = reflection at i, S22 = reflection at j, S21 = i→j, S12 = j→i.

## Running the tests

- Run `.venv\Scripts\python.exe tools/run_tests.py`. It runs each file in its own process, 6 at a time, and took under 2 minutes.
- The tissue GUI test rewrites `docs/screenshots/feature1_layers_dark.png`, `feature1_tissue_dark.png` and `feature1_tissue_light.png`. Restore only those three afterwards with `git checkout -- <file>`.
- `tests/test_vna_workflow.py` covers the new features; the older files do not.

## Open

- Commit the working tree once the user is happy with it.
- Review the uncommitted diff against `SONNET_PROMPT.md`.
- The user checks the GUI by eye: 3D slices, result windows, guided chain, comparison, lab report, tutorial.
- Try it on real files, especially T1→R2, R3, R4 with an empty scan. So far the subtraction has been checked only on simulated data.
