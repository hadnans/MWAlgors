# mwi_lab: make the app easy to use

`mwi_lab` is a PySide6 microwave-imaging desktop app (`src/mwi_lab`, `.venv`). The features work and the tests pass (188). This task removes effort for someone who has VNA `.s2p` files and wants an image. Items marked ✗ were reproduced by running the code; the rest are missing. Do U1 to U9 in order, then Final. Do not survey the repo or re-plan.

## Rules

- Open only the files named, and only the needed range (`grep -n "def name"` first). No screenshots, no launching the app, no subagents. The user checks the GUI by eye.
- The working tree may hold uncommitted work. Never run `git checkout`, `restore`, `stash`, `reset` or `clean` on source files. Do not commit or push.
- Do not change algorithm maths, and keep existing public names, handlers and widget attributes. Add no pages: a test needs `win.tabs.count() == 15`. No new dependencies.
- Pure logic goes in Qt-free modules, handlers in `gui/controllers/*.py`, wiring in `gui/app.py`. Data changes go through `self._push_dataset_step(ds)`, new data through `self._set_dataset(ds, is_new_raw=True)`, slow work through `self._run_async(...)`.
- Guard modal dialogs with `os_headless()`, and skip `QSettings` reads and writes when headless, as `gui/shell/layout_store.py` does.
- Write UI text in plain words: what happened, then what to do next.
- No tests until Final. After each item run only:
  `$env:QT_QPA_PLATFORM='offscreen'; .venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'src'); import mwi_lab.gui.app"`

---

## U1. One import path, one dialog (`gui/controllers/data.py`)

Today there are five import routes that behave differently. Dropping or reopening a folder skips the coordinates and Tx/Rx steps and shows a shorter summary, and opening one file asks a second file question.

- Add `_import_paths(paths: list[str], preset: dict | None = None)`. Route all of these through it: `_on_load_single_file`, `_on_select_multi_touchstone`, `_on_assemble_s2p_folder`, `_on_assemble_s2p_zip`, `dropEvent`, `_open_path`. Keep those method names as thin callers. `.mwisession`, CSV and array files keep their current loaders.
- Create `gui/import_dialog.py::ImportScanDialog`, a single dialog for Touchstone sets:
  - file table: file, Tx, Rx (editable, prefilled by `suggest_pair_from_filename`)
  - antenna layout: Ring / Line / From CSV / Keep last, with radius or span **in mm**, and "Antenna 1 at … °" plus "Clockwise" for the ring
  - optional empty scan: files or folder
  - background εr
  - `values()` returns a plain dict, which is also the preset format for U2
- Reuse the table and CSV code of `AntennaCoordinatesDialog` and `MultiFilePairDialog`; keep both classes, other code uses them.
- ✗ Coordinate typing is unsafe: `0,08` silently becomes 0, and `80` typed as millimetres is accepted as 80 m. Show and accept mm, convert to metres on return, accept a decimal comma, mark invalid cells red and disable OK. Put the parsing in a Qt-free `parse_length_mm(text) -> float` that raises on bad text.
- ✗ Choosing a parent folder that holds both `target/` and `empty/` loads 56 files with 28 duplicate pairs. In a Qt-free `io/scan_folder.py::split_scan_folder(folder) -> dict`, group files by subfolder. If one subfolder name contains empty, background, reference, ref or bg, use it as the empty scan and the other as the target. If there are several groups and no such name, let the user choose in the dialog. Never merge two groups that contain the same pairs.
- When an empty scan is given, attach it with `preprocessing/reference.py::attach_reference` before the dataset is set, so it is one step.

## U2. Recent files that really reopen (`gui/state.py`, `gui/shell/home_page.py`)

- ✗ After importing 28 files, the recent entry is only `T1_R2.s2p`. Reopening it gives 4 channels and no antenna positions instead of 28 channels.
- ✗ Recent files are kept only in memory and in session files, so the list is empty after every restart.
- Add `AppState.recent_sets: dict[str, dict]`, keyed by the text shown in the list, for example `D:\scans\target (28 files)`, holding `paths` and the U1 preset. Keep `recent_files` a `list[str]`. `_open_path` looks in `recent_sets` first and imports without asking again. Make `format_recent` handle these keys, which are not real paths.
- Save both, plus the last folder used per purpose (open, save, coordinates, empty scan), in `QSettings`. Add `start_dir(kind)` and `remember_dir(kind, path)` to `gui/controllers/_common.py` and use them in the file dialogs under `gui/`; about 36 calls exist and most pass `""`.

## U3. Settings that follow the data

- ✗ The imaging grid ignores the array: for antenna radii of 30, 80 and 250 mm it is always ±60 mm with a 55 mm phantom. Add Qt-free `geometry/grid.py::suggest_domain(positions, velocity, f_max) -> ImagingDomain`: centred on the array, half-width 0.75 × the smallest antenna distance from the centre for a ring, phantom radius 0.9 × that, pixel size near λ_min/8 in the medium, limited to 41–121 pixels per side. For a line array, span the array in x and the same distance in front of it in y. Apply it when a **new raw** dataset with positions is loaded, or when positions are first attached. Never overwrite values the user has edited; track that with a flag. Add a "Fit to array" button in Geometry.
- ✗ The εr box does not follow the data: a dataset with εr = 9 still shows 1.00, so pressing Apply would silently reset it. Set `sp_er_bg` from `ds.permittivity_bg` in `PreprocessingPanel.refresh`, with signals blocked.
- Show geometry inputs in mm while keeping metres inside. If changing `sp_xmin` and similar would break tests that call `setValue` in metres, leave them and add a live "= −60 mm … +60 mm" label instead.

## U4. "Quick Image": files to picture in one click

This gives the most benefit. The user should not need to know the order of steps.

- Create Qt-free `pipelines/quick.py::quick_image(ds, registry, manager, domain, context, algorithm="das") -> (dataset, record, notes)`, using only existing functions:
  1. If an empty scan is attached and not yet subtracted, `subtract_background(ds, "empty_reference")`. Otherwise do **not** subtract anything, and add the note "No empty scan: static reflections may hide the target."
  2. If the algorithm needs time data and there is none, `sparam_to_time` with the same settings as `_ensure_time_domain_if_needed`.
  3. `manager.run_and_record(...)`.
- `notes` lists in plain words what was done and what was assumed (εr, grid, subtraction, algorithm). Show it under the image.
- Add `_on_quick_image` in `controllers/algorithms.py`. Push the prepared dataset as **one** undo step, then show the result and go to `imaging.algorithms`.
- Entry points: a primary "Quick Image" button on Home (opens import first when no data is loaded), a button in the command bar, and `ActionSpec("imaging.quick", "Quick Image", "View", "_on_quick_image", shortcut="F6")`.
- If antenna positions are missing, open the antenna layout part of the U1 dialog instead of failing.

## U5. Always show the next step

- Nothing moves or guides the user after import, and running with F5 from another page produces an image the user cannot see.
- Add a thin bar under the stepper (`gui/shell/next_step.py::NextStepBar`): one sentence, one button and a close button. Its content comes from a Qt-free `next_step(state, has_array, validation_worst, bad_files) -> (text, button, page_id or handler name)`, refreshed inside `_refresh_stepper`. Cases, first match wins:
  1. no data → "Load your scan" → import
  2. files need attention → "3 of 28 files need attention" → `imaging.geometry`
  3. no positions → "Tell the app where the antennas are" → `imaging.geometry`
  4. empty scan attached, not subtracted → "Subtract the empty scan" → subtract
  5. no image → "Ready to make an image" → Quick Image
  6. image present → "Compare algorithms or export a report" → `studies.comparison`
- After a run the user started with F5 or F6, switch to the Algorithms page. Do not switch for comparison runs or guided chain steps.
- ✗ After loading new data, the image from the previous data stays on screen. In `AppState.set_dataset`, when `is_new_raw` is true, clear `last_result` and `last_metrics` and emit `result_changed(None)`. Clear the image view too, and check that `_update_result_buttons(False)` runs. Keep the records in the comparison history.

## U6. Errors people can act on (`gui/errors.py`, `gui/app.py::_run_async`)

- ✗ Running DAS without coordinates shows "Compatibility Engine blocked 'das' (Requires Additional Input): …" followed by a Python traceback. It also leaves an extra undo step behind, because the IFFT is pushed before the check.
- Add Qt-free `explain_error(msg) -> (title, plain_text, action_id | None)` with a small table of patterns: missing antenna positions, needs multistatic data, needs time signals, missing empty-scan pairs, empty scan does not cover the band, rotation needs equal spacings, grid too large or out of memory, file not readable. Unknown errors show their last line only.
- `_show_error` shows the plain text, an action button when there is one ("Open Geometry"), and the traceback under "Show details". Keep the full text in the log and keep the method signature.
- In `_on_run_algorithm`, check compatibility **before** the automatic IFFT, on the data as it would be after it. When blocked, show the reason and leave the dataset and the undo history unchanged.

## U7. Never lose work (`gui/session.py`, `app.py::closeEvent`)

- ✗ Saving and reopening a session loses the file mapping, the cable check, the raw S11/S21/S12/S22 matrices, the grid and the undo history, and the processed data becomes "raw", so Reset to Raw no longer works.
- Save dataset metadata: NumPy arrays go in the `.npz` under a `meta__` prefix, JSON-safe values in `dataset_meta.json`; skip anything else and log it. Save `raw_dataset` the same way, plus the imaging grid, the selected algorithm and its parameters, and the last result with its metrics. Keep `allow_pickle=False`. Old session files must still open. The undo history is not saved; say so in the save message.
- `save_session` and `load_session` keep their signatures. Add optional `extra: dict | None = None` for the grid and algorithm, and return them from `load_session` so the window applies them.
- On close with unsaved steps or results, ask "Save session / Don't save / Cancel" (not when headless). Mark unsaved work with `*` in the window title.
- Autosave to one file in the app data folder 30 s after the last change, written in a worker to a temporary file that is then renamed. Delete it on a normal close. If it exists at start, offer to restore it on Home. Disabled when headless.

## U8. Simpler screens

- Preprocessing: show "Subtract Empty", "Rotation" and εr first. Put windowing, gating, conditioning and calibration in a collapsed "Advanced" group. Keep every widget attribute.
- Replace internal names in the subtraction list with readable text, and keep the internal name in `itemData`: "Empty scan (target − empty)", "Average of all channels", "Rotation: one step", "Rotation: mean". Add `set_bg_mode(name)` and `bg_mode()` to the panel and use them wherever the text is read or set: `_subtract_empty` and the shift-enable signal in the panel, and `_on_load_empty_reference_s2p` and `_on_bg_sub` in `controllers/preprocessing.py`. No existing test reads this list.
- Algorithms: add a "Recommended" group at the top of the tree with DAS, DMAS, CF-DAS and Tikhonov, each with one line on when to use it. Give blocked algorithms a "Why?" tooltip with the first reason in plain words.
- Rename the History entries for display only, for example "Converted to time domain" instead of `sparam_to_time(mode=bandpass, …)`, with the original text as tooltip. Do not change `processing_history` itself; code depends on it.

## U9. Start with a double-click

Add `Start MWI Lab.bat` in the project root. It changes to its own folder with `%~dp0` in quotes (the path contains spaces and `&`), and runs `.venv\Scripts\pythonw.exe run_app.py`. If `.venv` is missing, it prints how to install and waits for a key. Mention it at the top of the README.

---

## Final: one test pass

1. Add `tests/test_usability.py`. Copy the fixtures from `tests/test_vna_workflow.py` (`qapp`, `main_window`, `_no_dialogs`, `scan`) and use `write_demo_scan`. Use one module-scoped window and grids of at most 25×25. Assert results, not just "no exception":
   - every import route gives 28 channels, positions and the same summary for the demo target folder; the parent folder gives 28 target files plus an attached empty scan
   - `parse_length_mm`: "80", "80.0" and "80,0" give 80; "abc" raises
   - reopening a recent set restores 28 channels and positions without a dialog
   - `suggest_domain` scales with radii 30, 80 and 250 mm, and user-edited values survive a reload
   - the εr box follows the dataset
   - `quick_image` on the demo scan puts the peak within 10 mm of the target in `expected.json`, in one undo step
   - `next_step` returns the right case for each of the six states
   - loading new data clears the old image; a blocked run leaves the undo stack unchanged and its message has no traceback
   - a session round trip keeps `file_records`, the four matrices, the grid, the result and a working Reset to Raw, and an old-format session still opens
2. Run `.venv\Scripts\python.exe -m pytest tests/test_usability.py -q -o addopts= -x` until green.
3. Run `.venv\Scripts\python.exe tools/run_tests.py` once in the background. Baseline: 21 files, 188 passed, 0 failed. Fix failures without weakening tests, re-run only those files, then run the full set one last time.
4. The tissue GUI test rewrites three images. Restore only these: `git checkout -- docs/screenshots/feature1_layers_dark.png docs/screenshots/feature1_tissue_dark.png docs/screenshots/feature1_tissue_light.png`
5. Update the tutorial text in `gui/tutorial_dialog.py` for the new buttons, and add up to 10 lines to `CHANGELOG.md`.

**Finish with:** pass/fail counts, files added, anything unfinished stated plainly, and at most 10 things for the user to check by eye.
