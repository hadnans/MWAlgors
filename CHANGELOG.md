# Changelog

## Unreleased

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
