# `gui/panels/`: one file per page

Each panel is a `QWidget` that builds its widgets and takes callbacks from `app.py`. Panels hold no
dataset state; they read what `app.py` passes in. Buttons listed in `self.dataset_buttons` are
enabled only while a dataset is loaded.

| File | Workspace › Page | What it does |
|---|---|---|
| `workbench_panel.py` | Workbench | The processing recipe (every step from scan to image), the image or the signals before / after a step, settings of the selected step |
| `data_panel.py` | Data › Data & Multi-S2P | Load files, assemble multi-S2P, synthetic generators |
| `sparam_panel.py` | Data › S11 / S21 Curves | Per-channel curves, markers, Smith chart, `Mark resonances` |
| `sparam_analysis_view.py` | … › Analysis tab | Resonances with Q and bandwidth, usable bands, VSWR, impedance, cable ripple and its distance, delay, coupling, noise, change against the empty scan, with a table to export |
| `validation_panel.py` | Data › Validation | Dataset checks table (click a row to plot) |
| `tissue_panel.py` | Signal › Tissue & Physics | Tissue library, layered-media echoes |
| `preprocessing_panel.py` | Signal › Preprocessing | Frequency ↔ time, windows, gating, undo / redo |
| `conditioning_view.py` | … › Clean and calibrate tab | Suggests spikes, antenna and cable calibration, impossible echoes and band for the loaded scan; before / after in S(f) and s(t) |
| `dsp_panel.py` | Signal › DSP Toolbox | Time-frequency views, gating, clutter tools |
| `geometry_panel.py` | Imaging › Geometry | Antenna arrays, imaging domain |
| `algorithms_panel.py` | Imaging › Algorithms | Workflow bar, browser grouped by role with input-lane chips, ParamSpec form (raw JSON under Advanced), How it works / Needs / PSF tabs (Needs marks what the loaded scan lacks), image or analysis result, metric cards |
| `psf_panel.py` | Imaging › PSF Explorer | Image of one small target: width and side spots against theory, two-target separation, algorithms side by side, sharpness over the whole area, depth sweep, filter factors for regularized inverses |
| `pipelines_panel.py` | Imaging › Hybrid Pipelines | Build and validate multi-stage pipelines (any transform plugin can be a stage) |
| `comparison_panel.py` | Studies › Comparison | Side-by-side runs and metrics history |
| `optimization_panel.py` | Studies › Optimization | Parameter sweeps; Apply Best loads the parameters into the Algorithms form |
| `mldl_panel.py` | ML Lab › Machine Learning | Channel check, channel groups, detectability by distance and noise, and training on your own labelled scans (cross-validated by position, with a chance test) |
| `recommender_panel.py` | Studies › Recommender | Suggests algorithms for the loaded data |
| `export_panel.py` | Report › Export & Tests | Bundles, reports, pytest runner |

To add a page (3 steps):
1. Create `my_panel.py` with a `QWidget` subclass (optional `properties_widget()` for the right dock).
2. Instantiate it in `MWILabMainWindow._build_panels()` as `self.my_panel`.
3. Add `PageSpec("<workspace>.my", "Title", "<icon>", "my_panel", -1)` to its `WorkspaceSpec` in
   `shell/workspace.py`.
