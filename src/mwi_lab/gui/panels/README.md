# `gui/panels/`: one file per page

Each panel is a `QWidget` that builds its widgets and takes callbacks from `app.py`. Panels hold no
dataset state; they read what `app.py` passes in. Buttons listed in `self.dataset_buttons` are
enabled only while a dataset is loaded.

| File | Workspace › Page | What it does |
|---|---|---|
| `data_panel.py` | Data › Data & Multi-S2P | Load files, assemble multi-S2P, synthetic generators |
| `sparam_panel.py` | Data › S11 / S21 Curves | Per-channel curves, markers, Smith chart |
| `validation_panel.py` | Data › Validation | Dataset checks table (click a row to plot) |
| `tissue_panel.py` | Signal › Tissue & Physics | Tissue library, layered-media echoes |
| `preprocessing_panel.py` | Signal › Preprocessing | Frequency ↔ time, windows, gating, undo / redo |
| `dsp_panel.py` | Signal › DSP Toolbox | Time-frequency views, gating, clutter tools |
| `geometry_panel.py` | Imaging › Geometry | Antenna arrays, imaging domain |
| `algorithms_panel.py` | Imaging › Algorithms | Workflow bar, browser grouped by role with input-lane chips, ParamSpec form (raw JSON under Advanced), Principle / Requirements / PSF tabs, image or analysis result, metric cards |
| `psf_panel.py` | Imaging › PSF Explorer | Point-target PSF: f spectrum + window, t pulse, 2D PSF, cuts, theory vs measured, depth sweep, overlay; filter factors for regularized inverses |
| `pipelines_panel.py` | Imaging › Hybrid Pipelines | Build and validate multi-stage pipelines (any transform plugin can be a stage) |
| `comparison_panel.py` | Studies › Comparison | Side-by-side runs and metrics history |
| `optimization_panel.py` | Studies › Optimization | Parameter sweeps; Apply Best loads the parameters into the Algorithms form |
| `mldl_panel.py` | ML Lab › ML / DL Lab | Training / inference demos |
| `recommender_panel.py` | Studies › Recommender | Suggests algorithms for the loaded data |
| `export_panel.py` | Report › Export & Tests | Bundles, reports, pytest runner |

To add a page (3 steps):
1. Create `my_panel.py` with a `QWidget` subclass (optional `properties_widget()` for the right dock).
2. Instantiate it in `MWILabMainWindow._build_panels()` as `self.my_panel`.
3. Add `PageSpec("<workspace>.my", "Title", "<icon>", "my_panel", -1)` to its `WorkspaceSpec` in
   `shell/workspace.py`.
