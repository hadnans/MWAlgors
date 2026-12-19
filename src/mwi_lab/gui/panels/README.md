# `gui/panels/`: one file per sidebar page

Each panel is a `QWidget` that builds its widgets and takes callbacks from `app.py`. Panels hold no
dataset state; they read what `app.py` passes in. Buttons listed in `self.dataset_buttons` are
enabled only while a dataset is loaded.

| File | Page | What it does |
|---|---|---|
| `data_panel.py` | Data & Multi-S2P | Load files, assemble multi-S2P, synthetic generators |
| `sparam_panel.py` | S11 / S21 Curves | Per-channel curves, markers, Smith chart |
| `validation_panel.py` | Validation | Dataset checks table (click a row to plot) |
| `tissue_panel.py` | Tissue & Physics | Tissue library, layered-media echoes |
| `preprocessing_panel.py` | Preprocessing | Frequency ↔ time, windows, gating, undo / redo |
| `dsp_panel.py` | DSP Toolbox | Time-frequency views, gating, clutter tools |
| `geometry_panel.py` | Geometry | Antenna arrays, imaging domain |
| `algorithms_panel.py` | Algorithms | Workflow bar, browser grouped by role with input-lane chips, ParamSpec form (raw JSON under Advanced), Principle / Requirements / PSF tabs, image or analysis result, metric cards |
| `psf_panel.py` | PSF Explorer | Point-target PSF: f spectrum + window, t pulse, 2D PSF, cuts, theory vs measured, depth sweep, overlay; filter factors for regularized inverses |
| `pipelines_panel.py` | Hybrid Pipelines | Build and validate multi-stage pipelines (any transform plugin can be a stage) |
| `comparison_panel.py` | Comparison | Side-by-side runs and metrics history |
| `optimization_panel.py` | Optimization | Parameter sweeps; Apply Best loads the parameters into the Algorithms form |
| `mldl_panel.py` | ML / DL Lab | Training / inference demos |
| `recommender_panel.py` | Recommender | Suggests algorithms for the loaded data |
| `export_panel.py` | Export & Tests | Bundles, reports, pytest runner |

To add a page, create `my_panel.py` with a `QWidget` subclass, instantiate it in
`MWILabMainWindow._build_ui`, and add it to the `pages` list there (label, icon, widget).
