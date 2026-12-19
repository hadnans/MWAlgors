# mwi_lab — Project Structure

A map of the repository: what each folder and file does, how data flows through the app, and where
to go to change something. Part B shows the target layout from [`IMPROVEMENT_PROMPT.md`](IMPROVEMENT_PROMPT.md).

---

## Part A — Current structure

### A.1 Top level

```
Master Code for Algorithms/
├── run_app.py                         Desktop entry point (launches the PySide6 GUI)
├── pyproject.toml / requirements.txt  Package metadata and dependencies (Python ≥3.10, PySide6, pyqtgraph …)
├── README.md                          Quickstart (install, test, run, CLI)
├── CHANGELOG.md                       Version history
├── IMPROVEMENT_PROMPT.md              The improvement task to send to Claude
├── PROJECT_STRUCTURE.md               This file
├── Qwen algorithms Explanation.md     Scientific reference: the 39 algorithms, PSF, regularization, VNA pipeline
├── antigravity_master_prompt.md       Original build specification of the project
├── src/mwi_lab/                       All application code (see A.2)
├── tests/                             pytest suite (see A.3)
├── docs/                              Guides, audit, methodology, screenshots (see A.4)
├── notebooks/Colab_Engine_Bridge.ipynb  Run the engine headless in Google Colab
├── packaging/                         PyInstaller spec + Windows .exe build scripts
├── logs/                              Runtime logs (mwi_lab.log, crash.log); not source
└── .venv/  .pytest_cache/  .claude/   Environment, test cache, Claude settings (not project code)
```

### A.2 `src/mwi_lab/` — the application package

```
src/mwi_lab/
├── __init__.py            Package version + optional-dependency flags (HAS_TORCH …)
├── logging_config.py      Central logging setup (engine + GUI)
│
├── core/                  ── Data model and rules ──
│   ├── dataset.py         MWIDataset (S, frequencies, time_signals, geometry …) and ReconstructionResult
│   ├── compatibility.py   AlgorithmManifest + compatibility check (can this algorithm run on this data?)
│   └── validation.py      Automatic data diagnostics (shape, grid uniformity, NaNs …)
│
├── io/                    ── Loading data ──
│   ├── loader.py          Touchstone, CSV/TXT, NPZ/NPY, MAT, HDF5, coordinate files
│   └── multi_s2p.py       Assemble many .s2p files into one multistatic dataset
│
├── synthetic/             ── Known-answer data ──
│   ├── generator.py       Point-scatterer / phantom generators for validation
│   └── forward_2d.py      2D TM forward operator (MoM / Green's function); used by the inverse solvers
│
├── physics/
│   └── tissue.py          Tissue dielectric library, dispersion-aware wave physics
│
├── geometry/
│   ├── arrays.py          1D/2D/3D antenna array builders
│   └── grid.py            ImagingDomain (pixel grid), ROI masks, aperture sampling checks
│
├── preprocessing/         ── Signal preparation (before imaging) ──
│   ├── calibration.py     #20 SOLT, #21 TRL, #23 2x-Thru, #24 AFR
│   ├── frequency.py       Frequency-domain stages (windowing, etc.)
│   ├── time_conversion.py Frequency → time (IFFT/ICZT), envelope, group delay, #17 TDR
│   ├── time_domain.py     #18/#22/#34 gating, #37 background subtraction, #19 pulse compression
│   └── propagation.py     Propagation velocity, effective permittivity, Debye model, autofocus
│
├── algorithms/            ── One file per algorithm (see algorithms/README.md) ──
│   ├── README.md · _TEMPLATE.py
│   ├── registry.py        Auto-discovers plugin files; validate_params(); run_entry() for every KIND
│   ├── base.py            RegisteredAlgorithm, profiler
│   ├── _core/             spec (ParamSpec, lanes/roles) · delays · operators · results · regularization · psf
│   ├── time_domain/       das · weighted_das · dmas · f_dmas · cf_das · gcf_das · micf_dmas · mvdr
│   │                      robust_capon · itdas · itdmas
│   ├── frequency_domain/  bpa · bpa_dispersive · rma · huygens · clean
│   ├── multistatic/       tr_music · adjoint
│   ├── regularized_inverse/ born_tikhonov · rytov · tsvd · ista · fista · omp · tv_regularization
│   │                      wiener_deconvolution
│   ├── nonlinear_inverse/ csi · mr_gni · level_set
│   ├── calibration/       solt · trl · two_x_thru · afr · tdg_deembedding · holography
│   ├── preprocessing/     tdr · tdg · simple_time_gating · pulse_compression · background_subtraction
│   │                      svd_clutter · wavelet_scattering · self_adaptive_filter
│   ├── features/          pca · kpca · cyclostationarity
│   ├── postprocessing/    adaptive_otsu
│   ├── learned/           ann_inversion · bim_cnn · cnn · lstm · latent_diffusion · dpdcnet
│   │                      dual_channel_clutter
│   ├── beamforming/ · inverse/ · clutter/   legacy re-export shims (old imports keep working)
│   └── signal/features.py · ml/lab.py       shared libraries used by the plugins
│
├── postprocessing/blobs.py   #29 Otsu thresholding, connected components, localization
├── metrics/evaluation.py     SCR, SMR, FWHM, localization error … (with the formula conventions written out)
├── pipelines/builder.py      Hybrid multi-stage pipelines: validation and fusion
├── experiments/manager.py    Fair comparison runs, channel-reduction study
├── optimization/sweeps.py    Grid / random / GP-UCB parameter sweeps
├── recommender/assistant.py  Suggests algorithms for the loaded data
├── export/writers.py         CSV, NPZ, MAT, HDF5, PNG/SVG/PDF, HTML, Markdown reports
├── cli/main.py               Headless CLI (`list-algorithms --lane/--role`, `psf <id>`, `run-synthetic` …)
│
└── gui/                   ── Desktop GUI (PySide6 + pyqtgraph) ──
    ├── app.py             Main window (~740 lines): pages, menus, docks, theme, sessions, _run_async
    ├── controllers/       Handler mixins: data · preprocessing · algorithms · studies · export
    ├── state.py           Single source of truth: dataset, history, results, medium
    ├── session.py         Save / restore .mwisession files
    ├── workers.py         Background threads for long tasks
    ├── theme.py           Dark/light QSS stylesheet and design tokens
    ├── widgets.py         Shared builders: cards, headers, buttons, empty states
    ├── plotting.py        MarkerPlotWidget (curves, legend, markers, crosshair), ImageMarkerWidget, pop-out plots
    ├── dialogs.py         Calibration dialog, command palette (Ctrl+K), welcome tour, help
    ├── errors.py          Global exception hook, Qt message routing, crash log
    └── panels/            One file per sidebar page:
        data_panel · sparam_panel · validation_panel · tissue_panel · preprocessing_panel
        dsp_panel · geometry_panel · algorithms_panel · psf_panel · pipelines_panel · comparison_panel
        optimization_panel · mldl_panel · recommender_panel · export_panel
```

### A.3 `tests/`

| File | Covers |
|---|---|
| `test_phase1_core.py` | Dataset, loaders, preprocessing, core beamformers |
| `test_phase2_gui_pipelines.py` | Pipelines, GUI wiring |
| `test_phase3_inverse.py` | Inverse solvers, RMA, holography, Huygens |
| `test_phase4_ml_signal.py` | Signal features, ML lab |
| `test_feature1_tissue.py` / `_gui.py` | Tissue physics + its panel |
| `test_gui_smoke.py` | Every panel opens and basic actions work |

Run: `.venv\Scripts\python.exe -m pytest`

### A.4 `docs/`

| File | Purpose |
|---|---|
| `PROJECT_GUIDE.md` | File-by-file walkthrough and extension guide |
| `REFERENCE_AUDIT.md` | Audit of the 39 Qwen algorithms; logged math discrepancies |
| `ALGORITHM_RUN_SHEET_AND_TUTORIAL.md` | Quick-run table + tutorials |
| `Microwave_Imaging_Analysis_Methodology.md` | Scientific methodology |
| `GUI_FEATURE_MATRIX.md` | GUI features per panel |
| `AI_PROJECT_REVIEW.md` | Technical dossier for reviewers |
| `screenshots/` | GUI screenshots |

### A.5 How data flows

```mermaid
flowchart LR
    A[io/loader · multi_s2p<br/>or synthetic/generator] --> B[core/dataset<br/>MWIDataset]
    B --> C[core/validation]
    B --> D[preprocessing/<br/>calibration → frequency → time_conversion → time_domain]
    D --> E{core/compatibility<br/>can it run?}
    E --> F[algorithms/registry<br/>execute_algorithm]
    F --> G[ReconstructionResult]
    G --> H[postprocessing/blobs]
    G --> I[metrics/evaluation]
    G --> J[export/writers]
    K[gui/app + panels] -.drives.-> D & F & J
    L[cli/main] -.drives.-> F
```

### A.6 "I want to change …" — where to go today

| Goal | File(s) |
|---|---|
| An algorithm's math | its one file under `algorithms/<lane>/` |
| An algorithm's name, lane, role, knobs, docs | the same file: `SPEC` and `PARAMS` |
| What data an algorithm requires | its `SPEC` flags; the rules live in `core/compatibility.py` |
| A new algorithm | copy `algorithms/_TEMPLATE.py` (see `CONTRIBUTING_ALGORITHMS.md`) |
| PSF theory / measurement | `algorithms/_core/psf.py`; page `gui/panels/psf_panel.py` |
| Automatic λ | `algorithms/_core/regularization.py` |
| The algorithm page layout | `gui/panels/algorithms_panel.py` |
| Legend / markers / plot behaviour | `gui/plotting.py` |
| Colours, fonts, spacing | `gui/theme.py` |
| Sidebar pages / menus | `gui/app.py` |
| A preprocessing step | `preprocessing/*.py` + `gui/panels/preprocessing_panel.py` |
| A metric | `metrics/evaluation.py` |

### A.7 Structural issues found before the refactor (status)

- ✅ Editing one algorithm meant touching up to three places. It is now one file.
- ✅ Categories did not show the **data lane** or the **role**. They are now `SPEC` fields, shown as chips and groups in the GUI.
- ✅ TDR, TDG, pulse compression, PCA, KPCA, wavelet, Otsu, gating and background subtraction used to point to
  a "not implemented" runner. They now run as transform / analysis / postprocess plugins.
- ✅ `docs/REFERENCE_AUDIT.md` referred to `algorithms/signal/pca.py` and `metrics/clutter.py`. It now points to
  `algorithms/features/pca.py` and `metrics/evaluation.py`.
- ✅ `gui/app.py` went from 1,977 to about 740 lines: its handlers moved into `gui/controllers/` (mixins). ⏳ `gui/plotting.py` is still large.
- ✅ Folder READMEs exist, and the algorithm-folder ones are generated by `tools/gen_algorithm_docs.py`. The project is under git.

---

## Part B — Target structure (after `IMPROVEMENT_PROMPT.md`)

> **Status:** implemented, except for per-algorithm golden-image tests (the
> principle tests share `tests/algorithms/test_algorithm_principles.py`). Deviations from this plan:
> `clean` is in `frequency_domain/` (it reads S(f)), `adaptive_otsu` is in `postprocessing/`,
> `dual_channel_clutter` is in `learned/`, `svd_clutter` is in `preprocessing/` and `tdg_deembedding`
> is in `calibration/`. A.2 shows the actual tree.

```
src/mwi_lab/algorithms/
├── README.md                 How the plugin system works
├── _TEMPLATE.py              Copy this to add a new algorithm
├── registry.py               Short: auto-discovers every algorithm file
├── _core/                    Shared helpers only (no algorithms)
│   ├── spec.py               AlgorithmSpec + ParamSpec (drive the GUI forms)
│   ├── delays.py  results.py  operators.py
│   ├── regularization.py     L-curve, GCV, discrepancy principle
│   └── psf.py                PSF harness for the PSF tab
├── time_domain/          README.md  das · weighted_das · dmas · f_dmas · cf_das · gcf_das · micf_dmas
│                                    itdas · itdmas · mvdr · robust_capon
├── frequency_domain/     README.md  bpa · bpa_dispersive · rma · huygens
├── multistatic/          README.md  tr_music · adjoint
├── regularized_inverse/  README.md  born_tikhonov · rytov · tsvd · wiener · ista_l1 · fista_l1 · omp · tv
├── nonlinear_inverse/    README.md  csi · mr_gni · level_set
├── preprocessing/        README.md  tdr · tdg · pulse_compression · gating · background_subtraction
│                                    wavelet_denoise · self_adaptive
├── calibration/          README.md  solt · trl · two_x_thru · afr · holography
├── postprocessing/       README.md  clean · otsu_mask · dual_channel
├── features/             README.md  pca · kpca · cyclostationarity
└── learned/              README.md  ann · bim_cnn · cnn · lstm · latent_diffusion · dpdcnet

src/mwi_lab/gui/
├── README.md
├── app.py                    Layout and wiring only
├── controllers/              data · preprocessing · algorithms · studies · export (done: mixins)
└── panels/  README.md        … + psf_panel.py (new PSF tab: f → t → image → numbers)

tests/algorithms/test_<id>.py  One principle test per algorithm (+ golden-image .npz)
```

Each algorithm file has the same four parts: `SPEC` (id, Qwen #, lane, role, output kind,
regularizer, principle), `PARAMS` (typed, with units and ranges), `run(ds, domain, **params)`, and an
optional `psf_theory()`. To edit an algorithm you open **one file**.
