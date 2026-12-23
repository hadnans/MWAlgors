# `mwi_lab` — Technical Project Dossier for AI Code Review

> **Purpose of this document:** Provide any AI reviewer or senior engineer with a complete, ground-truth specification of the repository layout, physics & data invariants, algorithm implementations, IO/Export formats, PySide6 GUI architecture, test suite, and known limitations—without needing to reverse-engineer the codebase from scratch.

---

## 1. Project Overview & Scientific Invariants

**Project:** `mwi_lab` (Microwave Imaging & Sensing Analysis Laboratory, `v0.1.0`)  
**Workspace Root:** `D:\R & D\Master Code for Algorithms`  
**Primary Specification:** [`Qwen algorithms Explanation.md`](../md%20files/Qwen%20algorithms%20Explanation.md) (39 original algorithms) + [`antigravity_master_prompt.md`](../md%20files/antigravity_master_prompt.md) (architecture & extensions)  
**Audit Log:** [`docs/REFERENCE_AUDIT.md`](REFERENCE_AUDIT.md)

### Non-Negotiable Engineering & Physics Rules
1. **Strict Engine / GUI Separation:** All numerical, electromagnetic, signal, and ML computation lives under `src/mwi_lab/` outside `gui/`. `gui/app.py` and `gui/panels/*.py` never perform reconstruction math inside widget callbacks; heavy work runs via `TaskWorker` on `QThreadPool`.
2. **Time-Harmonic Convention:** `exp(+jwt)` everywhere. Outgoing propagation uses `exp(-j*k*R)` and 2D scalar Green's function $G(\mathbf{r}, \mathbf{r}') = \frac{-j}{4} H_0^{(2)}(k_b |\mathbf{r}-\mathbf{r}'|)$; backpropagation/matched filtering uses `exp(+j*k*R)` and $\overline{G}$.
3. **Strict Tensor Shapes (Never Silently Transposed):**
   - `MWIDataset.S`: `[n_tx, n_rx, n_freq]` (`complex128`). Note `scikit-rf` stores `ntwk.s` as `[n_freq, n_rx, n_tx]`, so `load_touchstone` explicitly transposes `(2, 1, 0)`.
   - `MWIDataset.frequencies`: `[n_freq]` (`float64`, Hz, ascending).
   - `MWIDataset.time_signals`: `[n_channels, n_time]` (`complex128` or `float64`), explicitly tagged by `time_signal_kind` (`"rf_real" | "complex_analytic" | "envelope" | "none"`).
   - `MWIDataset.antenna_positions`: `[n_antennas, 3]` (`float64`, meters).
   - `MWIDataset.tx_rx_pairs`: `[n_channels, 2]` (`int64`).
4. **Two-Port vs Spatial Channel Integrity:** `MWIDataset.is_multistatic` explicitly returns `False` when `measurement_mode == "monostatic"` or only diagonal `(i, i)` pairs exist. Multi-file `.s2p` assembly preserves `S11`, `S21`, `S12`, and `S22` independently in `metadata` without forcing reciprocity.
5. **Compatibility Engine Gating:** Every algorithm declares an `AlgorithmManifest` in `src/mwi_lab/algorithms/registry.py`. Execution passes through `check_algorithm_compatibility` (`core/compatibility.py`):
   - Envelope-only `time_signals` block coherent phase-dependent methods (`dmas`, `f_dmas`, `micf_dmas`, `mvdr`, `robust_capon`).
   - Non-harmonic frequency grids ($f_0 \neq n\Delta f$) block `lowpass_impulse`, `lowpass_step`, and IEEE P370 `2x_thru`.
   - Non-planar arrays block `rma`.
   - `csi`, `mr_gni`, `level_set`, `born_tikhonov`, `rytov`, `tsvd`, `adjoint`, `ista`, `fista`, `omp`, `tv_regularization`, `wiener_deconvolution` block unless `has_forward_model=True` and data is multistatic.
   - Deep-learning models (`#10`, `#11`, `#30–#33`, `#38`) require `has_training_data` or `has_pretrained_model` (plus `HAS_TORCH`).

---

## 2. Repository Structure & File Responsibilities

```text
D:\R & D\Master Code for Algorithms\
├── pyproject.toml                       # Build metadata, deps, CLI script `mwi-lab`, pytest config
├── requirements.txt                     # Pinned CPU dependencies
├── README.md                            # Quickstart & doc index
├── run_app.py                           # High-DPI PySide6 desktop entry point
├── Qwen algorithms Explanation.md       # Primary 39-algorithm reference specification
├── antigravity_master_prompt.md         # Full project specification
├── packaging/
│   ├── mwi_lab.spec                     # PyInstaller bundle spec (Windows .exe)
│   └── build_windows_exe.ps1            # PowerShell build script
├── notebooks/
│   └── Colab_Engine_Bridge.ipynb        # GPU Colab bridge importing mwi_lab
├── docs/
│   ├── AI_PROJECT_REVIEW.md             # This reviewer dossier
│   ├── REFERENCE_AUDIT.md               # Audit of Qwen doc & logged math/citation issues
│   ├── PROJECT_GUIDE.md                 # Module-by-module walkthrough
│   ├── ALGORITHM_RUN_SHEET_AND_TUTORIAL.md
│   └── Microwave_Imaging_Analysis_Methodology.md
├── tests/
│   ├── test_phase1_core.py              # Core, IO, preprocessing, Phase 1 localization, metrics, exports
│   ├── test_phase2_gui_pipelines.py     # Hybrid pipelines, recommender, PySide6 GUI, sXp & exports
│   ├── test_phase3_inverse.py           # itDAS/itDMAS, RMA, Holography, Huygens, 2D MoM inversion, sweeps
│   └── test_phase4_ml_signal.py         # All 39 Qwen numbers check, signal features, leakage-free ML
└── src/mwi_lab/
    ├── __init__.py                      # Constants (C0, EPS0, MU0), HAS_TORCH, HAS_XGBOOST
    ├── core/
    │   ├── dataset.py                   # MWIDataset, ReconstructionResult, shape checks, subsetting
    │   ├── validation.py                # validate_dataset -> ValidationReport (Valid/Warning/Critical)
    │   └── compatibility.py             # AlgorithmManifest & check_algorithm_compatibility
    ├── io/
    │   ├── loader.py                    # Touchstone (.s1p..sNp, .sxp), CSVColumnMapping, NPZ/MAT/HDF5, coords
    │   └── multi_s2p.py                 # Multi-file Touchstone (.s1p/.s2p/.sNp/.sxp) folder/ZIP assembler
    ├── preprocessing/
    │   ├── frequency.py                 # Crop, resample, spectral windowing, reference sub, outliers, phase detrend
    │   ├── time_conversion.py           # sparam_to_time, iczt_to_time, Hilbert envelope, group delay, TDR (#17)
    │   ├── time_domain.py               # Tukey/hard time gating (#18/#22/#34), bg sub (#37), pulse comp (#19)
    │   ├── calibration.py               # SOLT (#20), TRL/MultilineTRL (#21), 2x-Thru (#23), AFR (#24)
    │   └── propagation.py               # Permittivity -> velocity, Debye dispersion, SAR autofocus sweep
    ├── geometry/
    │   ├── arrays.py                    # 1D linear, 2D circular, 2D planar, 3D cylindrical arrays
    │   └── grid.py                      # ImagingDomain, phantom masks, lambda_min/2 & range-res checks
    ├── synthetic/
    │   ├── generator.py                 # Born scalar point-scatterer simulator + clutter/noise/jitter
    │   └── forward_2d.py                # Full-wave 2D TM Method of Moments (Richmond cell) Forward2DTMOperator
    ├── algorithms/
    │   ├── base.py                      # profile_execution (runtime & tracemalloc), delay interpolation
    │   ├── registry.py                  # Central registry of all 39 Qwen methods + extensions
    │   ├── beamforming/
    │   │   ├── core_beamformers.py      # DAS, Weighted DAS, DMAS, F-DMAS, CF/GCF-DAS, MICF-DMAS, BPA, MVDR/RC
    │   │   └── advanced_beamformers.py  # itDAS, itDMAS, RMA (Stolt), Holography, Huygens, CLEAN
    │   ├── clutter/subspace.py          # SVD subspace projection & TR-MUSIC (#35)
    │   ├── inverse/solvers.py           # Adjoint, TSVD, Born, Rytov, ISTA/FISTA, OMP, TV, Wiener, CSI, MR-GNI, Level Set
    │   ├── signal/features.py           # PCA, KPCA, Wavelet denoise/scattering, STFT, CWT, Cyclo, NLMS, RPCA, NMF
    │   └── ml/lab.py                    # GroupShuffleSplit SVM/RF/XGB, KMeans/GMM/IsoForest, PyTorch nets, #32 selector
    ├── pipelines/builder.py             # HybridPipeline, stage compatibility & phase/window guards, fusion, YAML/JSON
    ├── postprocessing/blobs.py          # Otsu 2D (#29), peak/blob extraction (prior-masked vs blind)
    ├── metrics/evaluation.py            # SMR/SCR (20*log10 vs 10*log10), CR, CNR, FWHM, loc err, NRMSE/CORR
    ├── experiments/manager.py           # ExperimentManager with Fairness Guard + Channel Reduction Study
    ├── optimization/sweeps.py           # Grid, Random, and GP-UCB Bayesian parameter sweeps
    ├── recommender/assistant.py         # Objective/compatibility-aware algorithm ranking
    ├── export/writers.py                # Direct CSV/NPZ/MAT/HDF5/PNG/SVG/PDF/HTML & full bundle + REPORT.md
    ├── cli/main.py                      # Click CLI (`list-algorithms`, `run-synthetic`, `validate`, `channel-reduction`)
    └── gui/
        ├── theme.py                     # Centralized Dark & Light Fusion QSS + PyQtGraph palette sync
        ├── widgets.py                   # Card helpers, constrained inputs, SidebarTabsProxy
        ├── workers.py                   # Non-blocking QRunnable + WorkerSignals
        ├── app.py                       # MWILabMainWindow (13-page sidebar, menu, status bar, undo/reset stack)
        └── panels/                      # 13 modular view classes (Data, SParamCurves, Validation, Preprocessing,
                                         # DSPToolbox, Geometry, Algorithms, Pipelines, Comparison, Optimization,
                                         # MLDL, Recommender, Export)
```

---

## 3. Data Import & Multi-Format Export Details

- **Touchstone `.sXp` / `.sNp` Loader (`io/loader.py`):**
  - Standard `.s1p`, `.s2p`, ..., `.sNp` (including multiport `.s6p`, `.s16p`, `.s36p` from CST/HFSS/ADS) load directly via `scikit-rf`.
  - Literal `.sxp` files are supported by `_load_skrf_network_any_sxp`: reads `[Number of Ports]` (Touchstone v2) or counts numeric tokens in the first Touchstone v1 frequency block (1 odd-token start line + consecutive even-token continuation lines) to infer port count $N$, then loads via a temporary `.s{N}p` file.
- **Multi-File Assembly (`io/multi_s2p.py`):**
  - Accepts folder, list of paths, or `.zip` containing `.s1p`, `.s2p`, or a single multiport `.sNp`/`.sxp`.
  - Preserves per-file metadata in `ds.metadata["file_records"]` and raw `S11_matrix`/`S21_matrix`/`S12_matrix`/`S22_matrix` so `SParamCurvesPanel` can plot `S11` and `S21` curves per file.
- **Exporters (`export/writers.py`):**
  - `export_dataset(ds, path)`: `.csv` (`tx, rx, freq_hz, s_real, s_imag, s_mag, s_mag_db, s_phase_rad` or time traces), `.npz`, `.mat`, `.h5`/`.hdf5`.
  - `export_reconstruction_output(res, path, scale="db")`: `.png`, `.svg`, `.pdf`, interactive Plotly `.html`, grid `.csv`, `.npz`, `.mat`, `.h5`.
  - `export_reconstruction_bundle(...)`: writes all formats plus `config_and_metrics.json`, `metrics.csv`, and `REPORT.md`.

---

## 4. GUI Architecture & Verification Notes

- **Navigation:** `QListWidget#SidebarNav` (13 pages) synchronized with `QStackedWidget` (`SidebarTabsProxy` preserves `win.tabs.count()` / `setCurrentIndex()`).
- **Key Interactive Panels:**
  - **`SParamCurvesPanel`**: Per-file/pair table with multi-row selection, `S11`/`S21`/`S12`/`S22` checkboxes, `Magnitude (dB/Linear)`, `Phase (wrapped/unwrapped)`, `Real & Imag`, `Group Delay (ns)`, and CSV export.
  - **`DSPToolboxPanel`**: Live Frequency vs Time (`IFFT` / `ICZT`) sandbox with frequency cropping, spectral windowing + unwindowed sinc comparison, harmonic-grid status check, native vs zero-padded resolution readout, time-gate preview (`bandpass`/`notch`), TDR distance mode, and **Apply to Active Dataset** / CSV export.
  - **`PreprocessingPanel`**: 5 grouped cards + live signal preview + **Pipeline History** (`Undo Last Step`, `Reset to Raw`).
- **Offscreen Testing on Windows:** When running Qt headless (`QT_QPA_PLATFORM=offscreen`), set `$env:QT_QPA_FONTDIR='C:\Windows\Fonts'` so Qt loads `Segoe UI` instead of fallback boxes.

---

## 5. How to Run Tests & Checks

```powershell
# Full verification suite (Unit, Known-Answer Localization, 2D MoM Inversion, GUI, Signal/ML)
.\.venv\Scripts\python.exe -m pytest -v

# Launch Desktop GUI
.\.venv\Scripts\python.exe run_app.py

# CLI checks
.\.venv\Scripts\python.exe -m mwi_lab.cli.main list-algorithms
.\.venv\Scripts\python.exe -m mwi_lab.cli.main run-synthetic --algorithm das
```

---

## 6. Known Limitations & Reviewer Focus Areas
1. **Optional DL Extras:** `torch` and `xgboost` are optional (`HAS_TORCH=False`, `HAS_XGBOOST=False` in the default CPU `.venv`). DL architectures (`#10, #11, #30–#33, #38`) raise an explicit `ImportError` until `[dl]` extras are installed or `notebooks/Colab_Engine_Bridge.ipynb` is used.
2. **Forward Solver Scope:** Built-in `Forward2DTMOperator` solves 2D TM scalar scattering; 3D vector EM forward modeling is out of scope unless plugged in externally.
3. **Reference Audit Caveats:** See [`docs/REFERENCE_AUDIT.md`](REFERENCE_AUDIT.md) for logged discrepancies in the original specification (`#36` MICF-DMAS factor of 2, `#3` MLEM positivity, `#38` citation mismatch, `20*log10` vs `10*log10` SCR conventions).
4. **Windows `.exe` Packaging:** [`packaging/build_windows_exe.ps1`](../packaging/build_windows_exe.ps1) and [`packaging/mwi_lab.spec`](../packaging/mwi_lab.spec) are provided; PyInstaller build execution has not been run yet in this workspace.
