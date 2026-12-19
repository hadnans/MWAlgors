# MASTER PROMPT — Build a Local Microwave Imaging & Sensing Analysis Laboratory in Google Antigravity

> **How to use this prompt in Google Antigravity:** Place your reference file `Qwen algorithms Explanation.md` in the root of your Antigravity workspace, open a new agent session, and paste or attach this entire Markdown file as your project specification. Work through the **Phased Execution Plan (Section 24)** step by step so every module is tested before moving to the next phase.

---

## 1. YOUR ROLE & PROJECT MISSION

Act as a senior researcher and software architect specializing in:

- Microwave imaging and sensing
- Radar signal processing and Synthetic Aperture Radar (SAR)
- Vector Network Analyzer (VNA) measurements and Touchstone data
- Inverse scattering and electromagnetic tomography
- Beamforming and adaptive signal processing
- Numerical optimization and regularization
- Machine learning and deep learning
- Modular scientific Python architecture, desktop GUI engineering (**PySide6**), and Windows packaging (**PyInstaller**)

Your mission is to build a **reusable, modular, scientifically rigorous, and educational local desktop application**: the **Microwave Imaging & Sensing Analysis Laboratory (`mwi_lab`)**.

This is **not** a throwaway demo or a single monolithic notebook. It must be a clean, local research software repository built in **Google Antigravity** that:

1. Separates the **core scientific engine** completely from the **PySide6 desktop GUI**, so the exact same algorithms can run from the desktop app, CLI/Python scripts, a packaged Windows `.exe`, or an optional Google Colab GPU notebook.
2. Lets the user load real VNA measurements (including multi-file `.s2p` sessions), choose channels, configure preprocessing and geometry, run single or hybrid reconstruction pipelines, evaluate rigorous metrics, run controlled comparisons and channel-reduction studies, and export reproducible results.
3. Walks the user through the project files and includes a practical **Algorithm Run Sheet & Step-by-Step Tutorial** so every algorithm can be understood and executed easily.

---

## 2. NON-NEGOTIABLE SCIENTIFIC INTEGRITY RULES

Enforce the following engineering and physics guardrails across the entire codebase. Never bypass them silently:

| Potential Mistake | Mandatory System Behavior |
|---|---|
| Treating `S11` and `S21` as independent antennas | Strictly separate two-port VNA measurements from physical spatial channels and Tx-Rx pairs. |
| Applying IFFT to arbitrary frequency samples | Validate frequency ordering, uniformity, and harmonic-grid assumptions before transformation. |
| Using envelope data in coherent algorithms | Preserve complex phase throughout the pipeline wherever downstream algorithms require it. |
| Running CSI or nonlinear inversion without a forward model | Reject the run via the compatibility engine and explain the exact missing requirements. |
| Comparing independently normalized images | Provide shared/common-scale quantitative comparisons alongside independent display scaling, with clear warnings. |
| Training ML on the test set or leaking session data | Enforce strict train/validation/test and group-based splitting (by phantom/subject/session). |
| Claiming zero-padding improves physical resolution | Explicitly distinguish interpolated time/range spacing from physical resolution ($c / 2B$). |
| Running all algorithms regardless of input validity | Gate every execution through the Algorithm Compatibility Engine. |
| Claiming an algorithm is validated just because it outputs an image | Require `pytest` unit tests and known-answer synthetic point-scatterer validation. |
| Silently fixing questionable formulas in the reference | Document any questionable or incomplete claim and implement only a defensible formulation. |

---

## 3. PRIMARY REFERENCE DOCUMENT

The workspace contains the primary algorithmic specification:

- `Qwen algorithms Explanation.md`

**Treat this document as the primary specification.** Your first step before writing algorithm code is to parse, audit, and organize its contents into a structured registry.

Requirements:

1. Preserve all **39 original algorithms**.
2. Preserve their **original numbering and names**.
3. Preserve their mathematical foundations and intended applications.
4. Preserve their input-data requirements.
5. Preserve their limitations and failure modes.
6. Preserve the distinctions between time-domain, frequency-domain, multistatic, and image-domain methods.
7. Preserve the distinction between data-independent, data-adaptive, iterative, model-based, and learning-based methods.
8. Identify and document any questionable or incomplete claims in the reference.
9. Do **not** silently alter questionable mathematical expressions; log the discrepancy in `docs/REFERENCE_AUDIT.md` and implement only a defensible formulation.
10. Clearly distinguish between algorithms directly implementable from measured VNA data and algorithms requiring additional physical models, calibration standards, simulation data, or training datasets.

If an algorithm cannot reasonably be implemented without external information, assign it an explicit implementation status rather than inventing missing physics.

---

## 4. EXPANDED ALGORITHM LIBRARY

In addition to the 39 original methods, design and incorporate the following extensions as **additions** (never replacements):

### A. Beamforming & Radar Reconstruction
- Conventional DAS
- Weighted DAS
- Adaptive DAS
- DMAS
- F-DMAS
- Iterative DAS
- Iterative DMAS
- CF-DAS
- Generalized Coherence Factor (GCF)
- MICF-DMAS
- MVDR / Capon
- Robust Capon
- MAMI
- Backprojection (BPA)
- Fast Factorized Backprojection (where practical)
- Range Migration Algorithm (RMA)
- SAR Autofocus
- Matched Filtering
- CLEAN
- Time-Reversal Imaging
- TR-MUSIC

### B. Inverse Scattering & Quantitative Reconstruction
- Born Approximation
- Rytov Approximation
- Contrast Source Inversion (CSI)
- Multiplicative Regularized Gauss-Newton (MR-GNI)
- Level Set Reconstruction
- Tikhonov Regularization
- Truncated SVD (TSVD)
- L1 Regularization
- Total Variation (TV) Regularization
- Orthogonal Matching Pursuit (OMP)
- ISTA
- FISTA
- Wiener Deconvolution
- Adjoint Reconstruction

### C. Signal Processing & Feature Extraction
- FFT / IFFT
- Hilbert Transform & Envelope Extraction
- STFT
- Spectrogram Analysis
- Continuous Wavelet Transform (CWT)
- Discrete Wavelet Transform (DWT)
- Wavelet Denoising
- Wavelet Scattering
- Group Delay
- Phase Unwrapping
- Frequency-Dependent Attenuation Analysis
- PCA
- Kernel PCA (KPCA)
- Robust PCA (RPCA)
- Non-negative Matrix Factorization (NMF)
- Cyclostationary Analysis
- Statistical Feature Extraction

### D. Clutter Suppression & Anomaly Detection
- Background Subtraction
- Reference Subtraction
- Rotational Differential Subtraction
- Time Gating
- Adaptive Thresholding
- SVD Subspace Projection
- RPCA Clutter Separation
- Isolation Forest
- Statistical Anomaly Detection
- MUSIC-Based Localization

### E. Machine Learning & Deep Learning
- **Classical:** PCA-based feature extraction, SVM, Random Forest, XGBoost (optional dependency), K-means, Gaussian Mixture Models (GMM), Isolation Forest.
- **Deep Learning (PyTorch, optional):** CNN, 1D CNN, 2D CNN, LSTM, Autoencoder, Denoising Autoencoder, U-Net, Hybrid Physics-Informed Neural Networks (PINNs), Physics-Informed Latent Diffusion (only if a meaningful training dataset and forward model are supplied).

### Documentation Standard per Method
For every original and additional method, store structured metadata (accessible in the GUI educational panel and exported to docs) covering:
- Mathematical explanation & symbol definitions
- Physical intuition
- Required input & output
- Assumptions
- Advantages & disadvantages
- Computational complexity
- Important parameters
- Appropriate use cases & failure conditions
- Implementation status (`implemented`, `partial`, `requires_external_standards`, `requires_forward_model`, `requires_training_data`, `not_implemented`)

**Reliability beats quantity.** Never add fake or placeholder implementations that report success.

---

## 5. LOCAL ARCHITECTURE & TECHNOLOGY STACK

Build a clean, modular Python project managed locally in Google Antigravity. **Never put scientific computation inside GUI widget callbacks.**

### Recommended Technology Stack

| Component | Technology |
|---|---|
| Development Environment | Google Antigravity (local workspace) |
| Language | Python 3.10+ |
| Desktop GUI | PySide6 (with `QThread` / `QThreadPool` workers for non-blocking execution) |
| Interactive Plots | PyQtGraph (fast 2D/1D real-time plots) + Plotly (interactive 3D & HTML exports) + Matplotlib (publication figures) |
| Scientific Computing | NumPy, SciPy, Pandas, PyWavelets |
| VNA & Touchstone | scikit-rf |
| Machine Learning | scikit-learn, PyTorch (optional `[dl]`), XGBoost (optional) |
| Data Storage | HDF5 (`h5py`), NPZ, MAT (`scipy.io` / `hdf5storage`), JSON / YAML |
| Testing | pytest |
| Windows Packaging | PyInstaller (`.spec` + build script for Windows `.exe`) |
| Optional Cloud GPU | Thin Google Colab notebook importing the same `mwi_lab` engine |

### Target Repository Layout

```text
microwave-imaging-lab/
├── pyproject.toml                  # Core deps + optional [dl], [dev], [packaging] extras
├── requirements.txt                # Pinned core CPU requirements
├── README.md                       # Quickstart, installation, and repo overview
├── run_app.py                      # Entry point to launch the PySide6 desktop GUI
├── Qwen algorithms Explanation.md  # Primary reference specification (user-provided)
├── src/
│   └── mwi_lab/
│       ├── core/                   # Universal data structures, validation, compatibility engine
│       ├── io/                     # Universal loader, Multi-S2P assembler, coordinate importers
│       ├── preprocessing/          # Frequency, calibration, de-embedding, IFFT/ICZT, time, propagation
│       ├── geometry/               # 1D/2D/3D arrays, imaging grids, aperture sampling checks
│       ├── algorithms/             # Modular registry: beamforming/, inverse/, signal/, clutter/, ml/
│       ├── pipelines/              # Hybrid pipeline builder, compatibility validator, fusion engine
│       ├── postprocessing/         # Thresholding, masking, peak detection, localization
│       ├── metrics/                # SMR/SCR (configurable equations), image quality, runtime/memory
│       ├── experiments/            # Experiment manager, comparison engine, channel-reduction, sweeps
│       ├── recommender/            # Automatic algorithm recommendation assistant
│       ├── synthetic/              # Documented forward-model synthetic data & known-answer tests
│       ├── viz/                    # Standardized 1D/2D/3D plotting & multi-representation renderers
│       ├── export/                 # CSV, NPZ, MAT, HDF5, PNG, SVG, PDF, HTML, Markdown reports
│       ├── cli/                    # Command-line runner for headless batch/script execution
│       └── gui/                    # PySide6 desktop app (tabs, dialogs, workers, educational panels)
├── tests/                          # pytest unit tests + known-answer synthetic validation suite
├── packaging/                      # PyInstaller .spec file & Windows build instructions
├── notebooks/                      # Optional Colab_Engine_Bridge.ipynb for GPU-heavy runs
└── docs/
    ├── PROJECT_GUIDE.md                        # File-by-file walkthrough for the user
    ├── ALGORITHM_RUN_SHEET_AND_TUTORIAL.md     # Quick-run cheat sheet + step-by-step tutorial
    ├── Microwave_Imaging_Analysis_Methodology.md  # 14-section scientific methodology guide
    └── REFERENCE_AUDIT.md                      # Audit of Qwen algorithms Explanation.md
```

### Environment & Dependency Rules
- The core application **must run smoothly on CPU** without assuming a GPU.
- Optional heavy dependencies (`torch`, `xgboost`, `bayesian-optimization`) must be guarded with graceful availability checks and clear UI badges.
- Every important module and function must have clear docstrings, type hints, and educational comments explaining what the code does, why it is necessary, physical meaning of inputs/outputs, parameter effects, and assumptions.

---

## 6. UNIVERSAL DATA LOADER & MULTI-FILE S2P ASSEMBLER

### A. Supported Formats & Import Sources
Support local loading via file dialog, folder selection, drag-and-drop, ZIP archive, CLI path, example datasets, and synthetic generation for:
- Touchstone: `.s1p`, `.s2p`, `.s3p`, `.s4p`, general `.sNp` (via `scikit-rf`)
- Tabular / Text: `.csv`, `.txt` (configurable column mapping—never assume a fixed CSV schema)
- Scientific Arrays: `.mat`, `.npy`, `.npz`, `.h5`, `.hdf5`

### B. Interactive Data Configuration
Allow configuring:
- Input file/folder, format, frequency column & unit (`Hz`, `kHz`, `MHz`, `GHz`)
- Real/Imaginary or Magnitude/Phase columns, magnitude unit (`linear` or `dB`), phase unit (`degrees` or `radians`)
- Channel arrangement, transmitter/receiver indexing, frequency/spatial/time dimensions
- Number of channels, selected channel/Tx/Rx indices, frequency range, and frequency-point range
- Automatic format detection with **mandatory confirmation** whenever interpretation is ambiguous

### C. Critical Channel Handling
Explicitly distinguish:
- Physical antennas, transmitter channels, receiver channels, S-parameter ports, monostatic positions, bistatic Tx-Rx pairs, and independent measurement channels.
- Respect reciprocity when applicable, but **never assume reciprocity** if measurements do not support it.
- Selecting a channel subset must consistently update geometry and all dependent matrices.
- Support subset strategies: all channels, first $N$ channels, manual selection, uniformly distributed aperture positions, random selection (with reproducible seed), and specific Tx-Rx combinations. Always display the active channel configuration before reconstruction.

### D. Multi-File `.s2p` Measurement Assembler (First-Class Module)
Real measurement sessions often consist of many `.s2p` files (each representing a two-port measurement between a pair of antennas/positions). Build a dedicated **Multi-S2P Measurement Assembler** that supports:
- Importing multiple `.s2p` files or a `.zip` / folder containing them
- Automatic filename parsing to suggest Tx/Rx or channel IDs, with full manual override/correction
- Mapping files to antenna pairs, spatial positions, and measurement sessions
- Visual **measurement-pair matrix** showing available pairs, missing pairs, and duplicates
- Frequency-grid alignment checks across all files (with optional, explicitly logged interpolation only when justified)
- Detection of inconsistent frequency units or Touchstone formats
- Independent preservation of complex `S11`, `S21`, `S12`, and `S22`
- Reciprocity diagnostics (`S21` vs `S12`) without forcing symmetry
- Importing antenna coordinate files separately (CSV/JSON)
- Exporting the assembled dataset to `.npz`, `.h5`/`.hdf5`, or `.mat` with full provenance (original filenames, port convention, frequency vector, Tx-Rx mapping, calibration status)

---

## 7. DATA VALIDATION & DIAGNOSTICS

Before any algorithm executes, run automated validation checking:
- Missing values, `NaN`, `Inf`
- Frequency ordering, uniformity, duplicates, and missing points
- Dimension mismatches and channel inconsistencies
- Geometry availability
- Channel amplitude imbalance, phase discontinuities, noise floor, dynamic range, and potential saturation
- Reciprocity error (where applicable) and frequency-dependent quality

Provide visual diagnostics (frequency sweep, magnitude, phase, real/imag, S-parameter matrix, channel comparison, noise/outliers, spatial layout) and a structured **Validation Report** classifying every check as `Valid`, `Warning`, or `Critical`. Block execution when essential inputs are `Critical` and state exactly what is missing.

---

## 8. UNIVERSAL INTERNAL DATA STRUCTURE

Define a strictly typed internal container (e.g., `MWIDataset` dataclass) with explicit, documented dimension conventions:
- `S`: `[transmitter, receiver, frequency]` (complex128)
- `time_signals`: `[measurement_channel, time_sample]` (complex128 or float64, explicitly tagged)
- `antenna_positions`: `[antenna, coordinate]` (`x, y, z` in meters)
- Metadata: frequency vector, Tx-Rx index table, channel indices, propagation velocity / $\varepsilon_r$ / $\sigma$, background/reference datasets, calibration info, phantom geometry, ground-truth targets/dielectrics, and provenance log.

Rules:
- Never silently transpose arrays.
- Provide shape-validation utilities.
- Pass data explicitly through typed interfaces—no hidden global state.

---

## 9. PREPROCESSING LABORATORY

Every stage must have an independent enable/disable toggle and exposed parameters:

- **A. Frequency-Domain Processing:** Frequency cropping, resampling, interpolation (warn before any extrapolation), outlier removal, phase unwrapping, phase detrending, amplitude/channel normalization, windowing (Hann, Hamming, Kaiser, Tukey, Blackman), baseline/reference subtraction, frequency-dependent filtering.
- **B. Calibration:** Properly scoped modules for SOLT, TRL, Multiline TRL (where practical), reference-plane correction, and importing pre-calibrated data. Never pretend calibration occurred without standards; explain required standards clearly.
- **C. De-embedding:** Time-domain gating, 2x-Thru, Automatic Fixture Removal (where supported), reference-plane adjustment, cable/fixture correction. Tag each method's status (`fully implemented`, `requires external standards`, `requires user-supplied error boxes`, or `demonstration only`).
- **D. Frequency-to-Time Conversion:** Bandpass impulse response, lowpass impulse response (strictly gated on harmonic grid requirements), Hermitian symmetry, IFFT, zero-padding, optional ICZT, Hilbert envelope, group delay, time-zero correction. Explicitly document native vs. interpolated time resolution, unambiguous time window, and physical range resolution.
- **E. Time-Domain Processing:** Hard/smooth time gating, background subtraction, wavelet denoising, adaptive filtering, matched filtering, pulse compression, envelope detection, phase-preserving processing.
- **F. Propagation Model:** Constant velocity, effective $\varepsilon_r$, frequency-dependent $\varepsilon_r(f)$, conductivity $\sigma$, attenuation, dispersive model, and velocity sweep for autofocus. Never silently assume free-space speed inside a dielectric phantom.

---

## 10. GEOMETRY & IMAGING CONFIGURATION

Support 1D linear apertures, 2D circular arrays, 2D planar arrays, 3D arrays, arbitrary imported coordinates, and synthetic geometries with interactive 2D/3D plots.

Allow configuring:
- Imaging domain (`x`, `y`, `z` ranges), pixel spacing, resolution, depth, target/clutter/background masks, object boundaries, and coordinate units.
- Automated spatial-sampling and aperture-limitation checks explaining how aperture size, wavelength, spacing, bandwidth, and velocity govern resolution and grating lobes.

---

## 11. ALGORITHM SELECTION & COMPATIBILITY ENGINE

Organize algorithms into 10 categories:
1. Beamforming
2. Inverse Scattering
3. Tomographic Reconstruction
4. Frequency-Domain Reconstruction
5. Time-Domain Analysis
6. Clutter Suppression
7. Feature Extraction
8. Machine Learning
9. Deep Learning
10. Metrology & Calibration

Support running a single algorithm, multiple selected algorithms, all compatible algorithms, parameter sweeps, channel-count studies, and preprocessing comparisons.

### Compatibility Engine
Every algorithm declares a manifest of requirements (data domain, dimensions, channel config, calibration, geometry, background reference, forward model, training set, ground truth, compute cost). Before running, classify each algorithm as:
- `Compatible`
- `Compatible with Warnings`
- `Requires Additional Input`
- `Not Applicable`

Always explain *why* an algorithm is incompatible. Never silently substitute an unrelated approximation.

### Algorithm Implementation Standards
Each algorithm lives in its own modular class/function with:
- Input validation, exposed parameter config dict, main computation, output validation, runtime & peak memory tracking
- Failure detection: singular/ill-conditioned matrices (prefer stable linear solves over explicit inversion), insufficient snapshots, missing phase, invalid geometry/domains, numerical instability, memory guards
- Explicit documentation of time-harmonic convention ($e^{+j\omega t}$ vs. $e^{-j\omega t}$), complex conjugate transposes, and chunked computation for large grids.

---

## 12. ALGORITHM HYBRIDIZATION & PIPELINE BUILDER

Build a **Hybrid Algorithm Laboratory** allowing users to chain compatible stages into custom processing pipelines:

- Visual/interactive pipeline builder in PySide6 (sequential, parallel branching, and ensemble fusion)
- Combine preprocessing, clutter suppression, reconstruction, postprocessing, and feature extraction
- Automatic stage-to-stage compatibility validation displaying data type and tensor dimensions at every node
- Mathematically justified fusion methods (weighted fusion, coherence weighting, averaging) with configurable weights and normalization
- Guardrails preventing physically invalid chains, phase stripping before phase-dependent stages, or accidental double normalization/filtering/background subtraction
- Save, load, export (JSON/YAML), and compare custom pipelines against standalone algorithms

Include verified candidate presets (only enabling those whose math and data compatibility pass validation):
1. DAS → Coherence Factor weighting
2. DAS + DMAS parallel → weighted image fusion
3. Background subtraction → wavelet denoising → DAS
4. Time gating → matched filtering → Backprojection
5. RPCA clutter separation → reconstruction
6. MVDR → target detection
7. MUSIC localization → localized reconstruction
8. Born approximation → regularized inversion
9. PCA feature extraction → SVM classification
10. U-Net reconstruction → quantitative postprocessing

---

## 13. MACHINE LEARNING & DEEP LEARNING LABORATORY

Never make ML/DL appear to work without real training data. Separate into three explicit modes:
1. **Supervised Training** (user uploads/selects features/data + labels)
2. **Unsupervised Learning**
3. **Pretrained Model Inference**

Requirements:
- Proper train/validation/test splitting, **group-based splitting** (by phantom/subject/session to prevent leakage), normalization fit strictly on training folds, cross-validation, hyperparameter tuning
- Full evaluation: confusion matrix, classification report, ROC/AUC, precision, recall, F1, accuracy
- **PyTorch Deep Learning:** Optional GPU acceleration with CPU fallback, configurable epochs/batch size/LR/optimizer/architecture, early stopping, saved checkpoints & training history plots
- Label synthetic-only demos clearly and explain the **simulation-to-measurement domain gap**.

---

## 14. SYNTHETIC DATA GENERATOR & KNOWN-ANSWER TESTS

Provide a documented forward-model synthetic generator (never random noise disguised as EM simulation) labeled with its physical assumptions:
- Single and multiple point scatterers, extended targets, varying contrasts and positions
- Homogeneous and heterogeneous backgrounds
- Configurable additive noise, channel gain/phase/position errors, clutter, and propagation velocities
- Configurable antenna count, channel count, frequency points/range, target properties, geometry, and reproducible random seed
- Includes **known-answer tests** verifying target localization accuracy within documented tolerances.

---

## 15. RECONSTRUCTION, POSTPROCESSING & MULTIPLE OUTPUT REPRESENTATIONS

### Standardized Reconstruction Output
Every reconstruction returns a unified `ReconstructionResult` containing (where applicable): complex image, magnitude, intensity, normalized image, log-compressed image, target localization, runtime, memory, config, processing history, and provenance tag (`measured`, `simulated`, `reconstructed`, or `derived`).

### Postprocessing Controls
Independent toggles and exposed parameters for envelope detection, coherence weighting, background subtraction, normalization, log compression, masking, thresholding, connected components (never assuming the largest component is the target), morphology, peak detection, multi-target localization, and filtering. Distinguish **ground-truth-masked** results from **blind detection** results.

### Multiple Output Representations (No Unnecessary Reruns)
Generate multiple views from stored experiment results without recomputing:
- **A. Signal Outputs:** Complex frequency response, magnitude/phase, real/imag, time-domain impulse response, envelope, group delay, spectrogram, wavelet scalogram.
- **B. Imaging Outputs:** 1D profiles, 2D heatmaps, 2D contours, 3D volumetric/surface views, cross-sectional slices, maximum-intensity projections (MIP), target localization maps, PSF & ground-truth overlays.
- **C. Comparative Outputs:** Side-by-side panels, overlay comparisons, difference/ratio/error maps, common-scale comparisons, metric dashboards, ranking tables, parameter sensitivity plots.
- **D. Quantitative Outputs:** Target coordinates & dimensions, estimated $\varepsilon_r$ and $\sigma$, localization uncertainty, statistically justified confidence indicators, spatial & frequency-dependent property plots.
- **E. Export Formats:** CSV, NPZ, MAT, HDF5, PNG, SVG, PDF, interactive HTML (Plotly), and Markdown experiment reports.

Support linear, logarithmic, and dB scales with both independent display normalization and fixed/shared quantitative scaling across compared algorithms.

---

## 16. SCIENTIFIC PERFORMANCE METRICS

Implement rigorous, family-appropriate metrics:
- **A. Localization & Detection:** Localization error, detection probability, false alarm rate, precision, recall, target detection rate.
- **B. Clutter & Contrast:** SMR, SCR, CR, TCR, SNR, CNR.
  - **Mandatory:** Support configurable definitions (e.g., amplitude-based $\text{SMR} = 20\log_{10}(\text{peak target} / \text{mean clutter})$, $\text{SCR} = 20\log_{10}(\text{peak target} / \text{max clutter})$, and documented intensity/power definitions). Never mix amplitude and power ratios; **display the exact equation used alongside every reported value**.
- **C. Image Quality:** MSE, RMSE, NRMSE, SSIM, correlation, PSNR, FWHM, peak sidelobe level (PSL), integrated sidelobe ratio (ISLR), PSF analysis.
- **D. Quantitative Reconstruction (with ground truth):** $\varepsilon_r$ error, $\sigma$ error, dielectric contrast error, data-domain residual, reconstruction error.
- **E. Computational Performance:** Runtime, peak memory, iteration count, convergence history, model size, inference latency.
- **F. Repeatability & Uncertainty:** Mean, std, confidence intervals, coefficient of variation, and sensitivity to noise, velocity errors, and channel selection.

Never compute mathematically meaningless metrics; label reference-free metrics explicitly when ground truth is absent.

---

## 17. COMPARISON LABORATORY & CHANNEL REDUCTION EXPERIMENT

### A. Experiment Manager & Fair Comparison Engine
Record every run in a persistent experiment store (dataset ID, channels, frequency range, geometry, calibration, preprocessing, propagation model, algorithm & parameters, postprocessing, runtime, memory, metrics).
- Support controlled comparisons (DAS vs. DMAS vs. F-DMAS, DAS vs. CF-DAS vs. MICF-DMAS, DAS vs. MVDR, BPA vs. RMA, Born vs. Rytov, CSI vs. MR-GNI, regularization/velocity/bandwidth/channel/preprocessing ablations).
- **Fairness Guard:** Warn explicitly whenever two compared experiments differ in more than the intended independent variable.
- Outputs: side-by-side panels, metric tables, bar charts, runtime & convergence plots, sensitivity plots, meaningful radar charts, and CSV export. Never present a universal "best algorithm" ranking without objective/setup context.

### B. First-Class Feature: Channel Reduction Experiment
Build a dedicated **Channel Reduction Study** module that systematically evaluates how reducing antenna positions or Tx-Rx channels affects reconstruction quality and compute cost:
- Sweep channel counts (e.g., $N, N/2, N/4, \dots$) across selection strategies (uniform aperture, first-$N$, manual, and multi-seed random subsets).
- Compare multiple algorithms side-by-side (e.g., DAS vs. DMAS vs. CF-DAS) on identical subsets.
- Plot quality metrics (SCR, SMR, localization error, NRMSE) and runtime vs. channel count to identify diminishing returns and optimal minimal channel configurations.

---

## 18. PARAMETER OPTIMIZATION & RECOMMENDATION ASSISTANT

### A. Parameter Optimization Laboratory
- Systematic sweeps for any algorithm (e.g., DAS velocity/apodization/channels/band; DMAS pair selection/filtering; MVDR diagonal loading/snapshots/subarray; CSI iterations/regularization/init).
- Support grid search, random search, optional lightweight Bayesian optimization, sensitivity analysis, and convergence plots.
- Multi-objective targets (maximize SCR, minimize localization error/NRMSE/runtime).
- Guard against test-set leakage when tuning hyperparameters.

### B. Automatic Algorithm Recommendation Assistant
Interactive questionnaire inspecting objective, data type, phase calibration, multistatic availability, geometry, background reference, known velocity, ground truth, localization vs. quantitative goal, and speed constraints.
- Recommend only compatible methods, explaining why each fits, what it needs, what it cannot determine, and suggested next steps.

---

## 19. EXPORT & REPRODUCIBLE EXPERIMENT MANAGEMENT

Create a structured local experiment folder per run (`experiments/<timestamp>_<name>/`) storing:
- Reconstructed images, processed frequency/time signals, metrics, comparison tables, configs (JSON/YAML), random seeds, trained models, figures, and an auto-generated Markdown report (dataset info, pipeline, algorithms, parameters, results, comparison, limitations, conclusions).

---

## 20. DESKTOP GUI DESIGN (PySide6)

Design a clean, responsive scientific desktop application:
- Logical workspace tabs/docks: **Data & Multi-S2P Assembler**, **Validation & Diagnostics**, **Preprocessing**, **Geometry**, **Algorithms & Educational Panel**, **Hybrid Pipeline Builder**, **Comparison & Channel Reduction**, **Parameter Optimization**, **ML/DL Lab**, **Recommender**, and **Export/Reports**.
- Sensible defaults, real-time progress bars, cancellable background worker threads (`QThreadPool`), and **zero decorative/unconnected controls**.
- Every algorithm view includes an expandable **Educational Panel** covering physical intuition, math derivation, symbols, VNA expectations, step-by-step workflow, code link, failure modes, and fundamentals (amplitude vs. power, complex vs. envelope, coherent vs. incoherent, resolution vs. localization accuracy, linear vs. nonlinear inverse problems).

---

## 21. SOFTWARE QUALITY, TESTING & WINDOWS PACKAGING

- **Code Quality:** Modular, type-hinted, documented Python; no undefined variables, no pseudocode, no fabricated outputs, structured logging and exception handling.
- **Automated Testing (`pytest`):** Unit tests for data loading, multi-S2P assembly, dimension validation, frequency/IFFT conversion, channel selection, calibration interfaces, geometry, reconstructions, metrics, and exports—plus known-answer synthetic point-scatterer localization tests. Include a one-click **Run Validation Suite** button in the GUI and CLI (`pytest`).
- **Windows Packaging:** Provide `packaging/mwi_lab.spec` and `packaging/build_windows_exe.ps1` using **PyInstaller** (built on Windows) with clear hidden-import handling for `PySide6`, `pyqtgraph`, `scipy`, `skrf`, and `pywt`.
- **Optional Colab Bridge:** Provide a lightweight `notebooks/Colab_Engine_Bridge.ipynb` that installs/imports `mwi_lab` for GPU-heavy deep-learning or large-grid experiments using the exact same scientific engine.

---

## 22. REQUIRED USER GUIDES & TUTORIAL DELIVERABLES

In addition to the working application and code, generate **three standalone Markdown guides** inside `docs/`:

### 1. `docs/PROJECT_GUIDE.md` — File-by-File Walkthrough
- Clear map of every folder and file in the repository, explaining what each file does, how data flows from raw `.s2p` files to final reports, and where to edit or add new algorithms.

### 2. `docs/ALGORITHM_RUN_SHEET_AND_TUTORIAL.md` — Algorithm Run Sheet & Easy Tutorial
- **Quick-Run Cheat Sheet Table:** Every implemented algorithm listed with its category, required input format, minimal CLI command, minimal 5-line Python snippet, GUI menu path, starter parameters, and expected output.
- **Step-by-Step Hands-On Tutorials:**
  1. Tutorial 1: First run with synthetic point-scatterer data (zero external files needed).
  2. Tutorial 2: Assembling a real multi-file `.s2p` measurement session + geometry CSV.
  3. Tutorial 3: Running and comparing DAS, DMAS, F-DMAS, and CF-DAS on a common scale.
  4. Tutorial 4: Running a Channel Reduction Experiment.
  5. Tutorial 5: Building and saving a custom Hybrid Pipeline.
  6. Tutorial 6: Running an inverse-scattering / regularized reconstruction and checking metrics.

### 3. `docs/Microwave_Imaging_Analysis_Methodology.md` — Complete 14-Section Scientific Guide
Must include all 14 sections:
1. Introduction
2. Data Preparation (Touchstone, CSV, MAT, multichannel, geometry, references + example structures)
3. Understanding the Data (frequency points, ports, channels, Tx/Rx, spatial positions, complex S-parameters, common mistakes)
4. Recommended Processing Pipeline (step-by-step workflow + when to skip stages)
5. Algorithm Selection Methodology (decision tree by objective)
6. Recommended Starting Configurations (monostatic S11, multistatic, circular/planar arrays, single-freq vs. wideband, calibrated vs. uncalibrated phase, no ground truth vs. known phantom—labeled as starting points, not universal optima)
7. Parameter Selection Guide
8. Scientific Comparison Methodology (controlled experiments & ablation studies)
9. Performance Metrics (exact formulas, applicability, limitations, amplitude vs. power conventions)
10. Common Problems & Troubleshooting (`Symptom → Likely Cause → Recommended Fix` table)
11. Recommended Experimental Studies (channel count, bandwidth, velocity, noise, background subtraction, time gating, regularization, algorithm choice, aperture geometry)
12. Reproducible Experiment Reporting Template
13. Complete Algorithm Reference Table (all 39 original + added methods with family, data needs, adaptivity, training need, complexity, application, and implementation status)
14. Final Recommended End-to-End Workflow

---

## 23. PHASED EXECUTION PLAN FOR GOOGLE ANTIGRAVITY

Execute this project **incrementally in phases**. Do not skip verification between phases—run `pytest` and verify each phase works cleanly before starting the next.

### Phase 1 — Core Scientific Engine & Essential Working Lab
- Audit `Qwen algorithms Explanation.md` → `docs/REFERENCE_AUDIT.md`.
- Build repository scaffold, `pyproject.toml`, `MWIDataset`, shape validation, and Compatibility Engine.
- Build Universal Loader + **Multi-S2P Measurement Assembler** + Data Validation/Diagnostics.
- Build Preprocessing Lab (windowing, frequency/IFFT/time-domain, background subtraction, time gating, propagation model) + Geometry module.
- Build Synthetic Data Generator + known-answer point-scatterer tests.
- Implement core algorithms: **DAS, Weighted DAS, DMAS, F-DMAS, CF-DAS, Backprojection, Basic MVDR, MUSIC (where suitable)**.
- Implement Postprocessing, Metrics (with exact equations), Experiment/Comparison Manager, **Channel Reduction Experiment**, and Exports.
- **Gate 1:** All Phase 1 `pytest` unit & known-answer tests pass.

### Phase 2 — PySide6 Desktop GUI & Hybrid Pipeline Builder
- Build the PySide6 desktop app (`run_app.py`) connecting all Phase 1 engine modules with non-blocking worker threads, PyQtGraph/Plotly viewers, Educational Panels, and the Automatic Recommender.
- Build the **Hybrid Algorithm Pipeline Builder** with stage compatibility checks, fusion engine, and JSON/YAML save/load.
- **Gate 2:** Desktop app launches cleanly on CPU, runs synthetic and multi-S2P workflows end-to-end without freezing, and passes GUI/pipeline tests.

### Phase 3 — Advanced Reconstruction & Inverse Scattering
- Implement: **Iterative DAS, Iterative DMAS, RMA, Tikhonov, TSVD, Born/Rytov, CSI, MR-GNI, Level Set, Sparse Recovery (OMP/ISTA/FISTA/L1), TV Regularization, Wiener Deconvolution**.
- Add Parameter Optimization Lab (grid/random/optional Bayesian sweeps).
- **Gate 3:** All Phase 3 tests pass; any method needing external models/standards is accurately gated by the Compatibility Engine.

### Phase 4 — Signal Analysis, ML/DL Lab, Documentation & Packaging
- Implement: **PCA, KPCA, Wavelet methods, RPCA, NMF, SVM, Random Forest, CNN, LSTM, Autoencoders, Physics-Informed learning** (with strict leakage prevention and optional PyTorch GPU/CPU fallback).
- Generate all three user guides (`docs/PROJECT_GUIDE.md`, `docs/ALGORITHM_RUN_SHEET_AND_TUTORIAL.md`, `docs/Microwave_Imaging_Analysis_Methodology.md`) matching the **actual** implemented codebase.
- Add `packaging/mwi_lab.spec`, Windows `.exe` build script, and optional `notebooks/Colab_Engine_Bridge.ipynb`.
- **Gate 4:** Full `pytest` suite passes and documentation matches implementation 1-to-1.

---

## 24. FINAL VERIFICATION & IMPLEMENTATION SUMMARY

Before concluding the project in Antigravity, verify:
- Every Python module has zero syntax/import errors and passes `pytest`.
- Known-answer synthetic localization tests pass within documented tolerances.
- `run_app.py` launches the PySide6 desktop app cleanly on CPU.
- No unimplemented algorithm is falsely marked as implemented.
- All three `docs/*.md` files accurately reflect the real code, file paths, CLI commands, and GUI controls.

End with a concise **Implementation Summary**:
- Algorithms fully implemented
- Algorithms partially implemented
- Algorithms requiring external data, forward models, or calibration standards
- Algorithms requiring training data
- Algorithms not implemented
- `pytest` pass/fail summary
- Known limitations and next steps for building the Windows `.exe`
