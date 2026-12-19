# Deep Research Brief: Expanding and Improving the mwi_lab Algorithm Library

> **How to use:** paste this whole file into Gemini Deep Research as the research prompt.
> Section 9 is the instruction. Sections 1–8 are the context it needs.
> Bring the result back to the repository and hand it to the coding agent together with
> `CONTRIBUTING_ALGORITHMS.md` and `src/mwi_lab/algorithms/_TEMPLATE.py`.

---

## 1. What the library is

`mwi_lab` (Microwave Imaging & Sensing Analysis Laboratory) is a local, open Python library with a
PySide6 desktop GUI. It's built for researchers who measure with a **vector network analyser (VNA)**
and an **antenna array**, mostly for biomedical microwave imaging (breast, brain, tissue phantoms)
but also for general near-field radar imaging and non-destructive testing.

Typical hardware: 2–32 antennas (monostatic, bistatic or full multistatic), stepped-frequency sweeps
of about 0.5–12 GHz with 101–2001 points, complex S-parameters saved as Touchstone files (`.s1p`–`.sNp`).
Synthetic data comes from point-scatterer simulations and a 2-D method-of-moments TM forward solver
with Cole-Cole dispersive tissue models.

Stack: Python ≥ 3.10, numpy, scipy, scikit-rf, PyWavelets, scikit-learn, optional PyTorch and XGBoost.
**No commercial solvers, no MATLAB.** Every algorithm must be implementable in numpy/scipy (plus
torch for learned methods).

---

## 2. The four questions the library answers (the current top-level categories)

The library is organised around **what the user wants to know**:

| # | Question | Category | Typical output | Metrics |
|---|---|---|---|---|
| A | *Where is it?* | Radar / beamforming imaging (qualitative) | Energy / focus map | SMR, SCR, CR, TCR, FWHM, localisation error |
| B | *What is it made of?* | Quantitative tomography / inverse scattering | Permittivity / conductivity / contrast map | NRMSE, SSIM, correlation, MSE |
| C | *What class is it?* | Features + classifiers | Labels, scores, feature vectors | Accuracy, F1, AUC, latency |
| D | *Is my setup OK?* | Metrology, calibration, de-embedding | Corrected S-parameters, TDR curves, diagnostics | Residual error, repeatability |

**New categories are welcome.** If an important family of methods doesn't fit A–D, propose a new
category: for example detection and decision, uncertainty quantification, sensor fusion,
motion and temporal change, array design, data quality, or forward modelling. Define its question,
its outputs and its metrics in the same format as the table above.

---

## 3. How an algorithm is implemented (the plugin contract)

Every algorithm is **one Python file** in the folder of its input lane. The registry discovers the
file automatically. Each file exposes:

```python
KIND   = "image" | "transform" | "analysis" | "postprocess" | "unavailable"
SPEC   = AlgorithmManifest(...)   # identity, taxonomy, requirements, documentation
PARAMS = [ParamSpec(...), ...]    # typed knobs -> auto-generated GUI form
# exactly one entry function, chosen by KIND:
def run(ds, domain, **params)     -> ReconstructionResult   # KIND == "image"
def apply(ds, **params)           -> MWIDataset             # KIND == "transform"
def analyze(ds, **params)         -> dict (curves + summary)# KIND == "analysis"
def process(result, domain, **p)  -> ReconstructionResult   # KIND == "postprocess"
def psf_theory(ds, domain, **p)   -> dict                   # optional, closed-form PSF expectations
```

### 3.1 `AlgorithmManifest` fields (what a research result must provide)

| Field | Meaning / allowed values |
|---|---|
| `algorithm_id` | unique snake_case id |
| `name`, `category`, `principle` | display name, family, one-line formula |
| `implementation_status` | `implemented`, `requires_training_data`, `requires_external_standards`, … |
| `requires_domain` | `time`, `frequency`, `multistatic`, `image`, `feature`, `any` |
| `input_lane` | `time_traces`, `freq_complex`, `multistatic_K`, `image`, `features`, `any` (see 3.3) |
| `role` | `calibration`, `preprocessing`, `reconstruction`, `regularized_inverse`, `nonlinear_inverse`, `postprocessing`, `feature_extraction`, `learned` |
| `output_kind` | `qualitative_map`, `quantitative_contrast`, `processed_signal`, `features`, `mask` |
| `regularizer` / `regularization_param` | `none`, `tikhonov`, `tsvd`, `l1`, `sparsity_k`, `tv`, `wiener`, `multiplicative`, `shape_prior`, `early_stopping`, `diagonal_loading`, `subspace_rank`, `learned_prior`, and the name of the λ-like knob |
| `psf_kind` | `linear` (true PSF), `effective` (nonlinear/adaptive), `resolution_kernel` (regularised inverse), `none` |
| Requirement flags | `requires_complex_phase`, `requires_nonnegative_data`, `requires_geometry`, `requires_multistatic`, `requires_uniform_planar_grid`, `requires_uniform_frequency_grid`, `requires_background_reference`, `requires_forward_model`, `requires_calibration_standards`, `requires_training_data`, `requires_torch`, `min_channels`, `min_frequencies` |
| `compute_cost` | `trivial`, `low`, `medium`, `high`, `very_high` |
| `documentation` | `physical_intuition`, `math_summary`, `symbols`, `assumptions`, `pros_cons`, `complexity`, `failure_modes` |

### 3.2 `ParamSpec` (one per knob)

`name`, `type` (`float`, `int`, `bool`, `choice`, `str`, `complex`, `optional_int`, `optional_float`),
`default`, `min`, `max`, `step`, `choices`, `unit`, `label`, `help`, `log_scale`.

### 3.3 Data the algorithms read (input lanes)

| Lane | Data | Shape |
|---|---|---|
| `freq_complex` | calibrated complex S-parameters vs frequency | `S[n_tx, n_rx, n_freq]`, `frequencies[n_freq]` |
| `time_traces` | time-domain echoes after IFFT/ICZT (complex or envelope) | `time_signals[n_channels, n_time]` |
| `multistatic_K` | the same `S`, used as the full Tx×Rx matrix K(f) per frequency (needs a full multistatic measurement) | `S[n_tx, n_rx, n_freq]` |
| `image` | a reconstruction from another algorithm | `ReconstructionResult` on an `ImagingDomain` grid |
| `features` | sample × feature matrix | `X[n_samples, n_features]` (+ labels, groups) |
| `any` | learned models whose input depends on the network | — |

The dataset object also carries antenna positions, Tx-Rx pairs, background velocity, permittivity
and conductivity, a background reference, calibration status, ground truth (for synthetic data),
provenance, and a processing history.

### 3.4 Integrity rules every algorithm must respect

- Keep S11/S21 (VNA ports) separate from physical spatial channels.
- Check frequency ordering and uniformity before any IFFT. Keep complex phase where coherent methods need it.
- Quantitative inversion must have a forward model. If it doesn't, it is marked unavailable, never faked.
- Zero-padding changes sample spacing, not physical resolution (c/2B).
- ML must use group-based splits (by phantom / subject / session) with no test-set leakage.
- An algorithm only counts as validated when it has a known-answer test on synthetic point scatterers or a phantom.

---

## 4. What exists today (54 algorithms)

"Qwen #" refers to the 39 algorithms in the original specification. "—" means an extension added later.
**Kind = unavailable** means the plugin exists but can't run yet.

### A. Imaging (qualitative)

| Algorithm | Qwen # | Lane | Kind | Main knobs |
|---|---|---|---|---|
| Delay-and-Sum (DAS) | 1 | time | image | weighting, attenuation α |
| Delay-Multiply-and-Sum (DMAS) | 2 | time | image | band-pass fraction, complex mode |
| Iterative DAS / Iterative DMAS | 3 | time | image | n_iter |
| MVDR / Capon | 4 | time | image | diagonal loading, window, forward-backward |
| Coherence-Factor DAS | 36 | time | image | — |
| MICF-DMAS | 36 | time | image | window, max pairs |
| Filtered DMAS, Generalized CF-DAS, Robust Capon, Weighted DAS | — | time | image | various |
| Backprojection (BPA) | 5 | freq | image | chunk size |
| Range Migration (RMA) | 12 | freq | image | oversample |
| Huygens-principle reconstruction | 15 | freq | image | freq stride |
| Dispersion-aware BPA (tissue background) | — | freq | image | medium, loss compensation |
| Adjoint / direct inversion | 14 | K | image | freq index |
| TR-MUSIC (subspace) | 35 | K | image | n_scatterers, energy threshold |

### B. Quantitative / regularised inverse

| Algorithm | Qwen # | Lane | Regulariser |
|---|---|---|---|
| Born + Tikhonov | 6 | K | Tikhonov λ (with automatic λ rules) |
| Rytov | 6 | K | Tikhonov λ |
| Truncated SVD | 16 | K | rank k |
| ISTA, FISTA | — | K | L1 λ |
| Orthogonal Matching Pursuit | — | K | sparsity K |
| Total Variation | — | K | TV λ |
| Wiener deconvolution | — | K | noise-to-signal ratio |
| Contrast Source Inversion (CSI) | 7 | K | multiplicative |
| Multiplicative-regularised Gauss-Newton (MR-GNI) | 8 | K | multiplicative |
| Level-set shape reconstruction | 9 | K | shape prior |

### C. Features, classification, learned

| Algorithm | Qwen # | Lane | Kind |
|---|---|---|---|
| PCA, Kernel PCA | 25, 26 | features | analysis |
| Cyclostationarity analysis | 28 | time | analysis |
| ANN direct inversion (MLP) | 10 | K | unavailable (needs training data) |
| Hybrid BIM-CNN | 11 | K | unavailable |
| CNN | 30 | image | unavailable |
| RNN / LSTM | 31 | time | unavailable |
| Physics-informed latent diffusion | 32 | K | unavailable |
| DPDCNet (denoising classifier) | 33 | time | unavailable |
| Dual-channel scale-adaptive clutter suppression | 38 | image | unavailable |

Classical ML outside the plugin system (`algorithms/ml/lab.py`): SVM, random forest, XGBoost with
group-based splits; k-means, GMM, isolation forest. Signal features (`algorithms/signal/features.py`):
STFT, CWT, wavelet scattering, NMF, RPCA, statistical features.

### D. Metrology, calibration, preprocessing

| Algorithm | Qwen # | Lane | Kind |
|---|---|---|---|
| Microwave antenna holography | 13 | freq | image |
| SOLT, TRL, 2×-Thru (IEEE P370), AFR | 20–21, 23–24 | freq | unavailable as plugins (need standards); helper functions exist in `preprocessing/calibration.py` |
| Time-domain gating for de-embedding | 22 | freq | transform |
| TDR | 17 | freq | analysis |
| Time-domain gating, simple time gating | 18, 34 | time | transform |
| Pulse compression (matched filter) | 19 | time | transform |
| Wavelet scattering / DWT denoising | 27 | time | transform |
| SVD clutter projection | 35 | time | transform |
| Background subtraction | 37 | time | transform |
| Self-adaptive filter (wavelet + NLMS) | 39 | time | transform |

### Post-processing

CLEAN iterative deconvolution (no Qwen number), Otsu adaptive thresholding mask (Qwen #29), blob/target detection.

### Supporting engine (not plugins)

Frequency windowing, band crop, uniform resampling, RFI outlier removal, linear-phase detrend,
amplitude normalisation, ICZT, Hilbert envelope, group delay, propagation-medium setup, velocity
autofocus sweep, Debye/Cole-Cole dispersion compensation, multilayer Fresnel/echo prediction,
Maxwell-Garnett/Bruggeman mixing, a PSF harness (`compute_psf`, `psf_vs_depth`), parameter sweeps
(grid, random, Bayesian GP), a channel-reduction study, a fairness guard for comparisons, and an algorithm recommender.

---

## 5. Known gaps and weaknesses (starting points, not limits)

1. **All learned methods are placeholders** (`unavailable`): there's no training pipeline, dataset
   format or pretrained weights. Small-data and physics-informed options are needed.
2. **2-D only.** No 3-D imaging, no cylindrical or hemispherical 3-D reconstruction, no volumetric PSF.
3. **The inverse methods are single-frequency or few-frequency.** There's no frequency-hopping or
   multi-frequency CSI, no Distorted Born Iterative Method (DBIM), no subspace-based optimisation method (SOM).
4. **No λ selection beyond simple rules.** L-curve, GCV, discrepancy principle and UPRE should all be compared.
5. **No uncertainty quantification** (Bayesian inversion, bootstrap, ensembles) and no confidence maps.
6. **No detection layer** (CFAR, likelihood-ratio tests, ROC under clutter).
7. **Weak artefact handling.** Skin/surface reflections, antenna coupling, positioning and motion errors, and
   unknown or heterogeneous background (no autofocus beyond a velocity sweep).
8. **Calibration helpers are not exposed as runnable plugins.** There's no in-situ or self-calibration, and
   no antenna-pattern or phase-centre compensation.
9. **No array-design or sparse-sampling tools** (antenna placement optimisation, compressive sampling of frequency points).
10. **No temporal or differential imaging** (change detection between sessions, contrast-enhanced imaging).

---

## 6. What "improve" means for an existing algorithm

An improvement must do at least one of these, and the source must show it on data or in analysis:

- **Better image quality:** higher SCR/SMR/CR, narrower PSF, fewer side lobes, better localisation, lower NRMSE.
- **Robustness:** to noise, clutter, wrong velocity, antenna position error, dispersion, few channels.
- **Speed or memory:** FFT-based, NUFFT, GPU-friendly, chunked, multi-resolution.
- **Automatic parameters:** data-driven λ, rank or loading selection; adaptive windows.
- **Wider applicability:** 3-D, lossy or dispersive media, near-field, monostatic ↔ multistatic.
- **Better theory:** a closed-form PSF or resolution expression (for `psf_theory`), or convergence guarantees.

---

## 7. Constraints for proposals

- It must be implementable in numpy/scipy (torch only for learned methods) in roughly 50–500 lines.
- It must fit one input lane and one role, or explain clearly why it needs a new lane, role, `KIND` or category.
- It must be testable on the existing synthetic generators (point scatterers, 2-D MoM phantom, tissue phantom).
- Learned methods must say what training data they need, how much, and how to generate it with the 2-D MoM solver.
- Prefer methods with **peer-reviewed** evidence in microwave imaging, GPR, through-wall radar, medical
  ultrasound or SAR, because the methods transfer between these fields. Name the field each method was proven in.

---

## 8. Quality bar for sources

- Cite peer-reviewed journal or conference papers (IEEE TAP, TMTT, TGRS, TMI, Inverse Problems, JASA,
  AWPL, EuCAP, IMS…) with **DOI**. Use arXiv only if there's no peer-reviewed version, and label it as a preprint.
- **Don't invent citations, DOIs, equations or numbers.** If you can't verify a fact, write `UNVERIFIED`.
- For each method, give the reported quantitative gain *and* the conditions it was measured under (simulated or measured, SNR, array size).
- If open reference code exists, give the repository URL and its licence.

---

## 9. The research task (instruction)

> You are a research assistant for the microwave-imaging library described above.
> Produce a structured report that does **both** of the following:
>
> **Part 1: Improve what exists.** For each algorithm family in Section 4 (A, B, C, D and
> post-processing), find the most important published improvements and variants that the library
> doesn't have yet. Example: DAS → which coherence factors, delay-compensation or dispersion-compensation
> schemes; Tikhonov → which λ selection methods; CSI → multi-frequency and frequency-hopping variants.
> Also flag anything in the current list that the literature considers outdated, mis-specified or
> dominated by another method.
>
> **Part 2: Add what's missing.** Find algorithms that belong in such a library but are absent,
> including whole new categories beyond A–D (see Section 2). Cover at least: the gaps in Section 5,
> detection and decision, uncertainty quantification, 3-D imaging, autofocus and artefact removal,
> calibration and self-calibration, array and sampling design, temporal/differential imaging, and
> physics-informed or small-data learning. Add any other area you find relevant.
>
> **For every proposal, fill one card in exactly this format:**
>
> ```yaml
> - action: improve | new | both          # improve = upgrade/variant of an existing algorithm_id
>   improves: <existing algorithm_id or null>
>   name: <full name>
>   proposed_algorithm_id: <snake_case>
>   category: <A | B | C | D | NEW:<category name>>
>   question_answered: <where / what made of / what class / setup ok / new question>
>   input_lane: <time_traces | freq_complex | multistatic_K | image | features | any | NEW:<name + shape>>
>   role: <one of the roles in 3.1 or NEW:<name>>
>   kind: <image | transform | analysis | postprocess>
>   output_kind: <qualitative_map | quantitative_contrast | processed_signal | features | mask | NEW>
>   regularizer: <value from 3.1 or none>
>   principle: <one-line formula>
>   math_summary: <the key equations, in LaTeX>
>   params:                                # becomes PARAMS
>     - {name: , type: , default: , min: , max: , unit: , help: }
>   requirements: [requires_complex_phase, requires_multistatic, ...]
>   min_channels: <int>
>   compute_cost: <trivial | low | medium | high | very_high>
>   complexity: <big-O in pixels P, channels M, frequencies F, iterations I>
>   expected_gain: <metric + amount + test conditions, with source>
>   failure_modes: <when it breaks>
>   validation_test: <known-answer test on the library's synthetic data>
>   psf_theory: <closed-form PSF/resolution if it exists, else null>
>   pipeline_position: <what typically comes before and after it>
>   key_references: [<Author, Title, Venue, Year, DOI>]
>   reference_code: <URL + licence, or null>
>   priority: <1-5>    # 5 = high impact and low effort
>   effort: <S | M | L>
> ```
>
> **Finish the report with:**
> 1. A ranked **Top-20 roadmap** table: id, action, category, priority, effort, one-line reason.
> 2. A proposed **updated taxonomy**: any new lanes, roles, `KIND`s, output kinds or categories, each
>    with a one-line definition.
> 3. **Recommended pipelines**: 5–10 multi-algorithm chains that the literature shows work well
>    together (for example: background subtraction → time gating → DMAS → CF weighting → Otsu
>    mask → CNN classifier), listing the node order and the data type flowing between each pair of nodes.
> 4. A list of **claims you could not verify**.

---

## 10. After the research (for the coding agent)

- `action: improve` → edit the existing plugin file: add the variant as a `choice` knob, or create a
  sibling file if the maths differs a lot. Keep `algorithm_id` stable.
- `action: new` → copy `_TEMPLATE.py` into the lane folder and fill `SPEC` and `PARAMS` from the card.
- A new lane, role or category → first edit `LANES`, `ROLES` and `OUTPUT_KINDS` in
  `src/mwi_lab/algorithms/_core/spec.py`, and the package list in `registry.py`.
- Every new or changed algorithm gets a known-answer test in `tests/algorithms/`, then
  `python tools/gen_algorithm_docs.py` regenerates `docs/ALGORITHM_CATALOG.md`.
