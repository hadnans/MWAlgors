# `docs/Microwave_Imaging_Analysis_Methodology.md` — Complete 14-Section Scientific Guide

## 1. Introduction
Microwave imaging and sensing reconstructs spatial scatterers or quantitative dielectric properties ($\varepsilon_r'$, $\sigma$) from non-ionizing electromagnetic S-parameter measurements $S_{ij}(f)$. `mwi_lab` separates radar/qualitative localization (DAS, DMAS, BPA, RMA, MVDR, TR-MUSIC), quantitative inverse scattering (Born, Rytov, TSVD, CSI, MR-GNI, Level Set), signal/feature analysis (PCA, KPCA, Wavelets, Cyclostationarity, RPCA), clutter suppression, and ML/DL under strict physics validation and reproducibility rules.

---

## 2. Data Preparation
Supported input schemas in `mwi_lab.io`:
- **Touchstone (`.s1p`, `.s2p`, `.sNp`)**: Parsed via `scikit-rf` (`load_touchstone`), transposing `skrf` `[Nf, Np, Np]` cleanly to `MWIDataset.S [n_tx, n_rx, n_freq]`.
- **Multi-File `.s2p` Sessions (`assemble_multi_s2p`)**: Accepts folder, file list, or `.zip`. Maps filenames like `tx1_rx2.s2p` to `(tx, rx)` pairs with full manual override, checks frequency alignment, preserves `S11/S21/S12/S22` independently, and exports to `.npz`/`.mat`/`.h5`.
- **CSV / TXT (`load_csv_s_params`)**: Requires explicit `CSVColumnMapping` specifying frequency unit (`Hz`/`kHz`/`MHz`/`GHz`), `re_im` vs `mag_phase`, `linear`/`dB`, and `deg`/`rad`.
- **Coordinates (`load_coordinates`)**: CSV with `x,y,z` headers (meters) or JSON/NPY `[N, 3]`.
- **Background Reference**: Attach empty-chamber scans to `MWIDataset.reference_S` whenever available.

---

## 3. Understanding the Data
- **Two-Port S-Parameters vs Spatial Channels**: In a 2-port VNA measurement of pair `(tx, rx)`, `S21` is forward transmission, `S12` is reverse transmission, and `S11`/`S22` are port reflections. Never treat `S11` and `S21` as independent spatial antennas.
- **Monostatic vs Multistatic**: Monostatic scans record `S11(f, r_m)` at $M$ positions (`tx == rx`). Multistatic scans populate off-diagonal `S[tx, rx, f]` (`n_tx > 1, n_rx > 1`), enabling covariance/subspace methods (`TR-MUSIC`) and quantitative tomography (`CSI`, `MR-GNI`).
- **Complex Phasors vs Envelopes**: Coherent methods (`BPA`, `DMAS`, `F-DMAS`, `MVDR`, `RMA`, `CSI`) require complex/RF phase; `compute_hilbert_envelope` strips phase and triggers Compatibility Engine blocks on coherent algorithms.
- **Sampling & Resolution**:
  - Range resolution: $\delta R = v / (2B)$
  - Unambiguous range: $R_{\max} = v / (2\Delta f)$
  - Grating-lobe limit: element spacing $\le \lambda_{\min} / 2$ inside the medium
  - Zero-padding (`pad_factor`) interpolates time samples; it never improves physical resolution $v/(2B)$.

---

## 4. Recommended Processing Pipeline
1. **Load & Validate**: Run `validate_dataset(ds)` to verify finiteness, ascending frequency grid, and reciprocity.
2. **Calibrate / De-embed** (skip if pre-calibrated): `apply_solt_calibration`, `apply_trl_calibration`, or `apply_2x_thru_deembedding` when physical standards exist.
3. **Reference / Clutter Subtraction**: `subtract_frequency_reference` (`empty_reference` > `spatial_average` > `rotational_differential`).
4. **Spectral Windowing**: `apply_frequency_window` (e.g., Kaiser $\beta=6$ or Hann) — guarded against double windowing.
5. **Frequency-to-Time Conversion** *(skip for frequency-domain BPA, RMA, TR-MUSIC, CSI, MR-GNI)*: `sparam_to_time(mode="bandpass")` or `iczt_to_time`. Lowpass modes are strictly gated on harmonic grids ($f_n = n\Delta f$).
6. **Time Gating** *(optional)*: `apply_time_gate` with smooth Tukey roll-off to reject skin/wall reflections.
7. **Propagation Velocity**: `set_propagation_medium(ds, permittivity_bg=...)` or `autofocus_velocity_sweep`.
8. **Reconstruction & Postprocessing**: Execute compatible algorithm -> `detect_targets` -> `evaluate_reconstruction`.

---

## 5. Algorithm Selection Methodology
- **Need target location (`where?`), arbitrary aperture, phase-calibrated**: `bpa` (frequency) or `das` / `dmas` / `f_dmas` / `cf_das` (time).
- **Need target location on uniform planar rectilinear grid**: `rma` ($\mathcal{O}(N^3\log N)$).
- **Need high clutter rejection & sharp sidelobes (well-known $v$)**: `f_dmas`, `cf_das`, `micf_dmas`, `itdas`, or `mvdr`.
- **Need sub-wavelength point localization from multistatic matrix**: `tr_music`.
- **Need quantitative $\varepsilon_r(\mathbf{r}), \sigma(\mathbf{r})$ (`what is it made of?`)**:
  - Weak scatterer ($|\chi|ka \lesssim 1$): `born_tikhonov`, `tsvd`, `fista`, `tv_regularization`.
  - Smooth phase-accumulating object: `rytov`.
  - Strong multiple scattering: `csi` or `mr_gni`.
  - Known piecewise-constant contrast: `level_set`.
- **Need metrology / surface error**: `tdr`, `holography`, `solt`, `trl`, `2x_thru`.
- **Need signal classification**: `wavelet_scattering` / `pca` / `kpca` + `run_supervised_classifier` (with group-based splitting).

---

## 6. Recommended Starting Configurations
*(Starting points for exploration — never universal optima.)*
- **Monostatic wideband $S_{11}$ (circular)**: Bandpass Kaiser($\beta=6$), 8x zero-pad, `das` -> `f_dmas` -> `itdas` (`n_iter=6`).
- **Multistatic circular array**: Empty-reference subtraction -> `bpa` (qualitative) or `tr_music` (`energy_threshold=0.90`); with `Forward2DTMOperator`, run `born_tikhonov` ($\lambda=0.01$) then `csi` (`n_iter=25`).
- **Planar 2D grid**: `rma` (`oversample=2`) compared against `bpa`.
- **Uncalibrated / drifting phase**: Convert to envelope (`compute_hilbert_envelope`) and run `das` or `weighted_das` (avoid `dmas`/`mvdr`).
- **Unknown phantom $\varepsilon_r$**: Run `autofocus_velocity_sweep` minimizing image entropy before `cf_das` or `mvdr`.

---

## 7. Parameter Selection Guide
- **Kaiser $\beta$**: 4–8 (higher suppresses sidelobes at the expense of ~1.3–2x wider mainlobe).
- **`itdas` iterations**: 4–8 (`n_iter=6` default per `[R1]`; >10 amplifies checkerboard noise).
- **`mvdr` diagonal loading**: 0.01–0.10 of mean trace power (larger improves robustness against velocity error, approaching DAS).
- **`born_tikhonov` / `tv_regularization` $\lambda$**: $10^{-3}$ to $10^{-1}$ scaled by mean operator Gram diagonal.
- **Postprocessing threshold**: `0.40` of normalized peak (or Otsu) inside `phantom_mask` (always disclose mask & threshold!).

---

## 8. Scientific Comparison Methodology
Use `ExperimentManager.compare_records(records, intended_independent_var=...)`. Its **Fairness Guard** checks dataset name, channel count, frequency span, background $\varepsilon_r$, and preprocessing history, raising explicit warnings if any non-target variable differs. Always compare images on a common scale (`normalized_image` or shared dB clip `[-35, 0]`) alongside `log_image_db`.

---

## 9. Performance Metrics
Implemented in [`metrics/evaluation.py`](../src/mwi_lab/metrics/evaluation.py) with explicit formulas printed alongside every result:
- **Amplitude convention (`[R1]`)**:
  - $\text{SMR} = 20\log_{10}(\max A_{\text{target}} / \text{mean}(A_{\text{clutter}}))$
  - $\text{SCR} = 20\log_{10}(\max A_{\text{target}} / \max A_{\text{clutter}})$
- **Power/Intensity convention (`[R3]`)**:
  - $\text{SCR} = 10\log_{10}(\max I_{\text{target}} / \max I_{\text{clutter}})$
- **Contrast Ratio**: $\text{CR} = \text{mean}(I_{\text{target}}) / \text{mean}(I_{\text{clutter}})$
- **Localization Error**: $\|\hat{\mathbf{r}} - \mathbf{r}_0\|_2$ (requires ground truth)
- **Quantitative Permittivity Metrics** (only when `ground_truth["permittivity_map"]` exists): `MSE_er`, `RMSE_er`, `NRMSE_er`, `CORR_er`.
- **Reference-Free Labeling**: Metrics computed without ground truth are explicitly tagged `reference_status="reference_free_only"`.

---

## 10. Common Problems & Troubleshooting

| Symptom | Likely Cause | Recommended Fix |
|---|---|---|
| Ring / baseline drift near $t=0$ | Lowpass IFFT applied to non-harmonic grid | Use `mode="bandpass"` or resample onto $f_n = n\Delta f$ |
| Target shifted radially | Assumed background $\varepsilon_r$ / velocity $v$ is wrong | Run `set_propagation_medium` or `autofocus_velocity_sweep` |
| DMAS worse than DAS | Envelope-only input or dispersion/phase jitter | Set `keep_complex=True` in `sparam_to_time`; try `f_dmas` |
| MVDR / TR-MUSIC deletes target | Steering mismatch ($v$ error) or coherent multipath | Increase `diagonal_loading` or use `robust_capon` |
| `itdas` gets grainy/noisy | Too many MLEM iterations | Reduce `n_iter` to 5–6 |
| CSI / MR-GNI blocked | `has_forward_model=False` or monostatic data | Supply multistatic dataset + `Forward2DTMOperator` |
| RMA blocked by Compatibility Engine | Circular or non-uniform aperture | Use `bpa` for circular/arbitrary scans |

---

## 11. Recommended Experimental Studies
1. **Channel Reduction Study (`run_channel_reduction_study`)**: Sweep $N, N/2, N/4$ across `uniform`, `first_n`, and multi-seed `random` subsets comparing `das`, `dmas`, and `cf_das`.
2. **Bandwidth Ablation**: Crop `crop_frequency_band` and verify $\delta R = v/(2B)$ FWHM scaling.
3. **Velocity Sensitivity Sweep**: Run `autofocus_velocity_sweep` across $\pm 20\%$ velocity perturbations.
4. **Noise Robustness**: Vary `snr_db` in `simulate_point_scatterers` from 40 dB down to 5 dB.
5. **Background Subtraction Ablation**: Compare no subtraction vs `spatial_average` vs `empty_reference` with `static_clutter_amp > 0`.
6. **Regularization Sweep**: Sweep `reg_lambda` in `born_tikhonov` via `run_parameter_sweep(..., strategy="bayesian_gp")`.

---

## 12. Reproducible Experiment Reporting Template
Automatically generated as `REPORT.md` by `export_reconstruction_bundle()`:
- Timestamp, dataset provenance, channel/frequency counts, $\varepsilon_r$ & $v$, calibration status
- Full `processing_history` trace
- Metrics table with exact formulas
- Runtime & peak memory (`tracemalloc`)
- Warnings & limitations

---

## 13. Complete Algorithm Reference Table
See [`docs/REFERENCE_AUDIT.md`](REFERENCE_AUDIT.md) for the complete 39-algorithm + additions audit table, and run `mwi-lab list-algorithms` to inspect live implementation statuses from the code registry.

---

## 14. Final Recommended End-to-End Workflow
1. Assemble `.s2p` / load dataset -> `validate_dataset()`.
2. Check aperture sampling (`check_aperture_and_sampling`) and set background $\varepsilon_r$.
3. Apply reference subtraction + spectral windowing -> convert to time (if radar) or keep frequency (if BPA/RMA/MUSIC/CSI).
4. Query `recommend_algorithms` or `check_algorithm_compatibility`.
5. Run baseline (`das` / `bpa`) + advanced comparison (`f_dmas` / `cf_das` / `csi`) via `ExperimentManager`.
6. Export reproducible bundle (`export_reconstruction_bundle`) and verify with `pytest`.
