# Deep Research Report: Expanding and Improving the `mwi_lab` Algorithm Library

**Target Library:** `mwi_lab` (Microwave Imaging & Sensing Analysis Laboratory — Python $\ge$ 3.10, `numpy`, `scipy`, `scikit-rf`, `PyWavelets`, `scikit-learn`, optional `PyTorch` / `XGBoost` / `finufft`)  
**Date:** 2026-12-19  
**Scope:** Part 1 (Upgrades & Outdated/Dominated Audit of existing 54 plugins across Categories A–D and Post-processing) and Part 2 (Missing Algorithms & New Categories across 3-D Imaging, Autofocus, Calibration, Inverse Scattering, Detection & Decision, Uncertainty Quantification, Temporal/Differential Imaging, Array & Sampling Design, Physics-Informed/Small-Data Deep Learning, and Data Quality).

---

## Executive Implementation Scheme for the Coding Agent

Every proposal card below maps directly to `mwi_lab`'s plugin contract (`KIND`, `SPEC = AlgorithmManifest(...)`, `PARAMS = [ParamSpec(...), ...]`, and the lane-specific entry function `run`, `apply`, `analyze`, or `process`):

- **`action: improve`**: Edit the existing plugin file to expose the upgraded variant via a `choice` knob (keeping `algorithm_id` stable), or add a sibling file in the same lane folder when the mathematical structure diverges substantially.
- **`action: new`**: Copy `src/mwi_lab/algorithms/_TEMPLATE.py` into the folder matching `input_lane`, populate `SPEC` and `PARAMS` verbatim from the YAML card, and add the specified `validation_test` in `tests/algorithms/`.
- **`action: both`**: Replace or promote an existing `unavailable` placeholder into a runnable plugin while preserving or aliasing the legacy `algorithm_id`.
- **New Taxonomy Entries**: Before adding cards tagged `NEW:*`, register the new constants in `LANES`, `ROLES`, `OUTPUT_KINDS`, and categories inside `src/mwi_lab/algorithms/_core/spec.py` and `registry.py` (see Section: *Proposed Updated Taxonomy*).

---

## Part 1: Improve What Exists — Audit & Upgrades

### 1.1 Outdated, Mis-Specified, or Dominated Algorithms Audit

| Existing Algorithm | Category | Current Status | Verdict | Peer-Reviewed Rationale & Recommended Upgrade |
|---|---|---|---|---|
| **Naive $O(M^2)$ DMAS** | A | Implemented | **Dominated (compute & quality)** | Mathematically identical to the $O(M)$ algebraic identity $\frac{1}{2}[(\sum y_m)^2 - \sum y_m^2]$; dominated in both speed and sidelobe suppression by **Fast $O(M)$ DMAS-CF** and **Double-Stage DMAS (DS-DMAS)** ([Mozaffarzadeh et al., 2017](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1109%2FTBME.2017.2690959), [2018](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1016%2Fj.ultrasmedbio.2017.10.020)). Keep naive loop only as a unit-test reference. |
| **Plain MVDR / Capon (fixed loading)** | A | Implemented | **Mis-specified under mismatch** | Classic Capon suffers severe target self-cancellation under minor steering-vector, velocity, or antenna-position errors. Dominated by **Robust Capon Beamforming (RCB)** ([Li, Stoica \& Wang, 2003](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1109%2FTSP.2003.812831)) and **Eigenspace-Based MVDR (EIBMV)** ([Asl \& Mahloojifar, 2010](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1109%2FTUFFC.2010.1706)). |
| **Single-Frequency TR-MUSIC** | A | Implemented | **Dominated** | Single-frequency pseudospectra generate spurious ghost peaks and fail near frequency-dependent nulls. Dominated by **Multi-Frequency TR-MUSIC / DORT** with automatic MDL/AIC rank selection ([Devaney, 2005](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1109%2FTAP.2005.846723); [Yavuz \& Teixeira, 2009](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.3390%2Frs1030466)). |
| **Uniform-Grid-Only RMA** | A | Implemented | **Limited scope** | Restricts wavenumber-domain speed to ideal uniform planar apertures. Upgrade to **NUFFT / Cylindrical Stolt RMA** ([Sheen et al., 2001](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1109%2F22.942570); [Zhuge \& Yarovoy, 2011](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1109%2FTGRS.2010.2053038)) for irregular, sparse, and cylindrical arrays. |
| **Born + Tikhonov (simple $\lambda$ rules)** | B | Implemented | **Mis-specified on high contrast** | First-order Born breaks down whenever internal phase shift $k_b \Delta\sqrt{\varepsilon_r} d \gtrsim \pi/2$ (high-contrast breast/brain tissue). Upgrade with the **SVD Auto-$\lambda$ Suite** (L-curve / GCV / Morozov / UPRE) for weak contrast, and route high-contrast phantoms to **DBIM-TwIST** or **MF-MR-CSI**. |
| **Rytov (single-frequency)** | B | Implemented | **Outdated for sharp scatterers** | Handles electrically large smooth objects better than Born, but fails on sharp, high-contrast tissue interfaces due to phase-unwrapping ambiguity and multiple scattering. Dominated by **MF-MR-CSI**, **DBIM-TwIST**, and **FFT-SOM**. |
| **Single-Frequency Unregularized CSI** | B | Implemented | **Dominated by MF-MR-CSI** | Prone to non-uniqueness, local minima, and high-frequency cycle skipping. Upgrade to **Multi-Frequency / Frequency-Hopping Multiplicatively Regularized CSI** ([Abubakar et al., 2005](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1088%2F0266-5611%2F21%2F6%2FS02), [2006](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.2528%2FPIER06042205)). |
| **Wiener Deconvolution (fixed scalar NSR)** | B | Implemented | **Mis-specified** | Assumes shift-invariant PSF and known white noise-to-signal ratio; near-field multistatic scattering is spatially variant and dispersive. Prefer **TSVD + GCV/UPRE** or **SBL**. |
| **Standalone Level-Set Inversion** | B | Implemented | **Initialization-sensitive** | Requires an accurate initial contour/topology. Pair upstream with **Linear Sampling Method (LSM) / Factorization Method** for fast non-iterative support initialization. |
| **ANN Direct Inversion (MLP, Qwen #10)** | C | `unavailable` | **Mis-specified / Dominated** | Fully connected MLPs mapping flattened $K(f)$ to permittivity discard wave physics and spatial inductive bias, overfitting small VNA cohorts. Replace with **DCS-UNet** ([Wei \& Chen, 2019](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1109%2FTGRS.2018.2869221)) or **DeepNIS** ([Li et al., 2019](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1109%2FTAP.2018.2885437)). |
| **CNN (Qwen #30)** | C | `unavailable` | **Real-valued limitation** | Magnitude-only real CNNs discard coherent EM phase. Upgrade to **Complex-Valued CNN (CV-CNN)** ([Trabelsi et al., 2018](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.48550%2FarXiv.1705.09792)). |
| **RNN / LSTM (Qwen #31)** | C | `unavailable` | **Ill-suited for static VNA** | Sequential recurrent models on static stepped-frequency $S_{ij}(f)$ over-parameterize stationary wave physics with weak small-sample generalization. Deprioritize unless modeling longitudinal multi-session time series. |
| **Physics-Informed Latent Diffusion (Qwen #32)** | C | `unavailable` | **Over-parameterized for small data** | High compute and large synthetic corpus requirements make it unsuitable as a default laptop/small-lab tool. Keep as optional research plugin; prioritize zero-data **DIP-MoM** and unrolled solvers first. |
| **DPDCNet (Qwen #33)** | C | `unavailable` | **Unverifiable primary source** | Primary peer-reviewed DOI/architecture could not be verified. Replace with auditable modular pipeline (denoising transform $\to$ CV-CNN or Nested Group-CV classifier). |
| **Dual-Channel Scale-Adaptive Clutter Suppression (Qwen #38)** | C | `unavailable` | **Narrow NDT scope** | Specialized for curved RAM surface-damage pixel segmentation ([Fang et al., 2026](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.3390%2Fs26185854)); requires paired damage masks. Use **2-D CA/OS-CFAR** and **Multistatic GLRT** for general clutter detection. |
| **Cyclostationarity Analysis (Qwen #28)** | C | Implemented | **Domain mismatch (static VNA)** | Exploits periodic modulation (breathing, heartbeat, rotating blades) absent in static stepped-frequency sweeps. Scope explicitly to temporal/vital-signs measurements. |
| **Classical ML (`ml/lab.py`) without nested Group-CV** | C | Partial | **Leakage / optimistic bias risk** | Single-loop CV on correlated phantom scans inflates accuracy. Wrap with **Nested Group-CV Pipeline** ([Varma \& Simon, 2006](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1186%2F1471-2105-7-91)). |
| **SOLT / TRL / 2x-Thru / AFR** | D | `unavailable` | **Under-implemented** | Essential VNA calibration helpers already exist in `preprocessing/calibration.py` and `scikit-rf` (`BSD-3-Clause`) but are not exposed as runnable plugins. Expose immediately with IEEE Std 370-2020 validation. |
| **Simple Hard Time Gating** | D | Implemented | **Mis-specified / Outdated** | Rectangular time gates cause Gibbs ringing and clip shallow targets. Dominated by **Entropy-Windowed Hybrid Artifact Removal (HAR)** ([Elahi et al., 2014](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1109%2FLAWP.2014.2298975)). |
| **Standalone Otsu Thresholding on Raw DAS** | Post | Implemented | **Mis-specified under clutter** | Global bimodal assumption breaks on heavy-tailed radar sidelobe maps. Run **2-D CA/OS-CFAR**, **Neyman-Pearson K/Weibull Thresholding**, or **Cyclic Richardson-Lucy / CLEAN** before thresholding. |

---

### 1.2 Automatic Regularization Parameter ($\lambda$) Selection Comparison (`numpy`/`scipy`)

For linear forward operator $A \in \mathbb{C}^{N \times P}$ with SVD $A = U\Sigma V^H$, projected data $c_i = u_i^H b$, and Tikhonov filter factors $f_i(\lambda) = \frac{\sigma_i^2}{\sigma_i^2 + \lambda^2}$:

| Method | Objective / Rule | Needs $\sigma_n^2$? | Strengths & Failure Modes | `numpy`/`scipy` Implementation |
|---|---|---|---|---|
| **L-curve** ([Hansen \& O'Leary, 1993](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1137%2F0914086)) | $\arg\max_\lambda \kappa(\log\|Ax_\lambda-b\|_2, \log\|x_\lambda\|_2)$ | No | Robust to correlated clutter; corner can flatten on very smooth profiles or slowly decaying $\sigma_i$. | Precompute `np.linalg.svd`; evaluate vectorized filter factors over log-spaced $\lambda$; maximize analytic curvature $\kappa(\lambda)$ via `scipy.optimize.minimize_scalar`. |
| **GCV** ([Golub et al., 1979](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1080%2F00401706.1979.10489751)) | $\arg\min_\lambda \frac{\sum_i ((1-f_i)c_i)^2 + \|(I-UU^H)b\|^2}{(N - \sum_i f_i)^2}$ | No | Asymptotically minimizes predictive MSE for white noise; can undersmooth under correlated errors. | Vectorized SVD trace formula minimized on $[\sigma_{\min}, \sigma_{\max}]$ via `minimize_scalar(..., method='bounded')`. |
| **Morozov Discrepancy** ([Vogel, 2002](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1137%2F1.9780898717570)) | Solve $\|Ax_\lambda - b\|_2 = \tau\sqrt{N}\sigma_n$ ($\tau \approx 1.05\text{--}1.2$) | **Yes** | Guaranteed convergence if $\sigma_n$ is accurate; over-smooths if $\sigma_n$ is overestimated. | Monotone root-finding on $\phi(\lambda) = \sum_i ((1-f_i)c_i)^2 - (\tau\delta)^2 = 0$ via `scipy.optimize.brentq`. |
| **UPRE** ([Vogel, 2002](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1137%2F1.9780898717570)) | $\arg\min_\lambda \left[\|Ax_\lambda - b\|_2^2 + 2\sigma_n^2 \sum_i f_i - N\sigma_n^2\right]$ | **Yes** | Directly minimizes expected predictive risk without GCV's flat-minimum tendency when $\sigma_n^2$ is known. | Vectorized SVD formula minimized via `scipy.optimize.minimize_scalar`. |

---

### 1.3 Part 1 Proposal Cards (Upgrades to Existing Algorithms)

```yaml
- action: improve
  improves: cf_das
  name: Phase / Sign / Circular / Vector Coherence Factor Weighting (PCF, SCF, CCF, VCF)
  proposed_algorithm_id: pci_coherence_weighting
  category: A
  question_answered: where
  input_lane: time_traces
  role: reconstruction
  kind: image
  output_kind: qualitative_map
  regularizer: multiplicative
  principle: "I_PCI(r) = W(r) * I_DAS(r), where W(r) in [0, 1] measures instantaneous phase concentration across channels"
  math_summary: |
    Given delayed analytic signals $z_m(r) = s_m(\tau_m(r)) + j\,\mathcal{H}\{s_m(\tau_m(r))\}$ with phases $\phi_m(r)=\arg(z_m(r))$ and signs $b_m(r)=\operatorname{sgn}(\operatorname{Re}\{z_m(r)\})$:
    $$\text{PCF}(r) = \max\!\left(0,\, 1 - \frac{\gamma}{\sigma_0}\,\operatorname{std}_m(\phi_m^{\text{aux}}(r))\right), \quad \sigma_0 = \frac{\pi}{\sqrt{3}}$$
    $$\text{SCF}(r) = \left|1 - \sqrt{1 - \left(\frac{1}{M}\sum_{m=1}^M b_m(r)\right)^2}\right|^p, \qquad \text{VCF}(r) = \left|\frac{1}{M}\sum_{m=1}^M \frac{z_m(r)}{|z_m(r)| + \epsilon}\right|^p$$
  params:
    - {name: mode, type: choice, default: vcf, min: null, max: null, unit: "", help: "Coherence factor variant: pcf, scf, ccf, or vcf"}
    - {name: exponent, type: float, default: 1.0, min: 0.25, max: 4.0, unit: "", help: "Sensitivity exponent p (or gamma for PCF)"}
    - {name: smooth_sigma, type: float, default: 0.0, min: 0.0, max: 3.0, unit: px, help: "Optional Gaussian smoothing for SCF binarization artifacts"}
  requirements: [requires_complex_phase, requires_geometry]
  min_channels: 4
  compute_cost: low
  complexity: "O(P * M)"
  expected_gain: "Grating- and side-lobe suppression using phase rather than amplitude diversity; proven in ultrasound and NDT phased-array imaging (Camacho et al., 2009, 2020; exact microwave dB gain UNVERIFIED from abstract snippets)."
  failure_modes: "Over-suppresses weak diffuse scatterers when channels are misaligned by velocity errors or phase-center offsets; SCF exhibits local binarization speckle without smoothing."
  validation_test: "Two point scatterers in homogeneous medium with uncorrelated Gaussian noise (SNR=10 dB): verify VCF/PCF strictly lowers sidelobe peak relative to DAS while preserving peak location within 0.5 px."
  psf_theory: "No closed-form linear PSF (nonlinear multiplicative weighting); main-lobe width narrows monotonically with exponent p."
  pipeline_position: "After time-domain clutter removal and DAS delay alignment; before CFAR or Otsu thresholding."
  key_references:
    - "Camacho, J., Parrilla, M., Fritsch, C., Phase Coherence Imaging, IEEE Trans. Ultrason., Ferroelectr., Freq. Control (TUFFC), 2009, DOI: 10.1109/TUFFC.2009.1128"
    - "Camacho, J. et al., Phase Coherence Imaging: Principles, applications and current developments, Proc. Meetings on Acoustics (POMA), 2020, DOI: 10.1121/2.0001201"
  reference_code: null
  priority: 5
  effort: S

- action: improve
  improves: dmas
  name: Double-Stage & Fast O(M) DMAS with Coherence Factor (DS-DMAS / DMAS-CF)
  proposed_algorithm_id: ds_dmas_cf
  category: A
  question_answered: where
  input_lane: time_traces
  role: reconstruction
  kind: image
  output_kind: qualitative_map
  regularizer: multiplicative
  principle: "Algebraic O(M) reformulation of DMAS pairwise products plus second-stage spatial correlation and CF weighting"
  math_summary: |
    Let $y_m = \operatorname{sgn}(x_m)\sqrt{|x_m|}$. The standard $O(M^2)$ DMAS sum equals:
    $$y_{\text{DMAS}} = \frac{1}{2}\left[\left(\sum_{m=1}^M y_m\right)^2 - \sum_{m=1}^M y_m^2\right]$$
    Double-Stage DMAS (DS-DMAS) groups first-stage products into $M-1$ coherent sub-sums $d_i$ and applies a second DMAS stage:
    $$y_{\text{DS-DMAS}} = \operatorname{BPF}_{2f_0}\!\left\{\sum_{i=1}^{M-2}\sum_{j=i+1}^{M-1} \operatorname{sgn}(d_i d_j)\sqrt{|d_i d_j|}\right\}$$
  params:
    - {name: stage_mode, type: choice, default: fast_dmas_cf, min: null, max: null, unit: "", help: "fast_dmas_cf | ds_dmas | f_dmas"}
    - {name: bpf_low_frac, type: float, default: 1.4, min: 0.5, max: 2.0, unit: "f0", help: "Lower bandpass cutoff as multiple of center freq f0"}
    - {name: bpf_high_frac, type: float, default: 2.6, min: 1.5, max: 4.0, unit: "f0", help: "Upper bandpass cutoff as multiple of center freq f0"}
    - {name: apply_cf, type: bool, default: true, min: null, max: null, unit: "", help: "Multiply output by O(M) pairwise coherence factor"}
  requirements: [requires_complex_phase, requires_geometry]
  min_channels: 4
  compute_cost: low
  complexity: "O(P * M) (down from O(P * M^2) for naive DMAS)"
  expected_gain: "DS-DMAS (Mozaffarzadeh et al., 2017/2018): 23% SNR, 22% FWHM, 43% CR improvement over DMAS in ultrasound (Ultrasound Med Biol 2018); ~15 dB lateral valley reduction, 10 dB lower sidelobes, >13% SNR and >30% FWHM improvement in linear-array photoacoustic imaging (128 el., 7 MHz, 50 dB noise). Fast O(M) DMAS reduces multiplies from M(M-1) to 2M per pixel."
  failure_modes: "Nonlinear product distorts relative target amplitudes (weak scatterer suppression next to strong reflector); requires BPF centered at 2*f0 to remove DC component."
  validation_test: "Point-scatterer array with 2 targets of equal and 10 dB unequal reflectivity: verify O(M) DMAS matches explicit O(M^2) DMAS to <1e-12 relative error and DS-DMAS lowers sidelobes >= 6 dB vs DMAS."
  psf_theory: "Effective lateral wavelength halved (centered at 2*f0); exact nonlinear PSF measured numerically."
  pipeline_position: "Replaces naive O(M^2) DMAS after clutter removal; feeds into CFAR/CLEAN/Otsu."
  key_references:
    - "Lim, H. B. et al., Confocal Microwave Imaging for Breast Cancer Detection: Delay-Multiply-and-Sum Image Reconstruction Algorithm, IEEE Trans. Biomed. Eng. (TBME), 2008, DOI: 10.1109/TBME.2008.919716"
    - "Matrone, G., Savoia, A. S., Caliano, G., Magenes, G., The Delay Multiply and Sum Beamforming Algorithm in Ultrasound B-Mode Medical Imaging, IEEE Trans. Med. Imaging (TMI), 34(4):940-949, 2015, DOI: 10.1109/TMI.2014.2371235"
    - "Mozaffarzadeh, M. et al., Double-Stage Delay Multiply and Sum Beamforming Algorithm Applied to Ultrasound Medical Imaging, Ultrasound Med. Biol., 44(3):677-686, 2018, DOI: 10.1016/j.ultrasmedbio.2017.10.020"
    - "Mozaffarzadeh, M. et al., Double-Stage Delay Multiply and Sum Beamforming Algorithm: Application to Linear-Array Photoacoustic Imaging, IEEE TBME, 2017, DOI: 10.1109/TBME.2017.2690959"
  reference_code: null
  priority: 5
  effort: S

- action: improve
  improves: robust_capon
  name: Eigenspace-Based MVDR / RCB with Automatic Diagonal Loading
  proposed_algorithm_id: eibmv_rcb_auto
  category: A
  question_answered: where
  input_lane: time_traces
  role: reconstruction
  kind: image
  output_kind: qualitative_map
  regularizer: diagonal_loading
  principle: "w = (R_dl^-1 a) / (a^H R_dl^-1 a) projected onto dominant signal subspace E_s of spatially smoothed covariance R"
  math_summary: |
    Estimate forward-backward spatially smoothed covariance $\hat{\mathbf{R}}$ at pixel $r$ (subarray length $L$). Apply automatic diagonal loading $\gamma$ via the Li–Stoica–Wang uncertainty-set constraint $\|\hat{\mathbf{a}} - \mathbf{a}_0\|^2 \le \epsilon$:
    $$\mathbf{R}_{\text{dl}} = \hat{\mathbf{R}} + \gamma \mathbf{I}, \qquad \mathbf{w}_{\text{MV}} = \frac{\mathbf{R}_{\text{dl}}^{-1}\mathbf{a}_0}{\mathbf{a}_0^H \mathbf{R}_{\text{dl}}^{-1}\mathbf{a}_0}, \qquad \mathbf{w}_{\text{EIBMV}} = \mathbf{E}_s \mathbf{E}_s^H \mathbf{w}_{\text{MV}}$$
    retaining eigenvectors in $\mathbf{E}_s$ with eigenvalues $\ge \alpha \lambda_{\max}$.
  params:
    - {name: subarray_frac, type: float, default: 0.5, min: 0.25, max: 0.75, unit: "", help: "Subarray size L as fraction of channel count M"}
    - {name: auto_loading_mode, type: choice, default: rcb_norm, min: null, max: null, unit: "", help: "rcb_norm (uncertainty sphere epsilon) | trace_frac"}
    - {name: sv_epsilon, type: float, default: 0.5, min: 0.0, max: 5.0, unit: "", help: "Steering-vector norm error bound epsilon for RCB"}
    - {name: eig_thresh_frac, type: float, default: 0.05, min: 0.001, max: 0.5, unit: "", help: "Eigenvalue cutoff alpha * lambda_max for signal subspace"}
  requirements: [requires_complex_phase, requires_geometry]
  min_channels: 8
  compute_cost: high
  complexity: "O(P * (M*L + L^3))"
  expected_gain: "Outperforms regularized MVDR under steering-vector mismatch caused by velocity or positioning errors (Li, Stoica & Wang, 2003; Asl & Mahloojifar, 2010; exact microwave dB gain UNVERIFIED from snippets)."
  failure_modes: "Target self-cancellation if sv_epsilon is too small or eig_thresh_frac drops a weak target eigenvalue into noise subspace; fails on coherent multipath without spatial smoothing."
  validation_test: "Two point scatterers separated by 0.8*Rayleigh limit with 5% velocity error: verify EIBMV-RCB resolves both peaks without target cancellation where standard MVDR drops >6 dB."
  psf_theory: null
  pipeline_position: "Upgrades MVDR and Robust Capon on time-aligned channels; feeds into post-processing."
  key_references:
    - "Li, J., Stoica, P., Wang, Z., On robust Capon beamforming and diagonal loading, IEEE Trans. Signal Process. (TSP), 51(7):1702-1715, 2003, DOI: 10.1109/TSP.2003.812831"
    - "Asl, B. M., Mahloojifar, A., Eigenspace-based minimum variance beamforming applied to medical ultrasound imaging, IEEE TUFFC, 57(11):2381-2390, 2010, DOI: 10.1109/TUFFC.2010.1706"
    - "Vorobyov, S., Gershman, A., Luo, Z.-Q., Robust adaptive beamforming using worst-case performance optimization, IEEE TSP, 51(2):313-324, 2003, DOI: 10.1109/TSP.2002.806865"
  reference_code: null
  priority: 4
  effort: M

- action: improve
  improves: tr_music
  name: Multi-Frequency TR-MUSIC & DORT Subspace Imaging
  proposed_algorithm_id: mf_tr_music_dort
  category: A
  question_answered: where
  input_lane: multistatic_K
  role: reconstruction
  kind: image
  output_kind: qualitative_map
  regularizer: subspace_rank
  principle: "P_MF-TR-MUSIC(r) = 1 / sum_f ||U_n(f)^H g(r, f)||^2; DORT selectively focuses via dominant singular vectors u_i(f)"
  math_summary: |
    At each selected frequency $f_k$, compute SVD of multistatic response matrix $\mathbf{K}(f_k) = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^H$. Partition signal subspace $\mathbf{U}_s(f_k)$ (rank $r_k$ via MDL/AIC) and noise subspace $\mathbf{U}_n(f_k)$:
    $$I_{\text{MF-TR-MUSIC}}(r) = \left(\frac{1}{F_s}\sum_{k=1}^{F_s} \frac{\|\mathbf{U}_n(f_k)^H \mathbf{g}(r, f_k)\|_2^2}{\|\mathbf{g}(r, f_k)\|_2^2}\right)^{-1}, \qquad I_{\text{DORT}, i}(r) = \sum_k |\sigma_i(f_k) \mathbf{u}_i^H(f_k)\mathbf{g}(r, f_k)|^2$$
  params:
    - {name: mode, type: choice, default: mf_tr_music, min: null, max: null, unit: "", help: "mf_tr_music | dort_selective | hybrid"}
    - {name: rank_rule, type: choice, default: mdl, min: null, max: null, unit: "", help: "Automatic signal subspace rank selection: mdl | aic | energy | fixed"}
    - {name: freq_stride, type: int, default: 4, min: 1, max: 50, unit: "", help: "Subsampling stride across measured frequency sweep"}
    - {name: n_scatterers, type: optional_int, default: null, min: 1, max: 16, unit: "", help: "Manual model order when rank_rule=fixed"}
  requirements: [requires_complex_phase, requires_multistatic, requires_geometry]
  min_channels: 8
  compute_cost: medium
  complexity: "O(F_s * M^3 + P * F_s * M^2)"
  expected_gain: "Eliminates single-frequency spurious sidelobes/ghosts and achieves sub-wavelength localization (targets down to ~0.4 lambda detectable per Mukherjee et al., 2016) vs single-frequency TR-MUSIC (Devaney, 2005)."
  failure_modes: "Degrades for extended/strongly mutually coupled targets violating point-scatterer rank assumption or under low SNR breaking subspace separation."
  validation_test: "3 point scatterers in 2-D multistatic geometry (M=16): verify multi-frequency TR-MUSIC with MDL rank selection detects all 3 targets with localization error < 0.2*lambda_c."
  psf_theory: null
  pipeline_position: "Consumes calibrated multistatic K(f) after background subtraction; outputs qualitative super-resolution map."
  key_references:
    - "Devaney, A. J., Time reversal imaging of obscured targets from multistatic data, IEEE TAP, 2005, DOI: 10.1109/TAP.2005.846723"
    - "Mukherjee, S. et al., Target Localization Using Microwave Time-Reversal Mirror in Reflection Mode, IEEE TAP, 2016, DOI: 10.1109/TAP.2016.2627011"
    - "Yavuz, M. E., Teixeira, F. L., Ultrawideband Microwave Sensing and Imaging Using Time-Reversal Techniques: A Review, Remote Sensing, 2009, DOI: 10.3390/rs1030466"
  reference_code: null
  priority: 4
  effort: M

- action: improve
  improves: rma
  name: Non-Uniform / Cylindrical & Irregular-Array RMA (NUFFT Stolt Migration)
  proposed_algorithm_id: nufft_rma
  category: A
  question_answered: where
  input_lane: freq_complex
  role: reconstruction
  kind: image
  output_kind: qualitative_map
  regularizer: none
  principle: "I(r) = IFFT_3D{ NUFFT_k->kz[ S(k_x, k_y, omega) * exp(j k_z z_0) ] } using exact spherical-wave dispersion"
  math_summary: |
    Transform spatial data $s(x, y, \omega)$ to wavenumber domain $S(k_x, k_y, \omega)$ via 2-D Type-1 NUFFT (irregular coordinates) or 2-D FFT (uniform). Map $k_z = \sqrt{4k(\omega)^2 - k_x^2 - k_y^2}$ onto uniform $k_z$ via Stolt interpolation or Type-3 NUFFT:
    $$I(x, y, z) = \mathcal{F}_{k_x, k_y, k_z}^{-1}\!\left\{\operatorname{Stolt}\!\left[S(k_x, k_y, \omega)\, e^{j k_z z_0}\right]\right\}$$
    For cylindrical arrays, replace $(k_x, k_y)$ with cylindrical harmonic FFT in $\theta$ and axial FFT in $z$ (Sheen et al., 2001).
  params:
    - {name: geometry_mode, type: choice, default: planar_irregular, min: null, max: null, unit: "", help: "planar_irregular | cylindrical | uniform_stolt"}
    - {name: nufft_tol, type: float, default: 1e-6, min: 1e-9, max: 1e-2, unit: "", help: "FINUFFT relative tolerance"}
    - {name: oversample, type: float, default: 2.0, min: 1.0, max: 4.0, unit: "", help: "Wavenumber grid oversampling factor"}
  requirements: [requires_complex_phase, requires_geometry]
  min_channels: 8
  compute_cost: low
  complexity: "O(P log P + M * F)"
  expected_gain: "Extends FFT-speed RMA to arbitrary/sparse/non-planar arrays; improved near-field RMA cuts runtime ~2x vs traditional RMA with PSNR >14 dB in experimental tests (Remote Sensing 2024, DOI: 10.3390/rs16173342)."
  failure_modes: "Requires spatial sampling fine enough to avoid wavenumber aliasing; degrades in strongly heterogeneous media."
  validation_test: "Irregularly jittered (0.2*lambda) planar/cylindrical point-scatterer dataset: verify peak localization <= 1 mm and SNR within 1 dB of exact BPA at <1/10 runtime."
  psf_theory: "Delta_range = c / (2 B); Delta_cross = lambda_c / (2 * sin(theta_max/2))."
  pipeline_position: "Directly follows calibrated freq_complex lane; fastest route to 2-D/3-D qualitative images."
  key_references:
    - "Sheen, D. M., McMakin, D. L., Hall, T. E., Three-dimensional millimeter-wave imaging for concealed weapon detection, IEEE TMTT, 49(9):1581-1592, 2001, DOI: 10.1109/22.942570"
    - "Zhuge, X., Yarovoy, A., A Sparse Aperture MIMO-SAR-Based UWB Imaging System for Concealed Weapon Detection, IEEE TGRS, 49:509-518, 2011, DOI: 10.1109/TGRS.2010.2053038"
    - "Design of a Near-Field Synthetic Aperture Radar Imaging System Based on Improved RMA, Remote Sensing, 2024, DOI: 10.3390/rs16173342"
  reference_code: "https://github.com/flatironinstitute/finufft (Apache-2.0)"
  priority: 5
  effort: M

- action: improve
  improves: born_tikhonov
  name: Automatic Regularization Parameter Selection Suite (L-curve, GCV, Morozov, UPRE)
  proposed_algorithm_id: tikhonov_auto_lambda_suite
  category: B
  question_answered: what made of
  input_lane: multistatic_K
  role: regularized_inverse
  kind: image
  output_kind: quantitative_contrast
  regularizer: tikhonov
  principle: "x_lambda = argmin_x { ||A x - b||_2^2 + lambda^2 ||L x||_2^2 } with data-driven lambda*"
  math_summary: |
    $$\text{SVD: } A = U\Sigma V^H,\quad f_i(\lambda) = \frac{\sigma_i^2}{\sigma_i^2 + \lambda^2},\quad c_i = u_i^H b$$
    $$\text{L-curve: } \lambda^* = \arg\max_\lambda \kappa\bigl(\log\|Ax_\lambda-b\|_2,\; \log\|x_\lambda\|_2\bigr), \qquad \text{GCV: } \lambda^* = \arg\min_\lambda \frac{\sum_i ((1-f_i)c_i)^2}{\bigl(N - \sum_i f_i\bigr)^2}$$
    $$\text{Morozov: } \|Ax_{\lambda^*} - b\|_2 = \tau\sqrt{N}\sigma_n, \qquad \text{UPRE: } \lambda^* = \arg\min_\lambda \left[\|Ax_\lambda - b\|_2^2 + 2\sigma_n^2\sum_i f_i - N\sigma_n^2\right]$$
  params:
    - {name: lambda_method, type: choice, default: gcv, min: null, max: null, unit: "", help: "Selection rule: l_curve, gcv, morozov, upre"}
    - {name: noise_std, type: optional_float, default: null, min: 0.0, max: 1.0, unit: "", help: "Known additive noise std (required for morozov/upre)"}
    - {name: morozov_tau, type: float, default: 1.1, min: 1.0, max: 2.0, unit: "", help: "Safety factor tau for Morozov discrepancy principle"}
    - {name: reg_order, type: int, default: 0, min: 0, max: 2, unit: "", help: "Derivative order of L (0=identity, 1=gradient, 2=Laplacian)"}
    - {name: n_grid, type: int, default: 60, min: 16, max: 200, unit: "", help: "Log-spaced lambda candidates for bracketing"}
  requirements: [requires_complex_phase, requires_geometry, requires_multistatic, requires_forward_model]
  min_channels: 4
  compute_cost: low
  complexity: "O(min(N P^2, N^2 P) + n_grid * min(N, P)), where N = M*F"
  expected_gain: "Eliminates manual lambda tuning; L-curve outperforms GCV under correlated errors (Hansen & O'Leary 1993). Exact MWI NRMSE delta: UNVERIFIED."
  failure_modes: "GCV under-smooths under correlated clutter; Morozov over-smooths if noise_std is overestimated; L-curve loses distinct corner on very smooth profiles."
  validation_test: "2-D Born forward synthetic dataset with 2 weak-contrast cylinders (eps_r diff <= 0.5) at SNR 10/20/30 dB; verify recovered lambda* tracks oracle NRMSE-optimal lambda within 0.5 decades."
  psf_theory: "Resolution kernel R_lambda = V diag(f_i(lambda*)) V^H"
  pipeline_position: "After background subtraction and Born operator assembly; baseline before nonlinear CSI/DBIM."
  key_references:
    - "Hansen & O'Leary, The Use of the L-Curve in the Regularization of Discrete Ill-Posed Problems, SIAM J. Sci. Comput., 1993, DOI: 10.1137/0914086"
    - "Golub, Heath & Wahba, Generalized Cross-Validation as a Method for Choosing a Good Ridge Parameter, Technometrics, 1979, DOI: 10.1080/00401706.1979.10489751"
    - "Vogel, Computational Methods for Inverse Problems, SIAM, 2002, DOI: 10.1137/1.9780898717570"
    - "Chung & Gazzola, Computational methods for large-scale inverse problems: A survey on hybrid projection methods, SIAM Rev. 66:205-284, 2024, DOI: 10.1137/21M1441420"
  reference_code: null
  priority: 5
  effort: S

- action: improve
  improves: csi
  name: Multi-Frequency & Frequency-Hopping Multiplicatively Regularized CSI (MF-MR-CSI)
  proposed_algorithm_id: mf_mr_csi
  category: B
  question_answered: what made of
  input_lane: multistatic_K
  role: nonlinear_inverse
  kind: image
  output_kind: quantitative_contrast
  regularizer: multiplicative
  principle: "F_n(w, chi) = [F_S(w) + F_D(w, chi)] * F_MR(chi)"
  math_summary: |
    $$F_S(w) = \sum_{f=1}^{F} \eta_{S,f} \sum_{t} \|E_{s,t,f} - G_{S,f} w_{t,f}\|_2^2,\qquad
    F_D(w,\chi) = \sum_{f=1}^{F} \eta_{D,f} \sum_{t} \|\chi_f E_{i,t,f} - w_{t,f} + \chi_f G_{D,f} w_{t,f}\|_2^2$$
    $$F_{MR}(\chi) = \frac{1}{V_D} \int_D \frac{|\nabla \chi(\mathbf{r})|^2 + \delta_n^2}{|\nabla \chi_{n-1}(\mathbf{r})|^2 + \delta_n^2}\, d\mathbf{r}$$
  params:
    - {name: mode, type: choice, default: frequency_hopping, min: null, max: null, unit: "", help: "simultaneous | frequency_hopping"}
    - {name: n_iter_per_freq, type: int, default: 64, min: 10, max: 500, unit: "", help: "CG iterations per frequency stage"}
    - {name: use_multiplicative_reg, type: bool, default: true, min: null, max: null, unit: "", help: "Enable adaptive weighted L2-TV multiplicative regularizer"}
    - {name: positivity_constraint, type: bool, default: true, min: null, max: null, unit: "", help: "Enforce Re(eps_r)>=1 and sigma>=0"}
    - {name: dispersion_model, type: choice, default: conductivity_scaling, min: null, max: null, unit: "", help: "none | conductivity_scaling | debye"}
  requirements: [requires_complex_phase, requires_geometry, requires_multistatic, requires_background_reference, requires_forward_model]
  min_channels: 8
  compute_cost: high
  complexity: "O(I * F * M * P log P) using 2-D FFT convolution for G_D"
  expected_gain: "Eliminates manual regularization tuning; mitigates local minima/cycle skipping at high frequencies vs single-frequency CSI; blind inversion validated on 2nd Institut Fresnel experimental TM/TE datasets (Abubakar et al. 2005; exact % NRMSE delta UNVERIFIED)."
  failure_modes: "Severe model mismatch (3-D antenna effects approximated as 2-D line sources without incident-field calibration); wrong background permittivity."
  validation_test: "2-D MoM TM Fresnel-like twin-dielectric cylinder phantom (eps_r=3.0 and 6.0) across 1-4 GHz with 5% Gaussian noise; assert NRMSE < 0.25 and positivity preserved."
  psf_theory: null
  pipeline_position: "After incident-field calibration / background subtraction; output feeds postprocessing mask or Laplace UQ."
  key_references:
    - "van den Berg & Kleinman, A contrast source inversion method, Inverse Problems 13(6):1607-1620, 1997, DOI: 10.1088/0266-5611/13/6/013"
    - "van den Berg & Abubakar, Contrast source inversion method: State of art, PIER 34:189-218, 2001, DOI: 10.2528/PIER01061103"
    - "Abubakar et al., Application of the multiplicative regularized contrast source inversion method on TM- and TE-polarized experimental Fresnel data, Inverse Problems 21(6):S5, 2005, DOI: 10.1088/0266-5611/21/6/S02"
    - "Abubakar, Habashy & van den Berg, Nonlinear inversion of multi-frequency microwave Fresnel data using the multiplicative regularized contrast source inversion, PIER 62:193-201, 2006, DOI: 10.2528/PIER06042205"
  reference_code: "https://github.com/TUDsun/Alt-CC-INR (licence UNVERIFIED)"
  priority: 5
  effort: M

- action: both
  improves: hybrid_bim_cnn
  name: Dominant Current Scheme & Backpropagation U-Net (DCS-UNet / BPS-UNet)
  proposed_algorithm_id: dcs_bps_unet_inversion
  category: B
  question_answered: what made of
  input_lane: multistatic_K
  role: nonlinear_inverse
  kind: image
  output_kind: quantitative_contrast
  regularizer: learned_prior
  principle: "chi_hat = U_theta(chi_DCS or chi_BPS)"
  math_summary: |
    Compute physics-informed initial guess before 2-D U-Net refinement:
    $$\mathbf{J}^{\text{bp}}_l = \gamma_l \mathbf{G}_S^H \mathbf{E}^s_l, \qquad \chi_{\text{DCS}} = \frac{\sum_l (\mathbf{E}_l^i + \mathbf{G}_D \mathbf{J}_l^d)^* \mathbf{J}_l^d}{\sum_l |\mathbf{E}_l^i + \mathbf{G}_D \mathbf{J}_l^d|^2}$$
    where $\mathbf{J}_l^d$ combines the first $L$ SVD modes of $\mathbf{G}_S$ with low-frequency $\mathbf{G}_D$ correction. Feed $[\text{Re}\,\chi_{\text{init}}, \text{Im}\,\chi_{\text{init}}]$ into $\mathcal{U}_\theta$ trained with MSE + optional MoM physics loss.
  params:
    - {name: scheme, type: choice, default: dcs, min: null, max: null, unit: "", help: "Physics initializer: dcs | bps"}
    - {name: svd_modes, type: int, default: 15, min: 3, max: 64, unit: modes, help: "Number of dominant SVD modes L for DCS"}
    - {name: base_channels, type: int, default: 32, min: 16, max: 64, unit: channels, help: "U-Net encoder base width"}
    - {name: use_physics_loss, type: bool, default: true, min: null, max: null, unit: "", help: "Add MoM current/field consistency penalty"}
  requirements: [requires_complex_phase, requires_multistatic, requires_forward_model, requires_training_data, requires_torch]
  min_channels: 8
  compute_cost: medium
  complexity: "O(M^2 F + P^2) for DCS init + O(P * C^2) U-Net forward (<1 s inference)"
  expected_gain: "DCS-UNet outperforms BPS-UNet and direct inversion in reconstruction accuracy and executes 2-D ISPs in <1 s (Wei & Chen 2019, IEEE TGRS; exact numerical RE/SSIM delta UNVERIFIED)."
  failure_modes: "Degrades on strongly out-of-distribution contrast (>2x training eps_r) or severe antenna model mismatch."
  validation_test: "Training data recipe: 1,000-5,000 2-D MoM TM phantoms (64x64 grid, 16-32 antennas, eps_r in [1.5, 4.0] or breast Cole-Cole profiles, 5-20% AWGN). Validate NRMSE and SSIM against ground truth."
  psf_theory: null
  pipeline_position: "Directly on calibrated K(f) -> quantitative permittivity/conductivity map."
  key_references:
    - "Wei, Z., Chen, X., Deep-Learning Schemes for Full-Wave Nonlinear Inverse Scattering Problems, IEEE Trans. Geosci. Remote Sens., 57(4):1849-1860, 2019, DOI: 10.1109/TGRS.2018.2869221"
  reference_code: null
  priority: 5
  effort: M

- action: both
  improves: ann_direct_inversion
  name: DeepNIS Complex-Valued Cascaded Residual CNN
  proposed_algorithm_id: deepnis_complex_cnn
  category: B
  question_answered: what made of
  input_lane: multistatic_K
  role: nonlinear_inverse
  kind: image
  output_kind: quantitative_contrast
  regularizer: learned_prior
  principle: "chi^(k) = chi^(k-1) + f_{theta_k}(chi^(k-1)), chi^(0) = BP(E^s)"
  math_summary: |
    Start from complex-valued backpropagation estimate $\chi^{(0)} = \text{BP}(E^s)$ as 2-channel $(\text{Re}, \text{Im})$ tensor, refined by $K=3$ cascaded residual CNN modules with deep supervision:
    $$\chi^{(k)} = \chi^{(k-1)} + \mathcal{R}_{\theta_k}(\chi^{(k-1)}), \quad k = 1, \dots, K$$
  params:
    - {name: n_modules, type: int, default: 3, min: 1, max: 5, unit: modules, help: "Number of cascaded CNN refinement modules"}
    - {name: hidden_channels, type: int, default: 32, min: 16, max: 64, unit: channels, help: "Residual block channel width"}
    - {name: learning_rate, type: float, default: 1e-3, min: 1e-5, max: 1e-2, unit: "", help: "Adam learning rate"}
  requirements: [requires_complex_phase, requires_multistatic, requires_forward_model, requires_training_data, requires_torch]
  min_channels: 8
  compute_cost: medium
  complexity: "O(K * P * C^2 * k^2) inference after BP init"
  expected_gain: "Achieves super-resolution nonlinear reconstruction faster than iterative CSI (Li et al. 2019, IEEE TAP; tested on 2,000 digit-like samples at eps_r=3 and human body phantoms; exact SSIM/MSE numbers UNVERIFIED)."
  failure_modes: "Sensitive to background/geometry shift relative to training set; requires retraining if antenna radius or frequency changes."
  validation_test: "Training data recipe: 1,000-2,000 2-D MoM TM phantoms (64x64 grid, 16-32 antennas, eps_r=1.5-3.5, AWGN). Evaluate SSIM and NRMSE across K=1,2,3 modules vs BP and CSI."
  psf_theory: null
  pipeline_position: "Replaces ann_direct_inversion (MLP) placeholder on multistatic_K."
  key_references:
    - "Li, L., Wang, L. G., Teixeira, F. L., Liu, C., Nehorai, A., Cui, T. J., DeepNIS: Deep Neural Network for Nonlinear Electromagnetic Inverse Scattering, IEEE Trans. Antennas Propag., 67(3):1819-1825, 2019, DOI: 10.1109/TAP.2018.2885437"
  reference_code: null
  priority: 4
  effort: M

- action: improve
  improves: cnn
  name: Complex-Valued Phase-Aware CNN (CV-CNN)
  proposed_algorithm_id: complex_valued_cnn_classifier
  category: C
  question_answered: what class
  input_lane: image
  role: learned
  kind: analysis
  output_kind: features
  regularizer: learned_prior
  principle: "W * h = (A*x - B*y) + j(B*x + A*y) with complex batch norm and CReLU"
  math_summary: |
    For complex feature map $h = x + jy$ and complex kernel $W = A + jB$:
    $$W * h = (A * x - B * y) + j(B * x + A * y), \qquad \mathbb{C}\text{ReLU}(z) = \text{ReLU}(\text{Re}\,z) + j\,\text{ReLU}(\text{Im}\,z)$$
    Complex batch normalization whitens $(\text{Re}\,z, \text{Im}\,z)$ using the $2\times 2$ covariance matrix $V$: $\tilde{z} = V^{-1/2}(z - \mathbb{E}[z])$.
  params:
    - {name: base_channels, type: int, default: 16, min: 8, max: 64, unit: channels, help: "Base complex filter width (kept compact for small datasets)"}
    - {name: n_blocks, type: int, default: 3, min: 2, max: 5, unit: blocks, help: "Number of complex conv-BN-CReLU-pool blocks"}
    - {name: dropout, type: float, default: 0.25, min: 0.0, max: 0.6, unit: prob, help: "Dropout rate for small-data regularization"}
    - {name: epochs, type: int, default: 40, min: 5, max: 200, unit: epochs, help: "Training epochs"}
  requirements: [requires_complex_phase, requires_training_data, requires_torch]
  min_channels: 2
  compute_cost: medium
  complexity: "O(P * sum_l C_{l-1} C_l k^2) per image (4x real MACs per complex width)"
  expected_gain: "Preserves coherent EM phase coupling compared to real-valued CNNs (Trabelsi et al. 2018 ICLR; exact MWI classification accuracy delta UNVERIFIED)."
  failure_modes: "Degrades to RV-CNN if input is magnitude-only (envelope DAS/DMAS); unstable gradients if complex BN covariance is singular (add eps*I)."
  validation_test: "Training data recipe: 200-500 2-D MoM TM synthetic phantoms (64x64, 8-16 antennas, 1-6 GHz, randomized tumor radius 3-10 mm, +-15% Cole-Cole permittivity, SNR 10-30 dB), grouped by phantom. Assert group-CV AUC > 0.90."
  psf_theory: null
  pipeline_position: "After complex BPA/CSI/Born reconstruction; replaces real-valued CNN placeholder."
  key_references:
    - "Trabelsi, C. et al., Deep Complex Networks, ICLR 2018 / arXiv:1705.09792, DOI: 10.48550/arXiv.1705.09792"
    - "MDPI Electronics 14(10):1959, 2025 (URL: https://www.mdpi.com/2079-9292/14/10/1959; exact DOI UNVERIFIED)"
  reference_code: null
  priority: 4
  effort: M

- action: improve
  improves: ml_lab_classical_classifiers
  name: Nested Group-CV Hyperparameter Tuning & Unbiased Evaluator
  proposed_algorithm_id: nested_group_cv_classifier_pipeline
  category: C
  question_answered: what class
  input_lane: features
  role: feature_extraction
  kind: analysis
  output_kind: features
  regularizer: none
  principle: "E_true = (1/K_out) sum_k L(f_{theta*(D_tr^k)}(D_te^k)) strictly partitioned by phantom/subject group"
  math_summary: |
    Partition samples by group ID $g_i$ into $K_{\text{out}}$ outer folds. Inside each outer training split $D_{\text{tr}}^{(k)}$, tune $\theta$ via inner $K_{\text{in}}$-fold `GroupKFold`:
    $$\theta^*_k = \arg\min_{\theta \in \Theta} \frac{1}{K_{\text{in}}} \sum_{j=1}^{K_{\text{in}}} \mathcal{L}(f_\theta, D_{\text{val}}^{(k,j)})$$
    Refit scaler/PCA + estimator strictly inside $D_{\text{tr}}^{(k)}$ and evaluate on $D_{\text{te}}^{(k)}$.
  params:
    - {name: outer_splits, type: int, default: 5, min: 3, max: 10, unit: folds, help: "Outer GroupKFold splits"}
    - {name: inner_splits, type: int, default: 3, min: 2, max: 5, unit: folds, help: "Inner GroupKFold splits"}
    - {name: estimator, type: choice, default: svm_rbf, min: null, max: null, unit: "", help: "svm_linear | svm_rbf | random_forest | xgboost | logreg"}
    - {name: scoring, type: choice, default: roc_auc, min: null, max: null, unit: "", help: "roc_auc | f1_macro | balanced_accuracy"}
  requirements: []
  min_channels: 1
  compute_cost: low
  complexity: "O(K_out * K_in * |Theta| * C_fit(N, d))"
  expected_gain: "Eliminates optimistic CV bias from hyperparameter selection on small grouped datasets (Varma & Simon 2006, BMC Bioinformatics)."
  failure_modes: "Fails if fewer than outer_splits unique groups exist (switch to LeaveOneGroupOut when N_groups < 10)."
  validation_test: "Run on pure Gaussian noise X with random binary labels across 10 phantom groups: assert outer nested-CV ROC-AUC is centered near 0.50 (no leakage)."
  psf_theory: null
  pipeline_position: "Terminal evaluation node after PCA, wavelet scattering, or Riemannian tangent-space feature extraction."
  key_references:
    - "Varma, S., Simon, R., Bias in error estimation when using cross-validation for model selection, BMC Bioinformatics, 7:91, 2006, DOI: 10.1186/1471-2105-7-91"
  reference_code: "https://github.com/scikit-learn/scikit-learn (BSD-3-Clause)"
  priority: 5
  effort: S

- action: improve
  improves: solt_trl_2xthru_afr
  name: Runnable SOLT / TRL / 2x-Thru (IEEE P370) / AFR De-Embedding Plugin Suite
  proposed_algorithm_id: vna_calibration_suite_skrf
  category: D
  question_answered: setup_ok
  input_lane: freq_complex
  role: calibration
  kind: transform
  output_kind: processed_signal
  regularizer: none
  principle: "Wraps scikit-rf OnePort/TwoPort SOLT, TRL, and IEEE Std 370-2020 SE/MM 2x-Thru de-embedding into runnable plugins"
  math_summary: |
    For 2-port error-box model $\mathbf{T}_{\text{meas}} = \mathbf{T}_A \mathbf{T}_{\text{DUT}} \mathbf{T}_B$:
    - **SOLT/TRL**: Solve 8-term/12-term error network from Touchstone standards via `skrf.calibration`.
    - **IEEE P370 2x-Thru (NZC/ZC)**: Bisect 2x-Thru in time domain to extract fixture error boxes $\mathbf{S}_{F1}, \mathbf{S}_{F2}$, then de-embed:
    $$\mathbf{T}_{\text{DUT}} = \mathbf{T}_{F1}^{-1} \mathbf{T}_{\text{FIX-DUT-FIX}} \mathbf{T}_{F2}^{-1}$$
    Enforces IEEE Std 370 self-de-embedding check ($|S_{21}| < \pm 0.1$ dB, $|\angle S_{21}| < \pm 1^\circ$).
  params:
    - {name: method, type: choice, default: ieee_p370_2xthru_nzc, min: null, max: null, unit: "", help: "solt | trl | ieee_p370_2xthru_nzc | ieee_p370_2xthru_zc | afr"}
    - {name: standards_path, type: str, default: "", min: null, max: null, unit: "", help: "Path to folder of Touchstone (.s1p/.s2p) standards"}
    - {name: zc_correction, type: bool, default: false, min: null, max: null, unit: "", help: "Enable impedance-correction (ZC) mode for mismatched fixtures"}
  requirements: [requires_complex_phase, requires_calibration_standards]
  min_channels: 1
  compute_cost: trivial
  complexity: "O(M * F log F)"
  expected_gain: "Promotes 4 unavailable placeholder plugins into runnable standards-compliant VNA calibration using scikit-rf (< +-0.1 dB magnitude, < +-1 deg phase residual)."
  failure_modes: "TRL breaks near half-wavelength electrical lengths; 2x-Thru degrades under fixture asymmetry >5% without ZC mode."
  validation_test: "Synthetic cascaded 2-port fixture + known Beatty/resistor DUT in scikit-rf: verify de-embedded DUT matches truth to <0.05 dB / <0.5 deg across 0.5-12 GHz."
  psf_theory: null
  pipeline_position: "First node on raw VNA Touchstone data after S-parameter physicality audit."
  key_references:
    - "IEEE Std 370-2020, IEEE Standard for Electrical Characterization of Printed Circuit Board and Related Interconnects at Frequencies up to 50 GHz, Jan 2021 (exact DOI suffix UNVERIFIED)"
  reference_code: "https://github.com/scikit-rf/scikit-rf (BSD-3-Clause)"
  priority: 5
  effort: M

- action: improve
  improves: background_subtraction
  name: Skin / Early-Time Artifact Removal Suite (Rotation Subtraction, Wiener/RLS, Entropy-Windowed HAR)
  proposed_algorithm_id: skin_artifact_removal_har
  category: D
  question_answered: setup_ok
  input_lane: time_traces
  role: preprocessing
  kind: transform
  output_kind: processed_signal
  regularizer: wiener
  principle: "x_clean,m(t) = x_m(t) - w_m^T X_{-m}(t) restricted to an entropy-derived early-time artifact window"
  math_summary: |
    1. **Hybrid Artifact Removal (HAR)** (Elahi et al., 2014): Compute normalized Shannon entropy $H(t)$ across channels to isolate the early-time artifact window $W_{\text{art}} = [0, t_{\min}]$, then estimate each channel's artifact via an adaptive Wiener filter over the remaining $M-1$ channels:
    $$\mathbf{q}_m = \arg\min_{\mathbf{q}} \sum_{n \in W_{\text{art}}} \left(x_m[n] - \mathbf{q}^T \mathbf{b}_m[n]\right)^2, \qquad \tilde{x}_m[n] = x_m[n] - \mathbf{q}_m^T \mathbf{b}_m[n]$$
    2. **Rotation Subtraction (RS)** (Klemm et al., 2009): $x_{\text{RS}, m} = x_m^{(\theta_1)} - x_m^{(\theta_2)}$.
  params:
    - {name: method, type: choice, default: har_wiener, min: null, max: null, unit: "", help: "har_wiener | rotation_subtraction | wiener_only | pca_ica"}
    - {name: filter_order, type: int, default: 5, min: 1, max: 21, unit: taps, help: "Wiener FIR tap length per neighbor channel"}
    - {name: entropy_smooth, type: int, default: 7, min: 3, max: 31, unit: samples, help: "Smoothing window for entropy curve minima detection"}
    - {name: reg_delta, type: float, default: 1e-4, min: 1e-8, max: 1e-1, unit: "", help: "Tikhonov damping for Wiener normal equations"}
  requirements: [requires_geometry]
  min_channels: 4
  compute_cost: low
  complexity: "O(M^2 * N_t * filter_order)"
  expected_gain: "HAR improves PPRR by 20 dB and TAR by 59 dB compared to entropy-window-only algorithm in FDTD breast models (Elahi et al., 2014, IEEE AWPL 13:149-152)."
  failure_modes: "Very shallow tumors overlapping early skin reflection can be partially attenuated; rotation subtraction requires symmetric array rotation."
  validation_test: "2-D layered synthetic breast trace with strong skin echo (+30 dB above tumor): verify HAR suppresses skin peak >= 20 dB while attenuating tumor echo < 3 dB."
  psf_theory: null
  pipeline_position: "Directly after IFFT/ICZT time-domain conversion, before DAS/DMAS/MIST beamforming."
  key_references:
    - "Elahi, M. A., Shahzad, A., Glavin, M., Jones, E., O'Halloran, M., Hybrid Artifact Removal for Confocal Microwave Breast Imaging, IEEE AWPL, 13:149-152, 2014, DOI: 10.1109/LAWP.2014.2298975"
    - "Bond, E. J. et al., Microwave imaging via space-time beamforming for early detection of breast cancer, IEEE TAP, 51(8):1690-1705, 2003, DOI: 10.1109/TAP.2003.815446"
    - "Klemm, M. et al., Radar-Based Breast Cancer Detection Using a Hemispherical Antenna Array—Experimental Results, IEEE TAP, 57(6):1692-1704, 2009, DOI: 10.1109/TAP.2009.2019856"
  reference_code: null
  priority: 5
  effort: S

- action: improve
  improves: clean
  name: Cyclic Richardson-Lucy & Sparsity-Promoted CLEAN Deconvolution
  proposed_algorithm_id: richardson_lucy_clean
  category: A
  question_answered: where
  input_lane: image
  role: postprocessing
  kind: postprocess
  output_kind: qualitative_map
  regularizer: early_stopping
  principle: "x^(k+1) = x^(k) * [ H^T ( y / (H x^(k) + eps) ) ] using theoretical or measured PSF kernel H"
  math_summary: |
    Given nonnegative qualitative image $y(r)$ and PSF $h$:
    $$x^{(k+1)}(r) = x^{(k)}(r) \cdot \left[\frac{y(r)}{(h * x^{(k)})(r) + \epsilon} * h(-r)\right]$$
    Cyclic RL / Sparsity-CLEAN iteratively extracts dominant point-like scatterers while suppressing sidelobes without negative ringing.
  params:
    - {name: method, type: choice, default: richardson_lucy, min: null, max: null, unit: "", help: "richardson_lucy | cyclic_rl | clean_sparse"}
    - {name: n_iter, type: int, default: 20, min: 1, max: 200, unit: "", help: "Iteration count (early-stopping regularization)"}
    - {name: damping, type: float, default: 0.1, min: 0.01, max: 1.0, unit: "", help: "Loop gain / relaxation factor"}
    - {name: psf_fwhm_mm, type: optional_float, default: null, min: 0.5, max: 50.0, unit: mm, help: "Override PSF kernel FWHM if not supplied by psf_theory"}
  requirements: [requires_nonnegative_data]
  min_channels: 1
  compute_cost: low
  complexity: "O(I * P log P)"
  expected_gain: "Strong sidelobe suppression and resolution recovery without negative ringing (Tsao & Steinberg, 1988; Brinkmann et al., EuRAD 2024; exact dB gain UNVERIFIED from snippets)."
  failure_modes: "Over-iteration amplifies high-frequency noise into granular spikes; degrades if PSF is strongly space-variant."
  validation_test: "Convolve 3 synthetic point scatterers with known Gaussian/sinc PSF + 20 dB SNR noise: verify FWHM shrinks >= 30% and peak positions remain within 0.5 px."
  psf_theory: null
  pipeline_position: "Post-processing after DAS, DMAS, BPA, or RMA; before CFAR or Otsu thresholding."
  key_references:
    - "Tsao, J., Steinberg, B. D., Reduction of Side Lobe and Speckle Artifacts in Microwave Imaging: The CLEAN Technique, IEEE TAP, 36(4):543-556, 1988, DOI: 10.1109/8.1144"
    - "Brinkmann, M. et al., Sidelobe Suppression in Multistatic Radar Imaging Using Cyclic Richardson-Lucy Deconvolutions, 21st European Radar Conf. (EuRAD), 2024, DOI: 10.23919/eurad61604.2024.10734892"
    - "A Space-Variant Deblur Method for Focal-Plane Microwave Imaging, Applied Sciences, 8(11):2166, 2018, DOI: 10.3390/app8112166"
  reference_code: null
  priority: 4
  effort: S
```

---

## Part 2: Add What's Missing — New Algorithms & Categories

### 2.1 Radar, 3-D Volumetric & Refracted-Ray Imaging (Category A)

```yaml
- action: new
  improves: null
  name: Microwave Imaging via Space-Time (MIST) Beamforming
  proposed_algorithm_id: mist_beamformer
  category: A
  question_answered: where
  input_lane: freq_complex
  role: reconstruction
  kind: image
  output_kind: qualitative_map
  regularizer: diagonal_loading
  principle: "E(r) = sum_n |w_n(r)^H d_n(r)|^2 with per-channel FIR filter weights designed for unit gain at r and attenuation elsewhere"
  math_summary: |
    Solve constrained least-squares FIR design for length-$L$ weights $\mathbf{w}_m$ compensating background dispersion and radial spreading:
    $$\min_{\mathbf{w}} \mathbf{w}^H \mathbf{R}_0 \mathbf{w} \quad \text{s.t.} \quad \mathbf{w}^H \mathbf{a}(\omega_k, r) = e^{-j\omega_k \tau_0} \;\forall \omega_k \in \Omega$$
    $$I_{\text{MIST}}(r) = \sum_{n=n_0}^{n_0+N_w} \left|\sum_{m=1}^M \mathbf{w}_m^T(r)\, \mathbf{x}_m[n - n_m(r)]\right|^2$$
  params:
    - {name: fir_length, type: int, default: 11, min: 3, max: 31, unit: taps, help: "Length L of per-channel space-time FIR filter"}
    - {name: reg_lambda, type: float, default: 1e-3, min: 1e-8, max: 1.0, unit: "", help: "Diagonal loading for FIR weight solve"}
    - {name: window_len_ns, type: float, default: 0.5, min: 0.1, max: 5.0, unit: ns, help: "Time-window integration length around focal delay"}
  requirements: [requires_complex_phase, requires_geometry]
  min_channels: 4
  compute_cost: high
  complexity: "O(P * (M*L)^2 + P * M * L * F) (precomputable per grid/medium)"
  expected_gain: "Attenuates scattered signals from locations >1 cm from focal point by >20 dB in 2-D FDTD numerical breast phantoms (1-11 GHz, monostatic array; Bond et al., 2003)."
  failure_modes: "Sensitive to gross background dispersion mismatch between analytical design model and actual tissue; high CPU if weights are not cached."
  validation_test: "2-D Cole-Cole dispersive tissue phantom with 5 mm tumor: verify off-target sidelobe attenuation >= 15 dB vs DAS and localization error <= 2 mm."
  psf_theory: null
  pipeline_position: "After HAR/Wiener skin-artifact removal; dispersion-robust alternative to DAS/DMAS."
  key_references:
    - "Bond, E. J., Li, X., Hagness, S. C., Van Veen, B. D., Microwave imaging via space-time beamforming for early detection of breast cancer, IEEE TAP, 51(8):1690-1705, 2003, DOI: 10.1109/TAP.2003.815446"
  reference_code: null
  priority: 4
  effort: M

- action: new
  improves: null
  name: 3-D Volumetric DAS / DMAS & Fast 3-D BPA (with Volumetric PSF)
  proposed_algorithm_id: volumetric_3d_beamformer
  category: A
  question_answered: where
  input_lane: time_traces
  role: reconstruction
  kind: image
  output_kind: qualitative_map
  regularizer: none
  principle: "I(x,y,z) = |sum_m w_m(r) s_m((||r_tx,m - r|| + ||r - r_rx,m||)/v)|^2 over a 3-D voxel grid"
  math_summary: |
    Extend `ImagingDomain` to 3-D voxels $\mathbf{r}=(x,y,z) \in \mathbb{R}^{N_x \times N_y \times N_z}$ with chunked vectorized delay interpolation:
    $$I_{\text{3D-DAS}}(\mathbf{r}) = \left|\sum_{m=1}^{M} a_m(\mathbf{r})\, s_m\!\left(\frac{\|\mathbf{r}_{tx,m}-\mathbf{r}\|_2 + \|\mathbf{r}-\mathbf{r}_{rx,m}\|_2}{v_b}\right)\right|^2$$
    Supports optional `dmas_fast` ($O(M)$ identity) and `das_cf`. Includes closed-form volumetric PSF calculator `psf_theory`.
  params:
    - {name: combiner, type: choice, default: das_cf, min: null, max: null, unit: "", help: "das | das_cf | dmas_fast | bpa_freq"}
    - {name: voxel_size_mm, type: float, default: 2.5, min: 0.5, max: 20.0, unit: mm, help: "Isotropic 3-D voxel spacing"}
    - {name: z_chunk, type: int, default: 8, min: 1, max: 64, unit: slices, help: "Number of z-slices processed per memory chunk"}
    - {name: loss_comp_alpha, type: float, default: 0.0, min: 0.0, max: 50.0, unit: "Np/m", help: "Exponential tissue attenuation compensation"}
  requirements: [requires_complex_phase, requires_geometry]
  min_channels: 8
  compute_cost: high
  complexity: "O(N_x * N_y * N_z * M)"
  expected_gain: "Eliminates 2-D slice cross-talk and out-of-plane ghosting; Klemm et al. (2009) detected 4 mm and 6 mm spherical tumors in 3-D curved breast phantoms using a 16-antenna hemispherical array (120 multistatic paths)."
  failure_modes: "Memory exhaustion on fine grids without chunking; severe depth elongation for limited-aperture planar arrays."
  validation_test: "Synthetic 3-D hemispherical array (16 antennas, 120 pairs) with 2 off-plane point scatterers: verify 3-D peak localization error <= 1 voxel and measured 3-D FWHM matches psf_theory within 20%."
  psf_theory: "Delta_range = c / (2 B); Delta_lat = lambda_c / (2 sin(theta_az/2)); Delta_elev = lambda_c / (2 sin(theta_el/2))."
  pipeline_position: "After 3-D skin/clutter removal; outputs 3-D volume consumed by MIP projection or 3-D blob detection."
  key_references:
    - "Klemm, M., Craddock, I. J., Leendertz, J. A., Preece, A., Benjamin, R., Radar-Based Breast Cancer Detection Using a Hemispherical Antenna Array—Experimental Results, IEEE TAP, 57(6):1692-1704, 2009, DOI: 10.1109/TAP.2009.2019856"
    - "Fear, E. C., Li, X., Hagness, S. C., Stuchly, M. A., Confocal microwave imaging for breast cancer detection: Localization of tumors in three dimensions, IEEE TBME, 49:812-821, 2002, DOI: 10.1109/TBME.2002.800759"
    - "Muppala, A. V. et al., Fast-Fourier Time-Domain SAR Reconstruction for Millimeter-Wave FMCW 3-D Imaging, IEEE TMTT, 2024, DOI: 10.1109/TMTT.2024.3406938"
  reference_code: null
  priority: 5
  effort: L

- action: new
  improves: null
  name: Refracted-Ray / Multi-Layer Refraction-Compensated Beamforming
  proposed_algorithm_id: refracted_ray_beamformer
  category: A
  question_answered: where
  input_lane: time_traces
  role: reconstruction
  kind: image
  output_kind: qualitative_map
  regularizer: none
  principle: "tau_m(r) = sum_l d_{m,l}(r) / v_l where interface crossing points satisfy Snell's law"
  math_summary: |
    For planar layers of thickness $h_l$ and relative permittivity $\epsilon_{r,l}$ ($v_l = c / \sqrt{\epsilon_{r,l}}$), the refraction point $x_i$ on each interface satisfies Fermat's principle:
    $$\frac{\partial \tau_m}{\partial x_i} = 0 \iff \sqrt{\epsilon_{r,l}}\sin\theta_l = \sqrt{\epsilon_{r,l+1}}\sin\theta_{l+1}$$
    Solved via fast 1-D Newton-Raphson (or closed-form 2-layer quartic) to build exact delay tables for DAS, CF-DAS, or DMAS.
  params:
    - {name: layer_thicknesses_mm, type: str, default: "2.0", min: null, max: null, unit: mm, help: "Comma-separated intermediate layer thicknesses"}
    - {name: layer_eps_r, type: str, default: "36.0,10.0", min: null, max: null, unit: "", help: "Comma-separated relative permittivities from antenna to target"}
    - {name: combiner, type: choice, default: das, min: null, max: null, unit: "", help: "das | das_cf | dmas_fast"}
  requirements: [requires_complex_phase, requires_geometry]
  min_channels: 4
  compute_cost: medium
  complexity: "O(P * M * N_L * I_newton)"
  expected_gain: "Eliminates depth shift and hyperbolic defocusing caused by straight-ray approximation across walls/skin/coupling layers in GPR, through-wall radar, and breast MWI (Electronics 2026 review DOI: 10.3390/electronics15225374)."
  failure_modes: "Degrades when interface geometry is strongly curved/rough or layer permittivity/thickness estimates are off by >20%."
  validation_test: "2-layer synthetic geometry (air eps_r=1 over eps_r=9, slab thickness 100 mm): verify depth localization error <= 2 mm vs >10 mm error for straight-ray DAS."
  psf_theory: null
  pipeline_position: "Drop-in replacement for straight-ray DAS/DMAS when multilayer dielectric interfaces exist."
  key_references:
    - "Quick Determination of Refraction Points for GPR SAR Imaging, Proc. SPIE, DOI: 10.1117/12.600879"
    - "A Review of Image Reconstruction, Wall Clutter Mitigation, Electronics, 15(22):5374, 2026, DOI: 10.3390/electronics15225374"
  reference_code: null
  priority: 4
  effort: M
```

### 2.2 Quantitative Nonlinear & Qualitative Subspace Inverse Scattering (Category B)

```yaml
- action: new
  improves: null
  name: Distorted Born Iterative Method (DBIM)
  proposed_algorithm_id: dbim
  category: B
  question_answered: what made of
  input_lane: multistatic_K
  role: nonlinear_inverse
  kind: image
  output_kind: quantitative_contrast
  regularizer: tikhonov
  principle: "delta_chi_k = argmin { ||E_s - F(chi_k) - J_k delta_chi||_2^2 + lambda^2 ||delta_chi||_2^2 }"
  math_summary: |
    $$\mathbf{E}_s^{(k)} = \mathbf{E}_s - \mathbf{F}(\chi_k),\qquad
    J_{k}(r,t;\mathbf{r}') = \omega^2\mu_0\, G_k(\mathbf{r}_r,\mathbf{r}')\, E_t^{(k)}(\mathbf{r}',\mathbf{r}_t)$$
    $$\chi_{k+1} = \chi_k + (J_k^H J_k + \lambda_k^2 I)^{-1} J_k^H \mathbf{E}_s^{(k)}$$
  params:
    - {name: n_outer_iter, type: int, default: 12, min: 1, max: 50, unit: "", help: "Number of DBIM background updates (MoM forward solves)"}
    - {name: inner_reg, type: choice, default: gcv, min: null, max: null, unit: "", help: "fixed | gcv | l_curve | morozov"}
    - {name: step_relax, type: float, default: 0.8, min: 0.1, max: 1.0, unit: "", help: "Damping factor alpha on delta_chi update"}
    - {name: use_freq_hopping, type: bool, default: true, min: null, max: null, unit: "", help: "Step sequentially from lowest to highest frequency"}
  requirements: [requires_complex_phase, requires_geometry, requires_multistatic, requires_background_reference, requires_forward_model]
  min_channels: 8
  compute_cost: very_high
  complexity: "O(I_outer * (F * M * P^2 + P^3)) for dense MoM LU per outer iteration"
  expected_gain: "Faster convergence rate than Born Iterative Method (BIM) on moderate-to-high contrast 2-D permittivity distributions (Chew & Wang 1990)."
  failure_modes: "Diverges under high noise if lambda_k is too small; expensive Green's function recomputation at every outer step."
  validation_test: "2-D MoM TM layered dielectric cylinder (eps_r=2.5, 4.0) with 3% noise; verify residual monotonic decrease and NRMSE < 0.20."
  psf_theory: null
  pipeline_position: "After calibration/background subtraction; produces quantitative map + Jacobian J_k for Laplace UQ."
  key_references:
    - "Chew & Wang, Reconstruction of two-dimensional permittivity distribution using the distorted Born iterative method, IEEE TMI 9(2):218-225, 1990, DOI: 10.1109/42.56334"
  reference_code: null
  priority: 4
  effort: M

- action: new
  improves: null
  name: Multi-Frequency DBIM-TwIST
  proposed_algorithm_id: dbim_twist
  category: B
  question_answered: what made of
  input_lane: multistatic_K
  role: nonlinear_inverse
  kind: image
  output_kind: quantitative_contrast
  regularizer: l1
  principle: "DBIM outer loop + TwIST inner solver for non-quadratic l1/TV linearized updates"
  math_summary: |
    $$\delta\chi_k = \arg\min_{\delta\chi} \left\{ \tfrac{1}{2}\|J_k \delta\chi - \mathbf{r}_k\|_2^2 + \lambda\,\Phi(\delta\chi) \right\}$$
    $$x_{m+1} = (1-\alpha) x_{m-1} + (\alpha-\beta) x_m + \beta\,\Gamma_\lambda\!\left(x_m + J_k^H(\mathbf{r}_k - J_k x_m)\right)$$
  params:
    - {name: n_outer_iter, type: int, default: 15, min: 1, max: 60, unit: "", help: "Outer DBIM updates"}
    - {name: n_inner_twist, type: int, default: 30, min: 5, max: 200, unit: "", help: "Inner TwIST iterations"}
    - {name: lambda_sparse, type: float, default: 0.05, min: 1e-6, max: 10.0, unit: "", help: "Sparsity/TV regularization weight"}
    - {name: twist_alpha, type: float, default: 1.8, min: 1.0, max: 2.0, unit: "", help: "TwIST two-step parameter alpha"}
    - {name: twist_beta, type: float, default: 0.9, min: 0.1, max: 2.0, unit: "", help: "TwIST two-step parameter beta"}
    - {name: penalty, type: choice, default: l1, min: null, max: null, unit: "", help: "l1 | tv_isotropic"}
  requirements: [requires_complex_phase, requires_geometry, requires_multistatic, requires_background_reference, requires_forward_model]
  min_channels: 8
  compute_cost: very_high
  complexity: "O(I_outer * (MoM_solve + I_inner * M * F * P))"
  expected_gain: "Designed for high-contrast multi-frequency biomedical breast imaging (Miao & Kosmas 2017); preserves sharp tumor boundaries and accelerates inner convergence vs IST (exact numerical NRMSE table UNVERIFIED)."
  failure_modes: "Over-sparsifies smooth heterogeneous parenchyma if lambda_sparse is too high; sensitive to alpha/beta outside spectral bounds."
  validation_test: "2-D Cole-Cole breast phantom (adipose + fibroglandular + 10 mm tumor) across 1-3 GHz; verify tumor dielectric contrast recovered within 20% with sharper edges than Tikhonov-DBIM."
  psf_theory: null
  pipeline_position: "Quantitative stage for high-contrast biomedical phantoms; feeds segmentation or Laplace UQ."
  key_references:
    - "Miao & Kosmas, Multiple-Frequency DBIM-TwIST Algorithm for Microwave Breast Imaging, IEEE TAP 65:2507-2516, 2017, DOI: 10.1109/TAP.2017.2679067"
  reference_code: null
  priority: 5
  effort: M

- action: new
  improves: null
  name: FFT Twofold Subspace-Based Optimization Method (FFT-SOM)
  proposed_algorithm_id: fft_som
  category: B
  question_answered: what made of
  input_lane: multistatic_K
  role: nonlinear_inverse
  kind: image
  output_kind: quantitative_contrast
  regularizer: subspace_rank
  principle: "I_t = I_t^+ (SVD signal subspace) + I_t^- (noise-subspace residual via FFT-CG)"
  math_summary: |
    $$G_S = U \Sigma V^H \implies I_t^+ = \sum_{j=1}^{L} \frac{u_j^H E_{s,t}}{\sigma_j} v_j,\qquad I_t^- = V_n \alpha_t$$
    $$\min_{\chi,\,\{\alpha_t\}} \sum_t \left(\frac{\|G_S V_n \alpha_t + G_S I_t^+ - E_{s,t}\|_2^2}{\|E_{s,t}\|_2^2} + \frac{\|V_n\alpha_t - \chi(E_{i,t} + G_D(I_t^+ + V_n\alpha_t))\|_2^2}{\|I_t^+\|_2^2}\right)$$
  params:
    - {name: subspace_rank_L, type: int, default: 6, min: 1, max: 32, unit: "", help: "Number of dominant singular values L in G_S"}
    - {name: n_iter, type: int, default: 50, min: 5, max: 300, unit: "", help: "Alternating CG optimization iterations"}
    - {name: fft_pad_factor, type: int, default: 2, min: 1, max: 4, unit: "", help: "Zero-padding factor for 2-D FFT Green's convolution"}
  requirements: [requires_complex_phase, requires_geometry, requires_multistatic, requires_background_reference, requires_forward_model]
  min_channels: 8
  compute_cost: high
  complexity: "O(I * M * P log P + M^2 P)"
  expected_gain: "Faster convergence and higher robustness vs classical CSI/BIM on high-contrast/multiple-scattering targets by decoupling deterministic signal-subspace currents from ambiguous null-space currents (Zhong & Chen 2009; Chen 2010; exact NRMSE delta UNVERIFIED)."
  failure_modes: "L too large injects measurement noise into I_t^+; L too small slows convergence."
  validation_test: "2-D MoM TM 'Austria'-style high-contrast ring+cylinder benchmark (eps_r=2.0-3.5) with 10% noise; verify NRMSE < 0.15 within 50 iterations."
  psf_theory: null
  pipeline_position: "Direct quantitative competitor to MR-CSI for high-contrast multiple-scattering scenes."
  key_references:
    - "Zhong & Chen, Twofold subspace-based optimization method for solving inverse scattering problems, Inverse Problems 25:085003, 2009, DOI: 10.1088/0266-5611/25/8/085003"
    - "Chen, Subspace-Based Optimization Method for Solving Inverse Scattering Problems, IEEE TAP, 2010, DOI: 10.1109/TAP.2010.2103027"
  reference_code: null
  priority: 4
  effort: M

- action: new
  improves: null
  name: Lp-Norm Banach-Space Regularized Inversion
  proposed_algorithm_id: lp_banach_inversion
  category: B
  question_answered: what made of
  input_lane: multistatic_K
  role: nonlinear_inverse
  kind: image
  output_kind: quantitative_contrast
  regularizer: l1
  principle: "Inexact Newton / Landweber iteration in L^p Banach spaces (1 < p <= 2) with duality maps"
  math_summary: |
    $$\mathcal{J}_p(x) = \|x\|_p^{2-p} |x|^{p-2} x,\qquad
    x_{k+1} = \mathcal{J}_{q}\!\left(\mathcal{J}_p(x_k) - \alpha_k \mathcal{J}_{p^*}(A_k^*(A_k x_k - y))\right),\quad \frac{1}{p}+\frac{1}{q}=1$$
  params:
    - {name: exponent_p, type: float, default: 1.3, min: 1.05, max: 2.0, unit: "", help: "Banach space exponent p (p=2 is L2; p->1 sharpens edges)"}
    - {name: n_outer, type: int, default: 10, min: 1, max: 40, unit: "", help: "Outer inexact Newton linearizations"}
    - {name: n_inner_landweber, type: int, default: 25, min: 5, max: 200, unit: "", help: "Inner Banach-space Landweber steps"}
    - {name: noise_threshold, type: float, default: 0.02, min: 0.0, max: 0.5, unit: "", help: "Relative residual stopping tolerance"}
  requirements: [requires_complex_phase, requires_geometry, requires_multistatic, requires_background_reference, requires_forward_model]
  min_channels: 8
  compute_cost: high
  complexity: "O(I_outer * I_inner * M * F * P)"
  expected_gain: "Reduces over-smoothing and background ringing of Hilbert L2 Tikhonov/Newton solvers while remaining strictly convex for p > 1 (Estatico, Pastorino & Randazzo 2012; exact numerical error reduction UNVERIFIED)."
  failure_modes: "Numerical instability in duality map J_p as p -> 1 near zero contrast (add epsilon smoothing)."
  validation_test: "2-D MoM TM dielectric cylinder phantom with sharp boundary: verify lower edge blur and lower background MSE for p=1.3 vs p=2.0."
  psf_theory: null
  pipeline_position: "Alternative regularizer for quantitative inversion when sharp edges without TV staircasing are needed."
  key_references:
    - "Estatico, Pastorino & Randazzo, A Novel Microwave Imaging Approach Based on Regularization in Lp Banach Spaces, IEEE TAP 60(7):3373-3381, 2012, DOI: 10.1109/tap.2012.2196925"
  reference_code: null
  priority: 3
  effort: M

- action: new
  improves: null
  name: Linear Sampling Method (LSM) / Factorization Method
  proposed_algorithm_id: lsm_factorization
  category: B
  question_answered: where
  input_lane: multistatic_K
  role: reconstruction
  kind: image
  output_kind: qualitative_map
  regularizer: tikhonov
  principle: "Indicator I(z) = 1 / ||g_z||_2 where K g_z = Phi_z (LSM) or (K*K)^{1/4} g_z = Phi_z (FM)"
  math_summary: |
    $$\text{LSM: } (K^H K + \alpha I) g_z = K^H \Phi_z,\quad I_{\text{LSM}}(z) = \frac{1}{\|g_z\|_2}$$
    $$\text{FM: } I_{\text{FM}}(z) = \left[\sum_{j=1}^{M} \frac{|\langle \Phi_z, v_j\rangle|^2}{\sigma_j}\right]^{-1}$$
  params:
    - {name: variant, type: choice, default: factorization, min: null, max: null, unit: "", help: "lsm | factorization"}
    - {name: freq_index, type: optional_int, default: null, min: 0, max: 2000, unit: "", help: "Single frequency index or null to average across band"}
    - {name: alpha_tikhonov, type: float, default: 1e-3, min: 1e-8, max: 1.0, unit: "", help: "Regularization for LSM normal equations"}
  requirements: [requires_complex_phase, requires_geometry, requires_multistatic]
  min_channels: 8
  compute_cost: low
  complexity: "O(F * (M^3 + P * M^2))"
  expected_gain: "Fast non-iterative support/shape reconstruction requiring NO prior knowledge of obstacle permittivity or boundary condition (dielectric vs PEC; Colton & Monk 1998; Kirsch 1998)."
  failure_modes: "Degrades with sparse/limited-view antenna apertures (< 16 surrounding antennas) or high noise inflating small singular values."
  validation_test: "2-D MoM TM multi-object phantom (one dielectric, one PEC); verify indicator peaks sharply inside both supports with IoU > 0.7 after thresholding."
  psf_theory: null
  pipeline_position: "Fast qualitative support prior to initialize Level-Set, DBIM, or MR-CSI bounding mask."
  key_references:
    - "Colton & Monk, A Linear Sampling Method for the Detection of Leukemia Using Microwaves, SIAM J. Appl. Math., 1998, DOI: 10.1137/S0036139996308005"
    - "Kirsch, Characterization of the shape of the scattering obstacle using the spectral data, Inverse Problems 14:1489-1512, 1998, DOI: 10.1088/0266-5611/14/6/009"
  reference_code: null
  priority: 4
  effort: S

- action: new
  improves: null
  name: Deep Image Prior + 2-D MoM Untrained Physics Inversion (DIP-MoM)
  proposed_algorithm_id: dip_mom_untrained_inversion
  category: B
  question_answered: what made of
  input_lane: multistatic_K
  role: nonlinear_inverse
  kind: image
  output_kind: quantitative_contrast
  regularizer: early_stopping
  principle: "theta* = argmin_theta || F_MoM(f_theta(z)) - E^s ||_2^2 + alpha * TV(f_theta(z)) (ZERO training data)"
  math_summary: |
    Fix random noise input $z$ and optimize weights $\theta$ of an untrained convolutional generator $f_\theta$ directly against the differentiable 2-D MoM forward operator $\mathcal{F}_{\text{MoM}}$:
    $$\theta^* = \arg\min_\theta \frac{1}{2} \|\mathcal{F}_{\text{MoM}}(f_\theta(z)) - E^s\|_2^2 + \alpha\,\text{TV}(f_\theta(z)), \qquad \hat{\chi} = f_{\theta^*}(z)$$
  params:
    - {name: n_iters, type: int, default: 300, min: 50, max: 2000, unit: iters, help: "Optimization iterations (early stopping prevents noise overfitting)"}
    - {name: lr, type: float, default: 1e-2, min: 1e-4, max: 5e-2, unit: "", help: "Adam learning rate"}
    - {name: tv_weight, type: float, default: 1e-4, min: 0.0, max: 1e-1, unit: "", help: "Isotropic TV regularization weight alpha"}
    - {name: use_born_forward, type: bool, default: false, min: null, max: null, unit: "", help: "Use fast linear Born operator instead of full MoM for preview"}
  requirements: [requires_complex_phase, requires_multistatic, requires_forward_model, requires_torch]
  min_channels: 4
  compute_cost: high
  complexity: "O(I * (C_MoM + C_CNN_backprop)) per reconstruction"
  expected_gain: "Eliminates training-data acquisition and distribution-drift vulnerability completely; produces smoother, artifact-suppressed reconstructions than pixel-wise optimization (Ulyanov et al. 2020; Khorashadizadeh et al. 2023)."
  failure_modes: "Running too many iterations overfits measurement noise; slower per-sample runtime than amortized U-Net inference."
  validation_test: "Zero training data needed. Run on 1 synthetic 2-D MoM phantom (2 cylinders, 16 antennas, 20 dB SNR). Verify monotonic data-residual drop and NRMSE < 0.25 with early stopping."
  psf_theory: null
  pipeline_position: "Standalone quantitative inversion on K(f) when zero training data exist."
  key_references:
    - "Ulyanov, D., Vedaldi, A., Lempitsky, V., Deep Image Prior, Int. J. Comput. Vis. 128:1867-1888, 2020, DOI: 10.1007/s11263-020-01303-4"
    - "Khorashadizadeh, A., Aghazadeh, A. et al., Deep Injective Prior for Inverse Scattering, IEEE TAP 71(11):8894-8906, 2023, DOI: 10.1109/TAP.2023.3312818"
  reference_code: "https://github.com/swing-research/scattering_injective_prior (licence UNVERIFIED)"
  priority: 5
  effort: M

- action: new
  improves: null
  name: Algorithm-Unrolled Subspace / Sparse Inversion (SOM-Net / LISTA)
  proposed_algorithm_id: unrolled_som_cie_net
  category: B
  question_answered: what made of
  input_lane: multistatic_K
  role: nonlinear_inverse
  kind: image
  output_kind: quantitative_contrast
  regularizer: learned_prior
  principle: "z^(k+1) = z^(k) + U_{theta_k}(z^(k), grad L_phys(z^(k)))"
  math_summary: |
    Unrolls $K$ iterations of an iterative inverse solver into differentiable layers:
    - **LISTA (Gregor & LeCun 2010):** $z^{(k+1)} = \mathcal{S}_{\tau_k}(W_e E^s - S_k z^{(k)})$.
    - **SOM-Net (Liu et al. 2022):** Decompose $\mathbf{J} = \mathbf{J}^+ + V^- \boldsymbol{\alpha}^-$, initialize from deterministic current and BP, and run $K=4$ physics-coupled CNN updates minimizing $\mathcal{L}_J + \mathcal{L}_E + \lambda_1 \mathcal{L}_{\text{SSIM}} + \lambda_2 \mathcal{L}_{\text{MSE}}$.
  params:
    - {name: unroll_type, type: choice, default: som_net, min: null, max: null, unit: "", help: "lista_born | som_net | cie_unroll"}
    - {name: n_stages, type: int, default: 4, min: 2, max: 10, unit: stages, help: "Number of unrolled iterations K"}
    - {name: svd_modes, type: int, default: 15, min: 5, max: 40, unit: modes, help: "Deterministic subspace rank L for SOM-Net"}
  requirements: [requires_complex_phase, requires_multistatic, requires_forward_model, requires_training_data, requires_torch]
  min_channels: 8
  compute_cost: medium
  complexity: "O(K * (M^2 F + P * C^2)) inference"
  expected_gain: "SOM-Net reduces reconstruction time by 92% vs classical 50-iteration SOM (1.96 s vs 27.5 s, 16 Tx / 32 Rx circular array, 400 MHz, 5,000 phantoms; Liu et al. 2022, IEEE TGRS). LISTA matches 18-35 FISTA iterations in 1 unrolled layer."
  failure_modes: "Diverges if unrolled past trained depth K without contraction constraints; sensitive to major aperture changes."
  validation_test: "Training data recipe: 500-5,000 2-D MoM TM phantoms (16-32 antennas, eps_r in [1.5, 2.5]). Verify NMSE/SSIM gain over classical ISTA/SOM at equal wall-clock time."
  psf_theory: null
  pipeline_position: "Quantitative inversion lane replacing/complementing classical CSI/SOM/ISTA."
  key_references:
    - "Liu, Y. et al., SOM-Net: Unrolling the Subspace-Based Optimization for Solving Full-Wave Inverse Scattering Problems, IEEE TGRS, 2022, DOI: 10.1109/TGRS.2022.3217162"
    - "Xu, K. et al., Physically Unrolling Network Under Contraction Integral Equation for Limited-Aperture Inverse Scattering Problem, IEEE TAP 71(11):9130-9135, 2023, DOI: 10.1109/TAP.2023.3305834"
    - "Gregor, K., LeCun, Y., Learning Fast Approximations of Sparse Coding, ICML 2010 (URL: https://icml.cc/Conferences/2010/papers/449.pdf)"
  reference_code: null
  priority: 4
  effort: L

- action: new
  improves: null
  name: PINN for 2-D Helmholtz Inverse Scattering
  proposed_algorithm_id: pinn_helmholtz_2d_inverse
  category: B
  question_answered: what made of
  input_lane: freq_complex
  role: nonlinear_inverse
  kind: image
  output_kind: quantitative_contrast
  regularizer: learned_prior
  principle: "L_PINN = ||E_theta - E_meas||^2 + lambda_PDE || (nabla^2 + k_0^2 eps_theta) E_theta ||^2"
  math_summary: |
    Parameterize field $E_\theta(x,y)$ and permittivity $\epsilon_\phi(x,y)$ via Fourier-feature coordinate MLPs and minimize PDE residual over $N_c$ collocation points:
    $$\mathcal{L}(\theta, \phi) = \mathcal{L}_{\text{data}} + \lambda_{\text{PDE}} \frac{1}{N_c} \sum_{c=1}^{N_c} \big| \nabla^2 E_\theta(x_c, y_c) + k_0^2 \epsilon_\phi(x_c, y_c) E_\theta(x_c, y_c) \big|^2$$
  params:
    - {name: n_collocation, type: int, default: 2048, min: 256, max: 16384, unit: points, help: "Interior PDE collocation points"}
    - {name: lambda_pde, type: float, default: 1.0, min: 1e-3, max: 1e2, unit: "", help: "Helmholtz PDE residual weight"}
    - {name: n_iters, type: int, default: 2000, min: 200, max: 10000, unit: iters, help: "Adam + optional L-BFGS steps"}
    - {name: hidden_width, type: int, default: 64, min: 32, max: 256, unit: neurons, help: "Coordinate MLP hidden width"}
  requirements: [requires_complex_phase, requires_geometry, requires_torch]
  min_channels: 4
  compute_cost: very_high
  complexity: "O(I * N_c * W^2) per inversion (autodiff second derivatives)"
  expected_gain: "Mesh-free permittivity retrieval without external labeled datasets; validated against 2-D FEM simulations (Chen et al. 2020, Optics Express)."
  failure_modes: "Spectral bias misses high-frequency oscillations without Fourier features; slow convergence on CPU."
  validation_test: "Zero external training data. Test on 2-D MoM single dielectric cylinder (eps_r=2.5, 16 receivers, 25 dB SNR). Verify PDE residual < 1e-3 and centroid error < 0.2 lambda."
  psf_theory: null
  pipeline_position: "Standalone mesh-free research solver on single/few-frequency complex data."
  key_references:
    - "Chen, Y., Lu, L., Karniadakis, G. E., Dal Negro, L., Physics-informed neural networks for inverse problems in nano-optics and metamaterials, Optics Express 28(8):11618-11633, 2020, DOI: 10.1364/OE.384875"
  reference_code: null
  priority: 3
  effort: L
```

### 2.3 Calibration, Autofocus & Artefact Removal (Category D & `NEW:Autofocus & Artefact Removal`)

```yaml
- action: new
  improves: null
  name: Antenna Phase-Center & Radiation-Pattern Compensation
  proposed_algorithm_id: antenna_phase_center_comp
  category: D
  question_answered: setup_ok
  input_lane: freq_complex
  role: calibration
  kind: transform
  output_kind: processed_signal
  regularizer: none
  principle: "S_comp(tx, rx, f) = S_meas(tx, rx, f) * exp(+j k(f) [d_pc,tx(f) + d_pc,rx(f)]) / [G_tx G_rx]"
  math_summary: |
    Compensate frequency-dependent near-field phase-center drift $\Delta d_m(f)$ (dispersive electrical length of UWB Vivaldi/bowtie antennas) and optional embedded element pattern $G_m(\hat{\mathbf{u}}_{mr}, f)$:
    $$S_{\text{comp}, mn}(f) = S_{\text{meas}, mn}(f) \cdot \exp\!\left(+j k(f)\left[\Delta d_m(f) + \Delta d_n(f)\right]\right) \cdot \frac{1}{G_m(\hat{\mathbf{u}}_{mr}, f) G_n(\hat{\mathbf{u}}_{nr}, f) + \epsilon_G}$$
  params:
    - {name: phase_center_mode, type: choice, default: constant_offset, min: null, max: null, unit: "", help: "constant_offset | poly_freq | table_file"}
    - {name: electrical_length_mm, type: float, default: 0.0, min: -100.0, max: 100.0, unit: mm, help: "Fixed electrical length offset per antenna"}
    - {name: pattern_floor, type: float, default: 0.1, min: 0.01, max: 1.0, unit: "", help: "Gain floor epsilon_G preventing noise blow-up in pattern nulls"}
  requirements: [requires_complex_phase, requires_geometry]
  min_channels: 1
  compute_cost: trivial
  complexity: "O(M^2 * F)"
  expected_gain: "Eliminates radial range bias (typically 5-30 mm for UWB Vivaldi/horn feeds) and improves coherent focusing across wide fractional bandwidths."
  failure_modes: "Wrong sign on electrical length doubles range error; dividing by unregularized pattern nulls amplifies thermal noise."
  validation_test: "Inject known 15 mm electrical length delay into synthetic UWB point-scatterer S-parameters: verify compensation restores range peak to within 0.5 mm of true target position."
  psf_theory: null
  pipeline_position: "Directly after VNA SOLT/2x-Thru calibration, before IFFT or BPA/RMA."
  key_references:
    - "Bellomo, L. et al., An Improved Antenna Calibration Methodology for Microwave Diffraction Tomography in Limited-Aspect Configurations, IEEE TAP, 2014, DOI: 10.1109/TAP.2014.2308534"
  reference_code: null
  priority: 4
  effort: S

- action: new
  improves: null
  name: In-Situ Self-Calibration & Antenna Mutual Coupling Compensation
  proposed_algorithm_id: insitu_mutual_coupling_cal
  category: D
  question_answered: setup_ok
  input_lane: multistatic_K
  role: calibration
  kind: transform
  output_kind: processed_signal
  regularizer: tikhonov
  principle: "K_cal(f) = C_tx^-1 (K_meas(f) - K_coup(f)) C_rx^-1, jointly estimating gain/phase errors and coupling"
  math_summary: |
    $$\mathbf{K}_{\text{meas}}(f) = \mathbf{G}(f)\mathbf{C}(f)\mathbf{K}_{\text{true}}(f)\mathbf{C}^T(f)\mathbf{G}(f) + \mathbf{K}_{\text{direct}}(f) + \mathbf{N}(f)$$
    Subtract empty-chamber $\mathbf{K}_{\text{direct}}(f)$, then alternate between target estimation and Tikhonov-regularized least squares for per-port gain/phase $\mathbf{G}=\operatorname{diag}(g_m e^{j\phi_m})$ and banded-Toeplitz mutual coupling $\mathbf{C}$.
  params:
    - {name: mode, type: choice, default: gain_phase_only, min: null, max: null, unit: "", help: "gain_phase_only | coupling_matrix | joint_alternating"}
    - {name: coupling_bandwidth, type: int, default: 2, min: 0, max: 6, unit: ports, help: "Adjacent neighbors in Toeplitz coupling model"}
    - {name: reg_lambda, type: float, default: 1e-2, min: 1e-6, max: 1.0, unit: "", help: "Tikhonov regularization stabilizing inversion"}
    - {name: max_iters, type: int, default: 10, min: 1, max: 50, unit: "", help: "Alternating calibration iterations"}
  requirements: [requires_complex_phase, requires_multistatic]
  min_channels: 4
  compute_cost: medium
  complexity: "O(I * F * M^3)"
  expected_gain: "Decouples per-port amplitude/phase drift and mutual coupling without re-calibrating the VNA; prerequisite for super-resolution TR-MUSIC and quantitative tomography (Friedlander & Weiss, 1990; Bellomo et al., 2014)."
  failure_modes: "Scale/rotation ambiguity without at least one reference constraint; ill-conditioned if C has near-zero singular values."
  validation_test: "Inject random +-2 dB gain, +-25 deg phase errors, and -12 dB adjacent coupling into 16-antenna K(f): verify calibrated K recovers true TR-MUSIC peaks to <1 mm and reduces Frobenius error >= 80%."
  psf_theory: null
  pipeline_position: "Between VNA import/SOLT and multistatic imaging / inverse scattering."
  key_references:
    - "Friedlander, B., Weiss, A. J., Eigenstructure methods for direction finding with sensor gain and phase uncertainties, Circuits, Systems and Signal Processing, 9:272-300, 1990 (DOI UNVERIFIED)"
    - "Bellomo, L. et al., An Improved Antenna Calibration Methodology for Microwave Diffraction Tomography in Limited-Aspect Configurations, IEEE TAP, 2014, DOI: 10.1109/TAP.2014.2308534"
  reference_code: null
  priority: 4
  effort: M

- action: new
  improves: null
  name: Image-Entropy / Contrast Autofocus & Phase Gradient Autofocus (PGA)
  proposed_algorithm_id: entropy_pga_autofocus
  category: "NEW:Autofocus & Artefact Removal"
  question_answered: "How do I focus the image despite unknown background permittivity or antenna positioning/phase errors?"
  input_lane: freq_complex
  role: preprocessing
  kind: transform
  output_kind: processed_signal
  regularizer: none
  principle: "min_{eps_r or phi(m)} E(I) = -sum_r p(r) ln p(r), where p(r) = |I(r)|^2 / sum |I|^2"
  math_summary: |
    1. **Minimum-Entropy Autofocus** (unknown bulk permittivity $\epsilon_r$):
    $$H(\epsilon_r) = -\sum_{r} \frac{|I(r; \epsilon_r)|^2}{\mathcal{E}} \ln\!\left(\frac{|I(r; \epsilon_r)|^2}{\mathcal{E}}\right)$$
    2. **Phase Gradient Autofocus (PGA)** (Wahl et al., 1994) for residual aperture phase errors $\phi_e(m)$:
    $$\Delta \hat{\phi}(m) = \arg\left(\sum_k g_k^*[m] g_k[m+1]\right), \qquad \hat{\phi}_e(m) = \sum_{u<m} \Delta\hat{\phi}(u)$$
  params:
    - {name: mode, type: choice, default: min_entropy_eps, min: null, max: null, unit: "", help: "min_entropy_eps | max_contrast_eps | pga_phase"}
    - {name: eps_min, type: float, default: 1.0, min: 1.0, max: 60.0, unit: "", help: "Lower bound for relative permittivity search"}
    - {name: eps_max, type: float, default: 25.0, min: 2.0, max: 80.0, unit: "", help: "Upper bound for relative permittivity search"}
    - {name: pga_iters, type: int, default: 5, min: 1, max: 20, unit: "", help: "Max iterations for PGA loop"}
  requirements: [requires_complex_phase, requires_geometry]
  min_channels: 4
  compute_cost: medium
  complexity: "O(I * P * M)"
  expected_gain: "Replaces brute-force velocity sweep with principled minimum-entropy/PGA phase-error estimation; recovers focus under unknown bulk permittivity and uncalibrated motion jitter (Wahl et al., 1994; Van Rossum et al., 2006)."
  failure_modes: "PGA requires at least one isolated bright dominant scatterer; minimum-entropy can lock onto unremoved skin clutter."
  validation_test: "Synthetic point targets in unknown eps_r=12.0 medium with random channel phase errors up to +-60 deg: verify min_entropy_eps recovers eps_r within +-5% and PGA reduces residual phase RMSE to <5 deg."
  psf_theory: null
  pipeline_position: "After skin/clutter removal and before final high-resolution DAS/DMAS/RMA imaging."
  key_references:
    - "Wahl, D. E., Eichel, P. H., Ghiglia, D. C., Jakowatz, C. V., Phase gradient autofocus—a robust tool for high resolution SAR phase correction, IEEE TAES, 30(3):827-835, 1994, DOI: 10.1109/7.303752"
    - "Van Rossum, W. L., Otten, M. P. G., Van Bree, R. J. P., Extended PGA for range migration algorithms, IEEE TAES, 42(2):478-488, 2006, DOI: 10.1109/TAES.2006.1642565"
    - "Azouz, A. A. E., Li, Z., Improved phase gradient autofocus algorithm based on segments of variable lengths and minimum-entropy phase correction, IET Radar Sonar Navig., 9(4), 2015, DOI: 10.1049/iet-rsn.2014.0201"
  reference_code: null
  priority: 4
  effort: M
```

### 2.4 Detection & Decision Theory (`NEW:Detection & Decision`)

```yaml
- action: new
  improves: null
  name: 2-D Cell-Averaging & Order-Statistic CFAR Detector (CA/OS-CFAR)
  proposed_algorithm_id: cfar_2d_ca_os
  category: "NEW:Detection & Decision"
  question_answered: "Is a target statistically present above clutter at a constant false-alarm rate?"
  input_lane: image
  role: "NEW:detection"
  kind: postprocess
  output_kind: mask
  regularizer: none
  principle: "I(x,y) > alpha * Z(x,y), Z = mean(R) [CA] or R_{(k)} [OS]"
  math_summary: |
    For each Cell Under Test $(x,y)$ on power map $I(x,y) = |u(x,y)|^2$, exclude guard band $G$ and sample $N$ reference ring cells $\{r_1,\dots,r_N\}$:
    - **CA-CFAR:** $Z = \frac{1}{N}\sum_{i=1}^N r_i$, $\alpha_{\text{CA}} = N(P_{fa}^{-1/N} - 1)$.
    - **OS-CFAR (Rohling 1983):** $Z = r_{(k)}$ ($k \approx 0.75 N$), solving $P_{fa} = k \binom{N}{k} \frac{\Gamma(N - k + 1 + \alpha_{\text{OS}})\,\Gamma(k)}{\Gamma(N + 1 + \alpha_{\text{OS}})}$.
  params:
    - {name: variant, type: choice, default: os_cfar, min: null, max: null, unit: "", help: "ca_cfar | os_cfar | go_cfar | so_cfar"}
    - {name: p_fa, type: float, default: 1e-3, min: 1e-6, max: 1e-1, unit: prob, help: "Target constant false-alarm probability"}
    - {name: guard_cells, type: int, default: 2, min: 1, max: 10, unit: pixels, help: "Guard-band half-width (match PSF half-width)"}
    - {name: ref_cells, type: int, default: 5, min: 2, max: 20, unit: pixels, help: "Reference ring half-width"}
    - {name: os_rank_frac, type: float, default: 0.75, min: 0.5, max: 0.95, unit: frac, help: "Order statistic rank fraction k/N"}
  requirements: []
  min_channels: 1
  compute_cost: low
  complexity: "O(P) for CA-CFAR via integral image; O(P * N log N) for OS-CFAR"
  expected_gain: "OS-CFAR prevents closely spaced targets and clutter edges from masking weak scatterers while maintaining calibrated P_fa (Rohling 1983, IEEE TAES)."
  failure_modes: "Guard window smaller than mainlobe PSF leaks target energy into reference ring (self-masking); heterogeneous boundaries elevate P_fa in CA-CFAR."
  validation_test: "Test on (1) pure exponential clutter map (128x128) verifying empirical P_fa matches nominal within 2x, and (2) two targets separated by 2.5*FWHM verifying OS-CFAR detects both."
  psf_theory: "Guard radius G >= ceil(FWHM / (2 * dx))."
  pipeline_position: "After DAS/DMAS/BPA/MVDR reconstruction; replaces or precedes Otsu thresholding."
  key_references:
    - "Rohling, H., Radar CFAR Thresholding in Clutter and Multiple Target Situations, IEEE TAES, AES-19(4):608-621, 1983, DOI: 10.1109/TAES.1983.309350"
  reference_code: null
  priority: 5
  effort: S

- action: new
  improves: null
  name: Generalized Likelihood Ratio Test (GLRT) Multistatic Detector
  proposed_algorithm_id: glrt_multistatic_detector
  category: "NEW:Detection & Decision"
  question_answered: "Is a scatterer present at pixel r with calibrated false-discovery rate?"
  input_lane: multistatic_K
  role: "NEW:detection"
  kind: image
  output_kind: "NEW:detection_report"
  regularizer: diagonal_loading
  principle: "T_GLRT(r) = |a^H R^{-1} y|^2 / ((a^H R^{-1} a)(1 + (1/L) y^H R^{-1} y))"
  math_summary: |
    Under $\mathcal{H}_0: \mathbf{y} = \mathbf{n} \sim \mathcal{CN}(\mathbf{0}, \mathbf{R})$ vs. $\mathcal{H}_1: \mathbf{y} = \alpha \mathbf{a}(\mathbf{r}) + \mathbf{n}$ with sample covariance $\hat{\mathbf{R}} = \frac{1}{L}\sum_{l=1}^L \mathbf{y}_l \mathbf{y}_l^H + \lambda I$:
    $$T_{\text{GLRT}}(\mathbf{r}) = \frac{|\mathbf{a}(\mathbf{r})^H \hat{\mathbf{R}}^{-1} \mathbf{y}|^2}{\big(\mathbf{a}(\mathbf{r})^H \hat{\mathbf{R}}^{-1} \mathbf{a}(\mathbf{r})\big)\big(1 + \frac{1}{L}\mathbf{y}^H \hat{\mathbf{R}}^{-1} \mathbf{y}\big)}$$
    Thresholded via target $P_{fa}$ or Benjamini-Hochberg False Discovery Rate (FDR) control across pixels.
  params:
    - {name: diag_loading, type: float, default: 1e-2, min: 1e-6, max: 1.0, unit: "", help: "Diagonal loading fraction of trace(R)/M"}
    - {name: fdr_alpha, type: float, default: 0.05, min: 1e-4, max: 0.2, unit: prob, help: "Target FDR for Benjamini-Hochberg mask"}
    - {name: use_fdr, type: bool, default: true, min: null, max: null, unit: "", help: "Use grid-wide FDR control instead of single-cell P_fa"}
  requirements: [requires_complex_phase, requires_geometry, requires_multistatic]
  min_channels: 4
  compute_cost: medium
  complexity: "O(M^3 F + P M^2 F)"
  expected_gain: "Detects and localizes small (<0.6 cm) tumors in numerical and experimental breast phantoms with controlled FDR even under weak contrast (Davis et al. 2005, IEEE TBME)."
  failure_modes: "Template mismatch (wrong background velocity/dispersion) degrades |a^H R^{-1} y|; insufficient clutter snapshots L < M requires strong diagonal loading."
  validation_test: "Synthetic multistatic 2-D point-scatterer phantom (12 antennas, 1-6 GHz, 15 dB SNR): compute ROC/AUC across 20 noise realizations; assert AUC > 0.95 and empirical FDR <= fdr_alpha."
  psf_theory: "Mainlobe width matches matched-filter diffraction limit ~ lambda_min / 2."
  pipeline_position: "After calibration and skin/background subtraction on K(f); outputs detection_report + mask."
  key_references:
    - "Davis, S. K., Tandradynata, H., Hagness, S. C., Van Veen, B. D., Ultrawideband microwave breast cancer detection: a detection-theoretic approach using the generalized likelihood ratio test, IEEE TBME, 52(7):1237-1250, 2005, DOI: 10.1109/TBME.2005.847528"
  reference_code: null
  priority: 5
  effort: M

- action: new
  improves: null
  name: Neyman-Pearson K-Distribution & Weibull Adaptive Clutter Threshold
  proposed_algorithm_id: clutter_adaptive_np_threshold
  category: "NEW:Detection & Decision"
  question_answered: "What threshold guarantees target P_fa under heavy-tailed non-Rayleigh clutter?"
  input_lane: image
  role: "NEW:detection"
  kind: postprocess
  output_kind: "NEW:detection_report"
  regularizer: none
  principle: "T* = F_clutter^{-1}(1 - P_fa | theta_hat)"
  math_summary: |
    Fit background clutter intensity (trimming top target candidates):
    - **Weibull:** $p(x; c, b) = \frac{c}{b}(x/b)^{c-1}\exp(-(x/b)^c) \implies T^* = b\,(-\ln P_{fa})^{1/c}$.
    - **Compound K-distribution:** $p(x; \nu, b) = \frac{2 b}{\Gamma(\nu)} \left(\frac{bx}{2}\right)^{\nu} K_{\nu-1}(bx)$, fitted via log-moments (Destrempes et al. 2013), solving survival function $Q(T^*) = P_{fa}$.
  params:
    - {name: distribution, type: choice, default: weibull, min: null, max: null, unit: "", help: "weibull | k_distribution | rayleigh"}
    - {name: p_fa, type: float, default: 1e-3, min: 1e-6, max: 1e-1, unit: prob, help: "Target false-alarm probability"}
    - {name: trim_top_pct, type: float, default: 5.0, min: 0.0, max: 20.0, unit: pct, help: "Top brightest pixels trimmed before background fit"}
  requirements: []
  min_channels: 1
  compute_cost: trivial
  complexity: "O(P log P)"
  expected_gain: "Eliminates excess false alarms caused by heavy-tailed tissue/surface clutter where Rayleigh/Gaussian assumptions underestimate tail probability (Watts 1987; Ward et al. 2013)."
  failure_modes: "Small background pixel count or unmasked large target biases shape parameter nu/c."
  validation_test: "Draw 10,000 samples from synthetic Weibull (c=1.2) and K-distribution (nu=1.5): assert recovered parameters within 10% and empirical P_fa within 1.5x of target."
  psf_theory: null
  pipeline_position: "After qualitative imaging maps (DAS/DMAS/BPA) or before ROC reporting."
  key_references:
    - "Watts, S., Radar Detection Prediction in K-Distributed Sea Clutter and Thermal Noise, IEEE TAES, AES-23(1):40-45, 1987, DOI: 10.1109/TAES.1987.313334"
    - "Ward, K., Tough, R. J. A., Watts, S., Sea Clutter: Scattering, the K Distribution and Radar Performance, 2nd ed., IET, 2013, DOI: 10.1049/PBRA025E"
    - "Destrempes, F., Porée, J., Cloutier, G., Estimation method of the homodyned K-distribution based on the mean intensity and two log-moments, SIAM J. Imaging Sci., 6(3):1499-1530, 2013, DOI: 10.1137/120875727"
  reference_code: null
  priority: 4
  effort: S
```

### 2.5 Uncertainty Quantification (`NEW:Uncertainty Quantification`)

```yaml
- action: new
  improves: null
  name: Laplace Approximation / Gauss-Newton Hessian Posterior Covariance
  proposed_algorithm_id: laplace_gn_posterior
  category: "NEW:Uncertainty Quantification"
  question_answered: "How confident is the reconstructed permittivity map at every pixel?"
  input_lane: multistatic_K
  role: postprocessing
  kind: postprocess
  output_kind: "NEW:uncertainty_map"
  regularizer: tikhonov
  principle: "Sigma_post = (J^H Gamma_n^{-1} J + Gamma_prior^{-1})^{-1} evaluated at MAP estimate"
  math_summary: |
    $$p(\chi \mid \mathbf{y}) \approx \mathcal{N}\bigl(\chi_{\text{MAP}},\, \Sigma_{\text{post}}\bigr),\qquad
    \Sigma_{\text{post}} = \bigl(J_{\text{MAP}}^H \Gamma_n^{-1} J_{\text{MAP}} + \Gamma_{\text{prior}}^{-1}\bigr)^{-1},\qquad
    \sigma(\mathbf{r}_i) = \sqrt{[\Sigma_{\text{post}}]_{ii}}$$
  params:
    - {name: noise_var, type: float, default: 1e-4, min: 1e-10, max: 1.0, unit: "", help: "Measurement noise variance"}
    - {name: prior_std, type: float, default: 1.0, min: 0.01, max: 20.0, unit: "", help: "Prior contrast standard deviation"}
    - {name: low_rank_k, type: int, default: 50, min: 5, max: 300, unit: "", help: "Low-rank eigendecomposition rank for fast posterior covariance"}
  requirements: [requires_complex_phase, requires_geometry, requires_multistatic, requires_forward_model]
  min_channels: 4
  compute_cost: medium
  complexity: "O(k * M * F * P + k^2 P) via low-rank Woodbury"
  expected_gain: "Provides calibrated per-pixel variance & credible intervals directly from linearized/DBIM/MR-GNI Jacobian with orders-of-magnitude speedup over MCMC (Bui-Thanh et al. 2013; IEEE Access 2023)."
  failure_modes: "Underestimates uncertainty for strongly multimodal nonlinear posteriors."
  validation_test: "Linear Born forward test with known Gaussian noise: verify empirical coverage of 95% credible interval (+-1.96 sigma) across 50 noise draws is 93-97%."
  psf_theory: "Posterior variance inversely proportional to Fisher information diag(J^H J)."
  pipeline_position: "Directly after Born-Tikhonov, DBIM, or MR-GNI; outputs mean + per-pixel std map."
  key_references:
    - "Bui-Thanh, Ghattas, Martin & Stadler, A computational framework for infinite-dimensional Bayesian inverse problems. Part I: The linearized case, SIAM J. Sci. Comput., 2013, DOI: 10.48550/arXiv.1308.1313"
    - "Bayesian Experimental Design for Efficient Sensor Placement in Two-Dimensional Electromagnetic Imaging, IEEE Access 11:65649-65662, 2023, DOI: 10.1109/ACCESS.2023.3288997"
  reference_code: null
  priority: 5
  effort: S

- action: new
  improves: null
  name: Ensemble Kalman Inversion (EKI)
  proposed_algorithm_id: eki_inversion
  category: "NEW:Uncertainty Quantification"
  question_answered: "What is the posterior ensemble mean and spread without computing adjoints?"
  input_lane: multistatic_K
  role: nonlinear_inverse
  kind: image
  output_kind: "NEW:uncertainty_map"
  regularizer: early_stopping
  principle: "u_{n+1}^{(j)} = u_n^{(j)} + C_{up}(C_{pp} + Gamma)^{-1}(y_n^{(j)} - G(u_n^{(j)}))"
  math_summary: |
    $$\mathbf{p}_n^{(j)} = \mathcal{G}(u_n^{(j)}),\qquad
    C_{up} = \frac{1}{J}\sum_{j=1}^J (u_n^{(j)} - \bar{u}_n)(\mathbf{p}_n^{(j)} - \bar{\mathbf{p}}_n)^H$$
    $$u_{n+1}^{(j)} = u_n^{(j)} + C_{up}(C_{pp} + \Gamma)^{-1}\bigl(\mathbf{y} + \eta_n^{(j)} - \mathbf{p}_n^{(j)}\bigr)$$
  params:
    - {name: ensemble_size_J, type: int, default: 64, min: 16, max: 256, unit: "", help: "Ensemble particles"}
    - {name: max_iter, type: int, default: 12, min: 1, max: 50, unit: "", help: "Artificial-time Kalman update iterations"}
    - {name: noise_std, type: float, default: 0.01, min: 1e-6, max: 1.0, unit: "", help: "Measurement noise std for Gamma"}
    - {name: discrepancy_tau, type: float, default: 1.05, min: 1.0, max: 2.0, unit: "", help: "Early stopping factor per Morozov discrepancy"}
  requirements: [requires_complex_phase, requires_geometry, requires_multistatic, requires_background_reference, requires_forward_model]
  min_channels: 8
  compute_cost: very_high
  complexity: "O(I * J * MoM_solve + I * (N^3 + J^2 P))"
  expected_gain: "Derivative-free, embarrassingly parallel across particles, yields ensemble mean + empirical spread for arbitrary nonlinear/Cole-Cole forward models (Iglesias, Law & Stuart 2013)."
  failure_modes: "Ensemble collapse in small J; solutions restricted to linear span of initial ensemble."
  validation_test: "2-D nonlinear MoM phantom with parameterized inclusion (position, radius, eps_r, sigma): verify mean converges within 10% and ensemble std shrinks monotonically."
  psf_theory: null
  pipeline_position: "Standalone derivative-free Bayesian solver for parameterized MWI phantoms."
  key_references:
    - "Iglesias, Law & Stuart, Ensemble Kalman methods for inverse problems, Inverse Problems 29(4):045001, 2013, DOI: 10.1088/0266-5611/29/4/045001"
    - "Iglesias & Yang, Adaptive regularisation for ensemble Kalman inversion, Inverse Problems 37(2):025008, 2021 (DOI UNVERIFIED)"
  reference_code: "https://github.com/alexgdebeer/GeothermalEnsembleMethods (licence UNVERIFIED)"
  priority: 3
  effort: M

- action: new
  improves: null
  name: Sparse Bayesian Learning (SBL / Block-SBL)
  proposed_algorithm_id: sbl_bayesian_inversion
  category: "NEW:Uncertainty Quantification"
  question_answered: "Where and what contrast + per-pixel posterior variance (sparse)?"
  input_lane: multistatic_K
  role: regularized_inverse
  kind: image
  output_kind: "NEW:uncertainty_map"
  regularizer: l1
  principle: "Automatic Relevance Determination (ARD) Gaussian prior with EM hyperparameter updates"
  math_summary: |
    $$p(\mathbf{x}\mid\boldsymbol{\gamma}) = \mathcal{N}(\mathbf{0}, \operatorname{diag}(\boldsymbol{\gamma})),\qquad
    \Sigma_x = \left(\sigma_n^{-2} A^H A + \operatorname{diag}(\boldsymbol{\gamma})^{-1}\right)^{-1},\qquad
    \boldsymbol{\mu}_x = \sigma_n^{-2}\Sigma_x A^H \mathbf{y}$$
    $$\gamma_i^{\text{new}} = |\mu_{x,i}|^2 + [\Sigma_x]_{ii}$$
  params:
    - {name: max_iter, type: int, default: 50, min: 5, max: 300, unit: "", help: "EM / Woodbury iterations"}
    - {name: noise_var_init, type: float, default: 1e-3, min: 1e-8, max: 1.0, unit: "", help: "Initial noise variance"}
    - {name: learn_noise_var, type: bool, default: true, min: null, max: null, unit: "", help: "Jointly estimate measurement noise variance"}
    - {name: basis, type: choice, default: pixel, min: null, max: null, unit: "", help: "pixel | wavelet_block (for non-sparse tissues)"}
  requirements: [requires_complex_phase, requires_geometry, requires_multistatic, requires_forward_model]
  min_channels: 4
  compute_cost: medium
  complexity: "O(I * N^2 P) via Woodbury identity when N << P"
  expected_gain: "Eliminates manual lambda tuning and directly outputs posterior mean + per-pixel variance; wavelet-domain BSBL detects early stroke in realistic head models with only 6 antennas (Guo & Abbosh 2015)."
  failure_modes: "Dense inversion scales poorly without Woodbury pruning; pixel-basis SBL over-prunes extended continuous organs."
  validation_test: "2-D Born sparse point-scatterer test (3 targets, 15 dB SNR): verify localization error < 0.15 lambda and posterior variance concentrated on scatterer support."
  psf_theory: null
  pipeline_position: "Alternative to ISTA/FISTA/OMP when automatic sparsity + variance map are needed."
  key_references:
    - "Wipf & Rao, Sparse Bayesian learning for basis selection, IEEE TSP 52(8):2153-2164, 2004, DOI: 10.1109/TSP.2004.831016"
    - "Guo & Abbosh, Microwave Imaging of Nonsparse Domains Using Born Iterative Method With Wavelet Transform and Block Sparse Bayesian Learning, IEEE TAP, 2015, DOI: 10.1109/tap.2015.2473000"
    - "Poli, Oliveri & Massa, Microwave Imaging Within the First-Order Born Approximation by Means of the Contrast-Field Bayesian Compressive Sensing, IEEE TAP 60(6):2865-2879, 2012, DOI: 10.1109/TAP.2012.2194676"
  reference_code: null
  priority: 4
  effort: M

- action: new
  improves: null
  name: Bootstrap / Jackknife Resampling Confidence Maps
  proposed_algorithm_id: bootstrap_confidence_map
  category: "NEW:Uncertainty Quantification"
  question_answered: "Which image pixels are statistically reliable across channels or frequencies?"
  input_lane: any
  role: postprocessing
  kind: postprocess
  output_kind: "NEW:uncertainty_map"
  regularizer: none
  principle: "Resample channels or frequencies B times -> pixelwise mean, std, IQR, and 95% CI maps"
  math_summary: |
    $$\bar{I}(\mathbf{r}) = \frac{1}{B}\sum_{b=1}^{B} \hat{I}^{(b)}(\mathbf{r}),\qquad
    \text{CV}(\mathbf{r}) = \frac{\operatorname{std}_b(\hat{I}^{(b)}(\mathbf{r}))}{|\bar{I}(\mathbf{r})| + \epsilon}$$
  params:
    - {name: method, type: choice, default: bootstrap, min: null, max: null, unit: "", help: "bootstrap | jackknife"}
    - {name: axis, type: choice, default: channels, min: null, max: null, unit: "", help: "channels | frequencies | both"}
    - {name: n_resamples, type: int, default: 50, min: 8, max: 500, unit: "", help: "Number of bootstrap replicates B"}
    - {name: seed, type: int, default: 42, min: 0, max: 99999, unit: "", help: "RNG seed"}
  requirements: [requires_geometry]
  min_channels: 4
  compute_cost: medium
  complexity: "O(B * cost(base_algorithm))"
  expected_gain: "Model-agnostic non-parametric reliability map works for ANY Category A or B algorithm; suppresses single-channel clutter spikes with high coefficient of variation CV(r)."
  failure_modes: "Underestimates systematic bias (e.g. wrong velocity) affecting all channels identically; slow if wrapping nonlinear solvers."
  validation_test: "Wrap DAS on 2-D point-scatterer + 1 faulty noisy channel: verify faulty channel elevates CV(r) along its hyperbola while true target keeps CV < 0.2."
  psf_theory: null
  pipeline_position: "Meta-wrapper around any fast Category A/B plugin; outputs reliability mask before detection."
  key_references:
    - "Cluster-bootstrap confidence intervals in radar sensing, Sensors 26(19):6325, 2026, DOI: 10.3390/s26196325"
  reference_code: null
  priority: 5
  effort: S
```

### 2.6 Temporal / Differential Imaging (`NEW:Temporal / Differential Imaging`)

```yaml
- action: new
  improves: null
  name: Differential DBIM / Differential CSI (Time-Lapse & Contrast-Enhanced)
  proposed_algorithm_id: differential_dbim_csi
  category: "NEW:Temporal / Differential Imaging"
  question_answered: "What changed in dielectric properties between t0 and t1?"
  input_lane: "NEW:multistatic_K_pair (S_ref, S_cur each [n_tx, n_rx, n_freq])"
  role: nonlinear_inverse
  kind: image
  output_kind: quantitative_contrast
  regularizer: tikhonov
  principle: "Delta_S(t0,t1) = S(t1) - S(t0) inverted around baseline reference medium at t0"
  math_summary: |
    $$\Delta S_{pq}(t_0, t_1; \omega) \approx -j\omega\varepsilon_0 \int_D \mathbf{E}_p^{(t_0)}(\mathbf{r})\cdot \mathbf{E}_q^{(t_0)}(\mathbf{r})\,\Delta\chi(\mathbf{r})\,d\mathbf{r}$$
    $$\Delta\hat{\chi} = (J_{t_0}^H J_{t_0} + \lambda^2 I)^{-1} J_{t_0}^H \Delta \mathbf{S}$$
  params:
    - {name: solver, type: choice, default: diff_dbim, min: null, max: null, unit: "", help: "diff_dbim | diff_csi"}
    - {name: lambda_reg, type: optional_float, default: null, min: 1e-8, max: 10.0, unit: "", help: "Tikhonov lambda (null uses GCV)"}
    - {name: use_multifreq, type: bool, default: true, min: null, max: null, unit: "", help: "Jointly invert across frequency band"}
    - {name: artifact_filter, type: bool, default: true, min: null, max: null, unit: "", help: "Suppress antenna-drift/motion outlier channels"}
  requirements: [requires_complex_phase, requires_geometry, requires_multistatic, requires_background_reference, requires_forward_model]
  min_channels: 8
  compute_cost: low
  complexity: "O(P^2 * N) once baseline Jacobian J_{t0} is cached; O(P * N) per real-time frame"
  expected_gain: "Cancels static anatomical clutter (skin/skull). Demonstrated continuous monitoring of 0-60 cm^3 evolving stroke phantom with 22 antennas at 0.8-1 GHz (Rodriguez-Duarte et al. 2022) and magnetic-nanoparticle contrast-enhanced breast MWI (Crocco et al. 2017)."
  failure_modes: "Antenna repositioning or patient motion between t0 and t1 breaks static-clutter cancellation; VNA cable drift needs reference tracking."
  validation_test: "2-D MoM head phantom at t0 (baseline) and t1 (10 mm hemorrhagic inclusion added): verify inclusion localized with <5 mm error and zero static skull artifact."
  psf_theory: null
  pipeline_position: "Ingests paired calibrated multistatic_K snapshots (baseline t0, current t1); feeds time-series contrast tracking."
  key_references:
    - "Rodriguez-Duarte et al., Experimental Assessment of Real-Time Brain Stroke Monitoring via a Microwave Imaging Scanner, IEEE OJAP 3:824-835, 2022, DOI: 10.1109/OJAP.2022.3192884"
    - "Crocco, Di Massa & Scapaticci, Experimental Framework for Magnetic Nanoparticles Enhanced Breast Cancer Microwave Imaging, IEEE Access 5:16332-16340, 2017, DOI: 10.1109/ACCESS.2017.2737488"
  reference_code: null
  priority: 5
  effort: S

- action: new
  improves: null
  name: Coherent Change Detection (CCD) & Differential S-Parameter SVD Tracking
  proposed_algorithm_id: coherent_change_detection_svd
  category: "NEW:Temporal / Differential Imaging"
  question_answered: "When and on which channels did a coherent physical change occur across sessions?"
  input_lane: "NEW:multistatic_K_stack (S_stack [n_sessions, n_tx, n_rx, n_freq])"
  role: preprocessing
  kind: analysis
  output_kind: features
  regularizer: subspace_rank
  principle: "Complex sample coherence gamma(t_i, t_j) + SVD singular-value drift on Delta S(t)"
  math_summary: |
    $$\gamma_{ij} = \frac{\bigl|\sum_{c,f} S_i(c,f)\, S_j^*(c,f)\bigr|}{\sqrt{\sum_{c,f}|S_i(c,f)|^2 \sum_{c,f}|S_j(c,f)|^2}},\qquad
    \Delta S_{\text{stack}} = U \Sigma V^H \implies r_k = \sigma_k / \sum_m \sigma_m$$
  params:
    - {name: ref_session, type: int, default: 0, min: 0, max: 1000, unit: "", help: "Baseline session index t0"}
    - {name: top_k_modes, type: int, default: 3, min: 1, max: 10, unit: "", help: "Number of SVD temporal modes to track"}
    - {name: phase_only, type: bool, default: false, min: null, max: null, unit: "", help: "Normalize amplitudes to isolate pure phase-shift changes"}
  requirements: [requires_complex_phase]
  min_channels: 2
  compute_cost: trivial
  complexity: "O(T^2 * M * F)"
  expected_gain: "Detects subtle sub-wavelength phase/amplitude changes (thermal drift, edema progression, NDT micro-cracks) before running full inversion (ISPRS 2018)."
  failure_modes: "Channel/time diagnostic only (no spatial localization); uncalibrated VNA cable drift produces false coherence drop."
  validation_test: "Synthetic 10-session S-parameter stack with gradual permittivity ramp starting at session 5: verify coherence drops monotonically after session 5 and sigma_1 captures >90% of change energy."
  psf_theory: null
  pipeline_position: "Upstream gatekeeper before differential_dbim_csi."
  key_references:
    - "Coherent Change Detection for Repeated-Pass Interferometric SAR Images, ISPRS Archives XLII-3/W4:383-388, 2018, DOI: 10.5194/isprs-archives-XLII-3-W4-383-2018"
  reference_code: null
  priority: 4
  effort: S
```

### 2.7 Array & Sampling Design (`NEW:Array & Sampling Design`)

```yaml
- action: new
  improves: null
  name: Array Placement Optimization (CRB / Condition Number / Mutual Coherence)
  proposed_algorithm_id: array_design_optimizer
  category: "NEW:Array & Sampling Design"
  question_answered: "Where should I place my M antennas to maximize imaging resolution and conditioning?"
  input_lane: "NEW:array_geometry_spec (candidates[N_cand, 2|3], freq_grid[F], roi)"
  role: "NEW:experiment_design"
  kind: analysis
  output_kind: features
  regularizer: none
  principle: "min_{S subset C, |S|=M} mu(A_S) (or kappa(A_S) or tr(CRB(S))) via greedy exchange / simulated annealing"
  math_summary: |
    Given candidate positions $\mathcal{C}$ and linearized sensing matrix $\mathbf{A}_S \in \mathbb{C}^{M^2 F \times P}$, minimize:
    $$\mu(\mathbf{A}_S) = \max_{i \neq j} \frac{|\mathbf{a}_i^H \mathbf{a}_j|}{\|\mathbf{a}_i\|_2 \|\mathbf{a}_j\|_2} \quad \text{or} \quad \kappa(\mathbf{A}_S) = \frac{\sigma_{\max}(\mathbf{A}_S)}{\sigma_{\min}(\mathbf{A}_S)} \quad \text{or} \quad \operatorname{tr}(\mathbf{I}_F(S)^{-1})$$
  params:
    - {name: objective, type: choice, default: mutual_coherence, min: null, max: null, unit: "", help: "mutual_coherence | condition_number | crb_trace"}
    - {name: n_select, type: int, default: 12, min: 2, max: 32, unit: antennas, help: "Target antenna count M"}
    - {name: method, type: choice, default: greedy_exchange, min: null, max: null, unit: "", help: "greedy_exchange | simulated_annealing"}
    - {name: n_restarts, type: int, default: 5, min: 1, max: 50, unit: "", help: "Random restarts"}
  requirements: [requires_geometry]
  min_channels: 2
  compute_cost: medium
  complexity: "O(n_restarts * M * N_cand * P^2)"
  expected_gain: "Reduces peak sidelobe levels and mutual coherence of sparse/reduced arrays vs uniform placement; enables fewer VNA switches without losing main-lobe resolution (Zhuge & Yarovoy, 2011; Gumbmann & Schmidt, 2011)."
  failure_modes: "Combinatorial local minima; ignores physical antenna footprint unless min_spacing_mm is enforced."
  validation_test: "Select M=8 antennas from N_cand=24 circular positions: verify optimized array achieves strictly lower mutual coherence and lower DAS PSLR than uniform M=8."
  psf_theory: "Returns predicted PSF (FWHM, PSLR, ISLR) directly from Gram matrix A_S^H A_S."
  pipeline_position: "Pre-acquisition experiment design feeding synthetic generator or hardware setup."
  key_references:
    - "Zhuge, X., Yarovoy, A., A Sparse Aperture MIMO-SAR-Based UWB Imaging System for Concealed Weapon Detection, IEEE TGRS, 49:509-518, 2011, DOI: 10.1109/TGRS.2010.2053038"
    - "Gumbmann, F., Schmidt, L.-P., Millimeter-Wave Imaging With Optimized Sparse Periodic Array for Short-Range Applications, IEEE TGRS, 2011, DOI: 10.1109/TGRS.2011.2164616"
  reference_code: null
  priority: 3
  effort: M

- action: new
  improves: null
  name: Compressive Sensing Random Frequency Subsampling + L1/NUFFT Reconstruction
  proposed_algorithm_id: cs_freq_subsample_l1
  category: "NEW:Array & Sampling Design"
  question_answered: "How few stepped-frequency points can I measure while reconstructing a sparse target?"
  input_lane: freq_complex
  role: regularized_inverse
  kind: image
  output_kind: qualitative_map
  regularizer: l1
  principle: "min_x 0.5 || P_Omega A x - y_Omega ||_2^2 + lambda ||x||_1 via FISTA"
  math_summary: |
    For random/jittered frequency subset $\Omega \subset \{1,\dots,F\}$ ($F_{\text{sub}} \ll F$):
    $$\hat{\mathbf{x}} = \arg\min_{\mathbf{x} \in \mathbb{C}^P} \frac{1}{2}\left\|\mathbf{P}_\Omega \mathbf{A}\mathbf{x} - \mathbf{y}_\Omega\right\|_2^2 + \lambda \|\mathbf{x}\|_1$$
    Solved via FISTA with complex soft-thresholding $\mathcal{S}_\tau(z) = \frac{z}{|z|}\max(|z|-\tau, 0)$.
  params:
    - {name: subsample_frac, type: float, default: 0.3, min: 0.05, max: 1.0, unit: "", help: "Fraction of frequency points retained"}
    - {name: lambda_l1, type: float, default: 0.05, min: 1e-5, max: 10.0, unit: "", help: "L1 penalty scaled relative to ||A^H y||_inf"}
    - {name: max_iters, type: int, default: 50, min: 10, max: 500, unit: "", help: "Maximum FISTA iterations"}
    - {name: seed, type: int, default: 42, min: 0, max: 100000, unit: "", help: "RNG seed for frequency mask"}
  requirements: [requires_complex_phase, requires_geometry]
  min_channels: 4
  compute_cost: medium
  complexity: "O(I * M * F_sub * P) or O(I * P log P) with NUFFT"
  expected_gain: "Reduces VNA sweep acquisition time by 3x-5x (retaining 20-35% of frequencies) while suppressing aliasing sidelobes for sparse targets (IEEE GRSL 2010; IEEE Access 2019)."
  failure_modes: "Degrades on dense non-sparse distributed clutter when subsample_frac < 0.2; uniform subsampling creates grating lobes."
  validation_test: "3 synthetic point scatterers at F=201 frequencies subsampled to 30% (F_sub=60): verify L1-CS recovers all 3 peaks <= 1 mm and PSLR > 15 dB better than direct backprojection."
  psf_theory: null
  pipeline_position: "Alternative to full-sweep BPA/RMA for accelerated stepped-frequency VNA acquisition."
  key_references:
    - "Compressed Sensing for Ground-Penetrating Radar, IEEE GRSL, 7:665-669, 2010, DOI: 10.1109/LGRS.2010.2045340"
    - "Compressed Sensing Radar Imaging With Magnitude Sparse Representation, IEEE Access, 2019, DOI: 10.1109/ACCESS.2019.2902445"
  reference_code: "https://github.com/flatironinstitute/finufft (Apache-2.0)"
  priority: 4
  effort: M
```

### 2.8 Small-Data ML, Physics-Guided Data Generation & Data Quality (Category C & `NEW:Data Quality`)

```yaml
- action: new
  improves: null
  name: Riemannian Covariance Tangent-Space Feature Extractor
  proposed_algorithm_id: riemannian_covariance_tangent_space
  category: C
  question_answered: what class
  input_lane: multistatic_K
  role: feature_extraction
  kind: analysis
  output_kind: features
  regularizer: diagonal_loading
  principle: "s_i = upper(log(P_ref^{-1/2} C_i P_ref^{-1/2}))"
  math_summary: |
    Form HPD/SPD covariance across frequencies $C_i = \frac{1}{F}\sum_{f=1}^F K_i(f) K_i(f)^H + \lambda I$, compute Riemannian geometric mean $P_{\text{ref}}$ minimizing $\sum_i \|\log(P^{-1/2} C_i P^{-1/2})\|_F^2$, and map to tangent space:
    $$S_i = P_{\text{ref}}^{1/2} \log(P_{\text{ref}}^{-1/2} C_i P_{\text{ref}}^{-1/2}) P_{\text{ref}}^{1/2}$$
  params:
    - {name: reg_loading, type: float, default: 1e-4, min: 1e-8, max: 1e-1, unit: "", help: "Diagonal loading for strict positive definiteness"}
    - {name: metric, type: choice, default: riemann, min: null, max: null, unit: "", help: "riemann | logeuclid | euclid"}
    - {name: use_real_embedding, type: bool, default: true, min: null, max: null, unit: "", help: "Embed complex HPD into real 2Mx2M SPD matrix"}
    - {name: freq_subband_bins, type: int, default: 1, min: 1, max: 8, unit: bands, help: "Frequency sub-bands to concatenate"}
  requirements: [requires_complex_phase, requires_multistatic]
  min_channels: 2
  compute_cost: low
  complexity: "O(N * F * M^2 + I * N * M^3)"
  expected_gain: "Accuracy +5.1 percentage points (65.1% to 70.2%) over baseline on small-sample biosignal SPD classification (Barachant et al. 2012, IEEE TBME; quantitative MWI VNA gain UNVERIFIED)."
  failure_modes: "Rank-deficient covariance when F < M (mitigated by diagonal loading); high dimensionality when M=32."
  validation_test: "40 synthetic 2-D MoM scans (homogeneous vs 10 mm inclusion, 8 antennas, 20 dB SNR): verify SPD eigenvalues > 0, affine geodesic invariance, and group-CV AUC > 0.90."
  psf_theory: null
  pipeline_position: "After calibration/background subtraction on K(f); before nested_group_cv_classifier_pipeline."
  key_references:
    - "Barachant, A., Bonnet, S., Congedo, M., Jutten, C., Multiclass Brain-Computer Interface Classification by Riemannian Geometry, IEEE TBME 59(4):920-928, 2012, DOI: 10.1109/TBME.2011.2172210"
  reference_code: "https://github.com/pyRiemann/pyRiemann (BSD-3-Clause)"
  priority: 5
  effort: S

- action: new
  improves: null
  name: Physics-Guided 2-D MoM Synthetic Data & Loss Pipeline
  proposed_algorithm_id: physics_guided_synthetic_augmentation
  category: C
  question_answered: what class / what made of
  input_lane: any
  role: preprocessing
  kind: transform
  output_kind: processed_signal
  regularizer: learned_prior
  principle: "L = L_chi(chi_hat, chi) + lambda_J L_current(J_hat, J) + lambda_E L_field(E_hat, E)"
  math_summary: |
    Generates paired $(K(f), \chi, J, E^t)$ tuples via 2-D MoM TM solver with domain randomization (Cole-Cole perturbation, antenna jitter $\delta r$, AWGN) and provides physics-guided loss (Liu et al. 2022):
    $$\mathcal{L}(\theta) = \|\hat{\chi} - \chi\|_2^2 + \lambda_J \| \hat{\chi} \odot E^t - J \|_2^2 + \lambda_E \| G_D(\hat{\chi} \odot E^t) - E^s_{\text{DOI}} \|_2^2$$
  params:
    - {name: n_samples, type: int, default: 500, min: 50, max: 10000, unit: phantoms, help: "Randomized 2-D MoM phantoms"}
    - {name: pos_jitter_mm, type: float, default: 1.5, min: 0.0, max: 5.0, unit: mm, help: "Random antenna positioning error"}
    - {name: snr_db_min, type: float, default: 10.0, min: 0.0, max: 40.0, unit: dB, help: "Minimum AWGN SNR"}
    - {name: lambda_current, type: float, default: 0.5, min: 0.0, max: 5.0, unit: "", help: "Induced-current loss weight"}
    - {name: lambda_field, type: float, default: 0.5, min: 0.0, max: 5.0, unit: "", help: "DOI scattered-field loss weight"}
  requirements: [requires_forward_model, requires_geometry, requires_torch]
  min_channels: 2
  compute_cost: high
  complexity: "O(N_samples * F * N_cells^2)"
  expected_gain: "Near-field induced-current and scattered-field losses improve reconstruction accuracy and noise robustness over contrast-only MSE (Liu et al. 2022, IEEE TCI; exact numerical delta UNVERIFIED)."
  failure_modes: "2-D TM vs 3-D measured antenna mismatch if domain randomization is omitted."
  validation_test: "Generate 100 synthetic 2-D MoM phantoms: verify reciprocity |S_ij - S_ji| < 1e-6, finite J/E^t tensors, and reproducible group IDs."
  psf_theory: null
  pipeline_position: "Offline pre-training generator feeding all PyTorch plugins."
  key_references:
    - "Liu, Z., Roy, M., Prasad, D. K., Agarwal, K., Physics-Guided Loss Functions Improve Deep Learning Performance in Inverse Scattering, IEEE TCI 8:236-245, 2022, DOI: 10.1109/TCI.2022.3158865"
    - "Diagnostics 15(8):986, 2025, DOI: 10.3390/diagnostics15080986"
  reference_code: null
  priority: 5
  effort: M

- action: new
  improves: null
  name: Sim-to-Real Transfer Learning & Domain Adaptation Wrapper
  proposed_algorithm_id: sim_to_real_domain_adaptation
  category: C
  question_answered: what class / what made of
  input_lane: any
  role: learned
  kind: analysis
  output_kind: features
  regularizer: learned_prior
  principle: "theta_real = argmin_{theta_head} L_task(D_meas) + lambda_adapt L_align(f(D_sim), f(D_meas))"
  math_summary: |
    1. Pretrain PyTorch backbone on randomized 2-D MoM synthetic dataset $\mathcal{D}_{\text{sim}}$ (500-5,000 phantoms).
    2. Fine-tune on small measured VNA cohort $\mathcal{D}_{\text{meas}}$ (20-100 scans, grouped by phantom) with frozen early layers + CORAL covariance alignment loss $\mathcal{L}_{\text{CORAL}} = \frac{1}{4d^2}\|C_{\text{sim}} - C_{\text{meas}}\|_F^2$.
  params:
    - {name: freeze_encoder_epochs, type: int, default: 10, min: 0, max: 50, unit: epochs, help: "Epochs keeping encoder frozen"}
    - {name: lr_ratio_encoder, type: float, default: 0.1, min: 0.01, max: 1.0, unit: ratio, help: "Encoder LR multiplier relative to head"}
    - {name: coral_weight, type: float, default: 0.1, min: 0.0, max: 5.0, unit: "", help: "CORAL feature alignment weight"}
  requirements: [requires_training_data, requires_torch]
  min_channels: 2
  compute_cost: medium
  complexity: "O(E_ft * N_meas * C_forward)"
  expected_gain: "Bridges simulation-to-experiment domain shift (antenna coupling, coupling liquid, hardware tolerances) in medical MWI (Diagnostics 2025; Diès et al. 2025 Sensors; exact delta UNVERIFIED)."
  failure_modes: "Negative transfer if synthetic background/band does not overlap measured VNA setup."
  validation_test: "Pretrain on 500 clean 2-D MoM phantoms; fine-tune on 30 shifted phantoms (+20% eps_b, 2 mm jitter): verify lower error than zero-shot sim and from-scratch 30-sample models."
  psf_theory: null
  pipeline_position: "Wraps physics_guided_synthetic_augmentation -> pretrained PyTorch model -> measured VNA cohort."
  key_references:
    - "Diagnostics 15(8):986, 2025, DOI: 10.3390/diagnostics15080986"
    - "Diès, A. et al., Application of Spectral Approach Combined with U-NETs for Quantitative Microwave Breast Imaging, Sensors 25(8):2450, 2025, DOI: 10.3390/s25082450"
  reference_code: null
  priority: 4
  effort: M

- action: new
  improves: null
  name: S-Parameter Passivity, Reciprocity, Causality & SNR/Drift Audit
  proposed_algorithm_id: sparam_physicality_audit
  category: "NEW:Data Quality"
  question_answered: "Are Touchstone .sNp S-parameters physically valid, causal, reciprocal, passive, and drift-free?"
  input_lane: freq_complex
  role: "NEW:data_quality"
  kind: analysis
  output_kind: "NEW:quality_report"
  regularizer: none
  principle: "sigma_max(S(f)) <= 1, ||S-S^T||_F small, Hilbert/Kramers-Kronig residual small"
  math_summary: |
    Per frequency $f$ and port matrix $S(f) \in \mathbb{C}^{M \times M}$:
    - **Passivity:** $\max_f \sigma_{\max}(S(f)) \le 1 + \tau_p$.
    - **Reciprocity:** $\max_f \|S(f) - S(f)^T\|_F / \|S(f)\|_F \le \tau_r$.
    - **Causality (Kramers-Kronig):** $\mathcal{R}_{\text{KK}} = \|\text{Im}(S_{ij}) + \mathcal{H}\{\text{Re}(S_{ij})\}\|_2 / \|S_{ij}\|_2$ on windowed uniform grid (Triverio et al. 2007).
    - **SNR:** Estimated from late-time noise floor of IFFT($S_{ij}$).
  params:
    - {name: passivity_tol, type: float, default: 1e-2, min: 1e-5, max: 0.1, unit: "", help: "Tolerance above unity singular value"}
    - {name: reciprocity_tol, type: float, default: 5e-2, min: 1e-4, max: 0.5, unit: ratio, help: "Max relative ||S - S^T||_F"}
    - {name: causality_tail_ratio, type: float, default: 0.05, min: 0.0, max: 0.5, unit: ratio, help: "Acceptable band-limited Hilbert residual"}
    - {name: snr_warn_db, type: float, default: 15.0, min: 0.0, max: 50.0, unit: dB, help: "Minimum acceptable per-channel SNR"}
  requirements: [requires_complex_phase, requires_uniform_frequency_grid]
  min_channels: 1
  compute_cost: trivial
  complexity: "O(F * M^3 + M^2 * F log F)"
  expected_gain: "Automated pre-imaging hygiene gate catching faulty cables, non-reciprocal switches, and bad VNA calibrations before inversion/ML (Triverio et al. 2007, IEEE TADVP)."
  failure_modes: "Active amplifiers intentionally violate passivity; finite bandwidth causes edge artifacts in discrete Hilbert transforms (warn rather than hard-fail)."
  validation_test: "Test on (1) synthetic reciprocal lossless 8-port MoM network (passivity <= 1.0, reciprocity < 1e-6) and (2) corrupted S*1.15 with swapped S12/S21 (both fail)."
  psf_theory: null
  pipeline_position: "First node immediately after loading .sNp Touchstone files."
  key_references:
    - "Triverio, P., Grivet-Talocia, S., Nakhla, M. S., Canavero, F. G., Achar, R., Stability, Causality, and Passivity in Electrical Interconnect Models, IEEE TADVP 30(4):795-808, 2007, DOI: 10.1109/TADVP.2007.901567"
  reference_code: "https://github.com/scikit-rf/scikit-rf (BSD-3-Clause); https://github.com/Sparamix/SQualCheck (licence UNVERIFIED)"
  priority: 5
  effort: S
```

---

## 1. Ranked Top-20 Implementation Roadmap

| Rank | `proposed_algorithm_id` | Action | Category | Priority | Effort | One-Line Reason |
|---:|---|---|---|---:|---|---|
| 1 | `sparam_physicality_audit` | `new` | `NEW:Data Quality` | 5 | S | Zero-dependency hygiene gate catching non-passive, non-reciprocal, or noisy `.sNp` sweeps before any imaging. |
| 2 | `skin_artifact_removal_har` | `improve` | D | 5 | S | +20 dB PPRR / +59 dB TAR skin-clutter suppression; unlocks realistic biomedical imaging without ideal empty-tank scans. |
| 3 | `ds_dmas_cf` | `improve` | A | 5 | S | Exact $O(M)$ speedup over naive $O(M^2)$ DMAS plus Double-Stage sidelobe and FWHM gains. |
| 4 | `pci_coherence_weighting` | `improve` | A | 5 | S | Drop-in phase/vector coherence factor (VCF/PCF/SCF) suppressing grating and sidelobes at $O(PM)$ cost. |
| 5 | `tikhonov_auto_lambda_suite` | `improve` | B | 5 | S | Eliminates manual $\lambda$ guessing via SVD-vectorized L-curve, GCV, Morozov, and UPRE. |
| 6 | `cfar_2d_ca_os` | `new` | `NEW:Detection & Decision` | 5 | S | Replaces brittle global Otsu thresholding with calibrated constant-false-alarm-rate 2-D detection. |
| 7 | `nested_group_cv_classifier_pipeline` | `improve` | C | 5 | S | Eliminates phantom/session leakage and hyperparameter selection bias across all classical ML classifiers. |
| 8 | `riemannian_covariance_tangent_space` | `new` | C | 5 | S | High-signal, small-data SPD manifold features directly from multistatic $K(f)$ with `pyRiemann` reference. |
| 9 | `laplace_gn_posterior` | `new` | `NEW:Uncertainty Quantification` | 5 | S | Instant per-pixel variance and 95% credible-interval maps directly from Born/DBIM/MR-GNI Jacobians. |
| 10 | `bootstrap_confidence_map` | `new` | `NEW:Uncertainty Quantification` | 5 | S | Model-agnostic channel/frequency resampling reliability wrapper working on every Category A and B plugin. |
| 11 | `differential_dbim_csi` | `new` | `NEW:Temporal / Differential Imaging` | 5 | S | Cancels static anatomical clutter (skull/skin) for stroke monitoring, thermal ablation, and contrast-enhanced MWI. |
| 12 | `vna_calibration_suite_skrf` | `improve` | D | 5 | M | Promotes 4 unavailable calibration placeholders (SOLT, TRL, IEEE P370 2x-Thru, AFR) to runnable `scikit-rf` plugins. |
| 13 | `mf_mr_csi` | `improve` | B | 5 | M | Upgrades CSI to frequency-hopping/multi-frequency multiplicative regularization with zero manual $\lambda$ tuning. |
| 14 | `dbim_twist` | `new` | B | 5 | M | State-of-the-art nonlinear multi-frequency biomedical tomography preserving sharp lesion boundaries. |
| 15 | `nufft_rma` | `improve` | A | 5 | M | Extends FFT-speed range migration to irregular, sparse, and cylindrical antenna apertures via FINUFFT. |
| 16 | `glrt_multistatic_detector` | `new` | `NEW:Detection & Decision` | 5 | M | Calibrated multistatic space-frequency hypothesis test with Benjamini-Hochberg FDR control. |
| 17 | `dip_mom_untrained_inversion` | `new` | B | 5 | M | First runnable PyTorch quantitative solver requiring **zero training data**, immune to distribution shift. |
| 18 | `physics_guided_synthetic_augmentation` | `new` | C | 5 | M | Unblocks every supervised PyTorch plugin (`dcs_bps_unet_inversion`, `deepnis_complex_cnn`, `complex_valued_cnn_classifier`) using the 2-D MoM solver. |
| 19 | `dcs_bps_unet_inversion` | `both` | B | 5 | M | Sub-second physics-initialized nonlinear 2-D permittivity reconstruction replacing the `hybrid_bim_cnn` placeholder. |
| 20 | `volumetric_3d_beamformer` | `new` | A | 5 | L | Breaks the 2-D ceiling with chunked 3-D DAS/DMAS/BPA and closed-form volumetric PSF for hemispherical/cylindrical arrays. |

---

## 2. Proposed Updated Taxonomy

### 2.1 New Top-Level Categories (Extending Section 2 A–D)

| # | Question | Category | Typical Output | Metrics |
|---|---|---|---|---|
| E | *Is a target statistically present above clutter?* | `NEW:Detection & Decision` | Binary/soft detection mask, test-statistic map, calibrated threshold | $P_d$, $P_{fa}$, FDR, ROC-AUC |
| F | *How confident is this image / inversion?* | `NEW:Uncertainty Quantification` | Per-pixel posterior std, credible-interval width, CV map | 95% CI coverage, calibration error, NLL |
| G | *What changed between sessions or states?* | `NEW:Temporal / Differential Imaging` | Differential contrast $\Delta\chi$, coherence time-series, SVD drift modes | $\Delta\chi$ NRMSE, localization error, coherence $\gamma$ |
| H | *How should I focus despite unknown media/motion?* | `NEW:Autofocus & Artefact Removal` | Focused S-parameters, estimated $\hat{\varepsilon}_r$, aperture phase correction | Image entropy, contrast sharpness, phase RMSE |
| I | *Where should I place antennas / sample frequencies?* | `NEW:Array & Sampling Design` | Selected antenna coordinates, frequency mask, predicted PSF | Mutual coherence $\mu$, condition number $\kappa$, CRB, PSLR |
| J | *Are my raw Touchstone S-parameters physically valid?* | `NEW:Data Quality` | Pass/fail audit report, passivity/reciprocity/causality curves, SNR | $\max\sigma_{\max}(S)$, $\|S-S^T\|_F$, KK residual, SNR (dB) |

### 2.2 New Input Lanes, Roles & Output Kinds (for `spec.py`)

| Extension Type | Proposed Identifier | One-Line Definition |
|---|---|---|
| `input_lane` | `multistatic_K_pair` | Paired baseline and current multistatic matrices `(S_ref, S_cur)`, each `[n_tx, n_rx, n_freq]`, for differential imaging. |
| `input_lane` | `multistatic_K_stack` | Longitudinal stack of multistatic scans `S_stack[n_sessions, n_tx, n_rx, n_freq]` for coherent change detection. |
| `input_lane` | `array_geometry_spec` | Candidate antenna coordinates `candidates[N_cand, 2|3]`, frequency grid `freq_grid[F]`, and ROI bounds for array design. |
| `role` | `detection` | Statistical hypothesis testing, CFAR, and clutter-adaptive thresholding. |
| `role` | `data_quality` | Automated passivity, reciprocity, causality, and SNR/drift diagnostics on Touchstone datasets. |
| `role` | `experiment_design` | Pre-acquisition antenna placement and compressive frequency sampling optimization. |
| `output_kind` | `detection_report` | Structured dict containing threshold, target $P_{fa}$/FDR, binary mask, test-statistic map, and ROC summary. |
| `output_kind` | `uncertainty_map` | Spatial map of per-pixel standard deviation, credible-interval width, or bootstrap coefficient of variation. |
| `output_kind` | `quality_report` | Structured dict of per-port/per-frequency passivity, reciprocity, Kramers-Kronig causality, and SNR flags. |

*(No new `KIND` values are required; every proposal fits cleanly into existing `"image"`, `"transform"`, `"analysis"`, or `"postprocess"`.)*

---

## 3. Recommended Multi-Algorithm Pipelines

### Pipeline 1: Clinical Breast Radar Imaging (End-to-End Qualitative + Detection)
```mermaid
flowchart LR
    A["sparam_physicality_audit<br/>(freq_complex -> quality_report)"] --> B["vna_calibration_suite_skrf<br/>(freq_complex -> freq_complex)"]
    B --> C["antenna_phase_center_comp<br/>(freq_complex -> freq_complex)"]
    C --> D["ICZT / IFFT<br/>(freq_complex -> time_traces)"]
    D --> E["skin_artifact_removal_har<br/>(time_traces -> time_traces)"]
    E --> F["ds_dmas_cf / pci_coherence_weighting<br/>(time_traces -> image)"]
    F --> G["cfar_2d_ca_os<br/>(image -> mask)"]
```

### Pipeline 2: High-Contrast Quantitative Biomedical Tomography with Uncertainty
```mermaid
flowchart LR
    A["sparam_physicality_audit<br/>(freq_complex)"] --> B["insitu_mutual_coupling_cal<br/>(multistatic_K -> multistatic_K)"]
    B --> C["lsm_factorization<br/>(multistatic_K -> support mask)"]
    C --> D["mf_mr_csi / dbim_twist<br/>(multistatic_K -> quantitative_contrast)"]
    D --> E["laplace_gn_posterior<br/>(multistatic_K + MAP -> uncertainty_map)"]
```

### Pipeline 3: Unknown-Background / Motion-Corrupted Near-Field NDT Inspection
```mermaid
flowchart LR
    A["vna_calibration_suite_skrf<br/>(freq_complex)"] --> B["SVD Clutter Projection<br/>(time_traces -> time_traces)"]
    B --> C["entropy_pga_autofocus<br/>(freq_complex -> focused freq_complex)"]
    C --> D["nufft_rma / refracted_ray_beamformer<br/>(freq_complex/time -> image)"]
    D --> E["richardson_lucy_clean<br/>(image -> deconvolved image)"]
    E --> F["clutter_adaptive_np_threshold<br/>(image -> detection_report)"]
```

### Pipeline 4: Real-Time Stroke / Thermal Ablation Time-Lapse Monitoring
```mermaid
flowchart LR
    A["sparam_physicality_audit<br/>(freq_complex)"] --> B["coherent_change_detection_svd<br/>(multistatic_K_stack -> features/trigger)"]
    B --> C["differential_dbim_csi<br/>(multistatic_K_pair -> Delta_chi image)"]
    C --> D["bootstrap_confidence_map<br/>(image -> uncertainty_map)"]
```

### Pipeline 5: Zero-Training-Data Physics-Constrained Quantitative Inversion
```mermaid
flowchart LR
    A["vna_calibration_suite_skrf<br/>(freq_complex)"] --> B["tikhonov_auto_lambda_suite<br/>(multistatic_K -> Born warm start)"]
    B --> C["dip_mom_untrained_inversion<br/>(multistatic_K -> quantitative_contrast)"]
```

### Pipeline 6: Small-Data Sim-to-Real Deep Quantitative Inversion
```mermaid
flowchart LR
    A["physics_guided_synthetic_augmentation<br/>(2-D MoM -> paired K, chi, J, Et)"] --> B["dcs_bps_unet_inversion / unrolled_som_cie_net<br/>(multistatic_K -> pretrained model)"]
    B --> C["sim_to_real_domain_adaptation<br/>(small VNA cohort -> adapted quantitative_contrast)"]
```

### Pipeline 7: Small-Sample Leakage-Free Tissue / Defect Classification
```mermaid
flowchart LR
    A["sparam_physicality_audit<br/>(freq_complex)"] --> B["insitu_mutual_coupling_cal<br/>(multistatic_K)"]
    B --> C["riemannian_covariance_tangent_space<br/>(multistatic_K -> features)"]
    C --> D["nested_group_cv_classifier_pipeline<br/>(features -> unbiased AUC/F1)"]
```

### Pipeline 8: Accelerated Sparse-Sweep VNA Acquisition & Array Design
```mermaid
flowchart LR
    A["array_design_optimizer<br/>(array_geometry_spec -> M antenna coords)"] --> B["VNA Random Freq Sweep<br/>(freq_complex, 30% freqs)"]
    B --> C["cs_freq_subsample_l1<br/>(freq_complex -> qualitative_map)"]
    C --> D["cfar_2d_ca_os<br/>(image -> mask)"]
```

---

## 4. Unverified Claims & Gaps Ledger

In strict accordance with Section 8 of the brief, no DOIs, metrics, or repository licences were fabricated. The following items could not be verified from open-access search snippets and should be checked directly against IEEE Xplore / publisher PDFs or repository `LICENSE` files before hardcoding in `mwi_lab` docstrings:

1. **Paywalled Exact Quantitative Gains (`UNVERIFIED` numbers — qualitative claims verified from abstracts):**
   - `dbim_twist` (`10.1109/TAP.2017.2679067`), `lp_banach_inversion` (`10.1109/tap.2012.2196925`), `fft_som` (`10.1109/TAP.2010.2103027`), `sbl_bayesian_inversion` CF-BCS (`10.1109/TAP.2012.2194676`), `dcs_bps_unet_inversion` (`10.1109/TGRS.2018.2869221`), `deepnis_complex_cnn` (`10.1109/TAP.2018.2885437`), `physics_guided_synthetic_augmentation` (`10.1109/TCI.2022.3158865`), `sim_to_real_domain_adaptation` (`10.3390/s25082450`), `pci_coherence_weighting` (`10.1109/TUFFC.2009.1128`), `eibmv_rcb_auto` (`10.1109/TUFFC.2010.1706`), and `richardson_lucy_clean` (`10.23919/eurad61604.2024.10734892`).
   - `riemannian_covariance_tangent_space`: the +5.1% accuracy gain (`10.1109/TBME.2011.2172210`) is verified on EEG/BCI SPD matrices, not yet benchmarked on multistatic microwave $K(f)$ datasets.
2. **Exact DOI Strings Not Returned Verbatim in Open Snippets:**
   - `IEEE Std 370-2020` (published Jan 2021; exact `10.1109/IEEESTD...` suffix `UNVERIFIED`).
   - Friedlander & Weiss (1990), *Circuits, Systems and Signal Processing* 9:272–300 (`DOI UNVERIFIED`).
   - Iglesias & Yang (2021), *Inverse Problems* 37(2):025008 (`DOI UNVERIFIED`).
   - MDPI *Electronics* 14(10):1959 (2025) URL verified (`https://www.mdpi.com/2079-9292/14/10/1959`), exact DOI string `UNVERIFIED`.
   - `DPDCNet` (Qwen #33): primary peer-reviewed paper and DOI could not be verified.
3. **Open-Source Repository Licences (`UNVERIFIED`):**
   - `https://github.com/TUDsun/Alt-CC-INR`, `https://github.com/alexgdebeer/GeothermalEnsembleMethods`, `https://github.com/swing-research/scattering_injective_prior`, and `https://github.com/Sparamix/SQualCheck` were verified as live URLs, but their exact SPDX licence files could not be read directly (`scikit-rf`, `scikit-learn`, `pyRiemann` are verified `BSD-3-Clause`; `finufft` is verified `Apache-2.0`).
