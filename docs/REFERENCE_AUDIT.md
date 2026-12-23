# Reference Audit — `Qwen algorithms Explanation.md`

This document audits the primary specification [`Qwen algorithms Explanation.md`](../md%20files/Qwen%20algorithms%20Explanation.md) as required by Section 2 & Section 3 of `antigravity_master_prompt.md`. All **39 original algorithms** are catalogued with their exact original numbering, names, domains, data requirements, limitations, discrepancies found in the source text, and implementation status in `mwi_lab`.

---

## 1. Summary of Audit Findings & Discrepancies Logged

In accordance with Scientific Integrity Rule #10 (*"Do not silently alter questionable mathematical expressions; log the discrepancy and implement only a defensible formulation"*), the following issues were identified in `Qwen algorithms Explanation.md`:

| Location | Subject | Issue / Discrepancy Identified | Defensible Implementation in `mwi_lab` |
|---|---|---|---|
| Lines 372, 1224 | **#25 PCA** | Source taxonomy misclassified PCA as *supervised*; `Qwen algorithms Explanation.md` explicitly flags it as **unsupervised**. | Implemented as unsupervised dimensionality reduction (`algorithms/features/pca.py`). |
| Lines 373, 648 | **SMR Definition** | Source papers vary on whether clutter mean is computed over the full image or phantom-minus-target mask. | `metrics/evaluation.py` computes clutter strictly over the clutter mask (`phantom_mask & ~target_mask`) and prints the exact formula alongside every value. |
| Lines 374, 649 | **SCR Log Convention** | `[R1]` uses $20\log_{10}(S_{\max}/C_{\max})$ (amplitude) whereas `[R3]` uses $10\log_{10}(\max I_t / \max I_b)$ (intensity/power). Comparing raw dB numbers across conventions is invalid. | `metrics/evaluation.py` exposes explicit `convention="amplitude_20log10"` vs `"power_10log10"` and displays the exact formula in all outputs and UI tables. |
| Lines 375, 1382 | **#38 Dual-Channel Scale-Adaptive Clutter Suppression** | Source taxonomy entry mixes in unrelated "White Blood Cell morphological features" text and cites unverified claims (`[R65]` missing from bibliography). | Marked `partial` / `requires_training_data` as a conceptual multi-scale dual-branch clutter suppressor; no fabricated pre-trained claims. |
| Lines 376, 902 | **#4 MVDR-Capon Complexity** | Naive cost is $\mathcal{O}(M^3)$ per pixel; reducible to $\mathcal{O}(M^2)$ via Cholesky/recursive updates. | Implemented using regularized Cholesky linear solves (`np.linalg.solve` / `scipy.linalg.cho_solve`) with diagonal loading, spatial smoothing, and forward-backward averaging. |
| Line 1354 | **#36 MICF-DMAS ICF Formula** | Written as $\frac{\sum_n (\mathrm{win}_{ij}(n)[s_{ij,e}(n)+s_{ml,e}(n)])^2}{\sum_n (s_{ij,e}^2(n)+s_{ml,e}^2(n))}$. Missing factor of $2$ in the denominator if bounded in $[0,1]$ (since $(a+b)^2 \le 2(a^2+b^2)$), and $\mathrm{win}_{ij}(n)$ notation is ambiguous across pairs $(ij, ml)$. | Implemented with normalized denominator $2\sum_n(s_{ij,e}^2 + s_{ml,e}^2) + \epsilon$ using the union/joint Otsu-detected echo window so $\text{ICF} \in [0,1]$, with log-product stability guards against underflow. |
| Lines 874–887 | **#3 itDAS / itDMAS** | MLEM multiplicative ratio $\frac{D}{\hat{\mathbf{F}}[I^{(n)}]}$ requires strictly non-negative data $D$ (signal envelope/energy) and a floor $\epsilon$ to prevent division by zero. Furthermore, `itDMAS` uses DMAS in $\hat{\mathbf{B}}[\cdot]$, which can produce negative values for RF signals and break MLEM positivity. | Implemented using nonnegative envelope/energy traces for $D$, zero-clipping / positivity floor (`np.maximum(..., eps)`) on $\hat{\mathbf{F}}[I^{(n)}]$ and $\hat{\mathbf{B}}[\cdot]$, and precomputed delay interpolation operators. |
| Lines 796–806 | **#1 DAS Snippet** | Reference snippet indexes `i0` without masking out-of-range delays ($\tau < t_0$ or $\tau > t_{\max}$) and squares `(np.sum(...))**2` directly, which yields complex values if traces are complex. | Implemented with explicit out-of-bounds delay masking (`valid = (tau >= t[0]) & (tau <= t[-1])`) and `np.abs(sum)**2` when input is complex. |
| Lines 501–522 | **§1.5 `sparam_to_time` Snippet** | Lowpass mode uses `Sw[..., 0]` as DC without DC extrapolation, omits uniformity/harmonic-grid checks, and scales `ifft` asymmetrically between modes. | `preprocessing/time_conversion.py` strictly validates frequency ascending order, uniformity, and harmonic-grid compliance ($f_0 \approx n \Delta f$) before allowing lowpass mode, refusing invalid inputs with explicit diagnostics. |
| Line 49 vs 87/915 | **Time-Harmonic Convention** | Uses $e^{+j\omega t}$ throughout (outgoing propagation $e^{-jkR}$, matched filter/backpropagation $e^{+jkR}$, 2D scalar Green's function $\frac{-j}{4}H_0^{(2)}(k_b R)$). | All frequency-domain forward models, BPA, Born/Rytov, CSI, MR-GNI, Huygens, and TR-MUSIC enforce $e^{+j\omega t}$ consistently. |
| Line 141, 69 | **Minor Typos** | Line 141 has `$\lambda_{\min}2$` (missing `/`); line 69 has stray character `ة`. | Noted only; physics uses $\lambda_{\min}/2$. |
| Lines 1376, 1381, 1596 | **Bibliography Truncation** | `Qwen algorithms Explanation.md` truncates mid-URL at `[R63]` (`https://www.cambridge.org/core/journals/inter`), and cites `[R64]` (2 mm UWB CMI) and `[R65]` (Dual-Channel Scale-Adaptive Clutter Suppression) without bibliography entries. | Logged as incomplete citations; core concepts still documented clearly. |

---

## 2. Complete Registry of the 39 Original Algorithms

| # | Original Name | Domain | Adaptivity / Class | Primary Input Data | External Requirements | Implementation Status in `mwi_lab` |
|---|---|---|---|---|---|---|
| 1 | Delay-and-Sum (DAS) Beamforming | Time | Data-independent (Adjoint) | `time_signals` + geometry + $v$ | None | `implemented` (Phase 1) |
| 2 | Delay-Multiply-And-Sum (DMAS) Beamforming | Time | Data-independent (Pairwise coherent) | `time_signals` (RF/complex preferred) + geometry + $v$ | None | `implemented` (Phase 1; includes F-DMAS) |
| 3 | Iterative Delay-and-Sum (itDAS) / Iterative DMAS (itDMAS) | Time | Iterative (MLEM deconvolution) | `time_signals` (nonnegative envelope/energy) + geometry + $v$ | None | `implemented` (Phase 3) |
| 4 | Minimum Variance (MVDR-Capon) Beamforming | Time / Multistatic | Data-adaptive | Multistatic / multichannel delayed snapshots + geometry + $v$ | Multi-channel snapshots | `implemented` (Phase 1) |
| 5 | Backprojection Algorithm (BPA) | Frequency or Time | Data-independent (Matched filter) | Complex `S` + `frequencies` + geometry + $v$ | Phase-coherent data | `implemented` (Phase 1) |
| 6 | Born / Rytov Approximations | Frequency | Linearized model-based | Complex scattered `S` + background + geometry | Homogeneous/known background Green's operator | `implemented` (Phase 3) |
| 7 | Contrast Source Inversion (CSI) | Frequency / Multistatic | Nonlinear iterative | Calibrated multistatic scattered `S` + Tx/Rx geometry + background | 2D TM Green's forward operator (`mwi_lab` built-in 2D MoM/Green's operator) | `implemented` (Phase 3, gated on multistatic + forward model) |
| 8 | Multiplicative Regularized Gauss-Newton Inversion (MR-GNI) | Frequency / Multistatic | Nonlinear iterative | Calibrated multistatic scattered `S` + background | Differentiable forward solver + Jacobian | `implemented` (Phase 3, gated on multistatic + forward model) |
| 9 | Level Set Method | Frequency / Multistatic | Nonlinear shape-based iterative | Calibrated multistatic scattered `S` + known $\chi_{\text{in}}, \chi_{\text{out}}$ | Forward + adjoint solver + initial contour | `implemented` (Phase 3, gated on forward model + contrast priors) |
| 10 | Artificial Neural Network (ANN) Direct Inversion | Frequency / Multistatic | Learning-based (MLP) | Complex scattered `S` matrix | Pre-matched training dataset `(S, permittivity_map)` | `requires_training_data` (Phase 4 architecture + trainer provided) |
| 11 | Hybrid BIM-CNN Inversion | Frequency / Multistatic | Physics + Learning hybrid | Calibrated scattered `S` $\to$ BIM $\to$ CNN | Forward model + training dataset | `requires_training_data` (Phase 4 architecture + trainer provided) |
| 12 | Range Migration Algorithm (RMA) | Frequency (uniform planar grid) | Fourier / Stolt migration | Complex `S` on uniform rectilinear aperture & uniform $f$ | Uniform planar grid | `implemented` (Phase 3, gated on planar grid) |
| 13 | Microwave Antenna Holography | Frequency (far-field angular grid) | Fourier aperture inversion | Complex far-field pattern $F(u,v)$ + phase reference | Angular scan grid $(u,v)$ | `implemented` (Phase 3, gated on angular scan metadata) |
| 14 | Direct Inversion (Adjoint Operator) | Frequency or Time | Linear adjoint $\mathbf{A}^H\mathbf{d}$ | Complex `S` or `time_signals` + forward operator $\mathbf{A}$ | Linear forward operator | `implemented` (Phase 3) |
| 15 | Huygens' Principle (HP) Based Reconstruction | Frequency | Field equivalence backpropagation | Complex `S` on closed/cylindrical surface + background $k_b$ | Background Green's function | `implemented` (Phase 3) |
| 16 | Truncated Singular-Value Decomposition (TSVD) | Frequency | Regularized linear inverse / DoF analysis | Linear forward operator $\mathbf{A}$ (+ optional `S`) | Linear forward operator | `implemented` (Phase 3) |
| 17 | Time-Domain Reflectometry (TDR) | Time (from $S_{11}$) | Metrology / 1D profiling | Calibrated $S_{11}(f)$ (harmonic grid for step mode) | Reference plane / $t_0$ | `implemented` (Phase 1 preprocessing/metrology) |
| 18 | Time Domain Gating (TDG) | Time $\leftrightarrow$ Frequency | Metrology / Clutter filtering | Complex `S(f)` or `time_signals` | Gate window bounds | `implemented` (Phase 1) |
| 19 | Pulse Compression | Time / Frequency | Matched filtering | Signal + reference waveform / chirp | Reference pulse (or stepped-freq IFFT) | `implemented` (Phase 1/4) |
| 20 | SOLT Calibration | Frequency | Metrology (12/8-term error box) | Raw DUT + Short, Open, Load, Thru measurements | Measured S/O/L/T standards + kit definitions | `requires_external_standards` (Phase 1 solver via `scikit-rf` implemented & gated) |
| 21 | TRL Calibration | Frequency | Metrology (eigenvalue error box) | Raw DUT + Thru, Reflect, Line(s) measurements | Measured T/R/L standards | `requires_external_standards` (Phase 1 solver via `scikit-rf` implemented & gated) |
| 22 | Time-Domain Gating (for De-embedding) | Time $\leftrightarrow$ Frequency | Partial-info de-embedding | Complex 2-port `S` + gate span | >100 ps separation between fixture and DUT | `implemented` (Phase 1) |
| 23 | 2x-Thru De-embedding | Frequency | Fixture bisection | Fixture-DUT-Fixture `S` + 2x-Thru `S` | Measured 2x-Thru standard | `requires_external_standards` (Phase 1 IEEE P370 solver via `scikit-rf` implemented & gated) |
| 24 | Automatic Fixture Removal (AFR) | Frequency | TDR + 2x-Thru bisection | Fixture-DUT-Fixture `S` + 1x-Thru (symmetric) | Measured thru + symmetry assumption | `requires_external_standards` (Phase 1 gated solver) |
| 25 | Principal Component Analysis (PCA) | Feature / Image / Signal | Unsupervised linear projection | Matrix of samples $\times$ features/pixels | Multiple samples for fitting | `implemented` (Phase 4) |
| 26 | Kernel Principal Component Analysis (KPCA) | Feature / Image / Signal | Unsupervised nonlinear projection | Matrix of samples $\times$ features | Multiple samples for fitting | `implemented` (Phase 4) |
| 27 | Wavelet Scattering-Denoising | Time / Spectrogram | Fixed filterbank / DWT thresholding | 1D traces or 2D maps | None for denoising; labels only if downstream classifier used | `implemented` (Phase 4) |
| 28 | Cyclostationarity Analysis | Slow-time / Signal | Second-order cyclic spectrum | Slow-time / modulated signal sequences | Multiple time frames / chirps | `implemented` (Phase 4) |
| 29 | Adaptive Thresholding Masking | Image / Spectrogram | Unsupervised ROI masking (Otsu) | 2D intensity/magnitude maps | None | `implemented` (Phase 1/4) |
| 30 | Convolutional Neural Networks (CNNs) | Image (2D/3D) | Supervised deep learning | Reconstructed images / spectrograms + labels | Labeled training dataset (group-split) | `requires_training_data` (Phase 4 PyTorch trainer/inference) |
| 31 | Recurrent Neural Networks (RNNs)-LSTMs | Time / Frame sequences | Supervised sequence DL | Multi-frame radar/time sequences + labels | Labeled sequence dataset | `requires_training_data` (Phase 4 PyTorch trainer/inference) |
| 32 | Physics-Informed Latent Diffusion Model | Frequency / Multistatic | Generative DL + forward verification | Multistatic scattered `S` + Tx coords | Large training set + forward solver | `requires_training_data` (Phase 4 conditional sampler + forward-consistency selector) |
| 33 | End-to-End Denoising Classifier (DPDCNet) | Time / I-Q / Spectrogram | Joint denoise + classify DL | Noisy/clean pairs + class labels | Paired noisy/clean training dataset + labels | `requires_training_data` (Phase 4 PyTorch trainer/inference) |
| 34 | Simple Time-Gating | Time | Clutter removal | `time_signals` | Gate start/stop times | `implemented` (Phase 1) |
| 35 | Subspace Projection (e.g., MUSIC) | Frequency / Multistatic | Subspace clutter removal & super-res localization | Multistatic matrix `K(f)` (for TR-MUSIC) or `X` (for SVD clutter removal) | Multistatic data + background $k_b$ for TR-MUSIC | `implemented` (Phase 1) |
| 36 | Coherence Factor-based Filtering (CF-DAS, MICF-DMAS) | Time | Coherence-weighted beamforming | `time_signals` + geometry + $v$ | None | `implemented` (Phase 1) |
| 37 | Background Subtraction | Time or Frequency | Reference / mean clutter removal | Multi-channel `S` or `time_signals` (+ optional empty reference) | Empty reference OR rotational symmetry | `implemented` (Phase 1) |
| 38 | Dual-Channel Scale-Adaptive Clutter Suppression | Image / Time | Learned multi-scale clutter suppression | Dual-scale input signals/images | Training dataset (citation mismatch flagged) | `partial` / `requires_training_data` (Phase 4 architecture) |
| 39 | Self-Adaptive Filter (Wavelet-based Denoising) | Time | Wavelet + LMS/NLMS adaptive filtering | 1D `time_signals` | None | `implemented` (Phase 4) |

---

## 3. Additions Beyond the 39 Original Methods

Per Section 4 of `antigravity_master_prompt.md`, the following extensions are incorporated **alongside** (never replacing) the 39 methods:
- **Beamforming & Radar:** Weighted DAS, Adaptive DAS, F-DMAS, Generalized Coherence Factor (GCF), Robust Capon, MAMI, Fast Factorized Backprojection (where practical), SAR Autofocus, Matched Filtering, CLEAN, Time-Reversal Imaging.
- **Inverse Scattering:** Tikhonov Regularization, L1 Regularization, Total Variation (TV) Regularization, Orthogonal Matching Pursuit (OMP), ISTA, FISTA, Wiener Deconvolution.
- **Signal Processing:** Hilbert Transform & Envelope, STFT, Spectrogram, CWT, DWT, Wavelet Denoising, Group Delay, Phase Unwrapping, Frequency-Dependent Attenuation, NMF, RPCA, Statistical Feature Extraction.
- **Clutter & Anomaly:** Rotational Differential Subtraction, SVD Subspace Projection, RPCA Clutter Separation, Isolation Forest, Statistical Anomaly Detection.
- **ML/DL:** SVM, Random Forest, XGBoost (optional), K-Means, GMM, 1D/2D CNN, Autoencoder, Denoising Autoencoder, U-Net, Hybrid PINN.

---

## 4. Feature 1 — Tissue Dielectric Library (added 2026-12-17)

| Item | Source used | Verification status |
|---|---|---|
| 4-term Cole-Cole equation `eps* = eps_inf + Σ Δ_n/(1+(jωτ_n)^(1-α_n)) + σ_i/(jωε0)` | Gabriel, Lau & Gabriel, *Phys. Med. Biol.* 41 (1996) 2271, eq. 3 | Standard form; consistent with exp(+jωt) (Im eps* ≤ 0). |
| Gabriel parameter table (skin dry/wet, fat, muscle, blood, bone cortical/cancellous, brain grey/white, liver, lung inflated, breast fat) | Gabriel 1996 Table 1, **transcribed from memory, not from the PDF** | **Partially verified.** Muscle, fat, blood and dry skin reproduce the IFAC-CNR calculator values (also recalled, not fetched) to < 0.02 % at 1 GHz, and muscle and fat at 2.45 GHz too (tested in `test_feature1_tissue.py`). The two independent recollections agree, which is strong evidence, but it is still not a check against the primary source. **Liver, lung, bone, brain white and breast fat are not cross-checked** — compare them with the paper or the IFAC site before you publish. |
| Breast adipose / glandular / malignant single-pole Cole-Cole medians | Lazebnik et al., *Phys. Med. Biol.* 52 (2007) 6093, median fits (0.5–20 GHz) | **Not verified against the paper.** Values: adipose (group 1) ε∞=3.140, Δε=1.708, τ=14.65 ps, α=0.233, σ=0.036; glandular (group 3) 7.821, 41.48, 10.66 ps, 0.047, 0.713; malignant 6.749, 50.09, 10.50 ps, 0.051, 0.794. The adipose α (0.233) is the least certain value. The qualitative result (tumour/adipose contrast ~10:1, tumour/glandular ≤ 1.3:1) is reproduced and tested. |
| Pure water Debye, 25 °C (ε_s=78.36, ε∞=5.2, τ=8.27 ps) | Kaatze, *J. Chem. Eng. Data* 34 (1989) 371 | From memory. Gives ε′≈77.2, σ≈1.25 S/m at 2.45 GHz, which is consistent with commonly quoted values. |
| Maxwell Garnett and symmetric Bruggeman (spheres) | Sihvola, *Electromagnetic Mixing Formulas and Applications*, IEE 1999 | Equation numbers cited in the docstrings are approximate. The physics is checked by tests: limits at f=0 and 1, Bruggeman symmetry, dilute-limit agreement, Hashin–Shtrikman bounds. |
| Temperature hook | — | **No tissue-specific coefficients are shipped** because published values vary by tissue and band. Defaults are 0 (identity), and the user supplies c_eps and c_sigma. |
| Fresnel (tangential E, impedance form) and multilayer impedance recursion | Balanis, *Advanced Engineering Electromagnetics*; Orfanidis, *Electromagnetic Waves and Antennas* | Verified by known answers: normal incidence (n1−n2)/(n1+n2), Brewster angle, total internal reflection, quarter-wave match (Γ=0), half-wave absentee layer. The TM coefficient here is the **tangential-E** ratio, so it equals TE at normal incidence. Some texts use the H-field convention, which flips the sign. |
| Dispersion compensation `H(f)=exp(+j(β−ω/v)L_ref)·exp(+αL_ref)` | Reference-range approximation, in the spirit of Bond et al., *IEEE TAP* 51(8) 2003 | Exact only at L = L_ref; first-order elsewhere. The gain is capped (default 40 dB). In tests it improves focus (peak/mean) by ~12–35 % on a dispersive synthetic case; localisation was already exact without it. |
| Tissue reflectivity of point targets (`PointScatterer.tissue`) | Heuristic: normal-incidence Fresnel Γ(f) | **Heuristic, not a scattering cross-section.** It is labelled as such in the dataset's `physical_assumptions`. |

---

## 5. Changed maths: background subtraction and 1-port SOL (2026-12-23)

| Item | Definition now used | Verification status |
|---|---|---|
| Rotational differential | Channels grouped by d = (rx − tx) mod N; `S[t,r] − S[(t+Δ) mod N, (r+Δ) mod N]`. Channels without a partner are dropped. | Assumes an evenly spaced, numbered ring (warned otherwise). Checked element-wise in `test_vna_workflow.py`. Leaves a negative ghost rotated by Δ. |
| Rotation mean | Channel minus the mean of its spacing group. | Removes a centred target. |
| Spatial average (frequency) | Mean over measured pairs only; unmeasured cells stay empty. | Tested. |
| Empty scan | `S_target − S_empty`, matched by (Tx, Rx) antenna label; interpolation only inside the reference band. | Demo scan reproduces the clutter-free simulation. Not checked on measured hardware data. |
| 1-port SOL | 3-term model `S_m = e00 + e10e01·Γ/(1 − e11·Γ)`, solved per frequency, applied to every measured Tx = Rx channel. | Ideal standards return the input. |

