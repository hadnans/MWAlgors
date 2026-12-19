---
title: "mwi_lab Complete Algorithm Study Guide"
aliases:
  - "MWI Lab Study Guide"
  - "Microwave Imaging Algorithms Compendium"
tags:
  - microwave-imaging
  - mwi-lab
  - inverse-scattering
  - radar-beamforming
  - vna-metrology
  - study-guide
created: 2026-12-19
status: active
---

# `mwi_lab` Complete Algorithm Study Guide

> [!abstract] How to Use This Study Guide
> This Obsidian handbook explains **every algorithm in `mwi_lab`**—both the **54 currently implemented / placeholder algorithms** and the **30+ new and upgraded algorithms** from the deep research roadmap. Each entry is written for deep conceptual understanding: physical intuition, core math, key tuning knobs, when to trust it, and when it breaks.
>
> **Status Badges:**
> - `Implemented` — Currently runnable in `mwi_lab`
> - `Upgrade` — Peer-reviewed improvement to an existing plugin
> - `Planned / New` — Newly proposed algorithm or category
> - `Placeholder` — Exists as `unavailable` in `mwi_lab` (with recommended replacement)

---

## 0. The Big Picture: How Data Flows Through `mwi_lab`

Microwave imaging with a Vector Network Analyzer (VNA) and an $M$-antenna array measures complex scattering parameters $S_{pq}(f)$ across frequency $f \in [0.5, 12]\,\text{GHz}$. Depending on **what question you are asking**, `mwi_lab` routes your data into specialized **input lanes**:

```mermaid
flowchart TD
    VNA["Raw VNA Touchstone (.sNp)"] --> DQ["Data Quality & Calibration<br/>(freq_complex)"]
    DQ -->|"IFFT / ICZT"| TT["Time-Domain Echoes<br/>(time_traces)"]
    DQ -->|"Full Tx x Rx Matrix"| MK["Multistatic Matrix K(f)<br/>(multistatic_K)"]
    DQ -->|"Direct Freq Domain"| FC["Frequency Imaging<br/>(freq_complex)"]
    TT --> IMG["Qualitative Energy Map<br/>(image)"]
    FC --> IMG
    MK --> QNT["Quantitative Permittivity Map<br/>(image / quantitative_contrast)"]
    IMG --> DET["Post-Processing, CFAR & Detection<br/>(mask / detection_report)"]
    QNT --> UQ["Uncertainty Quantification<br/>(uncertainty_map)"]
    MK --> FEAT["Features & Classification<br/>(features)"]
```

> [!info] Physical Resolution vs. Zero-Padding
> Never confuse **grid spacing** with **physical resolution**. Zero-padding an IFFT makes curves look smoother, but range resolution is strictly governed by bandwidth $B$:
> $$\Delta R = \frac{c}{2 B \sqrt{\varepsilon_r}}$$
> Cross-range (lateral) resolution is governed by center wavelength $\lambda_c$ and angular aperture $\theta_{\max}$:
> $$\Delta x \approx \frac{\lambda_c}{2 \sin(\theta_{\max}/2)}$$

---

## Category A — Qualitative Radar & Beamforming (*"Where is it?"*)

Qualitative imaging asks **where** scatterers are located by coherently focusing reflected energy back to candidate pixels $\mathbf{r}$. It is fast, robust, and does not require a full-wave nonlinear forward solver, but its output is an **energy/reflectivity map**, not true permittivity $\varepsilon_r$.

### 1. Delay-and-Sum Family (`time_traces`)

#### [[DAS]] — Delay-and-Sum `Implemented`
- **Physical Intuition:** Imagine shouting in a room and listening with $M$ microphones. If you shift each microphone's recording by the exact round-trip travel time $\tau_m(\mathbf{r})$ to point $\mathbf{r}$ and add them up, echoes from $\mathbf{r}$ add **constructively**, while echoes from elsewhere smear out.
- **Core Math:**
  $$I_{\text{DAS}}(\mathbf{r}) = \left| \sum_{m=1}^{M} w_m(\mathbf{r})\, s_m\!\left(\tau_m(\mathbf{r})\right) \right|^2, \qquad \tau_m(\mathbf{r}) = \frac{\|\mathbf{r}_{\text{tx},m} - \mathbf{r}\|_2 + \|\mathbf{r} - \mathbf{r}_{\text{rx},m}\|_2}{v_b}$$
- **Knobs:** Channel weighting $w_m$ (geometric spreading compensation), tissue attenuation factor $\alpha$.
- **Trade-offs:** Rock-solid baseline and linear PSF, but suffers from wide mainlobes and high sidelobes under sparse arrays.

#### [[Weighted-DAS]] & [[Iterative-DAS]] `Implemented`
- **Physical Intuition:** **Weighted DAS** applies distance/path-loss or coherence weights so deep targets aren't drowned out by shallow ones. **Iterative DAS** iteratively updates a reflectivity estimate by comparing forward-synthesized echoes to measured echoes (similar to Landweber iteration in the time domain).
- **When to Use:** Deep biological tissue where exponential loss attenuates late echoes by 20–40 dB.

#### [[DMAS]] & [[Filtered-DMAS]] — Delay-Multiply-and-Sum `Implemented`
- **Physical Intuition:** Instead of just adding delayed channels, **DMAS** multiplies every pair of channels $(i, j)$ together before summing. If a target is truly at $\mathbf{r}$, all pairs are in-phase and multiply to a strong positive value; random clutter/noise multiplies to near-zero. Because multiplying two signals at $f_0$ creates DC and $2f_0$ harmonics, **Filtered DMAS (F-DMAS)** applies a bandpass filter around $2f_0$.
- **Core Math:**
  $$y_{\text{DMAS}}(\mathbf{r}) = \sum_{i=1}^{M-1}\sum_{j=i+1}^{M} \operatorname{sgn}(x_i x_j)\sqrt{|x_i x_j|}$$
- **Failure Modes:** Nonlinear multiplication suppresses weak scatterers sitting next to a very bright reflector, and naive loops cost $O(P M^2)$.

#### [[DS-DMAS-CF]] — Fast $O(M)$ & Double-Stage DMAS `Upgrade`
- **Physical Intuition:** Algebraically rewrites the $O(M^2)$ pairwise sum into an exact $O(M)$ identity, then optionally runs a **second DMAS stage** on coherent sub-sums to crush sidelobes further.
- **Core Math:**
  $$y_{\text{DMAS}} = \frac{1}{2}\left[\left(\sum_{m=1}^{M} y_m\right)^2 - \sum_{m=1}^{M} y_m^2\right], \quad y_m = \operatorname{sgn}(x_m)\sqrt{|x_m|}$$
- **Why Upgrade:** Exact mathematical equivalence to naive DMAS at $O(M)$ cost; DS-DMAS improves SNR, FWHM, and contrast ratio over single-stage DMAS (`DOI: 10.1016/j.ultrasmedbio.2017.10.020`).

#### [[CF-DAS]], [[GCF-DAS]], [[MICF-DMAS]] & [[PCI-Coherence-Weighting]] `Implemented` + `Upgrade`
- **Physical Intuition:** A **Coherence Factor (CF)** measures how well all channels agree at pixel $\mathbf{r}$ by taking the ratio of coherent sum power to incoherent sum power. **Generalized CF (GCF)** widens the low-frequency spatial passband; **MICF-DMAS** pairs DMAS with mutual-information/coherence weighting. The new **Phase / Sign / Vector Coherence Factors (PCF, SCF, VCF)** ignore amplitude entirely and measure pure **phase alignment** across channels.
- **Core Math:**
  $$\text{CF}(\mathbf{r}) = \frac{\left|\sum_m s_m(\tau_m)\right|^2}{M \sum_m |s_m(\tau_m)|^2}, \qquad \text{VCF}(\mathbf{r}) = \left|\frac{1}{M}\sum_{m=1}^{M} \frac{z_m(\mathbf{r})}{|z_m(\mathbf{r})|+\epsilon}\right|^p$$
- **Warning:**
  > [!warning] Velocity Sensitivity
  > Phase-coherence weights (`PCF`/`SCF`/`VCF`) sharply penalize even small delay errors. Always run autofocus or accurate background velocity estimation before cranking exponent $p > 1$.

### 2. Adaptive & Space-Time Beamformers

#### [[MVDR-Capon]], [[Robust-Capon]] & [[EIBMV-RCB]] `Implemented` + `Upgrade`
- **Physical Intuition:** Instead of fixed DAS weights, **MVDR (Capon)** computes data-adaptive weights $\mathbf{w}$ at every pixel that pass signals from $\mathbf{r}$ with unit gain while placing deep **nulls** directly on interfering clutter directions. Because plain MVDR cancels the true target whenever velocity or antenna position is slightly wrong, **Robust Capon (RCB)** constrains the steering-vector error $\|\hat{\mathbf{a}} - \mathbf{a}_0\|^2 \le \epsilon$, and **Eigenspace-Based MVDR (EIBMV)** projects $\mathbf{w}$ onto the dominant signal subspace $\mathbf{E}_s$.
- **Core Math:**
  $$\mathbf{w}_{\text{MV}} = \frac{(\hat{\mathbf{R}} + \gamma \mathbf{I})^{-1}\mathbf{a}_0}{\mathbf{a}_0^H (\hat{\mathbf{R}} + \gamma \mathbf{I})^{-1}\mathbf{a}_0}, \qquad \mathbf{w}_{\text{EIBMV}} = \mathbf{E}_s \mathbf{E}_s^H \mathbf{w}_{\text{MV}}$$
- **References:** `DOI: 10.1109/TSP.2003.812831`, `DOI: 10.1109/TUFFC.2010.1706`.

#### [[MIST-Beamformer]] — Microwave Imaging via Space-Time Beamforming `Planned / New`
- **Physical Intuition:** Biological tissues are dispersive (higher frequencies attenuate faster and travel at different speeds). **MIST** designs a custom multi-tap FIR filter for each antenna at each focal pixel so that broadband dispersed echoes re-compress into a single crisp pulse at $\mathbf{r}$ while attenuating off-focus clutter by $>20\,\text{dB}$ (`DOI: 10.1109/TAP.2003.815446`).

### 3. Frequency-Domain, Migration, Subspace & 3-D Imaging

#### [[BPA]] & [[Dispersion-Aware-BPA]] — Backprojection Algorithm `Implemented`
- **Physical Intuition:** The frequency-domain twin of DAS. Instead of converting to time first, BPA multiplies each frequency measurement $S_{mn}(f)$ by the exact conjugate phase $\exp(+j k(f) R_{mn}(\mathbf{r}))$ and sums over all frequencies and channels. **Dispersion-Aware BPA** replaces constant $k(f) = 2\pi f / v$ with the complex Debye/Cole-Cole wavenumber $k(f) = \beta(f) - j\alpha(f)$ to compensate tissue dispersion and loss.

#### [[RMA]] & [[NUFFT-RMA]] — Range Migration / Stolt Migration `Implemented` + `Upgrade`
- **Physical Intuition:** By transforming a planar or cylindrical aperture into spatial frequencies $(k_x, k_y)$ and mapping temporal frequency $\omega$ onto depth wavenumber $k_z = \sqrt{4k^2 - k_x^2 - k_y^2}$ (Stolt interpolation), RMA reconstructs an entire 2-D/3-D image with a single 3-D IFFT in milliseconds. The **NUFFT-RMA** upgrade uses Type-1/Type-3 Non-Uniform FFTs (`finufft`) so irregular, sparse, and cylindrical arrays get FFT speed without grid-interpolation artifacts (`DOI: 10.1109/22.942570`, `DOI: 10.1109/TGRS.2010.2053038`).

#### [[Huygens-Principle]] & [[Adjoint-Direct-Inversion]] `Implemented`
- **Physical Intuition:** **Huygens-Principle** backpropagates measured boundary fields inward using the free-space Green's function $G(\mathbf{r}, \mathbf{r}_m)$ as secondary sources. **Adjoint Inversion** applies the Hermitian transpose $A^H \mathbf{y}$ of the linearized multistatic scattering operator—mathematically the single-step matched filter of tomography.

#### [[TR-MUSIC]] & [[MF-TR-MUSIC-DORT]] — Subspace Super-Resolution `Implemented` + `Upgrade`
- **Physical Intuition:** Take the SVD of the multistatic matrix $K(f) = U\Sigma V^H$. If there are $K < M$ point scatterers, only $K$ singular vectors span the **signal subspace**; the remaining $M - K$ vectors form the **noise subspace** $U_n$, which is orthogonal to the Green's function steering vector $\mathbf{g}(\mathbf{r})$ *only* at the true scatterer locations. Plotting $1 / \|U_n^H \mathbf{g}(\mathbf{r})\|^2$ produces razor-sharp sub-wavelength peaks ($\sim 0.4\lambda$). **Multi-Frequency TR-MUSIC** averages across frequencies with automatic MDL/AIC rank selection to kill single-frequency ghosts; **DORT** backpropagates each individual singular vector to focus selectively on one target at a time (`DOI: 10.1109/TAP.2005.846723`).

#### [[Volumetric-3D-Beamformer]] — 3-D DAS / DMAS / BPA `Planned / New`
- **Physical Intuition:** Extends delay focusing to 3-D voxels $(x, y, z)$ in memory-safe $z$-chunks for hemispherical and cylindrical arrays, eliminating out-of-plane ghosting and providing a closed-form 3-D volumetric PSF (`DOI: 10.1109/TAP.2009.2019856`).

#### [[Refracted-Ray-Beamformer]] — Multi-Layer Refraction-Compensated Beamforming `Planned / New`
- **Physical Intuition:** Straight-ray DAS fails when waves cross a high-contrast interface (air $\to$ concrete wall or coupling liquid $\to$ skin $\to$ breast) because waves bend according to Snell's law. Solving Fermat's minimum-travel-time refraction point via fast 1-D Newton-Raphson restores true depth localization.

---

## Category B — Quantitative Tomography & Inverse Scattering (*"What is it made of?"*)

Quantitative tomography recovers actual **complex permittivity** $\varepsilon_r(\mathbf{r})$ and **conductivity** $\sigma(\mathbf{r})$ (via contrast $\chi(\mathbf{r}) = \frac{\varepsilon(\mathbf{r}) - \varepsilon_b}{\varepsilon_b}$) by inverting the Lippmann-Schwinger integral equation using a forward EM model (in `mwi_lab`, the 2-D TM Method of Moments solver).

> [!tip] Linear vs. Nonlinear Regimes
> - **Weak contrast** ($k_b \Delta\sqrt{\varepsilon_r}\, d \ll \pi/2$): Linear **Born**, **Rytov**, **TSVD**, **FISTA**, **SBL** work fast and cleanly.
> - **High contrast / biological tissue** (multiple scattering): You **must** use nonlinear iterative solvers (**MF-MR-CSI**, **DBIM-TwIST**, **FFT-SOM**, **MR-GNI**) or physics-informed deep learning (**DCS-UNet**, **DIP-MoM**).

### 1. Linearized & Regularized Solvers

#### [[Born-Tikhonov]] & [[Tikhonov-Auto-Lambda]] `Implemented` + `Upgrade`
- **Physical Intuition:** Assumes the total electric field inside the object equals the known incident field ($E_t \approx E_i$), turning Maxwell's equations into a linear matrix system $A\chi = \mathbf{y}$. Because $A$ is severely ill-posed, Tikhonov adds a smoothness penalty $\lambda^2 \|L\chi\|_2^2$. The **Auto-$\lambda$ Suite** chooses $\lambda$ automatically via **L-curve**, **GCV**, **Morozov Discrepancy**, or **UPRE** using a single SVD (`DOI: 10.1137/0914086`, `DOI: 10.1080/00401706.1979.10489751`).

#### [[Rytov]], [[TSVD]] & [[Wiener-Deconvolution]] `Implemented`
- **Physical Intuition:** **Rytov** linearizes the *complex phase* $\ln(E_t/E_i)$ instead of the field (better for smooth, electrically large objects, worse for sharp jumps). **Truncated SVD (TSVD)** simply drops singular values below rank $k$ to stop noise blow-up. **Wiener** damps each mode by $\sigma_i^2 / (\sigma_i^2 + \text{NSR})$.

#### [[ISTA]], [[FISTA]], [[OMP]] & [[Total-Variation]] `Implemented`
- **Physical Intuition:** Instead of smooth $L_2$ penalties that blur edges, **ISTA/FISTA** minimize $\|A\chi - \mathbf{y}\|_2^2 + \lambda \|\chi\|_1$ (promoting sparse point-like targets), **OMP** greedily picks the top $K$ sparse pixels, and **Total Variation (TV)** penalizes $\|\nabla\chi\|_1$ to preserve sharp piecewise-constant organ/defect edges.

#### [[LSM-Factorization]] — Linear Sampling & Factorization Method `Planned / New`
- **Physical Intuition:** A fast, **non-iterative** method that solves $K g_z = \Phi_z$ at every test point $z$. Inside a scatterer, $\|g_z\|_2$ stays small; outside, it explodes—so $1/\|g_z\|_2$ sharply outlines the object's shape without knowing whether it's dielectric or metallic (`DOI: 10.1137/S0036139996308005`, `DOI: 10.1088/0266-5611/14/6/009`). Ideal for initializing Level-Set or DBIM masks.

### 2. Nonlinear Full-Wave Iterative Solvers

#### [[CSI]] & [[MF-MR-CSI]] — Contrast Source Inversion `Implemented` + `Upgrade`
- **Physical Intuition:** Instead of solving a full MoM forward problem at every iteration, **CSI** treats both the contrast $\chi$ and the induced contrast current $w_t = \chi E_t$ as unknowns and updates them alternately by conjugate gradient. **MF-MR-CSI** steps across frequencies (low $\to$ high to avoid cycle skipping) and multiplies the cost function by an adaptive edge-preserving regularizer $F_{\text{MR}}(\chi)$ that tunes itself automatically (`DOI: 10.1088/0266-5611/21/6/S02`).

#### [[MR-GNI]] & [[Level-Set]] `Implemented`
- **Physical Intuition:** **Multiplicative-Regularized Gauss-Newton (MR-GNI)** solves the exact forward problem and Jacobian at each step with second-order curvature convergence. **Level-Set** evolves the zero contour $\phi(\mathbf{r}) = 0$ of a signed distance function to recover clean geometric shapes when the contrast value is approximately known.

#### [[DBIM]] & [[DBIM-TwIST]] — Distorted Born Iterative Method `Planned / New`
- **Physical Intuition:** **DBIM** repeatedly updates both the internal field *and* the inhomogeneous Green's function around the current permittivity estimate $\chi_k$, achieving super-linear convergence on high-contrast targets (`DOI: 10.1109/42.56334`). **DBIM-TwIST** replaces the inner Tikhonov solve with a fast two-step sparse/TV solver (TwIST), making it a gold standard for multi-frequency breast tomography (`DOI: 10.1109/TAP.2017.2679067`).

#### [[FFT-SOM]] — Subspace-Based Optimization Method `Planned / New`
- **Physical Intuition:** Splits the unknown induced current into two orthogonal parts: a **deterministic part** $I^+$ computed directly from the dominant SVD modes of $G_S$, and an **ambiguous null-space part** $I^-$ optimized via FFT-accelerated conjugate gradient (`DOI: 10.1088/0266-5611/25/8/085003`). Far more robust to local minima than vanilla CSI.

#### [[Lp-Banach-Inversion]] — $L^p$ Banach-Space Regularization `Planned / New`
- **Physical Intuition:** Performs inexact Newton iterations in $L^p$ Banach spaces ($1 < p \le 2$) using duality maps $\mathcal{J}_p$. Choosing $p \approx 1.3$ suppresses background ringing and sharpens edges while keeping the problem strictly convex—avoiding TV's blocky staircasing (`DOI: 10.1109/tap.2012.2196925`).

### 3. Physics-Informed & Untrained Deep Quantitative Solvers (`PyTorch`)

#### [[DCS-BPS-UNet]] — Dominant Current / Backpropagation U-Net `Upgrade` *(replaces `Hybrid BIM-CNN`)*
- **Physical Intuition:** Never ask a neural network to learn Maxwell's equations from scratch. First compute a fast physics initial guess via the **Dominant Current Scheme (DCS)** or Backpropagation (BPS), then let a 2-D U-Net remove nonlinear multiple-scattering artifacts in $<1\,\text{s}$ (`DOI: 10.1109/TGRS.2018.2869221`).

#### [[DeepNIS]] — Cascaded Complex Residual CNN `Upgrade` *(replaces `ANN direct inversion`)*
- **Physical Intuition:** Refines an initial complex backpropagation map through $K=3$ cascaded residual CNN stages with deep supervision (`DOI: 10.1109/TAP.2018.2885437`).

#### [[DIP-MoM]] — Deep Image Prior + 2-D MoM `Planned / New`
- **Physical Intuition:** **Zero training data required!** Optimizes the weights of an *untrained* CNN generator $f_\theta(z)$ directly against the 2-D MoM forward model for a single VNA scan. The convolutional architecture naturally prefers clean physical structures over random measurement noise when stopped early (`DOI: 10.1007/s11263-020-01303-4`, `DOI: 10.1109/TAP.2023.3312818`).

#### [[SOM-Net-LISTA]] — Algorithm Unrolling `Planned / New`
- **Physical Intuition:** Unrolls $K=4$ iterations of SOM or ISTA into differentiable neural layers with learnable step sizes and proximal CNNs. Cuts SOM runtime by **92%** (1.96 s vs 27.5 s) while preserving physical interpretability (`DOI: 10.1109/TGRS.2022.3217162`).

#### [[PINN-Helmholtz]] — Mesh-Free Helmholtz PINN `Planned / New`
- **Physical Intuition:** Parameterizes both $E(x,y)$ and $\varepsilon_r(x,y)$ as coordinate MLPs and minimizes the 2-D Helmholtz PDE residual $\nabla^2 E + k_0^2 \varepsilon_r E = 0$ via automatic differentiation—no mesh and no external dataset needed (`DOI: 10.1364/OE.384875`).

---

## Category C — Features, Classification & Small-Data ML (*"What class is it?"*)

### 1. Signal Features & Unsupervised Projections (`Implemented`)
- **[[PCA]] & [[Kernel-PCA]]**: Linear and nonlinear (RBF/poly) dimensionality reduction compressing high-dimensional S-parameters or images into orthogonal modes.
- **[[Cyclostationarity]]**: Detects periodic spectral correlations (vital-sign breathing/heartbeat micro-Doppler; **not** for static VNA sweeps).
- **Signal Feature Bank (`signal/features.py`)**: **STFT**, **CWT**, **Wavelet Scattering** (translation/deformation-invariant multiscale features), **NMF** (non-negative parts-based factorization), **RPCA** (low-rank background + sparse anomaly decomposition), and statistical moments.
- **Classical ML (`ml/lab.py`)**: **SVM**, **Random Forest**, **XGBoost** (supervised), and **k-means**, **GMM**, **Isolation Forest** (unsupervised/anomaly).

### 2. Small-Data Upgrades & Physics-ML Infrastructure (`Upgrade` / `Planned / New`)
- **[[Riemannian-Tangent-Space]]** `Planned / New`: Forms the frequency-averaged Hermitian positive-definite covariance matrix $C_i = \frac{1}{F}\sum_f K_i(f)K_i(f)^H + \lambda I$ and maps it onto the Euclidean tangent space of the SPD manifold (`DOI: 10.1109/TBME.2011.2172210`, `pyRiemann`). Affine-invariant and strong on small VNA cohorts.
- **[[Nested-Group-CV]]** `Upgrade`: Wraps every classical classifier in outer/inner `GroupKFold` (grouped by phantom/subject/session) so hyperparameter tuning never leaks into test accuracy (`DOI: 10.1186/1471-2105-7-91`).
- **[[CV-CNN]]** `Upgrade` *(replaces real-valued `CNN` placeholder)*: Uses true complex convolutions $W*h = (A*x - B*y) + j(B*x + A*y)$ and complex batch norm to preserve coherent EM phase (`DOI: 10.48550/arXiv.1705.09792`).
- **[[Physics-Guided-Synthetic-Pipeline]]** `Planned / New`: Generates 500–5,000 domain-randomized 2-D MoM phantoms (with Cole-Cole jitter, antenna position error, AWGN) and provides induced-current / scattered-field physics losses (`DOI: 10.1109/TCI.2022.3158865`).
- **[[Sim-to-Real-Adaptation]]** `Planned / New`: Pretrains PyTorch models on 2-D MoM synthetic phantoms and adapts to small measured VNA sets (20–100 scans) via frozen early layers + CORAL feature alignment (`DOI: 10.3390/s25082450`).
- **Legacy Placeholders Audited:** `RNN/LSTM` (ill-suited for static VNA sweeps), `Physics-informed latent diffusion` (heavy compute/data; optional research tier), `DPDCNet` (unverifiable primary source), `Dual-channel scale-adaptive clutter suppression` (specialized curved-RAM NDT segmentation).

---

## Category D — Metrology, Calibration & Preprocessing (*"Is my setup OK?"*)

### 1. VNA Calibration & De-Embedding
- **[[SOLT-TRL-2xThru-AFR]]** `Upgrade` *(promotes 4 `unavailable` plugins)*: Wraps `scikit-rf` (`BSD-3-Clause`) OnePort/TwoPort **SOLT**, **TRL**, **IEEE Std 370-2020 2x-Thru (NZC/ZC)**, and **AFR** to strip cable and fixture error boxes with automated $< \pm 0.1\,\text{dB}$ / $\pm 1^\circ$ self-de-embedding verification.
- **[[Microwave-Holography]]** `Implemented`: Backpropagates near-field aperture measurements to inspect antenna surface currents and phase uniformity.
- **[[TDR]] — Time-Domain Reflectometry** `Implemented`: Converts $S_{11}(f)$ into impedance-vs-distance curves to locate cable faults, connector reflections, and dielectric interfaces.
- **[[Antenna-Phase-Center-Comp]]** `Planned / New`: Removes dispersive electrical-length phase drift $\exp(+j k(f)[\Delta d_{\text{tx}}+\Delta d_{\text{rx}}])$ and compensates embedded radiation patterns.
- **[[InSitu-Mutual-Coupling-Cal]]** `Planned / New`: Jointly estimates per-port gain/phase drift $\mathbf{G}$ and banded-Toeplitz mutual coupling $\mathbf{C}$ directly from multistatic $K(f)$ (`DOI: 10.1109/TAP.2014.2308534`).

### 2. Clutter Removal, Denoising & Signal Conditioning
- **[[Time-Domain-Gating]]** (freq & time) `Implemented`: Isolates reflections within a physical range window (use smooth Hann/Tukey tapers to avoid Gibbs ringing).
- **[[Pulse-Compression]]** `Implemented`: Matched-filtering with the transmitted waveform to maximize SNR and sharpen echoes.
- **[[Wavelet-Denoising]]** `Implemented`: Multi-scale DWT thresholding stripping high-frequency VNA thermal noise while preserving sharp echo edges.
- **[[SVD-Clutter-Projection]]** `Implemented`: Projects out the top $k$ singular vectors of the channel-time matrix, which capture strong spatially coherent antenna coupling and flat wall/skin reflections.
- **[[Background-Subtraction]]** & **[[Self-Adaptive-Filter]] (Wavelet + NLMS)** `Implemented`: Subtracts an empty-tank reference scan or adapts per-channel filter weights online.
- **[[Skin-Artifact-Removal-HAR]]** `Upgrade`: Uses across-channel Shannon entropy to detect the exact early-time skin-reflection window, then cancels skin clutter via a multi-channel Wiener filter (or Rotation Subtraction), yielding **+20 dB PPRR / +59 dB TAR** (`DOI: 10.1109/LAWP.2014.2298975`).

---

## Post-Processing & New Categories (E–J)

### Post-Processing (`image` $\to$ `image` / `mask`)
- **[[CLEAN]] & [[Cyclic-Richardson-Lucy]]** `Implemented` + `Upgrade`: Iteratively deconvolves the imaging PSF to strip sidelobes and sharpen mainlobes without negative ringing (`DOI: 10.1109/8.1144`, `DOI: 10.23919/eurad61604.2024.10734892`).
- **[[Otsu-Thresholding]] & [[Blob-Detection]]** `Implemented`: Global bimodal segmentation and connected-component centroid extraction (use *after* CFAR or deconvolution, not on raw sidelobe-heavy DAS).

### Category E — Detection & Decision (*"Is a target statistically present?"*) `Planned / New`
- **[[2D-CA-OS-CFAR]]**: Slides a 2-D guard + reference ring across any power map, setting an adaptive per-pixel threshold for a guaranteed constant false-alarm rate $P_{fa}$. **OS-CFAR** (using the 75th-percentile reference cell) prevents nearby targets from masking each other (`DOI: 10.1109/TAES.1983.309350`).
- **[[Multistatic-GLRT]]**: Tests $\mathcal{H}_1$ (scatterer present with steering vector $\mathbf{a}(\mathbf{r})$) vs. $\mathcal{H}_0$ (colored clutter $\mathbf{R}$) directly on $K(f)$ with Benjamini-Hochberg False Discovery Rate (FDR) control (`DOI: 10.1109/TBME.2005.847528`).
- **[[Clutter-Adaptive-NP]]**: Fits heavy-tailed **Weibull** or **Compound K-distributions** to background clutter pixels to compute exact Neyman-Pearson thresholds where Gaussian/Rayleigh assumptions fail (`DOI: 10.1109/TAES.1987.313334`).

### Category F — Uncertainty Quantification (*"How confident is this map?"*) `Planned / New`
- **[[Laplace-GN-Posterior]]**: Approximates the Bayesian posterior covariance $\Sigma_{\text{post}} = (J^H \Gamma_n^{-1} J + \Gamma_{\text{prior}}^{-1})^{-1}$ directly from the Gauss-Newton/DBIM Jacobian for instant per-pixel standard deviation maps (`DOI: 10.48550/arXiv.1308.1313`).
- **[[EKI-Inversion]]**: **Ensemble Kalman Inversion** evolves $J$ candidate phantoms in parallel without ever needing adjoints or derivatives, outputting posterior mean and empirical spread (`DOI: 10.1088/0266-5611/29/4/045001`).
- **[[SBL-Bayesian-Inversion]]**: **Sparse Bayesian Learning / Block-SBL** learns per-pixel sparsity variances via EM, yielding automatic regularization plus posterior variance maps—even on non-sparse tissues via wavelets (`DOI: 10.1109/TSP.2004.831016`, `DOI: 10.1109/tap.2015.2473000`).
- **[[Bootstrap-Confidence-Map]]**: Resamples channels or frequencies $B$ times around *any* fast Category A/B algorithm to expose fragile clutter spikes via pixelwise coefficient of variation $\text{CV}(\mathbf{r})$ (`DOI: 10.3390/s26196325`).

### Category G — Temporal / Differential Imaging (*"What changed?"*) `Planned / New`
- **[[Differential-DBIM-CSI]]**: Inverts $\Delta S = S(t_1) - S(t_0)$ around the baseline medium $t_0$. Static skull/skin clutter cancels out completely, enabling real-time stroke progression, thermal ablation, and magnetic-nanoparticle contrast monitoring (`DOI: 10.1109/OJAP.2022.3192884`, `DOI: 10.1109/ACCESS.2017.2737488`).
- **[[Coherent-Change-Detection-SVD]]**: Tracks complex sample coherence $\gamma_{ij}$ and SVD singular-value drift across multi-session stacks to trigger differential imaging only when a real physical change occurs (`DOI: 10.5194/isprs-archives-XLII-3-W4-383-2018`).

### Category H — Autofocus & Artefact Removal (*"How do I focus unknown media?"*) `Planned / New`
- **[[Entropy-PGA-Autofocus]]**: Automatically estimates unknown bulk permittivity $\varepsilon_r$ by minimizing image Shannon entropy $H(\varepsilon_r)$, and removes uncalibrated antenna motion/phase jitter via **Phase Gradient Autofocus (PGA)** (`DOI: 10.1109/7.303752`).

### Category I — Array & Sampling Design (*"Where to place antennas / frequencies?"*) `Planned / New`
- **[[Array-Design-Optimizer]]**: Selects optimal sparse antenna subsets minimizing sensing-matrix mutual coherence $\mu(A)$, condition number $\kappa(A)$, or Cramér-Rao localization variance (`DOI: 10.1109/TGRS.2010.2053038`).
- **[[CS-Freq-Subsample-L1]]**: Measures only 20–35% of stepped frequencies at random (3$\times$–5$\times$ faster VNA sweeps) and reconstructs sparse targets cleanly via FISTA $L_1$ minimization (`DOI: 10.1109/LGRS.2010.2045340`).

### Category J — Data Quality (*"Are my S-parameters physically valid?"*) `Planned / New`
- **[[Sparam-Physicality-Audit]]**: Automated gate checking **Passivity** ($\sigma_{\max}(S) \le 1$), **Reciprocity** ($S = S^T$), **Causality** (Kramers-Kronig / Hilbert residual), and late-time IFFT **SNR** immediately upon Touchstone import (`DOI: 10.1109/TADVP.2007.901567`).

---

## Quick Decision Matrix: Which Algorithm Should I Pick?

> [!example] Practical Lab Cheat Sheet
> | Your Lab Scenario | Start Here | Upgrade / Next Step |
> |---|---|---|
> | Just loaded raw `.sNp` VNA files | `sparam_physicality_audit` $\to$ `vna_calibration_suite_skrf` | `antenna_phase_center_comp` |
> | Fast qualitative target localization (homogeneous) | `ds_dmas_cf` or `nufft_rma` | `pci_coherence_weighting` + `cfar_2d_ca_os` |
> | Biomedical breast phantom (strong skin echo) | `skin_artifact_removal_har` $\to$ `mist_beamformer` or `ds_dmas_cf` | `glrt_multistatic_detector` |
> | Quantitative permittivity (weak contrast) | `tikhonov_auto_lambda_suite` (GCV/L-curve) | `sbl_bayesian_inversion` + `laplace_gn_posterior` |
> | Quantitative permittivity (high contrast tissue) | `mf_mr_csi` or `dbim_twist` | `lsm_factorization` init + `laplace_gn_posterior` |
> | Quantitative inversion with **zero** training data | `dip_mom_untrained_inversion` | `fft_som` for cross-check |
> | Sub-second deep inversion (have 2-D MoM solver) | `physics_guided_synthetic_augmentation` $\to$ `dcs_bps_unet_inversion` | `sim_to_real_domain_adaptation` |
> | Monitoring change over time (stroke / ablation) | `coherent_change_detection_svd` $\to$ `differential_dbim_csi` | `bootstrap_confidence_map` |
> | Classifying small measured VNA cohort | `riemannian_covariance_tangent_space` $\to$ `nested_group_cv_classifier_pipeline` | `complex_valued_cnn_classifier` |
