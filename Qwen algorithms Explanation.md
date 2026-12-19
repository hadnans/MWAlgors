---
title: "Microwave Sensing — Deep Algorithmic Companion (VNA → Image → Decision)"
aliases: [Microwave Algorithms Deep Dive, MWI Master Note]
tags: [microwave-imaging, radar, beamforming, inverse-scattering, VNA, signal-processing, MOC, deep-learning]
created: 2026-11-13
status: evergreen
cssclasses: [wide-page]
---

# 🛰️ Microwave Sensing — Deep Algorithmic Companion
> [!abstract] What this note is
> A **depth-first companion** to [[An Algorithmic Taxonomy of Microwave Sensing_ A Breadth-First Review of Methods, Applications, and Performance Metrics|the breadth-first taxonomy]]. Every one of the **39 algorithms** is explained as: **physical intuition → mathematics → what you literally do to your VNA S-parameters → cost, failure modes, metrics**.
> Read Part 0 and Part 1 first. **Everything else is a variation on Part 1.** If you understand the forward operator $\mathcal{A}$ and the VNA pipeline, all 39 methods collapse into *"different ways of approximating $\mathcal{A}^{-1}$, or different ways of throwing away what $\mathcal{A}^{-1}$ cannot recover."*

> [!tip] How to navigate
> - **Part 0** — Physics + DSP prerequisites (the things you must never re-derive under pressure).
> - **Part 1** — 🔌 The VNA pipeline: raw `.s2p` → calibrated → de-embedded → time-domain → image. **This is the spine.**
> - **Parts 2–9** — the 8 algorithm batches (1–39).
> - **Part 10** — unified operator view, decision tree, complexity table, debugging table.
> - **Part 11** — flashcards (Obsidian Spaced-Repetition compatible), glossary, cheat-sheet.
> - **Part 12** — references (real links).

## 🗺️ Map of Content

```mermaid
flowchart TD
    A["Antennas + VNA<br/>S_ij(f), complex, N_f points"] --> B["Calibration<br/>20 SOLT / 21 TRL"]
    B --> C["De-embedding<br/>22 gate / 23 2x-thru / 24 AFR"]
    C --> D["Reference & clutter removal<br/>34 gate / 35 SVD-MUSIC / 37 background"]
    D --> E{"What do you want?"}
    E -->|"WHERE is it?"| F["Radar / beamforming<br/>1 DAS · 2 DMAS · 3 itDAS · 4 MVDR · 5 BPA<br/>12 RMA · 14 adjoint · 15 Huygens"]
    E -->|"WHAT is it made of?"| G["Quantitative tomography<br/>6 Born/Rytov · 7 CSI · 8 MR-GNI · 9 Level-set<br/>10 ANN · 11 BIM-CNN · 32 diffusion"]
    E -->|"WHAT CLASS is it?"| H["Feature + classifier<br/>25 PCA · 26 KPCA · 27 wavelet · 28 cyclo · 29 Otsu<br/>30 CNN · 31 LSTM · 33 DPDCNet"]
    E -->|"IS MY SETUP OK?"| I["Metrology<br/>17 TDR · 18 TDG · 19 pulse compression<br/>13 holography · 16 TSVD"]
    F --> J["Metrics: SMR SCR CR TCR PSF"]
    G --> K["Metrics: NRMSE SSIM CORR MSE"]
    H --> L["Metrics: Acc F1 latency"]
```

---

# PART 0 — 🧱 The Foundations You Must Own

> [!note] Notation used everywhere
> $\mathbf{r}$ = pixel/voxel position; $\mathbf{r}_m$ = antenna $m$ position; $M$ = number of channels/aperture positions; $N_f$ = frequency points; $f$, $\omega=2\pi f$, $k=\omega/v$; $s_m(t)$ = time-domain trace; $S_{ij}(f)$ = complex S-parameter (Tx $j$ → Rx $i$); $(\cdot)^H$ = conjugate transpose; $\chi$ = dielectric contrast.

## 0.1 From Maxwell to one scalar equation

In a non-magnetic, low-loss medium, time-harmonic fields ($e^{j\omega t}$) obey the **Helmholtz equation**:

$$\nabla^2 \mathbf{E}(\mathbf{r}) + k^2(\mathbf{r})\,\mathbf{E}(\mathbf{r}) = 0,\qquad k^2(\mathbf{r}) = \omega^2\mu_0\varepsilon_0\,\tilde\varepsilon_r(\mathbf{r})$$

with **complex relative permittivity**

$$\tilde\varepsilon_r(\mathbf{r},\omega)=\varepsilon_r'(\mathbf{r},\omega) - j\left[\varepsilon_r''(\mathbf{r},\omega)+\frac{\sigma(\mathbf{r})}{\omega\varepsilon_0}\right].$$

Split the world into a **known background** $k_b$ (air, coupling gel, matching liquid) and an **unknown object**:

$$\boxed{\;\chi(\mathbf{r}) \equiv \frac{\tilde\varepsilon_r(\mathbf{r})-\tilde\varepsilon_{r,b}}{\tilde\varepsilon_{r,b}}\;}\qquad\text{(the "contrast" — the thing tomography wants)}$$

Define the **contrast source** (an equivalent current that radiates the scattered field):

$$w(\mathbf{r}) = \chi(\mathbf{r})\,E(\mathbf{r}).$$

Then the whole of microwave imaging is **two coupled equations**:

$$\underbrace{E_j = E_j^{\text{inc}} + \mathcal{G}_D\{w_j\}}_{\text{object/state equation (inside the domain }D)}\qquad
\underbrace{f_j = \mathcal{G}_S\{w_j\}}_{\text{data equation (on the measurement surface }S)}$$
ة
where $\mathcal{G}_D,\mathcal{G}_S$ are Green's-function integral operators of the **background**, and $j$ indexes the transmitter.

![[{2C0E0067-B2CC-478D-9673-152696D8709A}.png]]

> [!important] The two diseases of microwave imaging
> 1. **Nonlinearity**: $w=\chi E$ and $E$ itself depends on $\chi$. The map $\chi\mapsto f$ is nonlinear (multiple scattering inside the object). Methods 6, 10–16, 34–39 *linearize or ignore* this; methods 7–9, 32 *fight* it.
> 2. **Ill-posedness + non-uniqueness**: $\mathcal{G}_S$ is a compact operator ⇒ singular values decay ~exponentially ⇒ noise blows up on inversion; and only a finite number of degrees of freedom (DoF) of $\chi$ are recoverable from $M$ noisy channels. This is why **regularization / priors are not optional**, and why method 16 (TSVD) exists.

**Radar imaging sidesteps both** by declaring: *"I don't want $\chi$; I only want a reflectivity map $\sigma(\mathbf{r})$, and I assume single scattering + straight rays at constant speed $v$."* That single assumption is what makes DAS/DMAS/BPA/RMA fast — and what makes them wrong in heterogeneous, high-contrast bodies.

## 0.2 Propagation: speed, wavelength, attenuation

$$v=\frac{c}{\sqrt{\varepsilon_r'}}\ \ (\text{low loss}),\qquad \lambda=\frac{v}{f}=\frac{\lambda_0}{\sqrt{\varepsilon_r'}},\qquad
\alpha \approx \frac{\omega}{c}\sqrt{\frac{\varepsilon_r'}{2}\left(\sqrt{1+\tan^2\delta}-1\right)},\quad \tan\delta=\frac{\varepsilon''+\sigma/\omega\varepsilon_0}{\varepsilon_r'}$$

- **Monostatic** round-trip delay: $\tau_m(\mathbf{r}) = \dfrac{2\lVert\mathbf{r}-\mathbf{r}_m\rVert}{v}$.
- **Bistatic/multistatic**: $\tau_{ij}(\mathbf{r}) = \dfrac{\lVert\mathbf{r}-\mathbf{r}_i\rVert+\lVert\mathbf{r}-\mathbf{r}_j\rVert}{v}$.
- Phase (frequency domain): $e^{-j2kR}$ monostatic, $e^{-jk(R_i+R_j)}$ bistatic. **The delay and the phase are the same information** (Fourier shift theorem):
$$s(t-\tau)\ \longleftrightarrow\ S(f)\,e^{-j2\pi f\tau}.$$

> [!warning] The #1 practical killer: $v$ is wrong
> Breast tissue is heterogeneous ($\varepsilon_r'\approx 5$ fat → $50$ fibroglandular; tumour higher still). Assuming one $v$ produces **delay errors of several tens of ps**, i.e. a large fraction of a pulse width. Result: defocusing, target displacement, and (for MVDR/MUSIC) *self-nulling of the true target*. Everything in Part 1.6 exists to estimate $v$. In gating section 

**Penetration vs resolution trade-off**: attenuation grows with $f$; resolution improves with $f$ and bandwidth $B$. That is why breast MWI lives at **1–8 GHz** (e.g. 72 positions, 1001 points, 1–8 GHz [[R1]](#ref)) and why through-wall radar lives at 1–3 GHz.

## 0.3 Resolution — three different limits, do not confuse them

| Limit                                                      | Formula                                                                            | Set by                           | Typical value                                                                                                                                                         |
| ---------------------------------------------------------- | ---------------------------------------------------------------------------------- | -------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Range (axial)**                                          | $\delta R = \dfrac{v}{2B}$                                                         | bandwidth                        | $B=7$ GHz in air → 21 mm; in breast ($\varepsilon_r'\!\approx\!9$) → **7 mm**                                                                                         |
| **Cross-range (far field / SAR)**                          | $\delta_{cr}\approx \dfrac{\lambda_c R}{2L}=\dfrac{\lambda_c}{4\sin\theta_{\max}}$ | aperture size $L$ / angular span | few cm                                                                                                                                                                |
| **Diffraction (best possible, full aperture, near field)** | $\delta \approx \dfrac{\lambda_{\min}}{4}$ (in the medium!)                        | evanescent cut-off               | $\lambda$ at 1.6 GHz in agar ($\varepsilon_r'\!\approx\!70$) ≈ 22 mm → **≈5.6 mm** ✔ matches the 5 mm claimed for [[15-Huygens' Principle (HP) Based Reconstruction]] |

> [!tip] Sanity check you should always do
> Compute $v/(2B)$ **in the medium**, multiply by 1.5–2 for windowing, and compare with the tumour you claim to detect. If you claim 2 mm detection with a 7 GHz band, you are claiming **detection** (a bright blob exists), **not resolution** (two 2 mm blobs separated). Detection ≠ resolution ≠ quantification. Papers conflate these constantly.

## 0.4 Sampling rules for a stepped-frequency VNA



Let the sweep be $f_n=f_{\min}+n\Delta f$, $n=0\ldots N_f-1$, span $B=f_{\max}-f_{\min}$.

$$\boxed{\Delta t=\frac{1}{N_f\,\Delta f}\approx\frac{1}{B}}\qquad
\boxed{T_{\text{alias-free}}=\frac{1}{\Delta f}}\qquad
\boxed{R_{\max}=\frac{v}{2\Delta f}}$$

- **Frequency step criterion**: $\Delta f \le \dfrac{v}{2R_{\max}}$ — otherwise your far clutter *wraps around* into the image (time-domain aliasing).
- **Spatial sampling**: aperture step $\le \lambda_{\min}/2$ (in the medium) to avoid **grating lobes**. For a rotating monostatic system with $M=72$ positions on radius 10 cm: step $=2\pi(0.1)/72 = 8.7$ mm; $\lambda_{\min}/2$ at 8 GHz in air = 18.7 mm ✔ (in tissue $\lambda$ shrinks → re-check!).
- **Zero-padding ≠ resolution**: padding the spectrum by $8\times$ interpolates the time axis; the mainlobe width stays $\sim 1/B$. The itDAS paper's 700 samples over 0–6 ns (≈8.6 ps) from a 7 GHz band (≈143 ps native) is **interpolation via the inverse chirp-z transform (ICZT)**, not extra resolution [[R1]](#ref).

## 0.5 Coherent vs incoherent summation (why arrays work)

At the **true** target pixel, all $M$ delayed traces align:
$$\Big|\sum_{m=1}^{M}s_m\Big| \propto M\cdot A \quad\Rightarrow\quad \text{energy} \propto M^2A^2.$$
Uncorrelated noise/clutter adds in power: $\propto M\sigma^2$. Hence **array gain $\propto M$** in SNR (energy terms). At a **wrong** pixel the phases are random ⇒ the sum grows only as $\sqrt{M}$.

$$\text{Pixel brightness} = \text{"how much do the channels agree?"}$$

Every beamformer in Batch 1 is a different **agreement functional**:
- DAS: linear agreement (sum) → lets a single loud channel dominate.
- DMAS: pairwise agreement (products) → a channel must be corroborated.
- CF/MICF: *normalized* agreement ∈ [0,1] → an explicit coherence weight.
- MVDR: agreement **after** learning to null everything that disagrees.

## 0.6 Point Spread Function (PSF), mainlobe, sidelobes
### Three domains: frequency (RF) → time → image

### What your antenna dimensions set

- **Antenna size \(D\)** ↔ **beamwidth** \($\theta \approx \lambda/D$\) ↔ **aperture** in the beamformer.
- **Antenna bandwidth \(B\)** ↔ **pulse width** \($\tau \approx 1/B$\) in time.
- **Antenna spacing** \($\lambda_{\min}2$ ) ↔ no grating lobes in the image.

### What your RF signal (frequency sweep) sets

- **Span \(B = f_{\max}-f_{\min}\)** → time step \(\Delta t \approx 1/B\) → **axial PSF mainlobe** \(\sim v/(2B)\).
- **Step \(\Delta f\)** → alias-free time window \(T = 1/\Delta f\) → **unambiguous range** \(R_{\max} = v/(2\Delta f)\).
- **Number of points \(N_f\)** → number of time samples \(N_f\) → time record length.

### The three-domain chain (one statement each)

| Domain | What you set | What it becomes |
|---|---|---|
| **RF (frequency)** | Span \(B\), step \(\Delta f\), \(N_f\) | The spectrum \(S(f)\) you measure |
| **Time** | Pulse width \(\sim 1/B\), time step \(\Delta t \approx 1/B\), window \(1/\Delta f\) | The pulse \(s(t)\) after IFFT |
| **Image (PSF)** | Axial mainlobe \(\sim v/(2B)\), unambiguous range \(v/(2\Delta f)\), no grating lobes if spacing \(\le \lambda_{\min}/2\) | The PSF you get after beamforming |

### The duality in one line

**Antenna size sets beamwidth (angular resolution); bandwidth sets pulse width (range resolution); both are Fourier pairs—so the same physical antenna dimension that narrows your beam in space also shortens your pulse in time, and the same bandwidth that sharpens your pulse in time also sharpens your PSF mainlobe in the image.**


Image a mathematical point ⇒ you get the PSF. Its **mainlobe width = resolution**; its **sidelobes = dynamic range / clutter floor**. Reported as FWHM (e.g. 1.4 cm × 2.2 cm) and peak sidelobe level (e.g. −18.6 dB, −15.1 dB for the MIC curtain [[R2]](#ref)).

- Uniform (rectangular) spectrum ⇒ sinc ⇒ first sidelobe **−13.2 dB**.
- Hann/Hamming/Kaiser window ⇒ sidelobes −31…−60 dB, mainlobe **1.3–2× wider**. **You always trade resolution for dynamic range.** This same trade reappears in: spectral windowing (Part 1.4), time gates (18), pulse-compression weighting (19), and apodization in DAS.
##### Point Spread Function (PSF) — connected to RF signal and time domain

###### Definition (unchanged)

The **PSF** is the image of an ideal point scatterer:

$$\text{PSF}(\mathbf{r}) = \mathcal{I}\{\delta(\mathbf{r} - \mathbf{r}_0)\}$$

It is the system's **spatial impulse response** — the image-domain analogue of a filter's impulse response. For a linear imaging operator, any image is the true reflectivity convolved with the PSF:

$$I(\mathbf{r}) = (\sigma * \text{PSF})(\mathbf{r})$$

###### Where the RF signal and time domain enter

The PSF is **built from the time-domain pulse** — every property of the PSF traces back to the RF signal you measured and how you processed it.

###### The chain: RF → time → image

$$\underbrace{S(f)}_{\text{VNA, freq}} \xrightarrow{\text{IFFT}} \underbrace{s(t)}_{\text{time pulse}} \xrightarrow{\text{beamform}} \underbrace{I(\mathbf{r})}_{\text{image}} \xrightarrow{\text{point target}} \underbrace{\text{PSF}(\mathbf{r})}_{\text{blur kernel}}$$

The PSF is the **image of the time-domain pulse**, propagated through the beamformer. Change the pulse → change the PSF. Change the beamformer → change the PSF.

###### Time-domain interpretation of each PSF property

| PSF property                     | Time-domain / RF origin                                                                                                                                                                                                                                               |
| -------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Mainlobe width (axial)**       | **Pulse width** $\sim 1/B$ — the time-domain pulse duration. A short pulse (wide band) → narrow axial mainlobe. This is exactly $\delta R = v/(2B)$.                                                                                                                  |
| **Mainlobe width (cross-range)** | **Aperture** — how long the synthetic aperture is in time/space. Longer aperture → narrower cross-range mainlobe.                                                                                                                                                     |
| **Sidelobes**                    | **Spectral window** on $S(f)$ (Hann/Kaiser) and **apodization** across channels. A rectangular spectrum → sinc pulse → −13.2 dB sidelobes in *both* time and image. Windowing trades mainlobe width for sidelobe level — the **same trade** in time and image domain. |
| **Grating lobes**                | **Spatial aliasing** — aperture step $> \lambda_{\min}/2$. In time terms: the delay sampling is too coarse, so the beamformer's delay-and-sum aliases.                                                                                                                |
| **DC pedestal (DMAS)**           | **Low-frequency component** of the pairwise product — a slow time-domain envelope that becomes a broad spatial haze.                                                                                                                                                  |
| **Rings around target**          | **Nearest-neighbour interpolation** — staircase in delay $\tau_m(\mathbf{r})$ → quantization harmonics in the image.                                                                                                                                                  |

**Key insight:** the PSF's mainlobe is the **time-domain pulse shape**, mapped into space via the delay equation $\tau = 2R/v$. The pulse's **envelope** sets the mainlobe; the pulse's **sidelobes/ringing** set the PSF sidelobes; the pulse's **duration** sets the axial resolution. There is no separate "image PSF" — it *is* the pulse, viewed through the beamformer.

###### The Fourier duality that ties it together

$$\text{spectrum } S(f) \quad \longleftrightarrow \quad \text{time pulse } s(t) \quad \longleftrightarrow \quad \text{PSF}(\mathbf{r})$$

- **Bandwidth $B$** (frequency extent of $S$) ↔ **pulse duration** $\sim 1/B$ (time) ↔ **axial mainlobe** $\sim v/(2B)$ (image).
- **Spectral window** $W(f)$ ↔ **pulse sidelobes** (time) ↔ **PSF sidelobes** (image).
- **Aperture extent** $L$ ↔ **cross-range mainlobe** $\sim \lambda/(2L)$ (image).
- **Aperture apodization** ↔ **cross-range sidelobes** (image).

Every windowing choice you make in §1.5 (Hann/Kaiser on $S(f)$) **directly shapes the PSF** — you are choosing the PSF's sidelobe level when you choose the spectral window. This is why the note says "the same trade reappears in spectral windowing, time gates, pulse-compression weighting, and apodization in DAS."

###### How each algorithm shapes the PSF (time-domain view)

| Method        | Time-domain mechanism                                  | PSF effect                                                                       |
| ------------- | ------------------------------------------------------ | -------------------------------------------------------------------------------- |
| **DAS**       | sums delayed **RF pulses**                             | sinc-like mainlobe from pulse autocorrelation; sidelobes from window/apodization |
| **DMAS**      | pairwise **products** of RF pulses → $2f_0$ + DC       | narrower mainlobe (synthetic $2f_0$ aperture) + DC haze                          |
| **F-DMAS**    | **bandpass at $2f_0$** before squaring                 | narrow mainlobe, haze removed → cleaner PSF                                      |
| **CF-DAS**    | coherence weight from **channel agreement**            | sidelobes suppressed                                                             |
| **MVDR**      | data-adaptive weights on **delayed snapshots**         | narrower mainlobe, but data-dependent PSF                                        |
| **BPA**       | coherent sum of **complex phase histories** $e^{j2kR}$ | geometry-exact PSF                                                               |
| **itDAS**     | **iterative deconvolution** of the PSF                 | sharpens mainlobe, can amplify noise                                             |
| **Windowing** | taper on $S(f)$ / aperture                             | mainlobe widens, sidelobes drop                                                  |

###### Measurement and reporting (unchanged, but now time-aware)

- **Simulate/measure a point target** (small PEC sphere, sub-resolution inclusion) at known $\mathbf{r}_0$.
- Report **FWHM** (e.g. 1.4 cm × 2.2 cm, R2's MIC curtain) and **PSL** (e.g. −18.6 dB, −15.1 dB).
- **Connect to time:** the axial FWHM should equal $\sim v/(2B) \times$ window broadening factor — if it doesn't, your pulse/window/interpolation is wrong.
- For heterogeneous media, the PSF is **position-dependent** (not shift-invariant) — report at several depths.
- **Sanity check:** compute the time-domain pulse $s(t)$ first; its envelope width × $v/2$ is your expected axial PSF width. If the image PSF is wider, something downstream (interpolation, apodization, $v$ error) is broadening it.

###### One-sentence summary (time-domain version)

**The PSF is the image of a point target — the system's spatial impulse response — and it is nothing more than the time-domain RF pulse, propagated through the beamformer via the delay equation; its mainlobe width is the pulse duration (set by bandwidth), its sidelobes are the pulse's spectral window, and its artifacts are time-domain processing errors (interpolation staircase, DC pedestal, spatial aliasing) mapped into space.**

#### PSF vs. gain and radiation pattern — the relationship

###### The short answer

**Yes — the PSF is directly related to both, but they are not the same object.** The PSF is the *image-domain* manifestation of the antenna's **radiation pattern** and the array's **gain**, filtered through the beamforming geometry.

###### The three objects and their domains

| Object | Domain | What it describes |
|---|---|---|
| **Radiation pattern** $F(\theta,\phi)$ | angular (far field) | how one antenna radiates vs angle |
| **Gain** $G(\theta,\phi)$ | angular (far field) | radiated power density vs angle (pattern × efficiency) |
| **PSF** $\text{PSF}(\mathbf{r})$ | spatial (image) | image of a point target — the system blur kernel |

They are linked by **Fourier/geometry duality**, not identity.

###### How the radiation pattern enters the PSF

###### Single antenna (monostatic)
A point target at $\mathbf{r}$ is illuminated by the antenna's field at angle $\theta(\mathbf{r})$ and the echo is received by the same pattern. So the **two-way** contribution is:

$$\text{PSF}(\mathbf{r}) \propto \underbrace{F(\theta(\mathbf{r}))}_{\text{tx pattern}} \cdot \underbrace{F(\theta(\mathbf{r}))}_{\text{rx pattern}} \cdot \text{pulse}(t - \tau(\mathbf{r}))$$

- **Pattern shape** → **apodization** across the aperture → **PSF sidelobe level**.
- A **broad** pattern → uniform-ish illumination → sinc-like PSF, −13.2 dB sidelobes.
- A **tapered** pattern (low at edges) → apodized aperture → lower PSF sidelobes, wider mainlobe.
- **Nulls** in the pattern → **notches** in the PSF at corresponding angles.

**So the radiation pattern acts as the aperture apodization**, which is exactly the quantity that sets PSF sidelobes.

###### Array (multistatic / synthetic aperture)
Each antenna $m$ has pattern $F_m(\theta,\phi)$. The beamformer sums:

$$I(\mathbf{r}) = \Big|\sum_m w_m\, F_m^{\text{tx}}(\theta_m(\mathbf{r}))\, F_m^{\text{rx}}(\theta_m(\mathbf{r}))\, s_m(\tau_m(\mathbf{r}))\Big|^2$$

- The **product of patterns** modulates each channel's contribution → **effective aperture weighting** → **PSF shape**.
- **Element factor** (single-antenna pattern) × **array factor** (geometry) = **total PSF** (pattern multiplication, same as antenna theory).
- **Gain** $G_m(\theta)$ scales each channel's amplitude → affects **PSF peak** and **sidelobe asymmetry** (channels pointing at the target contribute more).

###### How gain enters the PSF

**Gain** is the pattern plus efficiency — the absolute amplitude scale. In the PSF:

- **Absolute gain** → PSF **peak amplitude** (overall brightness). It doesn't change the *shape* (mainlobe width, sidelobe ratio) — that's the pattern.
- **Gain variation across channels** → **PSF asymmetry** and **sidelobe imbalance** (a channel with higher gain dominates, breaking the symmetric sinc).
- **Gain × path loss** → the **$1/R^2$ (or $1/R$) weighting** the beamformer must compensate ($w_m \propto R_m$ or $R_m^2$). If uncompensated, near targets appear brighter → PSF is **position-dependent**.
- **Array gain** $\propto M$ (SNR) — this is the **coherent summation gain**, not the antenna gain. It sets the **PSF peak-to-noise ratio**, i.e. how far above the noise floor the mainlobe sits.

###### The precise mapping

$$\boxed{\text{PSF}(\mathbf{r}) = \Big|\sum_m w_m(\mathbf{r})\,G_m(\theta_m(\mathbf{r}))\,s_m(\tau_m(\mathbf{r}))\Big|^2}$$

| Antenna quantity                       | Where it appears in the PSF                                                       |
| -------------------------------------- | --------------------------------------------------------------------------------- |
| **Radiation pattern** $F(\theta,\phi)$ | amplitude/phase weighting per channel → **sidelobe level, mainlobe shape, nulls** |
| **Gain** $G(\theta,\phi)$              | absolute scale + channel imbalance → **peak brightness, asymmetry**               |
| **Polarization**                       | mismatch loss → **amplitude taper** (often ignored, but real)                     |
| **Phase center**                       | effective $\mathbf{r}_m$ → **delay error** → **defocus/PSF shift**                |
| **Dispersion** $H(f)$                  | pulse broadening → **mainlobe widening**                                          |

###### The duality in one line

**The radiation pattern is the PSF's *angular* Fourier dual; the PSF is the radiation pattern *focused into image space* by the beamformer geometry.**

- Far field: pattern $F(\theta)$ ↔ aperture distribution (Fourier pair).
- Image: PSF $(\mathbf{r})$ ↔ aperture distribution **× pulse** (the beamformer maps angle→position via $\tau = 2R/v$).

So when you window the aperture (apodization), you are **choosing the radiation pattern** and **choosing the PSF sidelobes** simultaneously — they are the same trade-off viewed in two domains.

###### Why this matters practically

1. **You cannot get a PSF better than your antenna allows.** A pattern with high sidelobes or nulls in the field of view will produce PSF artifacts no beamformer can remove.
2. **Gain calibration matters.** Uncalibrated per-channel gain → asymmetric PSF → biased localization and wrong metrics.
3. **Pattern-aware beamforming** (weighting by $1/G_m$ or by $F_m$) is a legitimate "improvement worth knowing" — it's apodization by the actual antenna, not an arbitrary window.
4. **Near-field vs far-field:** the pattern is defined in the far field; in near-field imaging (breast, TWI), the **actual aperture field** (not the far-field pattern) is what matters — but the same convolution logic applies.

###### One-sentence summary

**The PSF is the radiation pattern and gain, mapped from angle to position by the beamformer's delay geometry and convolved with the time-domain pulse — so pattern sets the PSF's sidelobes and shape, gain sets its brightness and symmetry, and neither can be improved downstream of a bad antenna.**

##### Radiation Pattern Choice 
###### The best radiation pattern for beamformer imaging

**There is no universal "best" pattern—it depends on your beamformer, geometry, and trade-offs.** But for most microwave imaging beamformers (DAS, DMAS, BPA), the practical optimum is:

**A directional, ultra-wideband, low-sidelobe pattern with a stable phase center and flat group delay—typically a Vivaldi or antipodal Vivaldi antenna.**

###### Why this pattern works

- **Directivity** concentrates energy on the target, improving SCR before beamforming.
- **Low sidelobes** translate directly to low PSF sidelobes—pattern *is* aperture apodization.
- **Stable phase center** preserves coherence for BPA/DMAS/MVDR; dispersion broadens the mainlobe.
- **Flat group delay (high fidelity >90%)** keeps the pulse short, preventing mainlobe widening.
- **Ultra-wideband** sets axial resolution: \(\delta R = v/(2B)\).

###### The caveat

For **full-view arrays**, bandwidth has *no effect* on resolution—single-frequency achieves the same resolution. Bandwidth and multistatic operation improve **sidelobe level**, not resolution. In that geometry, pattern quality matters more than bandwidth.

###### Summary

| Property     | Effect on PSF         | Best choice                    |
| ------------ | --------------------- | ------------------------------ |
| Directivity  | Improves SCR          | Directional (end-fire)         |
| Sidelobes    | Sets clutter floor    | As low as possible             |
| Phase center | Preserves coherence   | Stable vs frequency            |
| Group delay  | Keeps pulse short     | Flat (fidelity >90%)           |
| Bandwidth    | Sets axial resolution | Ultra-wideband                 |
| Gain         | Sets peak brightness  | Moderate–high, fidelity > gain |

**One line:** For a beamformer to deliver its best PSF, you want a **directional, low-sidelobe, high-fidelity ultra-wideband pattern**—not maximum gain, not omnidirectional coverage—because the pattern _is_ the aperture weighting, and the aperture weighting _is_ the PSF.
## 0.7 Ill-posedness, regularization, and the SVD picture

Linearized problem $\mathbf{d}=\mathbf{A}\boldsymbol\chi+\mathbf{n}$, SVD $\mathbf{A}=\mathbf{U}\boldsymbol\Sigma\mathbf{V}^H$:

$$\boldsymbol\chi_{\text{naive}}=\sum_{n}\frac{\mathbf{u}_n^H\mathbf{d}}{\sigma_n}\mathbf{v}_n \quad\xrightarrow{\ \sigma_n\to 0\ }\quad \text{noise explosion}$$

Cures (all used later):
- **TSVD** (16): chop the sum at $N_t$.
- **Tikhonov**: filter factor $\sigma_n^2/(\sigma_n^2+\lambda^2)$.
- **Sparsity / $\ell_1$ / TV**: change the prior instead of the filter.
- **Multiplicative regularization** (7, 8): let the data misfit itself set $\lambda$.
- **Learned prior** (10, 11, 32, 33): the network *is* the regularizer.
- **Non-negativity + iterative refinement** (3): MLEM implicitly regularizes by early stopping.

**Degrees of freedom (DoF/NDF)**: for a domain of radius $a$ probed at wavenumber $k$, the number of independently retrievable contrast parameters scales like $\mathcal{O}((ka)^2)$ in 2-D — *not* the number of pixels you draw. TSVD (16) is how you measure this for your actual system.

## 0.8 Metrics dictionary (memorize; papers use them inconsistently)

$$\text{SMR}=20\log_{10}\frac{S_{\max}}{C_{\text{mean}}},\qquad
\text{SCR}=20\log_{10}\frac{S_{\max}}{C_{\max}}\ \ \text{[itDAS convention, R1]}$$
$$\text{CR}=\frac{\text{mean}(I_{\text{tumour}})}{\text{mean}(I_{\text{background}})},\qquad
\text{SCR}=10\log_{10}\frac{\max I_t}{\max I_b}\ \ \text{[MICF-DMAS convention, R3]}$$

> [!warning] Errata in the source taxonomy (fix these in your own notes)
> 1. **[[25-Principal Component Analysis (PCA)]] is UNSUPERVISED**, not "supervised". It never sees labels. (LDA is the supervised cousin.)
> 2. **SMR is not "max / mean of the entire image"** — in the itDAS source it is max-of-tumour / **mean of the clutter region** (phantom minus tumour) [[R1]](#ref).
> 3. **SCR is defined with 20 log₁₀ in [R1] but 10 log₁₀ in [R3]** — so the "5.52 dB → 14.72 dB" MICF-DMAS gain and the "+5 dB itDAS" gain are **not on the same scale**. Never compare across papers without checking the definition.
> 4. **[[38-Dual-Channel Scale-Adaptive Clutter Suppression]]**: the taxonomy entry mixes in "White Blood Cell morphological features", which belongs to a different (haematology) paper. Treat that row as **low-confidence / citation mismatch**.
> 5. **[[4-Minimum Variance (MVDR-Capon) Beamforming]] $\mathcal{O}(M^3)$ is per pixel**, and can be reduced to $\mathcal{O}(M^2)$ with recursive/Cholesky updates — the cubic figure is the naive cost.

Other metrics: **TCR** (target-to-clutter, TWI), **localization error** $\lVert\hat{\mathbf{r}}-\mathbf{r}_0\rVert$, **PSF FWHM & PSL/ISLR**, **NRMSE / SSIM / CORR** (quantitative maps), **MSE in image & data domain** (32), **accuracy / precision / recall / F1** (classification), **latency & model size** (deployment).

---

# PART 1 — 🔌 The VNA Pipeline: What You Actually Do To Your Antenna Signals

> [!important] The mental model
> A VNA does **not** measure echoes. It measures a **complex ratio of phasors** $S_{ij}(f)=b_i(f)/a_j(f)$ at $N_f$ discrete CW frequencies. Everything "radar-like" (pulses, delays, gates, hyperbolas) is **synthesized in post-processing**. A stepped-frequency sweep is a *synthetic pulse*: you are recording the transfer function of the scene and computing its impulse response yourself.

## 1.0 The nine stages

```mermaid
flowchart LR
    S0["0 Acquire<br/>S_ij(f)"] --> S1["1 Calibrate<br/>SOLT/TRL"]
    S1 --> S2["2 De-embed<br/>cables→antenna aperture"]
    S2 --> S3["3 Reference subtract<br/>empty/rotational/ideal"]
    S3 --> S4["4 Antenna deconvolution<br/>+ time-zero"]
    S4 --> S5["5 Window + Hermitian<br/>+ zero-pad + IFFT/ICZT"]
    S5 --> S6["6 Time gate<br/>skin/wall/connector"]
    S6 --> S7["7 Speed & dispersion<br/>estimate v(f)"]
    S7 --> S8["8 Focus / invert<br/>Batches 1–3, 8"]
    S8 --> S9["9 Post-process + metrics"]
    S3 -.->|"stay in FREQUENCY domain"| Q["Tomography 7–11, 16, 32<br/>MUSIC 35 · RMA 12"]
```

> [!tip] Golden rule
> **Radar/beamforming (1–5, 12, 14–15, 34, 36–37) consumes TIME domain. Tomography (6–11, 16, 32) and subspace methods (35) consume FREQUENCY domain.** Do not IFFT data you intend to feed to CSI — you would throw away the absolute phase/amplitude calibration that the forward solver needs.

## 1.1 Stage 0 — Acquisition (what to write in your lab notebook)

- **Sweep**: linear frequency, $N_f$ points, harmonic grid if you want lowpass mode (§1.5).
- **IF bandwidth**: 100 Hz–1 kHz. Lower IFBW = lower noise floor ($\propto\sqrt{\text{IFBW}}$) but slower sweep. Trace averaging $N$ gives $\sqrt{N}$ noise reduction.
- **Power**: e.g. +10 dBm [[R3]](#ref); keep the receiver out of compression and the phantom out of heating.
- **Topology**:
  - *Monostatic synthetic aperture*: 1 antenna + rotation/translation stage ⇒ $S_{11}(f,\mathbf{r}_m)$, $m=1..M$ (e.g. **72 positions, double-ridged horn, 1–8 GHz, air** [[R1]](#ref)).
  - *Multistatic array*: $N$ antennas + switch matrix / multiport VNA ⇒ full $N\times N$ matrix per frequency (e.g. **6 Vivaldi antennas, Keysight P5023B, 2.5–8 GHz, 1001 pts** [[R3]](#ref); **18 line sources + 18 receivers** in simulation [[R4]](#ref)).
  - Reciprocity gives $S_{ij}=S_{ji}$ ⇒ only $N(N+1)/2$ independent channels. **Do not double-count them as independent information** when estimating DoF.
- **Save**: Touchstone `.sNp` or a complex `numpy` array `S[tx, rx, f]` + a JSON of geometry ($\mathbf{r}_m$, polarization, reference plane, $f$ vector). *Geometry errors are indistinguishable from medium errors.*

## 1.2 Stage 1–2 — Calibration & de-embedding (Batch 5 lives here)

Calibration moves the **measurement reference plane** from inside the VNA to the end of your cables, removing systematic errors (directivity, source/load match, tracking, crosstalk). De-embedding then removes whatever is *between* that plane and the antenna aperture (adapters, PCB launch, fixture).

$$\text{measured} = \underbrace{\text{error box A}}_{\text{cable/fixture}}\ \ast\ \underbrace{\text{DUT (antenna + scene)}}_{\text{what you want}}\ \ast\ \underbrace{\text{error box B}}_{\text{other port}}$$

In T-parameter (cascade) form: $\mathbf{T}_{\text{meas}}=\mathbf{T}_A\,\mathbf{T}_{\text{DUT}}\,\mathbf{T}_B \Rightarrow \mathbf{T}_{\text{DUT}}=\mathbf{T}_A^{-1}\mathbf{T}_{\text{meas}}\mathbf{T}_B^{-1}$ [[R5]](#ref). See [[20-SOLT Calibration]] … [[24-Automatic Fixture Removal (AFR)]] in Part 6.

> [!warning] For imaging specifically
> You usually **cannot** de-embed the antenna itself with a coaxial kit — the antenna is part of the scene. Instead you characterize it once (§1.4) and treat it as a known filter. Any residual cable phase drift between channels masquerades as a **position error** of the antenna ⇒ defocusing. Use phase-stable cables and re-calibrate when temperature moves.

## 1.3 Stage 3 — Reference / background subtraction (the single biggest SCR lever)

The raw signal is dominated by (a) antenna self-reflection/ringing, (b) coupling between array elements, (c) skin/wall reflection — often **40–60 dB above the tumour echo**. Options:

| Strategy                                                           | Formula                                                    | Assumption                             | Risk                                                       |
| ------------------------------------------------------------------ | ---------------------------------------------------------- | -------------------------------------- | ---------------------------------------------------------- |
| **Empty-scene reference**                                          | $S^{\text{scat}}=S^{\text{obj}}-S^{\text{empty}}$          | scene reproducible                     | removes antenna ringing perfectly; not available in clinic |
| **Ideal/average subtraction** ([[37-Background Subtraction]])      | $S_i^{\text{scat}}=S_i-\frac{1}{M}\sum_m S_m$              | clutter is (rotationally) symmetric    | also removes symmetric part of the tumour response         |
| **Rotational differential**                                        | $S^{\text{scat}}(\theta)=S(\theta)-S(\theta+\Delta\theta)$ | clutter rotation-invariant             | doubles noise power ($\times\sqrt2$ amplitude)             |
| **Subspace projection** ([[35-Subspace Projection (e.g., MUSIC)]]) | remove first $k$ singular triplets                         | clutter is low-rank & spatially smooth | kills weak/diffuse targets if $k$ too large                |
| **Time gate** ([[34-Simple Time-Gating]])                          | zero $t<t_{\text{skin}}+\epsilon$                          | target separable in time               | destroys targets adjacent to skin/wall                     |

$$\text{Do this BEFORE any beamforming. No beamformer can undo a 60 dB skin reflection.}$$

## 1.4 Stage 4 — Antenna transfer function & time-zero

Your recorded spectrum is
$$S^{\text{meas}}_{ij}(f)=H_i^{\text{Tx}}(f)\,H_j^{\text{Rx}}(f)\,G_{ij}^{\text{scene}}(f)\,e^{-j2\pi f t_0}$$
where $H$ are antenna transfer functions (amplitude taper + **dispersion**, i.e. frequency-dependent group delay) and $t_0$ is cable/fixture delay.

1. **Measure $t_0$ and $H$**: put a **metal plate / PEC sphere at a known distance** $R_{\text{ref}}$; the theoretical response is known ⇒
$$\hat H(f)=\frac{S^{\text{ref}}(f)}{S^{\text{theory}}(f;R_{\text{ref}})}.$$
2. **Deconvolve** with a **Wiener/regularized inverse** (never a raw division — it explodes where $|H|$ is small):
$$\hat G(f)=S^{\text{meas}}(f)\,\frac{\hat H^*(f)}{|\hat H(f)|^2+\epsilon},\qquad \epsilon\approx \text{noise-to-signal power}.$$
3. **Effect**: pulses get shorter and symmetric, sidelobes drop, and the **peak arrives at the true geometric delay**. This single step often buys more image quality than switching DAS→DMAS.

> [!tip] Cheap alternative
> If you cannot calibrate $H$, at least **equalize group delay** (fit and remove a linear phase $e^{-j2\pi f t_0}$ per channel) and use the **envelope** rather than the RF waveform for DAS. DMAS on RF waveforms with uncorrected dispersion loses coherence and can *lose* to DAS.

## 1.5 Stage 5 — Frequency → time (the exact recipe)

Because a naive IFFT of measured data produces artifacts. §1.5 is the list of five decisions you must make so the IFFT gives you a physically meaningful pulse:
**(a) Choose the mode.**
 can you use the high-resolution lowpass mode (needs DC + harmonic grid, which most systems don't have), or must you use the coarser bandpass mode (works with any band)?

| Mode | Requirement | What you get | Note |
|---|---|---|---|
| **Lowpass impulse** | frequencies must be a **harmonic grid** $f_n=n\Delta f$ down to (extrapolated) DC | real, bipolar baseband pulse; **best resolution** ($\sim0.6/B$ at −6 dB with normal window) | polarity tells you if $Z$ went up or down |
| **Lowpass step** | same | integral of impulse ⇒ classic TDR staircase | impedance profiling |
| **Bandpass impulse** | any start/stop (e.g. **1–8 GHz**) | **complex/RF envelope**, no polarity; resolution ~**2× coarser** | this is what most MWI systems actually have |

**(b) Window** the spectrum to control sidelobes: $S_w(f)=W(f)S(f)$, with Hann/Kaiser($\beta$). $\beta\uparrow$ ⇒ sidelobes $\downarrow$, mainlobe $\uparrow$.
 taper the band edges or you get ringing sidelobes.
 
**(c) Enforce Hermitian symmetry** if you want a **real** time signal:
$$S(-f)=S^*(f),\quad S(0)\in\mathbb{R}\ \text{(extrapolate or set 0)}.$$
to prevent throwing half the energy 

**(d) Zero-pad** $\times4$–$\times8$ (interpolation only), then **IFFT**. Or use the **inverse chirp-z transform (ICZT)** to zoom on an arbitrary time window with arbitrary sampling — exactly what the itDAS system does (700 points, 0–6 ns) [[R1]](#ref).
(choice difference is where you put your samples)

**(e) Take the envelope** (analytic signal) for display/energy detection:
$$s_a(t)=s(t)+j\,\mathcal{H}\{s(t)\},\qquad I(t)=|s_a(t)|^2 .$$
Keep the **complex/RF** version for coherent beamforming (BPA, DMAS, MUSIC); use the **envelope** for DAS energy images and for feature extraction.

**Why it matters:**

This is the **gateway** between measurement and every downstream algorithm. Get it wrong and:

- Your pulse is distorted (wrong window, double-windowed)
    
- Your baseline drifts (non-harmonic lowpass)
    
- You lose 3 dB (no Hermitian symmetry)
    
- Your resolution is worse than you think (confusing zero-padding with resolution)
    

And since §1.5 sits in the **spine** (Part 1) of the whole note, a mistake here propagates into _every_ beamformer, tomographic inversion, and classifier downstream. That's why it gets the "exact recipe" treatment with a warning box — it's a small step with outsized consequences.

```python
import numpy as np

def sparam_to_time(f, S, pad=8, window="kaiser", beta=6.0, lowpass=False):
    """f: (Nf,) Hz ascending; S: (..., Nf) complex calibrated S-params.
       Returns t (s), s(t) real (lowpass) or analytic envelope-ready (bandpass)."""
    Nf = f.size
    df = f[1] - f[0]
    W  = np.kaiser(Nf, beta) if window == "kaiser" else np.hanning(Nf)
    Sw = S * W
    N  = pad * Nf
    if lowpass:                       # build DC..+f..-f Hermitian spectrum
        spec = np.zeros(S.shape[:-1] + (2*N,), dtype=complex)
        spec[..., 1:Nf+1] = Sw                       # positive freqs
        spec[..., -Nf:]   = np.conj(Sw[..., ::-1])   # negative freqs
        spec[..., 0]      = np.real(Sw[..., 0])      # DC (extrapolate better!)
        s = np.fft.ifft(spec, axis=-1).real * 2
    else:                             # bandpass: analytic (complex) impulse resp.
        spec = np.zeros(S.shape[:-1] + (N,), dtype=complex)
        spec[..., :Nf] = Sw
        s = np.fft.ifft(spec, axis=-1)               # complex envelope
    dt = 1.0 / (2*N*df) if lowpass else 1.0 / (N*df)
    t  = np.arange(s.shape[-1]) * dt
    return t, s
```

At the true focus, all channels' **carrier phases** must align. But in practice:
- **v is slightly wrong** → each channel's phase is off by a different amount → coherent sum **cancels**.
    
- **Antenna dispersion** → different group delay per channel → phase misalignment.
    
- **You only care _where_ energy is**, not the carrier.
    

Using the **envelope** ∣sa∣ (non-negative) means the sum can't cancel — you're summing **energy**, not phasors. You lose the phase information but gain **robustness** to small timing errors. This is why DAS energy images use envelope: it's forgiving of the very errors that plague real measurements.

**Trade-off:** envelope summation is **incoherent** — array gain is ∝M (not M2), so SNR is worse and the PSF is broader/sidelobes higher. But it _works_ when phase is unreliable.

- **BPA** explicitly multiplies by e+j2kRe+j2kR to unwind the round-trip phase — if you feed it an envelope, there's no phase to unwind, and it degenerates to incoherent DAS.
    
- **DMAS** multiplies pairs smsnsm​sn​ — the product's sign and phase carry the coherence information. Envelopes are non-negative, so the signed-square-root trick collapses and DMAS loses its corroboration benefit.
    
- **MUSIC** builds a covariance matrix R=E[xxH]R=E[xxH] — needs complex phasors to form the steering vectors and noise subspace. Envelopes destroy the subspace structure.
    
- **MVDR** same — R−1aR−1a requires complex steering.
    

**Rule:** if the algorithm's math contains ej…ej…, (⋅)H(⋅)H, or a product of two channels, it needs the **complex** signal. If it only sums magnitudes, the envelope is fine (and more robust).

> [!warning] Three classic bugs
> 1. **Non-harmonic grid + lowpass mode** ⇒ silent spectral discontinuity at DC ⇒ huge low-frequency artefact / baseline drift. Either resample onto $n\Delta f$ or use bandpass mode.
> 2. **Forgetting Hermitian symmetry** ⇒ your "real" trace has an imaginary part you then discard, losing 3 dB and distorting the pulse.
> 3. **Applying the window twice** (VNA already windowed, then you window again) ⇒ over-broadened pulse, unexplained resolution loss.


## 1.6 Stage 6–7 — Gating and estimating the propagation speed

**Gate**: $s_g(t)=g(t)s(t)$, transform back if you need gated S-parameters: $S_g(f)=\text{FFT}\{s_g\}$. See [[18-Time Domain Gating (TDG)]].

**Estimate $v$ (equivalently $\varepsilon_{r,\text{eff}}$)** — pick one:
1. **Known geometry**: skin/phantom boundary at known $R_s$ ⇒ $v=2R_s/t_{\text{skin}}$.
2. **Reference target**: a small PEC/known inclusion at known $\mathbf{r}_0$; solve for $v$ minimizing localization error.
3. **Autofocus**: sweep $v$ (or $\varepsilon_r'$), reconstruct, and maximize an image-sharpness functional — e.g. total **coherence factor**, minimum entropy $-\sum p\log p$ with $p=I/\sum I$, or maximum SCR. This is *exactly* SAR autofocus, and it is the cheapest big win in breast MWI.
4. **Dispersive model**: use $k(f)=2\pi f\sqrt{\tilde\varepsilon_r(f)}/c$ (Debye/Cole–Cole) and backpropagate **per frequency** instead of applying one constant delay:
$$I(\mathbf{r})=\Big|\sum_m\sum_n S(f_n,\mathbf{r}_m)\,e^{+j2k(f_n)R_m(\mathbf{r})}\Big|^2 .$$

## 1.7 Stage 8–9 — Focus, post-process, measure

Post-processing chain: envelope → optional CF/MICF weighting → normalize → **log compression** ($20\log_{10}$, clip at −30/−40 dB) → mask outside the known object boundary → threshold at e.g. **40 % of max** to define the tumor blob (the "D" diameter metric in [[R3]](#ref)) → compute SMR/SCR/CR/localization error.


> [!note] Reporting discipline
> Always report: $f$-range, $N_f$, $M$, aperture geometry, IFBW, power, coupling medium, assumed $\varepsilon_r$, window, gate, and whether the reference was measured or averaged. **90 % of "algorithm A beats algorithm B" claims are actually preprocessing differences.**

##### The post-processing chain (Part 1.7) — what each step does and why

You have a raw intensity image $I(\mathbf{r})$ after beamforming. This chain turns it into a **reportable result** (a tumor blob + metrics).

---

###### Step 1: Envelope
$$I(\mathbf{r}) = |s_a(\mathbf{r})|^2$$
Take the magnitude of the complex beamformed signal. You now have a **non-negative energy map** — no phase, just "how bright is each pixel." This is the input to everything downstream.

**Why:** phase is unreliable after beamforming (speed errors, dispersion), and images are displayed/analyzed as intensity.

> The grid _defines_ the pixels, and beamforming _computes_ one intensity per pixel. The envelope is just the last operation before you store the value in `I[r]`.

---

###### Step 2: Optional CF/MICF weighting
$$I_{\text{CF-DAS}} = \text{CF}(\mathbf{r}) \cdot I_{\text{DAS}}(\mathbf{r}), \qquad \text{CF} = \frac{|\sum_m s_m|^2}{M\sum_m |s_m|^2} \in [0,1]$$
Multiply each pixel by a **coherence factor** — how well the channels agree at that pixel. True focus → CF ≈ 1; clutter → CF ≈ 0. This **suppresses sidelobes and clutter** by down-weighting pixels where the channels disagree.

**MICF** (from R3) is the aggressive version: pairwise coherence factors multiplied together, which kills any pixel where even one pair disagrees. Reported gain: SCR 5.52 → 14.72 dB, blob diameter 10.7 → 8.1 mm.

**Caveat:** MICF is numerically tiny and very aggressive — a slightly mis-delayed true target gets suppressed too.

---

###### Step 3: Normalize
Divide by the maximum (or a robust percentile):
$$I_{\text{norm}} = \frac{I}{\max I}$$
Now all pixels are in $[0,1]$. This makes the image **independent of absolute power/calibration scale**, so thresholds and metrics are comparable across measurements.

---

###### Step 4: Log compression ($20\log_{10}$, clip at −30/−40 dB)
$$I_{\text{dB}} = 20\log_{10}(I_{\text{norm}}), \qquad \text{clip at } -30 \text{ to } -40 \text{ dB}$$
Convert to decibels and **clip the floor**. Why:
- **Dynamic range**: the tumor may be 20 dB above clutter; on a linear scale you see only the brightest spot. Log compression reveals the weaker structure.
- **Clipping at −30/−40 dB** removes the noise floor so it doesn't dominate the display or the threshold step.
- **20 log₁₀** (not 10) because you're treating intensity as an amplitude-like quantity — this is a convention; just be consistent.

**Note:** this is display/analysis convention, not physics. The underlying numbers are unchanged.

---

###### Step 5: Mask outside the known object boundary
Set pixels outside the phantom/breast/body to zero (or NaN).

**Why:** you know the object's outline (from the phantom geometry or a prior scan). Anything outside is **not a candidate tumor** — it's coupling medium, chamber wall, or air. Masking prevents:
- Clutter outside the body from contaminating the threshold.
- The max/mean statistics from being polluted by out-of-body artifacts.
- False blobs at the boundary.

This is a **strong prior** — use it, but be honest that you did (it's not "blind" detection).

---

###### Step 6: Threshold at ~40% of max → define the tumor blob
$$\text{blob} = \{\mathbf{r} : I_{\text{norm}}(\mathbf{r}) > 0.4 \cdot \max I_{\text{norm}}\}$$
The connected region above 40% of the peak is declared the "tumor." Its **diameter $D$** is the metric reported in R3's table (e.g. 8.1 mm for MICF-DMAS vs 10.7 mm for CF-DAS — smaller = sharper).

**Why 40%?** It's a convention (roughly the −8 dB point). The choice affects the reported diameter — a lower threshold gives a bigger blob. **Always report the threshold** so results are comparable.

**Caveat:** this assumes one dominant blob. Multi-tumor cases need connected-component analysis or peak detection, not a single global threshold.

---

###### Step 7: Compute metrics

| Metric                 | Formula                                                                    | What it measures                                                |
| ---------------------- | -------------------------------------------------------------------------- | --------------------------------------------------------------- |
| **SMR**                | $20\log_{10}\frac{S_{\max}}{C_{\text{mean}}}$                              | peak signal vs **mean** clutter (clutter = phantom minus tumor) |
| **SCR**                | $20\log_{10}\frac{S_{\max}}{C_{\max}}$                                     | peak signal vs **max** clutter (harsher)                        |
| **CR**                 | $\frac{\text{mean}(I_{\text{tumor}})}{\text{mean}(I_{\text{background}})}$ | contrast ratio (linear)                                         |
| **Localization error** | $\|\hat{\mathbf{r}} - \mathbf{r}_0\|$                                      | distance from detected peak to true tumor center                |

**Critical warning (from the note's errata):**
- **SMR uses mean clutter; SCR uses max clutter** — they are not interchangeable.
- **SCR is defined with 20 log₁₀ in R1 but 10 log₁₀ in R3** — so "5.52 → 14.72 dB" and "+5 dB itDAS" are **not on the same scale**. Never compare across papers without checking the definition.
- **Detection ≠ resolution ≠ quantification** — a small blob diameter ($D$) means the thresholded region is small, not that two 2 mm tumors are resolved.

---

###### The whole chain in one line

$$\text{complex image} \xrightarrow{\text{envelope}} \text{intensity} \xrightarrow{\text{CF}} \text{clutter-suppressed} \xrightarrow{\text{normalize}} [0,1] \xrightarrow{\log} \text{dB} \xrightarrow{\text{mask}} \text{in-body only} \xrightarrow{40\%} \text{blob} \xrightarrow{} \text{metrics}$$

**Why the order matters:**
- Envelope **before** CF (CF needs magnitudes).
- Normalize **before** log (log of absolute scale is meaningless).
- Mask **before** threshold (otherwise out-of-body clutter sets the max).
- Threshold **before** metrics (metrics are computed on the declared blob vs background).

**The honest caveat:** steps 5–6 inject strong priors (known boundary, 40% threshold, single blob). They make numbers look good but are **not blind detection**. Report them explicitly — 90% of "algorithm A beats B" claims are actually preprocessing/threshold differences.


## 1.8 Which method eats which data?

| Data form | Methods |
|---|---|
| Time-domain traces $s_m(t)$ | 1, 2, 3, 5(time), 14, 17, 18, 19, 22, 27–29, 31, 33, 34, 36, 37, 39 |
| Frequency-domain $S(f)$ (complex, calibrated) | 5(freq), 6–11, 12, 13, 15, 16, 20, 21, 23, 24, 32, 35 |
| Reconstructed image (2-D/3-D) | 25, 26, 30, 38, and classifiers on top of any of the above |
| Multistatic matrix $\mathbf{K}(f)$ | 4, 12(MIMO), 35, 7–11, 32 |

##### Which methods eat which data (with names)

###### Time-domain traces $s_m(t)$

| #        | Name                                           |
| -------- | ---------------------------------------------- |
| 1        | Delay-and-Sum (DAS)                            |
| 2        | Delay-Multiply-and-Sum (DMAS)                  |
| 3        | Iterative DAS / Iterative DMAS (itDAS/itDMAS)  |
| 5 (time) | Backprojection Algorithm (time-domain form)    |
| 14       | Direct Inversion / Adjoint Operator            |
| 17       | Time-Domain Reflectometry (TDR)                |
| 18       | Time Domain Gating (TDG)                       |
| 19       | Pulse Compression                              |
| 22       | Time-Domain Gating (for de-embedding)          |
| 27       | Wavelet Scattering-Denoising                   |
| 28       | Cyclostationarity Analysis                     |
| 29       | Adaptive Thresholding Masking                  |
| 31       | RNNs / LSTMs                                   |
| 33       | End-to-End Denoising Classifier (DPDCNet)      |
| 34       | Simple Time-Gating                             |
| 36       | Coherence Factor Filtering (CF-DAS, MICF-DMAS) |
| 37       | Background Subtraction                         |
| 39       | Self-Adaptive Filter (Wavelet-based Denoising) |

###### Frequency-domain $S(f)$ (complex, calibrated)

| #        | Name                                                       |
| -------- | ---------------------------------------------------------- |
| 5 (freq) | Backprojection Algorithm (frequency-domain form)           |
| 6        | Born / Rytov Approximations                                |
| 7        | Contrast Source Inversion (CSI)                            |
| 8        | Multiplicative Regularized Gauss-Newton Inversion (MR-GNI) |
| 9        | Level Set Method                                           |
| 10       | ANN Direct Inversion                                       |
| 11       | Hybrid BIM-CNN Inversion                                   |
| 12       | Range Migration Algorithm (RMA)                            |
| 13       | Microwave Antenna Holography                               |
| 15       | Huygens' Principle Based Reconstruction                    |
| 16       | Truncated SVD (TSVD)                                       |
| 20       | SOLT Calibration                                           |
| 21       | TRL Calibration                                            |
| 23       | 2x-Thru De-embedding                                       |
| 24       | Automatic Fixture Removal (AFR)                            |
| 32       | Physics-Informed Latent Diffusion Model                    |
| 35       | Subspace Projection / MUSIC                                |

###### Reconstructed image (2-D/3-D)

| #   | Name                                             |
| --- | ------------------------------------------------ |
| 25  | Principal Component Analysis (PCA)               |
| 26  | Kernel PCA (KPCA)                                |
| 30  | Convolutional Neural Networks (CNNs)             |
| 38  | Dual-Channel Scale-Adaptive Clutter Suppression  |
| —   | any classifier on top of any reconstructed image |

###### Multistatic matrix $\mathbf{K}(f)$

| # | Name |
|---|---|
| 4 | Minimum Variance (MVDR-Capon) Beamforming |
| 12 (MIMO) | Range Migration Algorithm (MIMO variant) |
| 35 | Subspace Projection / MUSIC |
| 7 | Contrast Source Inversion (CSI) |
| 8 | Multiplicative Regularized Gauss-Newton Inversion (MR-GNI) |
| 9 | Level Set Method |
| 10 | ANN Direct Inversion |
| 11 | Hybrid BIM-CNN Inversion |
| 32 | Physics-Informed Latent Diffusion Model |

**Note:** several methods appear in more than one row because they can be formulated in either domain (e.g. BPA, #5; RMA, #12; MUSIC, #35) or because they operate on the full multistatic matrix built from frequency data.

---

# PART 2 — 📡 Batch 1: Radar & Beamforming Reconstruction (1–5)

> [!question] The one question this batch answers
> *"Given messy echoes at $M$ positions, **where** are the scatterers?"* — Not what they are made of. Output = reflectivity map $\sigma(\mathbf{r})$.

## [[1- Delay-and-Sum (DAS) Beamforming]]
#### The physical picture first

Imagine a scatterer sitting at pixel $\mathbf{r}$. If it were really there, it would **echo** back to antenna $m$ after a round trip of $2\|\mathbf{r}-\mathbf{r}_m\|$. So the echo should arrive in trace $s_m$ at time

$$\tau_m(\mathbf{r}) = \frac{2\|\mathbf{r}-\mathbf{r}_m\|}{v}.$$

**DAS asks one question per pixel:** *"If a scatterer lived here, would all $M$ traces have a pulse at their predicted arrival times?"*

- If **yes** → the samples add **in phase** → big sum → bright pixel.
- If **no** → samples are random → they cancel → dark pixel.

So DAS is a **hypothesis test**: "is there a scatterer here?" — evaluated at every pixel.

**Intuition.** For every pixel ask: *"if a scatterer lived here, when would its echo have hit each antenna?"* Fetch those samples, sum, square. Where the guess is right, everything adds in phase.

**Math.**
$$I_{\text{DAS}}(\mathbf{r})=\left|\sum_{m=1}^{M} w_m(\mathbf{r})\, s_m\!\big(\tau_m(\mathbf{r})\big)\right|^2
\quad\text{or, windowed:}\quad
I(\mathbf{r})=\left[\frac{1}{M}\sum_m \int_{-W/2}^{W/2}\! s_m(\tau_m(\mathbf{r})+t)\,dt\right]^2$$
Weights $w_m$ compensate spreading/attenuation ($\propto R_m$ or $R_m^2$, $e^{+\alpha R}$) and apodize the aperture.

**Why it blurs.** Expand:
$$\Big(\sum_m s_m\Big)^2=\underbrace{\sum_m s_m^2}_{\text{auto-terms: single-channel clutter}}+\underbrace{\sum_{m\neq n}s_ms_n}_{\text{cross-terms: true coherence}}.$$
 Because DAS sums each channel's _squared_ magnitude into every pixel (the auto-term), a single channel with a large spurious signal raises the brightness everywhere regardless of whether a real target is present — which is exactly the defect that DMAS fixes by discarding auto-terms and keeping only pairwise products, and that CF fixes by weighting each pixel by how well the channels actually agree.

At the **true** target pixel, all delayed samples are the *same pulse* seen from different angles → same phase → they add **constructively**:

$$|s|^2 = \Big|\sum_m s_m\Big|^2 \approx M^2 A^2 \quad (\text{array gain})$$

At a **wrong** pixel, the delays point to random parts of the trace → phases are random → they add **incoherently**:

$$|s|^2 \approx M \sigma^2 \quad (\text{noise floor})$$

The contrast between $M^2A^2$ and $M\sigma^2$ is **why DAS produces an image at all**. The PSF is the shape of this agreement as you move the pixel off the true target.


**VNA recipe.** Stages 0–7 → for each pixel compute $\tau_m$ from geometry and $v$ → **interpolate** the trace (linear/spline; nearest-neighbour produces quantization artefacts that look like rings) → weighted sum → square → log.

```python
def das(traces, t, ant_pos, grid, v, weights=None):
    """traces (M,Nt) real; grid (P,2|3); returns I (P,)"""
    R = np.linalg.norm(grid[:, None, :] - ant_pos[None, :, :], axis=-1)  # (P,M)
    tau = 2 * R / v
    idx = np.interp(tau.ravel(), t, np.arange(t.size)).reshape(tau.shape)
    i0 = np.floor(idx).astype(int); frac = idx - i0
    i1 = np.clip(i0 + 1, 0, t.size - 1)
    samp = traces[np.arange(traces.shape[0])[None, :], i0] * (1 - frac) + \
           traces[np.arange(traces.shape[0])[None, :], i1] * frac
    w = np.ones_like(samp) if weights is None else weights
    return (np.sum(w * samp, axis=1))**2
```


**Cost** $\mathcal{O}(M)$/pixel, $\mathcal{O}(PM)$. Real-time friendly; **13.1 s** for a 500×500 image from 72×700 data on a Ryzen 2700X [[R1]](#ref).
**Fails when**: strong single-channel clutter; heterogeneous $v$; sparse aperture (grating lobes).
If one channel has a huge spurious signal (skin reflection, cable ringing, a noise spike), its **auto-term** $∣s_m∣^2$ is large at _every_ pixel — so DAS paints the whole image bright from that one channel. The cross-terms (real coherence) are drowned out. This is the auto-term problem in action.
DAS assumes **one constant speed** vv for all pixels and all channels. In heterogeneous tissue (fat εr≈5εr​≈5, fibroglandular ≈50≈50), the true delay differs from the predicted one → channels don't align → **defocusing** (blur) and **radial displacement** (target appears at the wrong depth). The error is worst for deep targets (longer path through mixed tissue).
If antennas are spaced more than λmin⁡/2λmin​/2 apart, the array **aliases** spatially — the same target appears at multiple angles (grating lobes), like a diffraction grating. DAS faithfully sums all of them, producing **ghost targets**. Dense arrays or λ/2λ/2 spacing avoid this.

**Metrics**: SMR, SCR, localization error.
**Improvements worth knowing**: adaptive weighting (weighted DAS), **CF-DAS** (§36), **MAMI** (multistatic adaptive, two-stage Capon-like) [[R6]](#ref), Klemm's improved DAS [[R7]](#ref).
DAS is the **speed reference** every fancier method is compared against.
P Pixels M antennas 
## [[2-Delay-Multiply-And-Sum (DMAS) Beamforming]]

**Intuition.** Multiplication is a **corroboration operator**. A pair contributes only if *both* channels see the echo at the predicted time. Noise that lives on one channel is annihilated.

**Math.** Delay first, then for each unique pair:
$$b_{mn}(\mathbf{r})=\operatorname{sign}\!\big(s_m s_n\big)\sqrt{\lvert s_m s_n\rvert},\qquad
b(\mathbf{r})=\sum_{m=1}^{M-1}\sum_{n=m+1}^{M} b_{mn}(\mathbf{r}),\qquad
I_{\text{DMAS}}=\lvert b\rvert^2 .$$
The **signed square root** restores volt-like units and preserves sign so the outer sum does not rectify everything positive [[R8]](#ref).

> [!important] The deep reason DMAS works (and its hidden artefact)
> The product of two RF signals at $f_0$ generates components at **DC** and **$2f_0$**. The "sum of signed roots" therefore behaves like a **synthetic array at the second harmonic** with a *different* (larger effective) aperture — that's where the narrow mainlobe comes from. But it also carries a **DC/low-frequency pedestal** that shows up as a broad background haze.
> ⇒ **F-DMAS**: bandpass-filter $b(t)$ around $2f_0$ before squaring. This removes the pedestal and is usually a bigger improvement than DMAS itself [[R8]](#ref), [[R9]](#ref). Signed real-time variants avoid the $\sqrt{\cdot}$ cost [[R10]](#ref).

**VNA recipe.** Identical to DAS until the sample fetch; then compute all $M(M-1)/2$ pair products per pixel (vectorize with `np.triu_indices`), apply sign-sqrt, sum, (bandpass), square. Use **RF/complex traces**, not envelopes, if you want the coherence benefit; with envelopes DMAS degenerates toward a nonnegative weighted DAS.

**Cost** $\mathcal{O}(M^2)$/pixel (**14.6 s** vs DAS 13.1 s in the same optimized implementation — the theoretical ratio is hidden by memory/interp overheads) [[R1]](#ref).
**Wins**: SCR/CR ↑, sidelobes ↓. **Loses**: dynamic range compression (it is nonlinear — amplitudes are no longer proportional to reflectivity, so **never feed DMAS images to a quantitative estimator**), sensitivity to delay/dispersion errors (a half-cycle error flips a product's sign).
**Reported**: MICF-DMAS study gives DMAS SCR 6.09 dB, CR 11.92 vs CF-DAS 5.52 dB / 11.46 (homogeneous phantom) [[R3]](#ref).


## [[3-Iterative Delay-and-Sum (itDAS)-Iterative DMAS (itDMAS)]]

**Intuition.** One-shot beamforming *cannot remove its own PSF*. So: guess an image → **simulate the radar data that image would produce** → compare with the measurement → backproject the *ratio* → multiply the guess. Repeat. This is **MLEM from PET**, transplanted.

**You do not need to know if there is a tumor.** You start with a **dummy image** — any guess, e.g. all ones, or a plain DAS image. That dummy image is your _hypothesis_ about reflectivity everywhere, not a claim that a tumor exists.

**Step 1 — Forward: simulate echoes from the dummy image.**

You know your antenna positions and speed $v$. For each antenna $m$ and each time $t$, you ask: *"If the dummy image were true, which pixels would contribute an echo arriving at this time?"* A pixel at $\mathbf{r}$ contributes at $t = 2\|\mathbf{r}-\mathbf{r}_m\|/v$. So the simulated trace is:

$$s_m^{\text{sim}}(t) = \sum_{\mathbf{r}} I(\mathbf{r}) \cdot \delta\!\left(t - \tfrac{2\|\mathbf{r}-\mathbf{r}_m\|}{v}\right)$$

That's it — **splat each pixel's brightness into the trace at its delay**. No tumor knowledge needed; you are just propagating your dummy image through the geometry.


**Step 2 — Compare: ratio of measured to simulated.**

$$r_m(t) = \frac{s_m^{\text{meas}}(t)}{s_m^{\text{sim}}(t)}$$

- If the dummy image is too bright at some pixel, its simulated echo is too big → ratio < 1 there → that pixel will be dimmed.
- If too dim → ratio > 1 → brightened.
**Step 3 — Backproject the ratio and multiply.**

$$I^{\text{new}}(\mathbf{r}) = I(\mathbf{r}) \cdot \frac{1}{M}\sum_m r_m\!\left(\tfrac{2\|\mathbf{r}-\mathbf{r}_m\|}{v}\right)$$

Each pixel is multiplied by the average ratio of the channels that see it.

**Why "I don't know if there is a tumor" is fine:**

The measurement $s^{\text{meas}}$ *contains* the tumor echo (if any). The dummy image does *not*. So the ratio $s^{\text{meas}}/s^{\text{sim}}$ is > 1 exactly where the dummy image is missing something — i.e. at the tumor. The multiplicative update **grows** the image there and **shrinks** it where the dummy image invented something that isn't in the data. You never need to know the answer; the ratio *is* the correction.

**Math (exact form used in the source).** With $\hat{\mathbf{F}}$ = forward projector, $\hat{\mathbf{B}}$ = backprojector (DAS or DMAS), $D$ = measured data, $U$ = unity image:

$$\boxed{\;I^{(n+1)}=\frac{I^{(n)}}{\hat{\mathbf{B}}[U]}\;\odot\;\hat{\mathbf{B}}\!\left[\,D\cdot\frac{\hat{\mathbf{F}}[U]}{\hat{\mathbf{F}}[I^{(n)}]}\,\right]\;}$$

The $\hat{\mathbf{B}}[U]$ and $\hat{\mathbf{F}}[U]$ terms are **sensitivity normalizations** (they account for geometry/aperture coverage per pixel) [[R1]](#ref). The forward model is the trivial reflectivity radar model:
$$s_m(t)=\sum_{i=1}^{N}\sigma_i\,\delta\!\big(t-t_m(\mathbf{r}_i)\big),\qquad t_m(\mathbf{r})=\frac{2\lVert\mathbf{r}-\mathbf{r}_m\rVert}{v}.$$

**Why multiplicative?** MLEM is the EM algorithm for **Poisson** likelihood: it is automatically **non-negative**, conserves total "counts", and monotonically increases the likelihood. Early stopping = regularization; too many iterations = noise amplification (the classic PET "checkerboard"). **Optimal stopping in the source: iteration 6** [[R1]](#ref).

Each iteration sharpens the mainlobe but also amplifies noise. Too many iterations and the image becomes a checkerboard of noise—the classic PET artifact. Early stopping is the regularizer.

**VNA recipe.** Keep the *time-domain* dataset $D$ (72×700). Precompute the sparse delay index matrix once (it never changes), so each iteration is 1 forward splat + 1 backproject. Normalize by $\hat{\mathbf{B}}[U]$ **once** (it is constant).

**Cost**: **149 ± 2 s** for 500×500 (≈11× DAS) [[R1]](#ref).
**Gains**: SMR **+19 dB over DAS**, **+13 dB over DMAS**; SCR **+5 dB / +4 dB** [[R1]](#ref). itDMAS ≈ itDAS in most images — *the iteration matters more than the beamformer inside it*.
**Caveat**: the forward model is single-scattering, constant-$v$, point-like. It sharpens the image **without** correcting model error; it can sharpen an artefact into a convincing "tumour".
**Code**: reference implementation exists [[R11]](#ref).

## [[4-Minimum Variance (MVDR-Capon) Beamforming]]

**Intuition.** DAS uses weights fixed by geometry (*data-independent*). MVDR **designs the weights per pixel from the data**: keep gain 1 toward this pixel, and use every remaining degree of freedom to **null everything else**.

**Derivation.** After delay alignment, stack $\mathbf{x}(\mathbf{r},t)\in\mathbb{C}^{M}$; the steering vector becomes $\mathbf{a}=\mathbf{1}$. Covariance $\mathbf{R}=E[\mathbf{x}\mathbf{x}^H]$.

$$\min_{\mathbf{w}}\ \mathbf{w}^H\mathbf{R}\mathbf{w}\quad \text{s.t.}\quad \mathbf{w}^H\mathbf{a}=1.$$
Lagrangian $L=\mathbf{w}^H\mathbf{R}\mathbf{w}-\lambda(\mathbf{w}^H\mathbf{a}-1)$; $\partial L/\partial\mathbf{w}^*=0\Rightarrow \mathbf{w}=\lambda\mathbf{R}^{-1}\mathbf{a}$; enforcing the constraint:
$$\boxed{\mathbf{w}_{\text{opt}}=\frac{\mathbf{R}^{-1}\mathbf{a}}{\mathbf{a}^H\mathbf{R}^{-1}\mathbf{a}}},\qquad
\boxed{I_{\text{MVDR}}(\mathbf{r})=\mathbf{w}^H\mathbf{R}\mathbf{w}=\frac{1}{\mathbf{a}^H\mathbf{R}^{-1}\mathbf{a}}}$$

**The four things that break it in microwave imaging** (and their fixes):
1. **Cost**: $\mathcal{O}(M^3)$ per pixel naive → Cholesky solve + recursive updates → $\mathcal{O}(M^2)$.
2. **Signal self-nulling**: if $v$ is off by ~5 %, the true echo does not match $\mathbf{a}$ ⇒ MVDR treats the tumour as interference and nulls it. *Fix*: robust Capon (uncertainty-set steering), or estimate $v$ first.
3. **Coherent multipath** ⇒ $\mathbf{R}$ rank-deficient. *Fix*: **spatial smoothing** (average $L$ overlapping subarrays of size $M-L+1$, sacrificing aperture) + **forward–backward averaging** $\mathbf{R}_{fb}=\tfrac12(\mathbf{R}+\mathbf{J}\mathbf{R}^*\mathbf{J})$.
4. **Snapshot starvation / noise**: *Fix* **diagonal loading** $\mathbf{R}\!\leftarrow\!\mathbf{R}+\delta\mathbf{I}$, $\delta\sim$ noise power (as $\delta\to\infty$ you recover DAS — a beautiful continuum).

**VNA recipe.** Build $\mathbf{R}$ from the multistatic matrix per frequency (or from time windows across subarrays), per pixel. This is why the taxonomy notes it "**has not been successfully applied in CMI for realistic phantoms**" [[R12]](#ref) while it thrives in ultrasound and in comm basebands.
**Verdict**: use it as a *second stage* on an already-cleaned, well-calibrated dataset, or use MAMI-style hybrid schemes [[R6]](#ref).

## [[5-Backprojection Algorithm]]

**Intuition.** BPA is DAS's rigorous cousin: same "delay and add", but on **complex phase histories**, i.e. a **matched filter** to the exact propagation phase. It is the gold standard when the aperture is *not* a nice uniform line.

**Frequency-domain form (directly on VNA data — no IFFT needed):**
$$\boxed{I_{\text{BPA}}(\mathbf{r})=\sum_{m=1}^{M}\sum_{n=1}^{N_f} S(f_n,\mathbf{r}_m)\;e^{+j2k_n\lVert\mathbf{r}-\mathbf{r}_m\rVert}},\qquad k_n=\frac{2\pi f_n}{v}$$
Each term "unwinds" the round-trip phase; at the true target all $MN_f$ terms add in phase.

**Fast time-domain form:** range-compress once per position (1-D IFFT over $f$), then
$$I(\mathbf{r})=\Big|\sum_m s_{\text{RC}}\big(\tau_m(\mathbf{r}),\mathbf{r}_m\big)\,e^{+j\omega_c\tau_m(\mathbf{r})}\Big|^2 .$$
The $e^{j\omega_c\tau}$ factor re-attaches the carrier phase that the baseband IFFT removed — **forget it and you get an incoherent, defocused image.**

**Why it beats Fourier methods:** RMA/RDA assume a straight, uniformly sampled, constant-velocity aperture. BPA only needs to know **where the antenna actually was** at each sample ⇒ arbitrary curves, circles, handheld scans, drone wobble, sparse/non-uniform sampling.

**Cost** $\mathcal{O}(N^2M)$ for an $N\times N$ grid ($\mathcal{O}(N^3)$ when $M\propto N$); mitigated by **fast factorized backprojection** (hierarchical subaperture fusion, $\to\mathcal{O}(N^2\log N)$) and GPU batching.

**VNA recipe.** This is the *default* thing to do with a scanned $S_{11}(f,\mathbf{r}_m)$ dataset. Chunk over pixels (memory!), precompute $R_m(\mathbf{r})$, use `exp(2j*k[:,None]*R)` matrix products.
**Metrics**: PSF FWHM & sidelobes — e.g. **1.4 cm / 2.2 cm resolution, −18.6 / −15.1 dB sidelobes** in the MIC 3-D curtain [[R2]](#ref).

### Batch 1 comparison

| Alg | Core | Adaptivity | Cost/pixel | Superpower | Achilles heel |
|---|---|---|---|---|---|
| DAS | $\lvert\sum_m s_m\rvert^2$ | none | $\mathcal{O}(M)$ | fast, stable | auto-term clutter, wide lobe |
| DMAS | $\lvert\sum_{m<n}\!\text{sgn}\sqrt{s_ms_n}\rvert^2$ | none | $\mathcal{O}(M^2)$ | contrast, sidelobes | nonlinear amplitudes, DC haze |
| itDAS/itDMAS | MLEM multiplicative | iterative | $\mathcal{O}(KM^{1\text{–}2})$ | +19 dB SMR | slow; sharpens artefacts |
| MVDR | $1/(\mathbf{a}^H\mathbf{R}^{-1}\mathbf{a})$ | data-driven | $\mathcal{O}(M^{2\text{–}3})$ | nulls, super-resolution | self-nulling, coherence |
| BPA | $\sum_{m,n}S e^{j2kR}$ | none (exact) | $\mathcal{O}(MN_f)$ | arbitrary geometry | compute |

---

# PART 3 — 🧪 Batch 2: Quantitative Inverse Scattering & Tomography (6–11)

> [!question] The question changes
> Not *where* but **what**: recover $\varepsilon_r'(\mathbf{r})$ and $\sigma(\mathbf{r})$ (or $\chi$) — the actual tissue/material numbers. You must now solve the **nonlinear, ill-posed** pair of equations from §0.1, which means: a **forward solver**, a **misfit functional**, and a **regularizer**.

**Discretization primer.** Mesh the domain ($N$ cells). MoM/FEM gives
$$\mathbf{E}_j=\mathbf{E}_j^{\text{inc}}+\mathbf{G}_D\mathbf{W}_j,\quad \mathbf{W}_j=\operatorname{diag}(\boldsymbol\chi)\mathbf{E}_j,\quad \mathbf{f}_j=\mathbf{G}_S\mathbf{W}_j .$$
$\mathbf{G}_D$ is $N\times N$ (dense for MoM, sparse for FEM), $\mathbf{G}_S$ is $N_{\text{rx}}\times N$. **Every iteration costs one or more forward solves per transmitter** — that is the real cost driver, not the inversion.

## [[6-Born-Rytov Approximations]]

**Born (weak scatterer).** Assume the total field inside ≈ incident field: $\mathbf{E}\approx\mathbf{E}^{\text{inc}}$. Then
$$f(\mathbf{k}_s,\mathbf{k}_i)\;\propto\;\int_D \chi(\mathbf{r})\,e^{-j(\mathbf{k}_s-\mathbf{k}_i)\cdot\mathbf{r}}\,d\mathbf{r}$$
⇒ **the data are samples of the spatial Fourier transform of $\chi$ on the Ewald sphere** (the *Fourier diffraction theorem*). Image = inverse FFT. **Validity**: total extra phase through the object $\lesssim\pi$, i.e. $|\chi|\,k\,a\lesssim 1$ — small and/or low-contrast.

**Rytov (smooth, large, forward-scattering).** Write $E=e^{\phi}$, $\phi=\phi_{\text{inc}}+\phi_{\text{scat}}$; linearize in $\phi_{\text{scat}}$:
$$\phi_{\text{scat}}\;\approx\;\frac{1}{E^{\text{inc}}}\,\mathcal{G}\{\chi\,E^{\text{inc}}\}\quad\text{(a *weighted* transform of }\chi).$$
Rytov tolerates **large accumulated phase** as long as the phase *gradient* per wavelength is small ⇒ better for transmission/diffraction tomography and large smooth bodies [[R13]](#ref), [[R14]](#ref).

**DBIM (the practical child).** Re-linearize around the *current* estimate: update the background, recompute $\mathbf{G}_D,\mathbf{G}_S$ and $\mathbf{E}^{\text{inc}}$, solve a **Tikhonov-regularized linear step** for $\Delta\chi$, repeat. Outer loop = Gauss–Newton on the nonlinear problem; inner step = Born.

**VNA recipe.** Keep **complex frequency-domain** $S_{21}$ (transmission is where Rytov shines), calibrate absolutely (amplitude AND phase), normalize by the measured incident field (empty-chamber scan) so that $f=S^{\text{obj}}-S^{\text{empty}}$ is a true scattered field in the solver's units. **One frequency at a time** (or frequency hopping: low $f$ first for the coarse shape, high $f$ for detail).
**Failure**: high contrast (tumour vs fat is a big $\chi$), multiple scattering, loss. Never trust Born-quantified permittivity in breast tissue.

## [[7-Contrast Source Inversion (CSI)]]

**Intuition.** Don't eliminate $E$ (that makes the problem badly nonlinear in $\chi$ alone). Instead keep **two unknowns** — the contrast source $w$ and the contrast $\chi$ — and minimize the residuals of *both* equations simultaneously. Each subproblem is easy.

**Cost functional (normalized):**
$$F(w_j,\chi)=\frac{\sum_j\lVert f_j-\mathcal{G}_S w_j\rVert_S^2}{\sum_j\lVert f_j\rVert_S^2}
+\frac{\sum_j\lVert \chi E_j^{\text{inc}}-w_j+\chi\,\mathcal{G}_D w_j\rVert_D^2}{\sum_j\lVert \chi E_j^{\text{inc}}\rVert_D^2}$$

**Alternating updates:**
1. **Update $w_j$** by conjugate gradient (Polak–Ribière) — gradient involves $\mathcal{G}_S^H$ (adjoint = backpropagation!) and $(\mathbf{I}-\mathcal{G}_D^H\bar\chi)$.
2. **Update $E_j=E_j^{\text{inc}}+\mathcal{G}_D w_j$**, then $\chi$ in **closed form**:
$$\boxed{\chi=\frac{\sum_j w_j\,\overline{E_j}}{\sum_j \lvert E_j\rvert^2}}$$
3. Repeat. Optionally add **multiplicative TV / $\ell_1$ / sparsity** regularizers [[R15]](#ref), [[R16]](#ref), [[R17]](#ref).

**Key property**: **no full forward solve inside the iteration** (unlike DBIM/GNI) ⇒ each iteration is cheap (a few $\mathcal{G}$ applications per source); but convergence is slower and can stall in local minima.
**FEM-CSI**: replace the MoM background with a **finite-element** mesh ⇒ arbitrary boundaries, inhomogeneous/known background, exact chamber walls, anisotropy [[R18]](#ref).
**VNA recipe.** Absolute-calibrated multistatic $S_{ij}(f)$; the measurement vector $f_j$ = scattered field for Tx $j$ over all Rx. You must know the **antenna positions, polarization, and the background** to build $\mathcal{G}_S,\mathcal{G}_D$; use line/point-source equivalents or measured antenna patterns. Multi-frequency (simultaneous or hopping) is the standard cure for local minima.
**Metrics**: NRMSE/SSIM of $\varepsilon_r,\sigma$; data misfit; iteration count/wall-clock.

## [[8-Multiplicative Regularized Gauss-Newton Inversion (MR-GNI)]]

**Intuition.** Gauss–Newton is fast-converging but needs a regularization weight $\lambda$ — and choosing $\lambda$ by hand (or by L-curve/discrepancy search) is expensive. **Multiplicative regularization makes $\lambda$ a *function of the current data misfit*, so it self-tunes** [[R19]](#ref).

**Math.** Minimize a **product**, not a sum:
$$C_n(\chi)=F_{\text{data}}(\chi)\cdot F^{R}_n(\chi),\qquad
F^{R}_n(\chi)=\frac{1}{A}\int_D\frac{\lvert\nabla\chi\rvert^2+\delta_n^2}{\lvert\nabla\chi_n\rvert^2+\delta_n^2}\,d\mathbf{r},\qquad
\delta_n^2=\frac{F_{\text{data}}(\chi_n)}{\Delta^2}$$
Gauss–Newton step:
$$\big(\mathbf{J}^H\mathbf{J}+\lambda_n\mathbf{L}^H\mathbf{L}\big)\Delta\chi=-\mathbf{J}^H\mathbf{r}+\lambda_n\mathbf{L}^H\mathbf{L}\chi_n,\qquad \lambda_n\propto \frac{F_{\text{data}}(\chi_n)}{\delta_n^2}$$
$\mathbf{J}$ = Jacobian $\partial f/\partial\chi$ (computed with an **adjoint field**, one extra solve per receiver), $\mathbf{L}$ = gradient operator, $\mathbf{r}$ = residual.

**Behaviour**: early iterations (large misfit) ⇒ heavy smoothing; as the fit improves, $\lambda\to$ small ⇒ edges are preserved (it behaves like an **edge-preserving TV** prior). Add a line search + non-negativity/physical bounds on $\varepsilon_r',\sigma$.
**VNA recipe.** Same data as CSI; needs a **differentiable forward solver** (FEM/MoM) with adjoint capability; frequency hopping strongly recommended.
**Cost**: one $N\times N$ (or sparse) linear system per iteration + Jacobian assembly ⇒ heavier per iteration than CSI, far fewer iterations.
**Why you'd choose it**: stable, quantitative, *no manual tuning* — the reason it's a workhorse in clinical MWT prototypes.

## [[9-Level Set Method]]

**Intuition.** If you know the object is **piecewise homogeneous** (e.g. a tumour with known $\varepsilon$ inside a known fat background), don't reconstruct $N$ pixels — reconstruct a **boundary**. Represent it implicitly as the zero level set of a higher-dimensional function $\phi(\mathbf{r})$:
$$\chi(\mathbf{r})=\chi_{\text{in}}H(\phi(\mathbf{r}))+\chi_{\text{out}}\big(1-H(\phi(\mathbf{r}))\big),\qquad H=\text{Heaviside}.$$

**Evolution.** Gradient descent on the misfit gives a **normal velocity** $v_n$ on the boundary; extend it and evolve:
$$\frac{\partial\phi}{\partial t}+v_n\lvert\nabla\phi\rvert=0,\qquad
v_n\ \propto\ -\Re\Big\{(\chi_{\text{in}}-\chi_{\text{out}})\,E\,\overline{E^{\text{adj}}}\Big\}$$
where $E^{\text{adj}}$ is the adjoint (backpropagated residual) field. Periodically **reinitialize** $\phi$ to a signed-distance function ($\lvert\nabla\phi\rvert=1$) for numerical stability; use CFL-limited steps.

**Superpower**: **topology changes for free** — objects merge/split, you never re-parameterize. Unknown *number* of tumours is handled naturally [[R20]](#ref), [[R21]](#ref).
**Weakness**: local minima (a bad initial contour never finds a missed object), cost of forward+adjoint solves per step, sensitivity to the assumed $\chi_{\text{in}},\chi_{\text{out}}$.
**VNA recipe.** Frequency-domain multistatic data; typically initialized from a **qualitative** image (DAS/MUSIC/topological derivative) — i.e. **Batch 1 feeds Batch 2**. That pipeline (localize → segment → quantify) is the most reliable practical strategy.

## [[10-Artificial Neural Network (ANN) Direct Inversion]]

**Intuition.** Learn the map $\mathcal{A}^{-1}$ once, offline, then run it in milliseconds. Crucially, the source uses a **fully-connected** ANN, not a CNN: in inverse scattering **every output pixel depends on every input sample** (global Green's-function coupling), so local receptive fields are the *wrong* inductive bias [[R22]](#ref).

**Math.** $\hat{\boldsymbol\chi}=\mathcal{N}_\theta(\mathbf{f})$ with input = stacked $\Re/\Im$ of scattered-field samples, output = $\varepsilon_r'$ and $\sigma$ maps; loss $\mathcal{L}=\lVert\hat{\boldsymbol\chi}-\boldsymbol\chi\rVert_2^2$ (+ optional physics/data-consistency term).

**Training set**: **120,000 numerically generated realistic breast profiles** — the network learns the *prior* (what breasts look like) as much as the physics.
**Reported**: **~3.5 ms per reconstruction**, SSIM/NRMSE/CORR competitive with or better than DBIM/CSI [[R22]](#ref).

**VNA recipe & the domain gap (read this twice).**
1. Your simulated training fields must use **the same antenna positions, background, polarization, units, and normalization** as your measurement.
2. Real data has antenna coupling, drift, and noise that simulations lack ⇒ train with **augmentation**: additive/colored noise, random gain/phase per channel, small position jitter, random background $\varepsilon$.
3. **Calibrate the scale**: a global amplitude/phase mismatch between measurement and simulation is the most common cause of catastrophic failure. Fit a per-channel complex gain using a known reference scan.
**Failure mode**: hallucination — the network outputs a plausible breast that is *not* your patient. Always check the **data-domain residual** $\lVert\mathbf{f}_{\text{meas}}-\mathcal{A}(\hat\chi)\rVert$ (this is exactly what method 32 formalizes).

## [[11-Hybrid BIM-CNN Inversion]]

**Intuition.** Two-stage: **physics first, learning second**. A quadratic-programming-based Born iterative method (BIM) produces a physically consistent but blurry/biased estimate; a **CNN** then maps that estimate to accurate property maps [[R4]](#ref).

$$\hat\chi_0=\arg\min_\chi \lVert \mathbf{f}-\mathbf{A}\chi\rVert^2+\lambda\lVert\mathbf{L}\chi\rVert^2 \ \ (\text{QP/BIM}),\qquad \hat\chi=\text{CNN}_\theta(\hat\chi_0)$$

**Why it beats end-to-end**: the CNN's job is now *local* (deblur, denoise, correct bias) — which is exactly what convolutions are good at — and the physics stage guarantees data consistency and generalizes across geometries.
**Reported**: quantification error **>70 % → <10 %**; classification accuracy up to **92.95 %**; simulated **18 line sources + 18 receivers** circular array [[R4]](#ref).
**VNA recipe.** Run BIM on calibrated frequency data → feed the complex (or 2-channel real/imag) $\hat\chi_0$ image to the CNN → optionally add the residual map as an extra input channel.
**Design rule**: *physics-in = generalization; physics-out = hallucination.* This template (BIM/CSI/BPA → CNN) is the single most reusable idea in the whole taxonomy.

---

# PART 4 — 🌊 Batch 3: Fourier, Holographic & Direct Inversion (12–16)

## [[12-Range Migration Algorithm (RMA)]]

**Intuition.** A point target traces a **hyperbola** in the raw (aperture × time) data. Backprojection sums along that hyperbola one pixel at a time ($\mathcal{O}(N^2M)$). RMA instead **warps the whole dataset at once** so that all hyperbolas become straight lines, then takes one big inverse FFT.

**Derivation (the dispersion relation is the whole trick).** For a monostatic scan over a plane $(x',y')$ at $z_0$, the recorded field is a superposition of plane waves:
$$S(x',y',k)=\iint \sigma(x,y,z)\,e^{-j2kR}\,dV .$$
2-D FFT over the aperture ⇒ $(k_x,k_y)$ domain. Each plane-wave component propagates in $z$ with
$$\boxed{k_z=\sqrt{4k^2-k_x^2-k_y^2}}$$
(the **4** is the round trip; for MIMO/multistatic use the effective-phase-centre approximation $k_z=\sqrt{(k_{tx}+k_{rx})^2-\ldots}$ or Zhuge/Sheen's MIMO-RMA [[R23]](#ref), [[R24]](#ref)).

**Steps:**
1. `FFT2D` over aperture → $S(k,k_x,k_y)$.
2. **Phase-shift** to the reference plane: multiply by $e^{jk_z z_0}$ (removes the free-space propagation to the scene edge).
3. **Stolt interpolation**: resample the non-uniform $k_z$ axis onto a **uniform** $k_z$ grid (this is the change of variable $k\to k_z$).
4. `IFFT3D` → focused $\sigma(x,y,z)$.

**Cost** $\mathcal{O}(N^3\log N)$ ≪ BPA — but **Stolt is the bottleneck**: it is a non-uniform resampling (accuracy vs memory), it needs zero-padding/oversampling, and it degrades for wide-angle/near-field scenes. Alternatives: NUFFT-based Stolt, interpolation-free/decompression variants [[R25]](#ref), and generalized RMA for **dynamic metasurface antennas** where the "aperture sample" is a coded radiation pattern rather than a point [[R26]](#ref), [[R27]](#ref).

**VNA recipe.** Requires a **uniform rectangular (or cylindrical) grid** of positions and a **uniform frequency grid**. If your scan is a rotating circle → use BPA, not RMA. If your MIMO array is sparse → check the effective-phase-centre approximation error before trusting the image.
**Compare**: RDA (range-Doppler) is cheaper but assumes far-field/stop-and-go; RMA is exact for planar near-field; BPA is exact for anything.

## [[13-Microwave Antenna Holography]]

**Intuition.** The far-field pattern and the aperture field are a **Fourier pair**. Measure the complex far field of a big reflector, inverse-FFT it, and you get a picture of the **aperture** — where the illumination is wrong and, more importantly, where the **surface is deformed**.

**Math.**
$$A(x,y)=\mathcal{F}^{-1}_{2D}\{F(u,v)\},\qquad u=\sin\theta\cos\varphi,\ v=\sin\theta\sin\varphi$$
$$\text{pathlength error } \delta(x,y)=\frac{\lambda}{4\pi}\arg A(x,y)\quad(\text{factor }4\pi\text{: reflection doubles the path}).$$
Amplitude $\lvert A\rvert$ ⇒ feed alignment/illumination taper; phase ⇒ panel misalignment. Adjust panels, re-measure, iterate.

**Sampling**: angular sampling $\Delta u\le \lambda/D$ (else aperture aliasing); angular extent sets aperture-map resolution $\approx \lambda/\Theta_{\max}$; needs a **phase reference** (a second antenna staring at the transmitter, or a geostationary satellite beacon) to remove atmospheric/receiver phase drift.
**Real use**: NASA **DSN** 34/70 m antennas [[R28]](#ref); **MeerKAT** 64 antennas routinely at UHF/L/S bands [[R29]](#ref); reported **52 % aperture efficiency at Ka-band** [[R30]](#ref).
**VNA recipe.** This is a *phase-coherent* measurement: VNA port 1 → illuminating horn at the feed; port 2 → reference; scan the far-field pattern (or use the sky source + reference channel). **Absolute phase stability is everything** — a 1° drift at 30 GHz = 25 µm of apparent surface error.

## [[14-Direct Inversion (Adjoint Operator)]]

**The unifying idea of this whole note.** For a linear forward model $\mathbf{d}=\mathbf{A}\chi$:
$$\underbrace{\hat\chi=\mathbf{A}^H\mathbf{d}}_{\text{adjoint / matched filter}}\quad\text{vs}\quad\underbrace{\hat\chi=(\mathbf{A}^H\mathbf{A}+\lambda\mathbf{R})^{-1}\mathbf{A}^H\mathbf{d}}_{\text{regularized inverse}}$$
**Backprojection, Kirchhoff migration, DAS, RMA, time reversal are all $\mathbf{A}^H$** (up to weighting) [[R24]](#ref). In SVD terms $\mathbf{A}^H$ weights each mode by $\sigma_n$ *instead of* $1/\sigma_n$: it is **stable** (noise is suppressed) but **blurry** (well-measured modes are under-weighted, poorly-measured modes contribute nothing). That's the precise mathematical statement of *"fast but not a true inverse"*: it never amplifies noise, but it also never recovers what the physics attenuated.
**Consequences**: (i) artifacts = the PSF of $\mathbf{A}^H\mathbf{A}$ (the Gram operator); (ii) improving an adjoint image = deconvolving that Gram operator = what itDAS (3), MVDR (4), and CSI (7) do in different ways.
**VNA recipe.** Same as BPA. Add **obliquity/amplitude weighting** (Kirchhoff) if you want closer-to-quantitative amplitudes.

## [[15-Huygens' Principle (HP) Based Reconstruction]]

**Intuition.** Every measurement point on the observation surface is treated as a **secondary source** that re-radiates the measured field *backwards* into the domain. Superpose all these re-radiated fields; where they interfere constructively, there is an object. No matrix is ever built or inverted.

**Math (Stratton–Chu / equivalence theorem).** With measured tangential fields on surface $S$:
$$\mathbf{E}(\mathbf{r})\approx\oint_S\Big[ j\omega\mu\,\big(\hat n\times\mathbf{H}\big)G(\mathbf{r},\mathbf{r}') + \big(\hat n\times\mathbf{E}\big)\times\nabla' G + (\hat n\cdot\mathbf{E})\nabla' G\Big]dS'$$
with $G$ the **background** Green's function (conjugated for backpropagation). Numerically this is a sum, i.e. **exactly an adjoint operator again** (§14) — but derived from field equivalence rather than from a matched filter.

**Reported**: agar-gel cylinder + small PEC inclusion, **discone antennas, 1–1.6 GHz**, resolution **≈5 mm ≈ $\lambda_{\max}/4$** [[R31]](#ref). *(Sanity check: agar $\varepsilon_r'\approx70$ ⇒ $\lambda(1.6\,\text{GHz})\approx22$ mm ⇒ $\lambda/4\approx5.6$ mm ✔ consistent.)*
**Strengths**: no inversion, no training, fast, works with **field** (amplitude+phase) measurements.
**Limits**: needs the background Green's function (so, sensitive to $\varepsilon_b$), needs a reasonably closed measurement surface, gives qualitative not quantitative maps.
**VNA recipe.** Measure complex $S_{21}$ between a scanning probe and a fixed antenna over a closed/cylindrical surface; convert to field via the probe factor; sum with conjugate Green's function.

## [[16-Truncated Singular-Value Decomposition (TSVD)]]

**Intuition.** Before building any system, ask: *how much information can this system possibly deliver?* TSVD answers it **without forming an image** [[R32]](#ref).

**Math.** Linearize (Born) → $\mathbf{A}$; SVD → $\{\sigma_n,\mathbf{u}_n,\mathbf{v}_n\}$; reconstruct
$$\hat\chi_{N_t}=\sum_{n=1}^{N_t}\frac{\mathbf{u}_n^H\mathbf{d}}{\sigma_n}\,\mathbf{v}_n .$$
**Picard condition**: keep modes while $\lvert\mathbf{u}_n^H\mathbf{d}\rvert$ decays faster than $\sigma_n$; stop when noise dominates (**discrepancy principle**: $\lVert\mathbf{A}\hat\chi-\mathbf{d}\rVert\approx$ noise level). The optimal $N_t$ ≈ **number of degrees of freedom**.
**Fidelity metric**: normalized inner product $\dfrac{|\langle\hat\chi,\chi_{\text{true}}\rangle|}{\lVert\hat\chi\rVert\lVert\chi_{\text{true}}\rVert}$.
**What you learn**: whether adding frequencies buys DoF (it does, up to a saturation), whether adding antennas beyond $M^\star$ is wasted money, which frequency maximizes retrievable information for a given depth/loss.
**VNA recipe.** Purely a *design* tool: build $\mathbf{A}$ for your candidate geometry/frequency set from the calibrated model, sweep $N_t$, plot fidelity vs frequency/channel count. **Do this before you buy the switch matrix.**

---

# PART 5 — ⏱️ Batch 4: Time-Domain & Gating (17–19)

## [[17-Time-Domain Reflectometry (TDR)]]

**Intuition.** A discontinuity at distance $d$ produces an echo at $t=2d/v$. Transform $S_{11}(f)$ to time and you get a **map of impedance vs distance** — the VNA becomes a TDR [[R33]](#ref).

**Math.**
$$s(t)=\mathcal{F}^{-1}\{W(f)S_{11}(f)\},\qquad \rho=\frac{Z_L-Z_0}{Z_L+Z_0},\qquad d=\frac{v\,t}{2}=\frac{c\,t}{2\sqrt{\varepsilon_{r,\text{eff}}}}$$
Lowpass **step** response $=\int_0^t s(\tau)d\tau$ ⇒ the classic impedance staircase (series L → positive bump; shunt C → dip).
**Resolution**: $\Delta t\approx 1/B$. **18 GHz span ⇒ 55 ps** [[R33]](#ref) ⇒ in air $\Delta d = c\Delta t/2 \approx 8.3$ mm; in FR4 ($\varepsilon_{\text{eff}}\approx3$) ≈ 4.8 mm. **40 GHz ⇒ ≈25 ps** [[R5]](#ref).
**VNA recipe**: harmonic grid + DC extrapolation for lowpass; otherwise bandpass (envelope only, 2× coarser). Always identify **time zero** with a short/open at the reference plane.

## [[18-Time Domain Gating (TDG)]]

**Intuition.** Multiply the time trace by a window that keeps only what you want; FFT back to get **gated S-parameters** — a frequency response *as if* the unwanted reflector did not exist [[R33]](#ref), [[R34]](#ref).

$$S_{\text{gated}}(f)=\mathcal{F}\{g(t)\cdot\mathcal{F}^{-1}\{W(f)S(f)\}\}$$
- **Positive (band-pass) gate**: keep the DUT, drop connectors/antenna/skin.
- **Negative (notch) gate**: subtract a known unwanted reflection.

**Trade-offs (the physics of gating):**
- Gate in time = **convolution in frequency** ⇒ the gate's own spectral skirts smooth/ripple your S-parameters. Gate shape (minimum→maximum roll-off) trades **gate skirt steepness** against **gate sidelobes** — the same window trade-off as §0.6.
- **Gate width** must be ≳ 2–3 impulse widths, else you clip the DUT's own response and distort it.
- **Separation requirement**: features must be electrically separated by more than the time resolution — practical rule **>100 ps** between fixture and DUT [[R5]](#ref).
- Gating **cannot remove multiple reflections that overlap in time** with the DUT, and it **breaks causality/passivity** of the resulting S-parameters if abused.
**Uses**: material characterization (kill multipath), de-embedding (§22), wall-clutter mitigation in TWRI [[R35]](#ref), skin-reflection removal in CMI [[R36]](#ref).

## [[19-Pulse Compression]]

**Intuition.** You want **energy** (long pulse ⇒ long range) *and* **resolution** (short pulse). Contradiction — unless you **modulate** the long pulse and then matched-filter it. Resolution is set by **bandwidth**, not duration.

**Math.** Transmit $s(t)$, receive $r(t)$, filter with $h(t)=s^*(-t)$:
$$y(t)=r\star h = \text{autocorrelation of } s .$$
**LFM chirp**: $s(t)=\text{rect}(t/T)e^{j\pi\kappa t^2}$, $\kappa=B/T$ ⇒ $y(t)\approx T\,\mathrm{sinc}(Bt)$:
$$\text{compression ratio}=TB,\qquad \delta R=\frac{v}{2B},\qquad \text{PSL}=-13.2\ \text{dB (unweighted)}.$$
**Phase codes**: Barker-13 ⇒ PSL **−22.3 dB** but Doppler-intolerant; LFM is Doppler-tolerant (range–Doppler coupling). Weighting (Hamming/Taylor) lowers PSL at the cost of ~1.3× mainlobe and ~1–2 dB SNR loss (mismatch loss) [[R37]](#ref), [[R38]](#ref).
**Limits**: **blind range** (can't receive while transmitting), range sidelobes masking weak targets, ambiguity-function trade-offs.

> [!important] Your VNA *is* a pulse compressor
> A stepped-frequency sweep is the **frequency-domain dual** of a chirp: you transmit $T$ seconds of energy across $B$ Hz, then the IFFT performs the matched filtering. That's why $N_f$ and IFBW control your SNR while $B$ controls your resolution — exactly the $TB$ product logic. **Everything in §19 about PSL/weighting applies verbatim to your spectral window in §1.5.**

---

# PART 6 — 🎛️ Batch 5: Calibration & De-embedding (20–24)

> [!note] The error-model picture
> **12-term model** (both directions measured separately): directivity, source match, reflection tracking, load match, transmission tracking, isolation — ×2. **8-term / 7-term model** (one shared switch term): natural for TRL, needs all four S-parameters measured simultaneously. Converting 8→12 terms is standard; the uncertainty study in [[R39]](#ref) found the 12-term model can give slightly better results for a GCPW measurement, with combined uncertainty kept below a 10 % reliability threshold.

## [[20-SOLT Calibration]]

**Standards**: **S**hort, **O**pen, **L**oad, **T**hru. Coaxial workhorse [[R40]](#ref).
**One-port math** (3 unknowns: directivity $e_{00}$, source match $e_{11}$, reflection tracking $e_{10}e_{01}$):
$$m=e_{00}+\frac{e_{10}e_{01}\,\Gamma}{1-e_{11}\Gamma}$$
Measure three known $\Gamma$ (short ≈ −1, open ≈ +1 with fringing capacitance polynomial $C(f)$, load ≈ 0) ⇒ solve 3 equations ⇒ invert for any DUT:
$$\Gamma=\frac{m-e_{00}}{e_{10}e_{01}+e_{11}(m-e_{00})}.$$
**Strengths**: complete, well-established, broadband, kits characterized to **67 GHz** (e.g. Keysight 85058B) [[R39]](#ref).
**Limits**: accuracy is bounded by **how well the standards are known** (open fringing, load residual reflection, sliding-load quality); useless when the DUT is non-coaxial (on-wafer, PCB) because you cannot fabricate a perfect coaxial-matched open/short/load in that medium.
**For imaging**: SOLT at the cable ends is the minimum viable calibration; residual directivity shows up as a **static clutter term at $t\approx0$** which you then remove by reference subtraction (§1.3).

## [[21-TRL Calibration]]

**Standards**: **T**hru, **R**eflect, **L**ine — all fabricated **in the same medium as the DUT** ⇒ self-consistent on-wafer/PCB accuracy [[R41]](#ref), [[R42]](#ref).

**Math (why it works).** Using cascade (T) matrices with error boxes $\mathbf{T}_A,\mathbf{T}_B$:
$$\mathbf{M}_T=\mathbf{T}_A\mathbf{T}_B,\qquad \mathbf{M}_L=\mathbf{T}_A\mathbf{T}_{\text{line}}\mathbf{T}_B
\ \Rightarrow\ \mathbf{M}_L\mathbf{M}_T^{-1}=\mathbf{T}_A\,\mathbf{T}_{\text{line}}\,\mathbf{T}_A^{-1}.$$
This is a **similarity transform** ⇒ the eigenvalues of $\mathbf{M}_L\mathbf{M}_T^{-1}$ are those of the line ($e^{\pm\gamma\ell}$, *known* if the line is uniform) and its **eigenvectors give $\mathbf{T}_A$**. The **Reflect** standard (need not be known precisely — only roughly ±90° and identical on both ports) resolves the remaining sign/root ambiguity.
**Constraints**: line electrical length must be **~20°–160°** away from the thru (avoid 0°/180° where the eigenproblem is singular) ⇒ **one line per ~8:1 band** ⇒ **multiline TRL** [[R43]](#ref), [[R44]](#ref), [[R45]](#ref): combine many lines with a Gauss–Markov weighted 4×4 eigenvalue problem (NIST **MultiCal**), choose lengths as a Golomb-ruler-like set.
**Gotcha**: TRL's reference impedance is the **line's $Z_0$**, not 50 Ω ⇒ you must correct $Z_0$ (and its frequency dependence) afterwards.
**For imaging**: use TRL when your antenna feed is a PCB/GCPW launch and you need the reference plane exactly at the antenna input.

## [[22-Time-Domain Gating (for De-embedding)]]

Partial-information method: gate out the fixture in time, no physical standards needed [[R5]](#ref).
**Requires**: fixture electrically longer than the time resolution — rule of thumb **>100 ps** (≈15 mm of microstrip); at 40 GHz (25 ps resolution) you want ≥125 ps of trace [[R5]](#ref).
**Accuracy**: *good*, limited by gate resolution; **removes reflections but NOT fixture loss or mismatch-induced multiple reflections**. Port extension (delay-only) is even weaker.
**Verdict**: quick look-see, not production metrology.

## [[23-2x Thru De-embedding]]

Build a fixture **identical to the DUT fixture but with the two halves joined back-to-back**; measure it; **bisect** it mathematically [[R5]](#ref):
$$\mathbf{T}_{2x}=\mathbf{T}_A\mathbf{T}_B,\quad \mathbf{T}_B=\text{mirror}(\mathbf{T}_A)\ \Rightarrow\ \mathbf{T}_A=\sqrt{\mathbf{T}_{2x}}\ \text{(with mirroring)},$$
$$\boxed{\mathbf{T}_{\text{DUT}}=\mathbf{T}_A^{-1}\,\mathbf{T}_{\text{meas}}\,\mathbf{T}_B^{-1}}$$
**Strength**: removes the **full fixture matrix** (loss, mismatch, dispersion) ⇒ excellent accuracy.
**Limits**: fabricating a truly symmetric, identical 2x-thru is hard; the square root has branch/passivity pitfalls ⇒ validate with **IEEE P370** causality/passivity/reciprocity checks.
**Reported**: return-loss improvement of ≥ **7.957 dB** in one validation [[R46]](#ref).

## [[24-Automatic Fixture Removal (AFR)]]

Commercial automation combining **TDR-based discontinuity localization** + **2x-thru bisection**, needing only **one straight thru** instead of a full TRL standard set [[R46]](#ref), [[R5]](#ref).
**Assumptions**: symmetric fixture halves, uniform launch impedance, sufficient electrical length.
**Reported**: return loss reduced by up to **7.96 dB**, insertion loss increased by up to **0.77 dB** vs raw measurement (i.e. the fixture's fake loss was removed) for non-coaxial chips soldered to PCB [[R46]](#ref).
**Limits**: symmetry violation and very high frequencies (where the bisection ambiguity grows).

| Method | Needs | Accuracy | Use |
|---|---|---|---|
| Port extension | known delay | fair (delay only) | quick cable compensation |
| Time gating (22) | >100 ps separation | good | no cal fixture available |
| 2x-thru (23) | matched 2x-thru | excellent | production, high accuracy |
| AFR (24) | one thru + symmetry | excellent (if symmetric) | fast production |
| TRL (21) | in-medium standards | best (traceable) | on-wafer / metrology |

---

# PART 7 — 🧮 Batch 6: Classical Feature Extraction + ML (25–29)

> [!note] The two-stage paradigm
> $\text{signal}\to\underbrace{\text{handcrafted features}}_{\text{25–29}}\to\underbrace{\text{SVM / RF / KNN / SRC}}_{\text{classifier}}$. Still valuable: interpretable, tiny, trainable on hundreds (not millions) of samples.

## [[25-Principal Component Analysis (PCA)]]

**Unsupervised** (⚠ taxonomy says "supervised" — wrong). Center the data $\mathbf{X}$, covariance $\mathbf{C}=\frac{1}{N}\mathbf{X}^H\mathbf{X}$, eigen-decompose $\mathbf{C}=\mathbf{U}\boldsymbol\Lambda\mathbf{U}^H$; project onto the top-$k$ eigenvectors:
$$\mathbf{z}=\mathbf{U}_k^H(\mathbf{x}-\bar{\mathbf{x}}),\qquad \text{explained variance}=\frac{\sum_{i\le k}\lambda_i}{\sum_i\lambda_i}.$$
Equivalent to the SVD of $\mathbf{X}$; it is the **best linear $k$-dimensional approximation in MSE**.
**Limits**: linear only; maximizes *variance*, not *class separability* (a high-variance direction may be nuisance). Use LDA if you have labels and want separation.
**SAR use**: dimensionality reduction of high-res SAR chips before SVM/SRC; reported **97.12 % recognition with SVM+PCA** [[R47]](#ref).

## [[26-Kernel Principal Component Analysis (KPCA)]]

Map $\mathbf{x}\to\Phi(\mathbf{x})$ implicitly via a kernel $k(\mathbf{x},\mathbf{y})=\langle\Phi(\mathbf{x}),\Phi(\mathbf{y})\rangle$ (Gaussian/polynomial), then do PCA in that space. Center the Gram matrix $\tilde{\mathbf{K}}=\mathbf{K}-\mathbf{1}\mathbf{K}-\mathbf{K}\mathbf{1}+\mathbf{1}\mathbf{K}\mathbf{1}$, solve $\tilde{\mathbf{K}}\boldsymbol\alpha=\lambda N\boldsymbol\alpha$, project:
$$z_j(\mathbf{x})=\sum_i \alpha_i^{(j)}\,\tilde k(\mathbf{x}_i,\mathbf{x}).$$
**Wins**: captures nonlinear structure (e.g. azimuth-dependent SAR signatures). **Costs**: $\mathcal{O}(N^3)$ training, must store training points, kernel/σ selection.
**Reported**: **97.53 % with SRC+KPCA**; combining linear (PCA) + nonlinear (KPCA) features beats either alone [[R47]](#ref).

## [[27-Wavelet Scattering-Denoising]]

**Two distinct uses — don't mix them up.**

**(a) Denoising**: DWT → threshold detail coefficients → inverse DWT. Soft threshold $T_\lambda(x)=\text{sgn}(x)\max(|x|-\lambda,0)$ with universal $\lambda=\sigma\sqrt{2\ln N}$ (or SURE/BayesShrink).
**(b) Scattering transform (Mallat)** — a *fixed*, unlearned deep network:
$$S_1=\big|x\star\psi_{\lambda_1}\big|\star\phi_J,\qquad S_2=\Big|\big|x\star\psi_{\lambda_1}\big|\star\psi_{\lambda_2}\Big|\star\phi_J,\ \ldots$$
Properties: **translation-invariant up to $2^J$**, **stable to small time-warping deformations** ($\lVert S(\mathcal{L}_\tau x)-S(x)\rVert\le C\lVert\nabla\tau\rVert_\infty\lVert x\rVert$), non-expansive (energy decreasing) ⇒ **low-variance, discriminative features from very few samples** [[R48]](#ref).
**Reported**: **100 % cross-validated accuracy with SVM** on a radar-return demo dataset [[R48]](#ref) — ⚠ treat 100 % as a *dataset-easiness* signal, not a performance claim.
**VNA/radar recipe**: apply per-trace (1-D) or per-spectrogram-column; concatenate $S_1,S_2$ (log-scaled) → SVM/RF.

## [[28-Cyclostationarity Analysis]]

**Intuition.** Human motion, rotating blades, and modulated emitters make the signal's **statistics periodic**, even when the signal looks like noise. Second-order periodicity is captured by the **cyclic autocorrelation**:
$$R_x^\alpha(\tau)=\lim_{T\to\infty}\frac1T\int_{-T/2}^{T/2}x\!\left(t+\tfrac\tau2\right)x^*\!\left(t-\tfrac\tau2\right)e^{-j2\pi\alpha t}dt,\qquad
S_x^\alpha(f)=\int R_x^\alpha(\tau)e^{-j2\pi f\tau}d\tau$$
$\alpha$ = **cycle frequency** (e.g. gait cadence, blade rate). Stationary noise has $S^\alpha\equiv0$ for $\alpha\neq0$ ⇒ **inherent noise/interference rejection**.
**Reported (HAR, FMCW, UoG dataset)**: **73.7 % raw → 85.4 % after self-adaptive denoising**; **Random Forest** best among SVM/RF/KNN [[R49]](#ref).
**VNA/radar recipe**: build the slow-time signal (range bin vs chirp index) or the micro-Doppler spectrogram, estimate $S^\alpha(f)$ (FFT accumulation method / strip spectral correlation), take features (peak $\alpha$, cyclic-domain profile, spectral coherence).

## [[29-Adaptive Thresholding Masking]]

**Otsu's method**: choose threshold $k$ maximizing between-class variance
$$\sigma_B^2(k)=\omega_0(k)\,\omega_1(k)\,\big[\mu_0(k)-\mu_1(k)\big]^2 .$$
Iterate/multi-level to build a **binary ROI mask** of the radar spectrogram; apply the mask to **magnitude, phase, and unwrapped phase** channels before classification [[R50]](#ref).
**Why it works**: removes empty time–Doppler bins that only contribute noise variance, so the classifier sees the salient signature; also shrinks the input ⇒ tiny models.
**Reported (5.8 GHz FMCW, Glasgow)**: **93.1 %** with SVM, model **2.06 MB**, training **20.58 s** [[R50]](#ref).
**Note**: the *same* adaptive-Otsu machinery is reused **inside MICF-DMAS** to set the coherence time windows (§36) — a nice cross-batch link.

---

# PART 8 — 🧠 Batch 7: Deep Learning (30–33)

## [[30-Convolutional Neural Networks (CNNs)]]

**Core.** $y^{(l)}=\sigma\big(W^{(l)}*y^{(l-1)}+b^{(l)}\big)$; weight sharing ⇒ translation equivariance; stacking ⇒ hierarchical receptive fields; pooling ⇒ local invariance.
**Inputs in this field**: SAR chips, range-Doppler / micro-Doppler maps, B-scan images, reconstructed BMI images, 3-D radar volumes.
**Reported**: MIC 3-D curtain **92.6 % threat detection / 94 % concealed-object detection** [[R2]](#ref); HAR **94.2 %** with a convolutional autoencoder front-end [[R51]](#ref); BMI classification with precision/recall/F1 [[R52]](#ref), [[R53]](#ref).
**Microwave-specific pitfalls**:
- **Speckle & azimuth sensitivity** in SAR ⇒ small pose changes break naive CNNs; use augmentation, physics-based simulation pretraining (SAMPLE-style), or complex-valued CNNs.
- **Small datasets** ⇒ transfer learning + heavy augmentation + cross-validation **by subject/phantom, not by frame** (frame-wise splits leak and inflate accuracy).
- **Complex data**: feed 2 channels (Re/Im) or magnitude+phase; discarding phase throws away the physics that made the image.

## [[31-Recurrent Neural Networks (RNNs)-LSTMs]]

**Core (LSTM).**
$$f_t=\sigma(W_f[h_{t-1},x_t]+b_f),\quad i_t=\sigma(W_i[\cdot]),\quad o_t=\sigma(W_o[\cdot]),$$
$$\tilde c_t=\tanh(W_c[h_{t-1},x_t]+b_c),\quad c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t,\quad h_t=o_t\odot\tanh(c_t).$$
The additive cell-state path fixes the vanishing gradient ⇒ long-range temporal dependencies (an *activity* unfolds over seconds).
**Architectures**: 1-D raw-signal LSTM; **CNN→LSTM** (spatial features per frame, temporal model across frames) — the standard HAR recipe [[R51]](#ref), [[R48]](#ref).
**Reported**: **100 %** on a *synthesized* cylinder/cone RCS dataset [[R48]](#ref) — ⚠ synthetic-only; expect a large drop on measured data.

## [[32-Physics-Informed Latent Diffusion Model]]

**Intuition.** The inverse problem is **non-unique**. A deterministic network is forced to output the *average* of all plausible answers (⇒ blur). A **conditional generative model** instead samples **many plausible permittivity maps**, and then a **forward EM solver picks the one that actually reproduces the measurement** [[R54]](#ref), [[R55]](#ref).

**Architecture (verified):**
1. **Autoencoder**: $100\times100$ permittivity grid → latent $16\times24\times24$; trained with **pixel + VGG16 perceptual + adversarial** losses (keeps edges, avoids over-smoothing).
2. **Conditional latent diffusion**: forward noising $q(z_t|z_0)=\mathcal{N}\!\big(\sqrt{\bar\alpha_t}z_0,(1-\bar\alpha_t)\mathbf{I}\big)$; reverse U-Net denoiser $\epsilon_\theta(z_t,t,c)$ trained with $\mathcal{L}=\mathbb{E}\lVert\epsilon-\epsilon_\theta\rVert^2$.
3. **Physics-aware conditioning** $c$: the $24\times24$ complex scattered-field matrix (Re/Im channels) is embedded by convolutions **plus sinusoidal positional encodings of transmitter coordinates** (so the net knows *where* each sensor is), injected at every denoising step via concatenation + **cross-attention**.
4. **Physics-based selection**: sample e.g. **100 candidates**, run each through a **forward solver**, choose
$$\hat\chi=\arg\min_{\chi^{(i)}}\big\lVert \mathbf{f}_{\text{meas}}-\mathcal{A}(\chi^{(i)})\big\rVert^2 .$$
*No ground-truth prior is used in the selection* — it is a pure data-consistency test.

**Reported MSEs** (image / data): synthetic→synthetic single-freq **0.0590 / 0.0848**; synthetic→**experimental** **0.0905 / 0.0869**; **multi-frequency (3.0, 3.5, 4.0, 4.5, 5.0 GHz) 0.0334 / 0.0669** ⇒ ≈**1/3** of single-frequency error [[R54]](#ref).
**VNA recipe.** Your measured $S$ matrix must be reshaped/normalized exactly like the training $24\times24$ conditioning tensor (same Tx/Rx ordering, same units, same background subtraction). Multi-frequency conditioning is the cheapest accuracy lever.
**Cost**: 100 diffusion samplings + 100 forward solves per image ⇒ seconds-to-minutes; trade candidates for latency.
**Why it matters**: this is the cleanest existing template for *"generative prior + physical verification"*, and it directly fixes the hallucination problem of method 10.

## [[33-End-to-End Denoising Classifier (DPDCNet)]]

**Intuition.** Denoising-for-humans and denoising-for-classifiers have **different objectives**. So train them **jointly**: a U-Net-like denoiser feeds a ResNet-18 classifier, one loss, one gradient [[R49]](#ref).

$$\mathcal{L}=\lambda\,\underbrace{\lVert \hat x_{\text{clean}}-x_{\text{clean}}\rVert}_{\text{denoise}}+\underbrace{\text{CE}\big(y,\,C_\phi(D_\theta(x_{\text{noisy}}))\big)}_{\text{classify}}$$

The denoiser is free to keep whatever the classifier needs (even "noise" that is actually signal) and discard the rest.
**Reported**: **97.4 %** overall on the UoG data with **correlated** noise; robust down to **−14 dB SNR**; inference **0.26 s/sample** [[R49]](#ref).
**Compare with 39**: the classical wavelet+adaptive filter pipeline got 85.4 %; the joint deep model gets 97.4 % — *that gap is the value of task-aware denoising.*
**Recipe**: input = complex I/Q (2 channels) or spectrogram; corrupt training data with **realistic correlated** noise (not just AWGN) — this is where most published robustness claims fail to transfer.

---

# PART 9 — 🧹 Batch 8: Clutter Removal & Preprocessing (34–39)

> [!important] Priority rule
> Clutter removal **before** beamforming buys more dB than any beamformer upgrade. A 60 dB skin reflection cannot be fixed by DMAS.

## [[34-Simple Time-Gating]]

Zero (or taper) the early-time samples containing antenna ringing / wall / skin reflection [[R35]](#ref), [[R36]](#ref), [[R56]](#ref):
$$s_g(t)=s(t)\cdot g(t),\qquad g(t)=0\ \text{for}\ t<t_{\text{clutter}}+\epsilon .$$
**Strength**: trivial, effective against a single dominant, temporally isolated reflector.
**Weakness**: kills targets **close to** the clutter (the classic "tumour near the skin" or "person right behind the wall"); a hard gate creates spectral ringing ⇒ use a smooth (Kaiser/Tukey) transition.

## [[35-Subspace Projection (e.g., MUSIC)]]

**Intuition.** Wall/skin clutter is **spatially smooth and highly correlated across channels** ⇒ it lives in a **few leading singular vectors**. Targets live in the rest.

**Clutter removal by SVD.** Form the data matrix $\mathbf{X}$ (channels × time or channels × frequency), $\mathbf{X}=\mathbf{U}\boldsymbol\Sigma\mathbf{V}^H$; remove the first $k$ components:
$$\mathbf{X}_{\text{clean}}=\Big(\mathbf{I}-\sum_{i\le k}\mathbf{u}_i\mathbf{u}_i^H\Big)\mathbf{X}.$$
Choose $k$ by the singular-value gap, by entropy, or by cross-validation on a target-free scan [[R57]](#ref).

**TR-MUSIC (super-resolution localization).** Build the multistatic response matrix $\mathbf{K}(f)$ ($K_{ij}$ = signal at Rx $i$ from Tx $j$), form the **time-reversal operator** $\mathbf{K}\mathbf{K}^H$, eigendecompose, keep the **noise subspace** $\{\mathbf{u}_n\}_{n>L}$ ($L$ = number of significant scatterers). With the background Green's steering vector $\mathbf{g}(\mathbf{r})=[G(\mathbf{r}_1,\mathbf{r}),\ldots,G(\mathbf{r}_N,\mathbf{r})]^T$:
$$\boxed{P_{\text{MUSIC}}(\mathbf{r})=\frac{1}{\sum_{n>L}\big\lvert\mathbf{u}_n^H\mathbf{g}(\mathbf{r})\big\rvert^2}}$$
Peaks = scatterer locations, with resolution **not limited by $\lambda/2$** *if* SNR and the background model are good [[R58]](#ref), [[R59]](#ref), [[R60]](#ref).
**Achilles heel**: $\mathbf{g}(\mathbf{r})$ requires an accurate **background Green's function** ⇒ extreme sensitivity to assumed $\varepsilon_b$ [[R61]](#ref); also needs a defensible signal/noise-subspace split (double-threshold / energy strategies exist).
**Reported**: piezoelectric-array damage localization — true (0,0) & (50,50) mm found at **(0,1) & (100,60) mm** (⚠ note the second error is large — read such numbers carefully) [[R62]](#ref); **TCR** used for MIMO TWI [[R63]](#ref).

## [[36-Coherence Factor-based Filtering (CF-DAS, MICF-DMAS)]]

**Coherence factor** — normalized agreement ∈ [0,1]:
$$\text{CF}(\mathbf{r})=\frac{\Big\lvert\sum_{m}s_m(\tau_m)\Big\rvert^2}{M\sum_m\big\lvert s_m(\tau_m)\big\rvert^2}\quad\Rightarrow\quad I_{\text{CF-DAS}}=\text{CF}\cdot I_{\text{DAS}} .$$
At a true focus all channels agree ⇒ CF→1; at clutter they disagree ⇒ CF→0. (Generalized CF averages over a neighbourhood to reduce variance.)

**MICF-DMAS (verified equations)** [[R3]](#ref):
1. Delay all channels to the focal point $e$.
2. For each **pair of channels** compute an **improved CF**; when the two tumour echoes do **not overlap in time**, apply an **adaptive-Otsu-derived window** $\mathrm{win}(n)$ around the detected echo start/stop:
$$\text{ICF}_{ij,ml,e}=\frac{\sum_n\big(\mathrm{win}_{ij}(n)\,[s_{ij,e}(n)+s_{ml,e}(n)]\big)^2}{\sum_n\big(s_{ij,e}^2(n)+s_{ml,e}^2(n)\big)}$$
(otherwise the unwindowed version).
3. **Multiply** the pairwise ICFs: $\text{MICF}_e=\prod \text{ICF}$ — a product **amplifies** the difference between the coherent tumour focus and everything else (one small factor kills the pixel).
4. Multiply the DMAS intensity:
$$I_e=\text{MICF}_e\times\Big\lvert\sum_{p}\sum_{q\neq p}s_{p,e}(n)\,s_{q,e}(n)\Big\rvert .$$

**Reported (homogeneous single-tumour phantom)** [[R3]](#ref):

| Method | D (mm) | SCR (dB) | CR |
|---|---|---|---|
| CF-DAS | 10.7 | 5.52 | 11.46 |
| DMAS | 11.3 | 6.09 | 11.92 |
| CF-DMAS | 9.6 | 10.61 | 17.68 |
| **MICF-DMAS** | **8.1** | **14.72** | **23.14** |

Two-tumour heterogeneous phantom: SCR 10.26 dB vs 4.03 (CF-DAS) — i.e. it **resolves and preserves both** targets. Setup: **6 Vivaldi antennas, 2.5–8 GHz, 1001 points, +10 dBm**, Keysight P5023B.
**Caveat**: products of many ICFs are numerically tiny and **very** aggressive — a slightly mis-delayed true target gets suppressed too. Validate with $v$-sensitivity sweeps.

## [[37-Background Subtraction]]

$$s_i^{\text{scat}}(t)=s_i^{\text{cal}}(t)-\frac{1}{M}\sum_{m=1}^{M}s_m^{\text{cal}}(t)$$
Exploits the (approximate) rotational symmetry of the breast/chamber: the average is dominated by skin + antenna + chamber, the tumour is not symmetric ⇒ it survives [[R36]](#ref).
**Reported**: detection of tumours as small as **2 mm** in a low-cost UWB CMI pipeline [[R64]](#ref).
**Caveats**: assumes the clutter is common-mode; a centrally located tumour is *partly symmetric* and gets attenuated; array irregularities break the assumption ⇒ use per-channel gain/phase equalization first.

## [[38-Dual-Channel Scale-Adaptive Clutter Suppression]]

A deep-learning clutter suppressor for breast screening: two channels at different scales (coarse clutter/skin structure vs fine tumour detail), adaptively fused [[R65]](#ref).
> [!warning] Low-confidence entry
> The taxonomy row mixes in "White Blood Cell morphological features" from an unrelated citation. Treat the *concept* (multi-scale learned clutter suppression) as sound and the *specific claims* as unverified until you read the actual paper.

**Where it fits**: a learned replacement for stages 3+6 of Part 1; must be trained on data from **your** array, or with heavy domain randomization.

## [[39-Self-Adaptive Filter (Wavelet-based Denoising)]]

**Pipeline**: wavelet decomposition → threshold detail coefficients → use the **denoised signal as the reference** $d(n)$ of an adaptive filter, whose parameters are then tuned online [[R49]](#ref).

**LMS core**:
$$y(n)=\mathbf{w}^H(n)\mathbf{x}(n),\quad e(n)=d(n)-y(n),\quad \mathbf{w}(n+1)=\mathbf{w}(n)+\mu\,e(n)\,\mathbf{x}^*(n).$$
Stability: $0<\mu<2/\lambda_{\max}$; NLMS normalizes by $\lVert\mathbf{x}\rVert^2$ for signal-level independence.
**Why "self-adaptive" beats fixed thresholds**: the threshold/step adapts to the *current* signal statistics instead of a global $\sigma$ assumption ⇒ better for non-stationary radar returns.
**Reported**: HAR accuracy **73.7 % → 85.4 %**; "sitting down" **96.8 %**, "standing up" **88.0 %** [[R49]](#ref).

---

# PART 10 — 🔗 The Unified View (how to *remember* all 39)

## 10.1 Everything is an approximation of $\mathcal{A}^{-1}$

| Family | What it does to $\mathcal{A}^{-1}$ | Members |
|---|---|---|
| **Adjoint** | replace by $\mathcal{A}^H$ (stable, blurry) | 1, 5, 12, 14, 15, 34 (gating = diagonal preconditioner) |
| **Weighted adjoint** | reweight by coherence/adaptive weights | 2, 4, 36 |
| **Iterative deconvolution** | approximate $(\mathcal{A}^H\mathcal{A})^{-1}$ by iterations | 3, 37+3 |
| **Regularized linear inverse** | $(\mathcal{A}^H\mathcal{A}+\lambda R)^{-1}\mathcal{A}^H$ | 6 (Born/Rytov), 16 (TSVD) |
| **Full nonlinear inverse** | Newton/alternating on the true nonlinear $\mathcal{A}$ | 7, 8, 9 |
| **Learned inverse** | $\mathcal{A}^{-1}\approx\mathcal{N}_\theta$ (+ physics check) | 10, 11, 32 |
| **Subspace inverse** | invert only on the signal subspace | 35 |
| **Skip inversion** | classify features instead of imaging | 25–31, 33 |
| **Make $\mathcal{A}$ correct first** | metrology: remove system errors | 13, 17–24, 39 |

## 10.2 Decision tree

```mermaid
flowchart TD
    Q1{"Absolute phase + amplitude<br/>calibrated multistatic data?"}
    Q1 -->|No| R["Radar only: 1/2/3/5 + 34/36/37"]
    Q1 -->|Yes| Q2{"Need permittivity numbers?"}
    Q2 -->|No| Q3{"Uniform planar aperture?"}
    Q3 -->|Yes| RMA["12 RMA (fast)"]
    Q3 -->|No| BPA["5 Backprojection"]
    Q2 -->|Yes| Q4{"Good initial guess / known shape?"}
    Q4 -->|Yes| LS["9 Level-set (few params)"]
    Q4 -->|No| Q5{"Compute budget?"}
    Q5 -->|Offline, high| GN["8 MR-GNI or 7 CSI (+ multi-freq)"]
    Q5 -->|Real-time| ML["10 ANN / 11 BIM-CNN / 32 diffusion+forward check"]
```

## 10.3 Complexity & data-requirements cheat table

| Method | Per-image cost | Needs multistatic? | Needs absolute phase? | Needs training? |
|---|---|---|---|---|
| 1 DAS | $\mathcal{O}(PM)$ | no | no | no |
| 2 DMAS | $\mathcal{O}(PM^2)$ | no | no | no |
| 3 itDAS | $\times$ 6–20 iterations | no | no | no |
| 4 MVDR | $\mathcal{O}(PM^{2\text{–}3})$ | yes (for $\mathbf{R}$) | yes | no |
| 5 BPA | $\mathcal{O}(PMN_f)$ | no | **yes** | no |
| 12 RMA | $\mathcal{O}(N^3\log N)$ | optional | yes | no |
| 7/8/9 | forward solves × iters | **yes** | **yes** | no |
| 10/11/32 | ms–min (after training) | yes | yes | **yes** |
| 35 MUSIC | $\mathcal{O}(M^3+PM^2)$ | **yes** | **yes** | no |
| 25–29 | trivial | no | no | small data |
| 30/31/33 | ms (after training) | no | no | **yes** |

## 10.4 Debugging table (symptom → likely cause → fix)

| Symptom | Likely cause | Fix |
|---|---|---|
| Bright ring at image centre | DC/low-frequency artefact from non-harmonic lowpass IFFT | bandpass mode, or proper DC extrapolation |
| Target displaced radially | wrong $v$ / $\varepsilon_r$ | autofocus (§1.6), known-target calibration |
| Target smeared azimuthally | antenna position error / dispersion / missing carrier phase in BPA | survey geometry, deconvolve $H(f)$, restore $e^{j\omega_c\tau}$ |
| Everything is clutter | no reference subtraction | §1.3 before beamforming |
| DMAS worse than DAS | envelopes used instead of RF; dispersion; DC pedestal | use complex traces, F-DMAS bandpass |
| MVDR/MUSIC deletes the tumour | steering mismatch, coherent multipath | diagonal loading, spatial smoothing, FB averaging, robust Capon |
| itDAS gets noisier after ~10 iters | over-iteration | stop at ~6, or discrepancy-based stopping |
| CSI stagnates | local minimum, single frequency | frequency hopping, multi-frequency, better init from DAS/MUSIC |
| NN works on simulation, fails on measurement | domain gap, scale mismatch | per-channel gain/phase calibration, noise augmentation, physics residual check |
| Gated S-parameters look non-causal | gate too narrow / too sharp | widen gate, smoother roll-off, check IEEE-370 metrics |
| Repeatability poor across days | cable drift, temperature | re-cal, phase-stable cables, reference channel |

---

# PART 11 — 🧠 Memory Aids

## 11.1 Flashcards (Obsidian Spaced-Repetition style)

#flashcards/microwave

Range resolution formula? :: $\delta R = v/(2B)$ — bandwidth, not pulse length.
Unambiguous range of a stepped-frequency sweep? :: $R_{\max}=v/(2\Delta f)$.
Native time step of an $N_f$-point sweep? :: $\Delta t = 1/(N_f\Delta f)\approx 1/B$.
Max spatial step to avoid grating lobes? :: $\lambda_{\min}/2$ **in the medium**.
Why does DAS have high clutter? :: the auto-terms $\sum_m s_m^2$ let one channel paint every pixel.
What does DMAS remove? :: the auto-terms; it keeps only pairwise cross-terms (corroboration).
Why signed square root in DMAS? :: restore units and sign so the outer sum doesn't rectify.
Why F-DMAS bandpass? :: the pair products create a DC pedestal + a $2f_0$ component; keep $2f_0$.
itDAS update rule? :: $I^{n+1}=\frac{I^n}{\hat B[U]}\hat B\!\left[D\frac{\hat F[U]}{\hat F[I^n]}\right]$ (MLEM).
Why stop itDAS early? :: later iterations amplify noise; ~6 iterations was optimal.
MVDR weight vector? :: $w=\frac{R^{-1}a}{a^H R^{-1}a}$; output power $=1/(a^H R^{-1}a)$.
MVDR's killer failure in tissue? :: signal self-nulling from speed/steering mismatch.
Two cures for coherent multipath in MVDR? :: spatial smoothing (subarrays) + forward–backward averaging; plus diagonal loading.
BPA vs RMA? :: BPA = exact for arbitrary apertures, slow; RMA = FFT-fast, needs uniform planar grid.
Stolt mapping? :: $k_z=\sqrt{4k^2-k_x^2-k_y^2}$, resample $k\to k_z$.
Born validity? :: weak scatterer, extra phase $\lesssim\pi$ ($|\chi|ka\lesssim1$).
Rytov better for? :: large smooth objects, forward scattering / transmission tomography.
CSI's two unknowns? :: contrast source $w$ and contrast $\chi$; $\chi=\frac{\sum_j w_j\bar E_j}{\sum_j|E_j|^2}$.
MR-GNI's key advantage? :: regularization weight set automatically by the multiplicative cost (data misfit).
Level set's superpower? :: topology changes (merge/split) without re-parameterization.
Why fully-connected ANN for direct inversion? :: inverse scattering is globally coupled; CNN locality is the wrong prior.
Why hybrid BIM→CNN? :: physics guarantees data consistency; CNN only deblurs (local task).
Diffusion + forward solver: why? :: non-uniqueness ⇒ sample many candidates, pick min scattered-field MSE.
Adjoint vs inverse? :: $A^H$ weights modes by $\sigma_n$ (stable, blurry); $A^{-1}$ by $1/\sigma_n$ (sharp, noise-exploding).
TSVD tells you? :: the degrees of freedom / information content of your system, before imaging.
TDR distance? :: $d=vt/2$; $\rho=(Z_L-Z_0)/(Z_L+Z_0)$.
Gating separation rule? :: >100 ps between fixture and DUT (≈15 mm microstrip).
Pulse compression ratio & PSL of LFM? :: $TB$; unweighted sinc PSL $=-13.2$ dB.
SOLT unknowns (one port)? :: directivity, source match, reflection tracking (3 standards → 3 equations).
TRL's mathematical core? :: $M_L M_T^{-1}=T_A T_{line} T_A^{-1}$ ⇒ eigenvalue problem.
TRL line-length constraint? :: ~20°–160° electrical length difference from thru ⇒ multiline TRL.
2x-thru de-embedding formula? :: $T_{DUT}=T_A^{-1}T_{meas}T_B^{-1}$.
PCA supervised or unsupervised? :: **unsupervised** (taxonomy says otherwise — it's wrong).
Otsu objective? :: maximize $\omega_0\omega_1(\mu_0-\mu_1)^2$.
Coherence factor? :: $\mathrm{CF}=|\sum s|^2/(M\sum|s|^2)\in[0,1]$.
MUSIC pseudospectrum? :: $P(r)=1/\sum_{n>L}|u_n^H g(r)|^2$ (noise subspace ⟂ steering vector).
Why does MUSIC fail in heterogeneous media? :: $g(r)$ needs an accurate background Green's function.
SMR vs SCR? :: SMR uses **mean** clutter; SCR uses **max** clutter (check 10 vs 20 log!).

## 11.2 One-page formula sheet

$$v=\frac{c}{\sqrt{\varepsilon_r'}},\quad \tau=\frac{2R}{v},\quad \delta R=\frac{v}{2B},\quad \Delta t=\frac1{N_f\Delta f},\quad R_{\max}=\frac{v}{2\Delta f}$$
$$I_{\text{DAS}}=\Big|\sum_m w_m s_m(\tau_m)\Big|^2,\quad
I_{\text{DMAS}}=\Big|\sum_{m<n}\text{sgn}(s_ms_n)\sqrt{|s_ms_n|}\Big|^2,\quad
I_{\text{BPA}}=\sum_{m,n}S(f_n,\mathbf{r}_m)e^{j2k_nR_m}$$
$$I_{\text{MVDR}}=\frac{1}{\mathbf{a}^H\mathbf{R}^{-1}\mathbf{a}},\quad
\text{CF}=\frac{|\sum_m s_m|^2}{M\sum_m|s_m|^2},\quad
P_{\text{MUSIC}}=\frac{1}{\sum_{n>L}|\mathbf{u}_n^H\mathbf{g}|^2}$$
$$\chi=\frac{\tilde\varepsilon_r-\tilde\varepsilon_{r,b}}{\tilde\varepsilon_{r,b}},\quad w=\chi E,\quad E=E^{\text{inc}}+\mathcal{G}_Dw,\quad f=\mathcal{G}_Sw,\quad \chi_{\text{CSI}}=\frac{\sum_j w_j\bar E_j}{\sum_j|E_j|^2}$$
$$\text{SMR}=20\log_{10}\frac{S_{\max}}{C_{\text{mean}}},\qquad \text{SCR}=20\log_{10}\frac{S_{\max}}{C_{\max}}$$

## 11.3 Glossary

**Apodization** — amplitude taper across the aperture to lower sidelobes. **Autofocus** — estimating propagation/geometry errors by maximizing image sharpness. **Contrast** $\chi$ — normalized permittivity difference. **Contrast source** $w=\chi E$ — equivalent polarization current. **DoF/NDF** — retrievable independent parameters. **ICZT** — inverse chirp-z transform (zoom time grid). **Multistatic** — every Tx–Rx pair recorded. **PSF** — image of a point target. **Stolt interpolation** — $k\to k_z$ resampling. **TRO** — time-reversal operator $KK^H$. **2x-thru** — back-to-back fixture standard for bisection.

---

<a id="ref"></a>
# PART 12 — 📚 References

*(All links are the real sources cited in your taxonomy plus the primary papers verified while writing this note.)*

- **[R1]** Reimer T. et al., *The Application of an Iterative Structure to the Delay-and-Sum and the Delay-Multiply-and-Sum Beamformers in Breast Microwave Imaging* — https://pmc.ncbi.nlm.nih.gov/articles/PMC7345629/ · code: https://github.com/TysonReimer/itDAS
- **[R2]** *MIC: Microwave Imaging Curtain for Dynamic and Automatic Detection* — https://pmc.ncbi.nlm.nih.gov/articles/PMC10708795/
- **[R3]** *Multiplicative Improved Coherence Factor Delay Multiply and Sum (MICF-DMAS)*, Appl. Sci. 14(9):3820 — https://www.mdpi.com/2076-3417/14/9/3820
- **[R4]** *Machine Learning Approach to Quadratic Programming-Based Inverse Scattering (BIM-CNN)*, Sensors 22(11):4122 — https://www.mdpi.com/1424-8220/22/11/4122
- **[R5]** *What is Automatic Fixture Removal (AFR)?* — https://rfessentials.com/resources/rf-glossary/automatic-fixture-removal/
- **[R6]** Xie Y. et al., *Multistatic Adaptive Microwave Imaging (MAMI)* — https://www2.isye.gatech.edu/~yxie77/MAMI_TBME.pdf
- **[R7]** Klemm M. et al., *Improved Delay-and-Sum Beamforming for Breast Cancer Detection* — https://research-information.bris.ac.uk/en/publications/improved-delay-and-sum-beamforming-algorithm-for-breast-cancer-de/
- **[R8]** Matrone G. et al., *The Delay Multiply and Sum Beamforming Algorithm in Ultrasound B-Mode Medical Imaging* — https://www.researchgate.net/publication/268795969_The_Delay_Multiply_and_Sum_Beamforming_Algorithm_in_Ultrasound_B-Mode_Medical_Imaging
- **[R9]** *Specific Filtered Delay Multiply and Sum beamforming*, Ultrasonics (2025) — https://www.sciencedirect.com/science/article/pii/S0041624X25001684
- **[R10]** Kirchner T. et al., *Signed Real-Time Delay Multiply and Sum Beamforming* — https://www.mdpi.com/2313-433x/4/10/121
- **[R11]** itDAS reference implementation — https://github.com/TysonReimer/itDAS
- **[R12]** *Weighted delay-and-sum beamformer for breast cancer detection* (MVDR discussion) — https://www.sciencedirect.com/science/article/abs/pii/S0263224121002864
- **[R13]** *Comparative Study of the Rytov and Born Approximations* — https://www.jpier.org/ac_api/download.php?id=17081003
- **[R14]** *A family of approximations spanning the Born and Rytov scattering series* — https://opg.optica.org/viewmedia.cfm?r=1&seq=0&uri=oe-14-19-8837
- **[R15]** van den Berg P.M. et al., *Contrast Source Inversion Method: State of Art* — https://www.jpier.org/issues/volume.html?paper=0106113
- **[R16]** *Extended Contrast Source Inversion*, Inverse Problems 15 (1999) — https://iopscience.iop.org/article/10.1088/0266-5611/15/5/315
- **[R17]** *Sparsity-constrained contrast source inversion* — https://pubmed.ncbi.nlm.nih.gov/27914373/
- **[R18]** *The Finite-Element Contrast Source Inversion Method* (FEM-CSI) — https://mspace.lib.umanitoba.ca/bitstreams/0b77dc23-68ba-4ade-a581-137104085279/download · also https://www.ursi.org/proceedings/procGA08/papers/KBEp10.pdf
- **[R19]** Abubakar A. et al., *Microwave Biomedical Imaging Using the Multiplicative Regularized Gauss–Newton Inversion* — https://home.cc.umanitoba.ca/~lovetrij/EMILab/research/PDF/journals/jp32.pdf
- **[R20]** Dorn O., Lesselier D., *Level set methods for inverse scattering (Topical Review)* — https://ui.adsabs.harvard.edu/abs/2006InvPr..22R..67D/abstract
- **[R21]** *Shape Reconstruction Using the Level Set Method* — https://ieeexplore.ieee.org/iel5/7727/4446029/04470570.pdf
- **[R22]** *An End-to-End Deep Learning Approach for Quantitative Microwave Breast Imaging* (ANN, 120k profiles, 3.5 ms) — https://pmc.ncbi.nlm.nih.gov/articles/PMC9687617/
- **[R23]** Zhuge X., Yarovoy A., *Three-dimensional near-field MIMO array imaging using range migration techniques* — https://pubmed.ncbi.nlm.nih.gov/22345541/
- **[R24]** *Efficient range migration algorithm for near-field MIMO array imaging* (adjoint-operator view) — https://www.sciencedirect.com/science/article/abs/pii/S1051200422004523
- **[R25]** *Stolt Interpolation-Free Range Migration Algorithm for Dynamic-Aperture MIMO* — https://www.researchgate.net/publication/391373661_Stolt_Interpolation-Free_Range_Migration_Algorithm_for_Dynamic-Aperture-Based_Computational_MIMO_Microwave_Imaging
- **[R26]** *Generalized range migration algorithm for metasurface antenna SAR* — https://www.academia.edu/116122150/Generalized_range_migration_algorithm_for_synthetic_aperture_radar_image_reconstruction_of_metasurface_antenna_measurements
- **[R27]** *Multistatic 3-D microwave imaging with dynamic metasurface antennas* — https://hal.science/hal-04706190v1/document
- **[R28]** Reid M., *Microwave Antenna Holography* (DESCANSO, DSN) — https://descanso.jpl.nasa.gov/monograph/series10/08_Reid_chapt8.pdf
- **[R29]** *MeerKAT Holography Measurements in the UHF, L, and S bands* — https://arxiv.org/html/2301.06752v1
- **[R30]** *Microwave antenna holography* (aperture efficiency) — https://www.researchgate.net/publication/3118054_Microwave_Antenna_Holography
- **[R31]** *UWB Microwave Imaging for Medical Applications* (Huygens' principle, discone 1–1.6 GHz) — https://www.scribd.com/document/346882254/2P5-0808
- **[R32]** *A TSVD Analysis of Microwave Inverse Scattering for Breast Imaging* — https://pmc.ncbi.nlm.nih.gov/articles/PMC4175716/
- **[R33]** Copper Mountain, *VNA Gating with Time Domain Processing* — https://coppermountaintech.com/vna-gating-with-time-domain-processing/ · modes: https://coppermountaintech.com/help-cmtvna/1-port/time-domain-transformation.html
- **[R34]** Copper Mountain, *Making Material Measurements with a VNA* — https://coppermountaintech.com/making-material-measurements-with-a-vna/
- **[R35]** *Through-the-wall radar imaging, signal processing and applications* (thesis) — https://theses.hal.science/tel-05625381/document
- **[R36]** *A low-cost UWB microwave imaging system for early-stage breast cancer detection* — https://link.springer.com/article/10.1007/s11042-024-19761-0
- **[R37]** *Pulse Compression Radar System Analysis*, Microwave Journal — https://www.microwavejournal.com/articles/25733-pulse-compression-radar-system-analysis
- **[R38]** IEEE TechNav, *Pulse compression methods* — https://technav.ieee.org/area/pulse-compression-methods/
- **[R39]** *Assessment of Measurement Uncertainty for S-Parameter Measurements* (GCPW, 12- vs 8-term) — https://pmc.ncbi.nlm.nih.gov/articles/PMC11175335/
- **[R40]** Rohde & Schwarz, *VNA calibration methods and standards* — https://www.rohde-schwarz.com/us/products/test-and-measurement/essentials-test-equipment/spectrum-analyzers/vna-calibration-methods-and-standards_258187.html
- **[R41]** Keysight, *TRL and LRM Calibration* — https://helpfiles.keysight.com/csg/N1930xB/VNACalAndMeas/TRL_and_LRM_Calibration.htm
- **[R42]** *On-Wafer Microwave Measurements and De-embedding* (Artech House) — https://us.artechhouse.com/On-Wafer-Microwave-Measurements-and-De-embedding-P1816.aspx
- **[R43]** NIST, *An Optimal Multiline TRL Calibration Algorithm* — https://www.nist.gov/document/multilinenoisepdf
- **[R44]** scikit-rf, *Multiline TRL* (working code) — https://scikit-rf.readthedocs.io/en/latest/examples/metrology/Multiline%20TRL.html
- **[R45]** Hatab Z., *multiline-trl-calibration* (code + theory) — https://github.com/ZiadHatab/multiline-trl-calibration
- **[R46]** *A de-embedding method based on combining time and frequency domain (AFR)*, Sci. Rep. (2025) — https://www.nature.com/articles/s41598-025-02785-3
- **[R47]** *Target Recognition of SAR Images Based on SVM and KSRC* (PCA/KPCA) — https://pmc.ncbi.nlm.nih.gov/articles/PMC8665893/
- **[R48]** MathWorks, *Radar Target Classification Using Machine Learning and Deep Learning* (wavelet scattering, LSTM) — https://www.mathworks.com/help/radar/ug/radar-target-classification-using-machine-learning-and-deep-learning.html
- **[R49]** *Radar-based human activity recognition using denoising techniques and DPDCNet*, IET RSN — https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/rsn2.12501
- **[R50]** *Radar-based human activity recognition with adaptive thresholding*, Sci. Rep. (2023) — https://www.nature.com/articles/s41598-023-30631-x
- **[R51]** *A Survey of Deep Learning-Based Human Activity Recognition Using Radar* — https://www.mdpi.com/2072-4292/11/9/1068
- **[R52]** *A Deep Learning Framework for Breast Cancer Detection from RF Microwave Images* — https://scholar.xjtu.edu.cn/en/publications/a-deep-learning-framework-for-breast-cancer-detection-from-rf-mic/
- **[R53]** *Breast Cancer Detection Using Deep Learning* — https://arxiv.org/pdf/2304.10386
- **[R54]** Chehelgami S. et al., *Physics-Guided Conditional Diffusion Networks for Microwave Image Reconstruction* — https://arxiv.org/html/2510.25729v1
- **[R55]** IEEE version of [R54] — https://ieeexplore.ieee.org/iel8/8566058/8911222/11666995.pdf
- **[R56]** *Clutter Rejection Techniques for Microwave Head Imaging* — https://www.ieice.org/~isap/ISAP_Archives/2015/pdf/p297-zamani.pdf
- **[R57]** Tivive F., Bouzerdoum A., Amin M., *A Subspace Projection Approach for Wall Clutter Mitigation* — https://homepage.villanova.edu/moeness.amin/paper_pdf/tivive_bouser_amin_SubProjApp_April2015.pdf
- **[R58]** *Vectorial Extension of TR-MUSIC for Microwave Breast Imaging* — https://www.techrxiv.org/doi/abs/10.36227/techrxiv.176158620.04146078
- **[R59]** Fasoula A. et al., *On-Site Validation of a Microwave Breast Imaging System (TR-MUSIC)* — https://pmc.ncbi.nlm.nih.gov/articles/PMC6163546/
- **[R60]** *Time-reversal microwave imaging for localization and classification* — https://www.semanticscholar.org/paper/Time-reversal-microwave-imaging-for-the-and-of-Hossain-Yang/05cf423d6ea94fa213d9bc7dfd549c00bbdc33aa
- **[R61]** *Application of MUSIC-type imaging for anomaly detection* (background sensitivity) — https://www.sciencedirect.com/science/article/abs/pii/S0898122124003699
- **[R62]** *A Local TR-MUSIC Algorithm for Damage Imaging*, Sensors 21(10):3334 — https://www.mdpi.com/1424-8220/21/10/3334
- **[R63]** *Minimizing clutter for contrast target detection with MIMO-based through-wall imaging* — https://www.cambridge.org/core/journals/inter 