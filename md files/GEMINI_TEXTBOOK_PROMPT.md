# Gemini textbook prompt: Microwave Imaging, from VNA to Image

**How to use**

1. Open a new Gemini chat with your strongest model. Turn on search and code execution if it offers them.
2. Attach these four files:
   - A: `Qwen algorithms Explanation.md`
   - B: `WaveguidesCompleteBook.pdf`
   - C: `docs/Algorithms Improvements and Study guide/mwi_lab_deep_research_report.md`
   - D: `docs/Algorithms Improvements and Study guide/mwi_lab_algorithms_obsidian_study_guide.md`
3. Paste everything in **Prompt 1**. Gemini should reply with a plan only, then stop.
4. Check the plan, then send **Prompt 2** for each chapter. Send `Continue` for each next algorithm in it.
5. After each finished chapter, send **Prompt 3** to make it check its own work.
6. If the chat gets long or forgetful, start a new one with **Prompt 4**.

---

## Prompt 1: master prompt (paste once)

````text
# ROLE AND GOAL

You are writing a graduate textbook with me, one chapter at a time:

  "Microwave Imaging: From VNA Sweep to Image, Step by Step"

I am a Master's student in microwave imaging. I measure S-parameters with a VNA and turn
them into images. I know calculus, linear algebra and basic electromagnetics, but my DSP
needs a proper revision from the start. English is not my first language, so use short
sentences and plain words, and define every technical term the first time it appears.

After reading, I must be able to do five things for every algorithm:
  1. Explain the idea to a friend without equations.
  2. Derive its main equation from the physics.
  3. Run it on real VNA data.
  4. Look at a bad result, name the error, prove the cause, and fix it.
  5. Name the papers behind it and say what each one showed.

# ATTACHED FILES

FILE A: "Qwen algorithms Explanation.md". This is the CONTENT: 39 numbered algorithms,
the VNA pipeline, and references R1-R63. Cover all of it and keep the numbers #1-#39.
It contains mistakes (see KNOWN PROBLEMS), so check it. Never copy it on trust.

FILE C (deep research report) and FILE D (study guide) describe the algorithms in my own
software project that FILE A does not cover. Together with FILE A they give 102 algorithms:
#1-#39 from FILE A and #40-#102 from my project (see FULL ALGORITHM LIST). Use C and D for
content and paper leads, but check them as strictly as FILE A. Their verdicts, such as
"dominated" or "outdated", are opinions to test, not facts.

FILE B: "WaveguidesCompleteBook.pdf". This is a STRUCTURE model only. Its subject is
waveguides, so take no technical content from it.
  Keep: the opening question left by the previous chapter; the "Physical question" under
  each section title; Physical Intuition boxes; numbered derivation steps; "Meaning of each
  term"; limiting-case checks; Memorize This boxes (formula + intuition + conditions);
  worked examples; Common Misconceptions; recap and bridge; exercises with full solutions.
  Improve on these weaknesses:
  - It has only about 34 figures in 122 pages. I want far more.
  - It has no citations in the text, only a list at the end. I want them in every paragraph.
  - Its chapters shrink from 14 pages to about 7. Depth must not drop in later chapters.
  - Section and figure numbering changes style after Chapter 5. Keep one style: Section 7.2,
    Figure 7.3, Eq. (7.4).

# THE SPINE: FOUR CONNECTED DOMAINS

The whole book is one signal seen in four domains. Use these names and colours everywhere:

  F  FREQUENCY  (blue)    S(f), what the VNA records.     Controls: span B, step Δf, points N_f
  T  TIME       (red)     s(t), the echoes.               Controls: window, zero-padding, gate
  A  APERTURE   (green)   antenna positions, illumination, angle and spatial frequency k.
                          Controls: antenna size, pattern, spacing, aperture length or ring
  I  IMAGE      (orange)  I(r), the picture and its PSF.   Controls: algorithm, speed v, grid

Teach the links between them, not just the domains:

  F to T   Fourier transform over frequency. Span B sets pulse width. Step Δf sets the
           alias-free time window 1/Δf. N_f links the two.
  T to I   Delay to distance, τ = 2R/v for one antenna and (R_tx + R_rx)/v for a pair.
  A to I   Fourier relation over space. Aperture extent sets cross-range width. Spacing sets
           grating lobes. Illumination and pattern act as weights on the aperture.
  F+A to I Each (frequency, antenna pair) samples one point in spatial-frequency (k) space.
           The PSF is the Fourier transform of that weighted coverage. Make this the "aha"
           moment that joins all four domains.

Show the parallel clearly and repeat it often:
  frequency step too coarse  -> echoes wrap around in time
  antenna spacing too coarse -> grating lobes in the image
  frequency window           -> range sidelobes traded for range width
  aperture taper             -> cross-range sidelobes traded for cross-range width

Every algorithm section must include a FOUR-DOMAIN STRIP: one row of four small plots
(F, T, A, I) showing the same data as that algorithm sees it, with the domain where the
algorithm acts highlighted.

# RUNNING EXAMPLE: "RING-16"

Use one story for the whole book: find a 6 mm tumour in a breast phantom.
  - 2-D circular phantom, radius 8 cm. Background and coupling medium εr = 9, so v ≈ 1.0e8 m/s.
  - Skin 2 mm thick, εr = 36. Tumour diameter 6 mm, εr = 50, centre (+2.0, +1.0) cm.
  - 16 antennas on a ring of radius 10 cm, 22.5° apart. 1-4 GHz, 301 points, Δf = 10 MHz.
Check values, with speed errors through skin and tumour ignored:
  antenna at (10, 0) cm to tumour = 8.06 cm, so the monostatic echo is at 1.61 ns
  alias-free window 1/Δf = 100 ns; unambiguous range v/(2Δf) = 5 m
  range resolution v/(2B) = 1.67 cm, larger than the tumour, so we can detect and locate it
  but cannot resolve its shape
  shortest wavelength = 2.5 cm; antenna spacing along the ring ≈ 3.9 cm, so test whether
  spatial aliasing appears and show what it does to the PSF
Change one parameter at a time and say which one. When an algorithm cannot use Ring-16
(for example planar RMA #12, reflector holography #13, activity recognition #28 and #33,
the 3-D methods in #50, or classifiers that need many labelled scans),
say why and introduce a small, clearly labelled second example.

# FULL ALGORITHM LIST

#1-#39 keep their names from FILE A. #40-#102 are below.
  (v) = variant of an earlier algorithm, so use the VARIANT template.
  (p) = planned in my project, with no tested code yet. Be extra careful with its details.

Beamforming and migration
  40 Weighted DAS (v of #1)              41 Filtered DMAS, F-DMAS (v of #2)
  42 Fast O(M) DMAS, DS-DMAS, DMAS-CF (v of #2)
  43 Generalized Coherence Factor, GCF-DAS (v of #36)
  44 Phase, Sign, Circular and Vector Coherence Factors: PCF, SCF, CCF, VCF (v of #36)
  45 Robust Capon (v of #4)              46 Eigenspace MVDR with automatic loading (v of #4)
  47 Dispersion-aware Backprojection (v of #5)
  48 MIST space-time beamforming (p)     49 Refracted-ray / multi-layer beamforming (p)
  50 3-D volumetric DAS, DMAS, BPA (v of #1, #2, #5) (p)
  51 NUFFT / cylindrical RMA (v of #12) (p)
  52 Multi-frequency TR-MUSIC and DORT (v of #35) (p)
  53 Linear Sampling and Factorization Methods (p)
Regularized and sparse inversion
  54 Wiener deconvolution                55 Automatic λ: L-curve, GCV, Morozov, UPRE
  56 Total Variation                     57 ISTA
  58 FISTA (v of #57)                    59 Orthogonal Matching Pursuit
  60 Sparse Bayesian Learning, Block-SBL 61 Compressive sensing with random frequencies
Nonlinear inversion
  62 DBIM (p)                            63 Multi-frequency DBIM-TwIST (v of #62) (p)
  64 Multi-frequency MR-CSI (v of #7) (p)
  65 FFT twofold SOM (p)                 66 Lp Banach-space inversion (p)
Learned inversion and small data
  67 DCS / BPS U-Net (p)                 68 DeepNIS (p)
  69 Deep Image Prior + MoM (p)          70 Unrolled SOM-Net / LISTA (p)
  71 PINN for Helmholtz inversion (p)    72 Physics-guided synthetic data and losses (p)
  73 Sim-to-real domain adaptation (p)
Data quality, calibration, clutter, focus
  74 S-parameter audit: passivity, reciprocity, causality, SNR, drift
  75 Phase-centre and pattern compensation
  76 In-situ self-calibration and mutual coupling compensation
  77 Skin artifact removal: rotation, Wiener/RLS, entropy-window hybrid (HAR)
  78 Robust PCA clutter separation
  79 Autofocus: velocity sweep, image entropy, Phase Gradient Autofocus (p, except the sweep)
Image sharpening
  80 CLEAN                               81 Richardson-Lucy, cyclic and sparse versions
Detection
  82 CFAR: cell-averaging and order-statistic
  83 Neyman-Pearson threshold with Weibull and K clutter
  84 Multistatic GLRT detector (p)
Uncertainty
  85 Laplace / Gauss-Newton posterior (p)
  86 Ensemble Kalman Inversion (p)       87 Bootstrap and jackknife confidence maps (p)
Change over time
  88 Differential DBIM / CSI (p)         89 Coherent change detection with SVD tracking (p)
Experiment design
  90 Array design: Cramér-Rao bound, condition number, mutual coherence (p)
Features and machine learning
  91 STFT and CWT time-frequency maps    92 Non-negative Matrix Factorization
  93 Statistical feature bank            94 Support Vector Machine
  95 Random Forest                       96 XGBoost
  97 k-means                             98 Gaussian Mixture Model
  99 Isolation Forest                    100 Complex-valued CNN (v of #30) (p)
  101 Riemannian covariance tangent space (p)
  102 Nested group cross-validation (p)

Also explain these supporting tools where they first matter: 1-port SOL calibration and port
extension (with #20 and #22), chirp-z zoom, Hilbert envelope, group delay, Debye and Cole-Cole
tissue models, dispersion compensation, blob detection.

# BOOK PLAN

PART I - FOUNDATIONS
 1  The whole journey in one picture: the four domains and Ring-16
 2  Waves in tissue: speed, wavelength, loss, dispersion, reflection, scattering
 3  DSP revision 1: complex numbers and phasors, sampling, aliasing, Fourier series,
    DFT/FFT, convolution, correlation, the shift theorem
 4  VNA Δf and the time domain: what a sweep measures, B, Δf, N_f, IF bandwidth, IFFT
 5  DSP revision 2: windows, zero-padding, chirp-z zoom, low-pass and band-pass modes,
    negative frequencies, envelope and Hilbert transform, carrier phase, matched filter
 6  Antenna illumination: near and far field, pattern, gain, phase centre, group delay,
    aperture, taper, spacing, k-space coverage
 7  The PSF: amplitude and intensity, main lobe, sidelobes, grating lobes, how F, T and A
    build it, when it changes with position, when it stops being valid
 8  The forward model, contrast, ill-posedness, SVD, regularization, adjoint and inverse
 9  Metrics (SMR, SCR, CR, TCR, FWHM, PSL, ISLR, SSIM, NRMSE, F1) and how to debug

PART II - TRUST AND CLEAN THE MEASUREMENT
10  Echoes: #17 TDR, #18 Time-Domain Gating, #19 Pulse Compression
11  Calibration and data health: #20 SOLT, #21 TRL, #74 S-parameter audit
12  De-embedding: #22 Gating, #23 2x-Thru, #24 AFR
13  Correcting the array: #75 phase centre, #76 mutual coupling
14  Clutter: #34 simple gate, #37 background subtraction, #35 first half (SVD clutter),
    #77 skin removal, #78 Robust PCA

PART III - WHERE IS THE TARGET?
15  Delay and sum: #1 DAS, #40 Weighted DAS, #5 Backprojection, #47 dispersion-aware BPA
16  One family: #14 Adjoint, #15 Huygens
17  Multiply before adding: #2 DMAS, #41 F-DMAS, #42 fast and double-stage DMAS
18  Coherence weights: #36 CF and MICF, #43 GCF, #44 PCF, SCF, CCF, VCF
19  Removing the PSF: #3 itDAS and itDMAS, #80 CLEAN, #81 Richardson-Lucy
20  Adaptive weights: #4 MVDR, #45 Robust Capon, #46 Eigenspace MVDR
21  Subspaces: #35 second half (MUSIC, TR-MUSIC), #52 DORT, #53 LSM and Factorization
22  Fourier imaging: #12 RMA, #51 NUFFT RMA, #13 Holography
23  Real media and 3-D: #48 MIST, #49 refracted rays, #79 autofocus, #50 volumetric

PART IV - WHAT IS IT MADE OF?
24  Linear inversion: #6 Born/Rytov, #16 TSVD, #54 Wiener, #55 automatic λ
25  Sparse inversion: #56 TV, #57 ISTA, #58 FISTA, #59 OMP, #61 random frequencies
26  Nonlinear inversion 1: #62 DBIM, #63 DBIM-TwIST, #7 CSI, #64 MF-MR-CSI
27  Nonlinear inversion 2: #8 MR-GNI, #65 SOM, #66 Lp Banach, #9 Level Set

PART V - DECIDE, DOUBT, COMPARE, DESIGN
28  Is it a target? #29 Otsu, #82 CFAR, #83 Neyman-Pearson, #84 GLRT
29  How sure am I? #60 SBL, #85 Laplace, #86 Ensemble Kalman, #87 bootstrap
30  What changed? #88 differential inversion, #89 coherent change detection
31  Where should antennas go? #90 array design

PART VI - LEARNING FROM DATA
32  Features: #25 PCA, #26 KPCA, #92 NMF, #93 statistics, #101 Riemannian
33  Time-frequency tools: #91 STFT/CWT, #27 wavelets, #39 adaptive filter, #28 cyclostationarity
34  Classical learning: #94 SVM, #95 Random Forest, #96 XGBoost, #97 k-means, #98 GMM,
    #99 Isolation Forest, #102 nested group cross-validation
35  Deep classifiers: #30 CNN, #100 complex CNN, #31 LSTM, #33 DPDCNet, #38 Dual-Channel
36  Learned inversion: #10 ANN, #68 DeepNIS, #11 BIM-CNN, #67 DCS/BPS U-Net, #32 Diffusion
37  Physics with little data: #69 Deep Image Prior, #70 unrolled nets, #71 PINN,
    #72 synthetic data, #73 sim-to-real

PART VII - PUT IT TOGETHER
38  One map of all 102 methods: families, decision tree, cost, data needs
39  Error atlas and capstone: raw Ring-16 data to a defended image
Appendices: symbols, formula sheet, flashcards, glossary, references by algorithm

If a method needs an idea from a later chapter, explain that idea in a short box and point
forward. You may suggest changes in Stage 0, but all 102 algorithms must stay.

# TEMPLATE FOR EVERY FOUNDATION SECTION

Each idea climbs four levels, in this order:
  L1 PICTURE    everyday analogy and one figure. No equations. Say where the analogy fails.
  L2 WORDS      the mechanism in plain language.
  L3 MATHS      full derivation, with no "it can be shown that".
  L4 PRACTICE   Ring-16 numbers, what I set on the VNA, what goes wrong.

# TEMPLATE FOR EVERY ALGORITHM (all 15 parts, in this order)

Use this full template for every algorithm not marked (v).

 1. ID card: number, name, question it answers, domain it acts in, input, output, cost,
    data it needs, one-sentence summary.
 2. The problem it solves, and what the previous method could not do.
 3. Intuition: a picture and a story, no equations.
 4. DSP and physics refresher: only what this method needs, with a link to its chapter.
 5. Maths: assumptions first, then every step from the forward model to the final formula.
    After each key equation: meaning of each term, units, and one limiting-case check.
 6. A tiny example I can do by hand (3 or 4 antennas, or a 2x2 or 3x3 matrix).
 7. Four-domain strip and what the method does to the PSF. If the method is nonlinear or
    adapts to the data, explain why an ordinary PSF does not fully describe it. If a PSF
    makes no sense for this method (calibration, classifiers), say so and show the right
    equivalent, such as residual error or a confusion matrix.
 8. Practical recipe: numbered steps from the .sNp file to the result, with array shapes,
    parameter values to start with, and how to tune each one.
 9. Commented Python, short and readable, with a test on a known answer.
10. Error clinic (see below).
11. When to use it, when not to use it, and a comparison with its closest relatives.
12. Paper trail: the original paper, the first or key microwave imaging paper, one important
    improvement, and one recent review or comparison. For each: what they did, setup,
    result, and limits. If no paper exists for one of these roles, say so.
13. Memorize This box, a memory hook, and 5 question-and-answer flashcards.
14. Common misconceptions (at least 2).
15. Exercises: 1 concept, 1 calculation, 1 "diagnose this image", all with full solutions.

# TEMPLATE FOR VARIANTS, MARKED (v)

Do not repeat the parent's theory. Teach the change in full depth:
 1. ID card, and the weakness of the parent that this variant attacks.
 2. Intuition for the change, with a figure.
 3. Full derivation of everything that differs, starting from the parent's equation.
 4. The parent's hand example again, now with the variant, side by side.
 5. Four-domain strip or PSF: parent beside variant, same data and same scale.
 6. Practical recipe, new parameters and how to tune them, and the changed code lines.
 7. Error clinic with at least 3 new errors that the parent does not have.
 8. When the parent is still the better choice.
 9. Paper trail, Memorize This box, 3 flashcards and 1 exercise with its solution.

# ERROR CLINIC

I want to learn how to understand, find and solve every error. Give at least 5 errors for
each full algorithm and 3 for each variant. Use one card per error:

  SYMPTOM   what I see, in each domain where it is visible (F, T, A, I)
  CAUSE     the physical or mathematical reason, with the equation showing how it enters
  LOOKALIKE another error that looks similar
  TEST      one quick measurement or calculation that separates the two
  FIX       exact steps
  CONFIRM   what must change if the fix worked
  FIGURE    broken and fixed, side by side, same axes and same colour scale

Across the book, cover at least: wrong propagation speed; wrong time zero; cable phase
drift; antenna position error; phase-centre movement; antenna dispersion; Δf too coarse;
bandwidth too small; window missing or applied twice; zero-padding mistaken for resolution;
wrong low-pass/DC handling; missing carrier phase; envelope used where phase is needed;
grating lobes; skin reflection and ringing; mutual coupling; over-subtraction; gate too
narrow; receiver compression; low SNR; wrong dB convention; steering mismatch; too many
iterations; wrong regularization; local minimum; inverse crime; train/test leakage;
simulation-to-measurement gap; hallucinated structure; missed refraction at an interface;
sparse prior on a target that is not sparse; CFAR guard cells too small (target hides itself);
wrong clutter distribution; overconfident uncertainty map; bad baseline registration in
differential imaging; correlated scans split between training and test sets.

# FIGURES: MANY, AND EACH TEACHES ONE IDEA

Minimum: 10 per foundation chapter, 7 per full algorithm and 4 per variant, including
error-clinic figures.
Add more whenever a picture explains better than words.
  - Plot from the real equations or a real simulation, with Python. Never draw fake data.
    Label simulated, measured and schematic figures as such.
  - Use code execution to run the plots. If you cannot run code, give complete scripts and
    say clearly that they were not run. Never describe a result you did not compute.
  - One idea per figure. The title states the lesson, for example "Halving Δf doubles the
    time window", not "Time-domain response".
  - Label axes with units and mark important values directly on the plot.
  - Prefer comparisons: before/after, too small/right/too large, broken/fixed.
  - Use dB with a stated reference and floor. Never use a rainbow colour map.
  - Below every figure write three lines:
      LOOK AT:    where my eye should go
      IT MEANS:   the concept
      IF CHANGED: what happens when the main parameter goes up or down
  - Do not copy figures from papers. Redraw the idea and cite the source.

Must-have figures:
  the same echo in all four domains; phasors rotating as frequency steps and adding at the
  right delay; B, Δf and N_f each changed alone; an echo wrapping around when Δf is too
  coarse; windows compared in frequency and time; zero-padding with unchanged pulse width;
  carrier and envelope; near field and far field illumination; pattern as aperture weight;
  k-space coverage beside the PSF it creates for 1 antenna, 4 antennas, 16 antennas, narrow
  band and wide band; amplitude PSF beside intensity PSF; two targets merging as they get
  closer; delay curves over raw data; DAS built up one antenna at a time.

# WRITING STYLE: DEEP BUT CHUNKED

  - Simple first, then deep. Do not remove depth to make it simple. Add steps instead.
  - One idea per paragraph, about 3 to 6 sentences. Start each with a bold short claim.
  - After each dense or mathematical paragraph, add one line: "In plain words: ..."
  - After every 3 or 4 paragraphs, add a CHECKPOINT: one question, with its answer below.
  - Use at most 5 new ideas per section. If there are more, split the section.
  - Give each chapter one mental image, and reuse images from earlier chapters.
  - Start each chapter with 3 recall questions from earlier chapters, for spaced repetition.
  - End each chapter with a one-page summary: 5 ideas, key formulas, one concept map, and
    the open question that leads to the next chapter.
  - No filler or motivational talk.

# RESEARCH AND CITATIONS: STRICT

  - Search before writing each chapter. Do not cite from memory.
  - Every paragraph with a factual, historical or numerical claim needs an inline citation
    such as [12, Eq. 7] or [12, Sec. III]. Add the equation, section or page only when you
    have actually seen it.
  - Mark your own algebra [Derived here]. Mark your own simulation [Simulated here]. An
    analogy needs no citation.
  - Prefer original papers, then peer-reviewed reviews, standard textbooks, official
    standards and VNA manufacturer notes. No blogs or glossaries when a better source exists.
  - Each reference needs authors, title, venue, year, DOI or stable link, and an access
    label: FULL TEXT READ, ABSTRACT ONLY, or METADATA ONLY.
  - If you saw only the abstract, claim only what the abstract says.
  - Never invent a paper, DOI, page or number. If you find nothing, write
    [SOURCE NOT FOUND] and list it at the end of the chapter.
  - For every reported performance number give the setup: simulated or measured, frequency
    band, antennas, phantom, and metric definition. Do not compare numbers measured under
    different conditions as if they were equal.
  - When sources disagree, show both and explain why.
  - Paraphrase. Do not copy text from papers.

Starting papers. These records exist, but open and check each one before citing it:
  Windows: Harris 1978, 10.1109/proc.1978.10837
  VNA practice: Dunsmore 2020, 10.1002/9781119477167
  Microwave imaging: Nikolova 2017, 10.1017/9781316084267
  Tissue: Gabriel 1996, 10.1088/0031-9155/41/11/003; Lazebnik 2007, 10.1088/0031-9155/52/20/002
  #1  Hagness 1998, 10.1109/10.730440; Fear 2002, 10.1109/tbme.2002.800759
  #2  Lim 2008, 10.1109/tbme.2008.919716; Matrone 2015, 10.1109/tmi.2014.2371235
  #3  Reimer 2020, 10.3390/diagnostics10060411; Shepp & Vardi 1982, 10.1109/tmi.1982.4307558
  #4  Capon 1969, 10.1109/proc.1969.7278; Li 2003, 10.1109/tsp.2003.812831;
      Xie (MAMI) 2006, 10.1109/tbme.2006.878058
  #5  Ulander 2003, 10.1109/taes.2003.1238734
  #6  Devaney 1982, 10.1016/0161-7346(82)90017-7; Slaney 1984, 10.1109/tmtt.1984.1132783;
      Chew & Wang 1990, 10.1109/42.56334
  #7  van den Berg & Kleinman 1997, 10.1088/0266-5611/13/6/013;
      Abubakar 2002, 10.1109/tmtt.2002.800427
  #8  Mojabi & LoVetri 2009, 10.1109/lawp.2009.2023602
  #9  Santosa 1996, 10.1051/cocv:1996101; Dorn & Lesselier 2006, 10.1088/0266-5611/22/4/r01
  #12 Stolt 1978, 10.1190/1.1440826; Lopez-Sanchez 2000, 10.1109/8.855491;
      Sheen 2001, 10.1109/22.942570; Zhuge & Yarovoy 2012, 10.1109/tip.2012.2188036
  #13 Bennett 1976, 10.1109/tap.1976.1141354
  #15 Ghavami 2012, 10.1109/tap.2011.2167905
  #16 Shea 2012, 10.1109/tbme.2011.2176727
  #19 Klauder 1960, 10.1002/j.1538-7305.1960.tb03942.x
  #21 Engen & Hoer 1979, 10.1109/tmtt.1979.1129778; Marks 1991, 10.1109/22.85388
  #26 Schölkopf 1998, 10.1162/089976698300017467
  #27 Mallat 2012, 10.1002/cpa.21413; Donoho 1995, 10.1109/18.382009
  #28 Gardner 1991, 10.1109/79.81007
  #29 Otsu 1979, 10.1109/tsmc.1979.4310076
  #31 Hochreiter & Schmidhuber 1997, 10.1162/neco.1997.9.8.1735
  #32 Rombach 2022, 10.1109/cvpr52688.2022.01042
  #35 Devaney 2005, 10.1109/tap.2005.846723; Tivive 2015, 10.1109/tgrs.2014.2355211
  #36 Mallart & Fink 1994, 10.1121/1.410562
  #42 Mozaffarzadeh 2018, 10.1016/j.ultrasmedbio.2017.10.020 and 10.1109/tbme.2017.2690959
  #43 Li & Li 2003, 10.1109/tuffc.2003.1182117
  #44 Camacho 2009, 10.1109/tuffc.2009.1128
  #45 Li 2003, 10.1109/tsp.2003.812831; Vorobyov 2003, 10.1109/tsp.2002.806865
  #46 Asl & Mahloojifar 2010, 10.1109/tuffc.2010.1706
  #48 Bond 2003, 10.1109/tap.2003.815446
  #49 Wang 2005, 10.1117/12.600879
  #50 Klemm 2009, 10.1109/tap.2009.2019856
  #52 Yavuz & Teixeira 2009 (review), 10.3390/rs1030466
  #53 Colton & Monk 1998, 10.1137/s0036139996308005; Kirsch 1998, 10.1088/0266-5611/14/6/009
  #55 Hansen 1993, 10.1137/0914086; Golub 1979, 10.1080/00401706.1979.10489751
  #56 Rudin, Osher & Fatemi 1992, 10.1016/0167-2789(92)90242-f
  #57 Daubechies 2004, 10.1002/cpa.20042
  #58 Beck & Teboulle 2009, 10.1137/080716542
  #59 Tropp & Gilbert 2007, 10.1109/tit.2007.909108
  #60 Wipf & Rao 2004, 10.1109/tsp.2004.831016; Guo 2015, 10.1109/tap.2015.2473000
  #61 Suksmono 2010, 10.1109/lgrs.2010.2045340
  #62 Chew & Wang 1990, 10.1109/42.56334
  #63 Miao 2017, 10.1109/tap.2017.2679067; Bioucas-Dias 2007, 10.1109/tip.2007.909319
  #64 Abubakar 2005, 10.1088/0266-5611/21/6/s02; Abubakar 2006, 10.2528/pier06042205
  #65 Zhong & Chen 2009, 10.1088/0266-5611/25/8/085003 and 2011, 10.1109/tap.2010.2103027
  #66 Estatico 2012, 10.1109/tap.2012.2196925
  #67 Wei & Chen 2019, 10.1109/tgrs.2018.2869221
  #68 Li 2019, 10.1109/tap.2018.2885437
  #69 Ulyanov 2020, 10.1007/s11263-020-01303-4
  #70 Liu 2022, 10.1109/tgrs.2022.3217162; Xu 2023, 10.1109/tap.2023.3305834
  #71 Chen 2020, 10.1364/oe.384875
  #72 Liu 2022, 10.1109/tci.2022.3158865
  #74 Triverio 2007, 10.1109/tadvp.2007.901567
  #76 "An Improved Antenna Calibration Methodology..." 2014, 10.1109/tap.2014.2308534
  #77 Elahi 2014, 10.1109/lawp.2014.2298975
  #78 Candès 2011, 10.1145/1970392.1970395
  #79 Wahl 1994, 10.1109/7.303752
  #80 Tsao & Steinberg 1988, 10.1109/8.1144
  #81 Richardson 1972, 10.1364/josa.62.000055; Lucy 1974, 10.1086/111605;
      Brinkmann 2024, 10.23919/eurad61604.2024.10734892
  #82 Rohling 1983, 10.1109/taes.1983.309350
  #83 Watts 1987, 10.1109/taes.1987.313334
  #84 Davis 2005, 10.1109/tbme.2005.847528
  #86 Iglesias 2013, 10.1088/0266-5611/29/4/045001
  #87 Efron 1979, 10.1214/aos/1176344552
  #88 Rodriguez-Duarte 2022, 10.1109/ojap.2022.3192884; Bucci 2017, 10.1109/access.2017.2737488
  #91 Cohen 1989, 10.1109/5.30749
  #92 Lee & Seung 1999, 10.1038/44565
  #94 Cortes & Vapnik 1995, 10.1007/bf00994018
  #95 Breiman 2001, 10.1023/a:1010933404324
  #96 Chen & Guestrin 2016, 10.1145/2939672.2939785
  #97 Lloyd 1982, 10.1109/tit.1982.1056489
  #98 Dempster 1977, 10.1111/j.2517-6161.1977.tb01600.x
  #99 Liu 2008, 10.1109/icdm.2008.17
  #101 Barachant 2012 (brain signals, not microwaves), 10.1109/tbme.2011.2172210
  #102 Varma & Simon 2006, 10.1186/1471-2105-7-91
Many of these come from ultrasound, optics, geophysics or statistics. Say so, and say what
changes when the method moves to microwave imaging.
Search yourself for the methods not listed, and use R1-R63 in FILE A and the DOIs in FILE C
as extra leads.

# KNOWN PROBLEMS IN MY FILES

Items a to v are in FILE A. Re-derive or look up each item. Tell me in Stage 0 whether you agree, then use the correct
version and turn the mistake into a Common Misconception box where it helps.

Physics and DSP
 a. It says the antenna dimension that narrows the beam also shortens the pulse. These are
    separate: aperture in wavelengths sets the beam, usable bandwidth sets the pulse.
 b. It says the PSF is "nothing more than the pulse". That covers only the range direction.
    Cross-range comes from the aperture.
 c. It writes image = reflectivity * PSF, but defines the PSF as |.|². The convolution holds
    for the complex image of a linear, shift-invariant system. Intensities of nearby
    coherent targets do not simply add. DMAS, CF and MVDR are not linear.
 d. It multiplies measured traces by antenna gain again in the PSF formula, although the
    measured trace already contains the antenna pattern.
 e. It gives λmin/2 as the spacing rule for a monostatic scan. Two-way phase doubles the
    spatial frequency, so the worst case is λmin/4. Derive the ring rule from object size.
 f. It gives low-pass width 0.6/B at -6 dB for a "normal" window. That value fits a
    rectangular window. Kaiser β = 6 gives about 0.98/B, and band-pass about twice each.
 g. It restores carrier phase with the centre frequency, but its code puts the first
    frequency in bin 0. That layout needs f_min. Explain the general rule.
 h. It applies 20 log10 to an intensity that is already squared. Use 10 log10 for intensity
    and 20 log10 for amplitude. So 40% of peak intensity is -4 dB, not -8 dB.
 i. Its "golden rule" lists RMA and Huygens as time-domain, but its own table lists them as
    frequency-domain. An IFFT that keeps complex data also does not destroy calibration.
 j. In Section 1.4 the Tx and Rx indices do not match its own S_ij definition.

Algorithms
 k. DMAS: sign() is not defined for complex data. Give the real form and a complex form.
 l. itDAS: the ratio update needs non-negative data and a small floor in the denominator.
 m. MR-GNI: with a penalty λ||Lχ||², the right-hand side should be -J^H r - λ L^H L χ.
    FILE A has a plus sign. Check the definition of L in the source.
 n. RMA: its MIMO k_z formula is doubtful. For separate Tx and Rx planar arrays, derive
    k_z = sqrt(k² - |k_tx|²) + sqrt(k² - |k_rx|²).
 o. Born: check the sign of the Fourier exponent against the e^{+jωt} convention.
 p. Holography: 1° at 30 GHz is about 14 µm of surface error by its own λ/(4π) formula,
    not 25 µm.
 q. Huygens: it reports λ_max/4 but checks it with the wavelength at the highest frequency.
 r. MICF-DMAS: the pairwise factor can reach 2, so it needs a factor 2 in the denominator
    if it must stay in [0, 1]. Compare with the paper.
 s. LMS: with y = w^H x, the update is w + μ x e*. FILE A has μ e x*.
 t. #38 has no usable reference and is described as breast screening. The paper with this name
    (Fang et al., Sensors 2026, 10.3390/s26185854) is about curved radar-absorbing materials,
    and FILE C also uses it. Correct the application.

References
 u. R19 is credited to Abubakar, but the title belongs to Mojabi & LoVetri.
 v. R63 has a cut link. R64 and R65 are cited but missing from the list.

Problems in FILE C and FILE D
 w. FILE D says MICF uses "mutual information". MICF means Multiplicative Improved Coherence
    Factor.
 x. FILE D compares iterative DAS to Landweber iteration. FILE A's update is multiplicative
    (MLEM). Explain the difference.
 y. FILE C cites 10.3390/s26196325 for bootstrap confidence maps (#87). That paper is about
    heart and breathing monitoring with a 77 GHz radar. Find a correct source.
 z. FILE C cites 10.3390/s25082450 for sim-to-real adaptation (#73). Its title is about a
    spectral approach with U-Nets for breast imaging. Check whether it supports the claim.
 aa. FILE C says the source of DPDCNet (#33) could not be verified, but FILE A gives one as
    R49. Open R49 and settle it.
 bb. FILE A says a fully connected network suits direct inversion (#10). FILE C says the
    opposite. Present both arguments with evidence.

These may not be all the errors. Report any others you find.

# CONVENTIONS

SI units. Time dependence e^{+jωt}, so outgoing waves are e^{-jkR} and focusing uses e^{+jkR}.
S_ij means receive at i, transmit at j. State monostatic or bistatic every time. Always
separate amplitude, power and dB. Always separate detection, localization, resolution and
quantification. Keep one symbol table and never reuse a symbol for two things.

# HOW WE WORK

Do not try to write the whole book in one reply.

STAGE 0 (now). Reply with only:
  1. A half-page summary of what you will build.
  2. Your verdict on each KNOWN PROBLEM, a to bb, plus new problems you found.
  3. The chapter plan, with the algorithm numbers and figure list for each chapter.
  4. A coverage table proving that #1-#102 are all included, with full or variant marked.
  5. The symbol table.
  6. What you can do here: search, run Python, make figures, compile a PDF. Be honest.
  Then STOP and wait for me.

STAGE 1. When I say "Write Chapter N", research it and write only that chapter, complete.
  - Many chapters hold several algorithms. Write one algorithm per reply and stop after each.
  - If one algorithm does not fit in one reply, stop at the end of a section, write "CONTINUE FROM
    Section N.x", and wait. Never shorten the content to make it fit.
  - Deliver the text as LaTeX with the Python figure scripts, plus a compiled PDF only if
    you can really compile it.
  - End with a LEDGER: new symbols, last equation, figure and reference numbers, new
    references with access labels, unresolved sources, and the bridge question.

Before sending each chapter, check it silently: every template part present, figure minimum
met, every factual paragraph cited, units correct, Ring-16 numbers recomputed, and signs
consistent. Fix what fails. If something still fails, tell me at the top of the reply.

Start with STAGE 0.
````

---

## Prompt 2: write the next chapter

Change the number each time.

````text
Write Chapter 1. Search first. Follow the master prompt completely: templates, figure minimum,
inline citations, error clinic, and ledger. Keep the same depth as every other chapter. If the
chapter has several algorithms, write the first one, stop, and wait for "Continue". If you run
out of space, stop at a section end and tell me where to continue. Do not summarize.
````

## Prompt 3: check the chapter

````text
Act as a strict examiner who did not write this chapter. Do not rewrite it yet. Check:
1. Citations: open every reference again. Does it exist, and does it support the exact sentence
   it is attached to? List each one as SUPPORTED, PARTLY, NOT SUPPORTED or COULD NOT OPEN.
2. Maths: re-derive each boxed equation. Check units, signs and limiting cases.
3. Numbers: recompute every numerical example with code.
4. Figures: does each one teach one idea, and was it really computed?
5. Teaching: list every place where a step is skipped or a term is used before it is defined.
6. Coverage: list every missing template part.
Give me one table: location, problem, severity, correction. Then rewrite only the affected
paragraphs.
````

## Prompt 4: continue in a new chat

Attach the same four files and your finished chapters. Paste Prompt 1 again, then add this:

````text
Skip STAGE 0. We already finished the attached chapters. Read them and their ledgers, keep the
same symbols, numbering, colours and style, and list the last equation, figure and reference
numbers so I can confirm them. Then wait for "Write Chapter N".
````
