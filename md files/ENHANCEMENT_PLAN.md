# MWI Lab: enhancement plan

Written 25 Dec 2026 after reading and running the working tree (commit `b7f47c6` plus the uncommitted work of that day).
Goal: better images that are proven better, a picture for every usable scan with an honest statement of how far to trust it, and a window that leads there without detours.

- **✗** = fault reproduced by running the code. **(read)** = seen in the code only, confirm it first.
- **✓ done** = built and tested; numbers in `CHANGELOG.md`. Section 3 still describes the state before that.
- Numbers come from simulation unless they say "real scan". The usual setup: ring of 8 antennas, radius 80 mm, εr 10, 1–6 GHz.
- "Hit" = strongest spot within 10 mm of the target. 3 / 7 / 15 / 28 paths = measured antenna pairs, each counted once.

## 1. How to use this plan

Give one session one task. Prompt to paste:

> Read `md files/ENHANCEMENT_PLAN.md`, sections 2 and 3 (for a 9.x task also the start of Phase 9), then do task **X.Y** only. Check that every file and function it names still exists. Finish with its acceptance tests and one line per test result.

**Opus** = numerics or design where a mistake stays hidden. **Sonnet** = the steps are fully decided here.

## 2. Rules

1. "An image is always found" means the app always returns its best picture **with a grade**. It never marks a target the data does not support. If every reading is missing or zero, say that instead of drawing something.
2. Physics: `exp(+jωt)`, outgoing wave `exp(-jkR)`, matched filter `exp(+jkR)`, `S[tx, rx, f]` 0-based inside, 1-based in labels. Rows of `time_signals` follow `tx_rx_pairs`.
3. Logic goes in Qt-free modules, handlers in `gui/controllers/*.py`, wiring in `gui/app.py`. Data changes go through `_apply_steps(Step(...))`, slow work through `_run_async(...)`.
4. One file per algorithm (`SPEC`, `PARAMS`, `KIND`, `run`). After adding one: `python tools/gen_algorithm_docs.py`.
5. No fake implementations. Nothing is called ML unless it is trained and tested.
6. Never tune on the test cases: tune on seeds 0–99, report on seeds 1000 and up.
7. No screenshots; the user checks the GUI by eye. Run only a task's own tests while working and the full suite once per phase (396 passed on 25 Dec, 3.5 min with six files at a time).
8. Build on `preprocessing/conditioning.py` (spikes, delay limits, `calibrate_system`, `usable_band`, `suggest_steps`). Do not write a second version of any of it.

## 3. What the review found

| # | Finding | Evidence |
|---|---|---|
| F1 | ✗ "SCR" says nothing: it follows from the 40 % threshold | about 4.0 dB for a target and for pure noise (`metrics/evaluation.py`, `postprocessing/blobs.py`) |
| F2 | ✗ Nearly every algorithm marks a target in pure noise | SMR on noise reaches 53 dB, against 54 dB on a real target |
| F3 | ✗ The recommender ignores the data | 18 algorithms tie at 80; same ranking for clean data and noise (`recommender/assistant.py`) |
| F4 | ✗ DMAS, DS-DMAS and F-DMAS miss by 54–59 mm on clean data | they use only the real part; `phasor` mode gives 0 mm (`time_domain/dmas.py`, `ds_dmas_cf.py`) |
| F5 | ✗ Channel order changes the picture | mvdr, robust_capon, eibmv: change 0.25–0.35; micf_dmas too |
| F6 | ✗ rytov depends on phase and scale, tv on rotation | change 0.19–0.30 and 0.67 |
| F7 | ✗ level_set returns a blank image on clean data, no warning; mr_gni is 48 mm off with a drifted reference, no warning | |
| F8 | ✗ Uncalibrated gain ×30 gives εr maps from −169 to +156, no warning | born_tikhonov; tsvd and tv alike |
| F9 | ✗ A weaker second target is missed and the error still reads 0.0 mm | `evaluation.py` keeps only the nearest match |
| F10 | ✗ An empty scan compared with itself (real scan) still gets a marked target | Quick Image gives no warning and uses εr 1 |
| F11 | ✗ `autofocus_velocity_sweep` is not used by the app, and its default `min_entropy` fails on 3 paths | its `max_peak` works |
| F12 | ✗ Parameter sweep on noise returns NaN and still names a "best" row | `optimization/sweeps.py` |
| F13 | ✗ `suggest_domain` on an 80 mm ring masks at 54 mm: a target at 62 mm is shown 16.7 mm off | no warning |
| F14 | ✗ bpa 12 s, clean 13 s, huygens 15 s, cs_freq 16.5 s for 64 channels | an FFT version of bpa is about 35× faster, same image to 0.1 % |
| F15 | Cancel only drops the late result; the calculation runs on | `gui/workers.py` |
| F16 | The app's simulator is too easy: same ray model as the imaging, perfect reference (read) | `synthetic/generator.py` |
| F17 | ✗ A wrong εr ruins the picture silently; import and Quick Image start at 1.0 (air) | εr 10: Quick Image hits 3 % with 1.0, 37 % when 30 % off, 75 % with the right value |
| F18 | ✗ Wrong antenna positions do the same | 3 paths, clean data, right positions 100 %: ring 10 mm too large 8 %, counted the other way round 19 %, 4 antennas of an 8-place ring spread over the whole ring 16 % |

**Real scan of 3 December** (`Test_data/VNA_measurement 3 Dec`): 3 paths. Two scans of the same empty beaker differ by 73 % in S21, as much as metal against phantom (50–75 %). Best gain and delay correction still leaves 70 %. 3–6 GHz repeats better (44 %) than 1–3 GHz (83 %). No target position is supported at any εr or band. **Repeatability and the number of paths limit these images, not the algorithm.**

**What helps, measured:**

| Change | Result |
|---|---|
| Measure all 28 paths, leftovers 3× the target | hits 98 %, against 48 % (7 paths) and 22 % (3 paths) |
| Search εr (true value 30 % off) | 7 paths: from 25–42 % to 75–100 % hits; 3 paths: from 0–8 % to 58–100 % |
| Equal-energy channels × coherence, instead of DAS | drift 2×: 3 paths 10→32 %, 7 paths 40→60 %; half the false spots |
| Drift-aware subtraction when the direct wave drifted | 3 paths 47→92 %, 7 paths 63→100 % |
| The same when leftovers are echoes | **worse**: 93→80 %, 98→83 %, so use it only when the data call for it |
| All of it together (5.1–5.3) against today's Quick Image | all cases: 84 % with εr searched, 91 % with εr known; Quick Image 37 % at 30 % off, 75 % with the exact εr. Leftovers 2–3× the target: 73 and 87 against 27 and 55 % |
| Evidence test, code of 4.1 as printed, εr search and filter choice inside, 1,960 target and 1,960 empty scans | 55 % of target scans "supported", spot right in 99.4 %, 0.7 % of empty scans; εr known: 63, 99.9 and 0.5 % |

Where the εr search costs something: few paths with echo leftovers. 7 paths, 2×: 65 % against 90 % for Quick Image that was told the exact εr. So ask for the medium first and search only when it is unknown.

No single algorithm wins on hard data, so choosing by simulating the user's own setup (phase 7) is worthwhile.

## 4. Targets

- T1: about 1 % of empty scans graded "supported" (test: at most 17 of 1,000), and from 7 paths up a supported spot is right in at least 98 % (measured 99.9 %). With 3 paths only 89 % were right (99 % with εr known), hence the cap in 4.1.
- T2: with the **same knowledge of εr**, Auto Image is never more than 3 points below today's Quick Image and at least 15 points above it on average over the hard cases (prototype: 87 against 55 %).
- T3: no imaging run ends in an unexplained blank image, a crash or a silent wrong scale.
- T4: Auto Image ready within 60 s for 64 channels × 201 frequencies; Cancel works within 2 s.

---

## Phase 0. Prepare

**0.1 Settle the working tree** (user + Sonnet). ✓ **done 25 Dec, see CHANGELOG.** Another session was changing the GUI in this folder on 25 Dec (last look 10:46). Wait until it is finished, let the user commit, then branch `enhance/phase-1`. Run the full suite once and save the result in `md files/CHANGELOG.md`.

## Phase 1. Measure honestly (first, because everything later is judged by it)

**1.1 Hard-case simulator** (Opus). ✓ **done 25 Dec.** New `src/mwi_lab/synthetic/hard_cases.py`.
- 2D field `(-j/4)·H0^(2)(kR)` with complex k (`scipy.special.hankel2`), not the ray model of `generator.py`.
- Options: targets with strength, paths (3 / 7 / 15 / 28 / both directions / reflections only), SNR, conductivity, direct wave, drift of the reference (gain and delay per path), changed echoes, late common signal, antenna position error, wrong assumed εr, no reference, no target.
- Return target scan, empty scan and a **second empty scan** (the repeat).
- Named cases: clean, low SNR, wrong εr, drifted, no reference, lossy, one-way, three paths, two targets, reflections only, all hard, empty.
- Accept: fixed seed gives identical data; reciprocity below 1e-12; field equals the analytic value at three points.

**1.2 Truthful metrics** (Opus). ✓ **done 25 Dec.** Open: SCR in the comparison history, lab report, exports and sweep objective. `metrics/evaluation.py`, `postprocessing/blobs.py`.
- Match found spots to **all** true targets one to one within a tolerance; report found, missed, false, and error per target.
- Replace SCR by peak over the median of the image outside the spot, named "Peak over background", and say that it is not proof of a target. Keep the old keys for one version so saved sessions load.
- Accept: two targets with one missed gives `missed = 1`, not 0.0 mm; an empty scene counts every spot as false.

**1.3 Picture-invariance tests** (Sonnet). ✓ **done 25 Dec.** New faults found: rma took channel i for antenna i (fixed); csi, mr_gni and level_set change with phase and scale (→ 2.5); mr_gni does not turn with the array. New `tests/test_image_invariance.py`: global phase, scale, channel order, antenna numbering, 90° rotation, for every `KIND = "image"` algorithm. Normalised images must agree to 1e-3. Mark F4–F6 as expected failures; phase 2 removes the marks.

**1.4 Benchmark runner** (Sonnet, after 1.1, 1.2). ✓ **done 25 Dec.** Of two targets, das, bpa and clean find only the stronger one (5 of 5 scans each). rma cannot run on a ring and counts as missed. New `experiments/benchmark.py` and `tools/run_benchmark.py`: algorithms × cases × seeds → JSON in `benchmarks/` with hits, missed, false spots, time and commit id; `--compare old.json` prints what got better or worse. Save today's state as `benchmarks/baseline.json`. Quick mode under 1 min for tests.

**1.5 Physics checks** (Opus). ✓ **done 25 Dec.** Pin the MoM solver against the exact dielectric-cylinder series (measured: 0.7–2.4 % at 41 cells across 30 mm; test limit 4 %). Give `test_mr_gni_recovers_the_contrast` and the MoM test in `test_accuracy_regression.py` data from a different grid than the solver uses.

**1.6 Measured data** (Sonnet). ✓ **done 25 Dec (reader + 3 Dec repeat test; awaits user archive download for 20-scan benchmark).** Two parts.
- The 3 December repeat of the empty beaker becomes a test: it must never be graded "supported".
- Public scans with known positions. Best fit (page read 25 Dec 2026): [2D near-field database](https://ieee-dataport.org/open-access/2d-near-field-microwave-imaging-database-machine-learning-training), DOI 10.21227/rh89-dv06, CC BY 4.0. 24 antennas around the target, 3–5 GHz, over 1,000 full scans of metal, nylon and plastic objects with the true centre in mm, an empty scan for every day, `antenna_positions.txt`, JSON files, 1–7 GB per object. It needs an IEEE login; the page also mentions a subscription, so **the user downloads** the positions file and one metal cylinder (1.1 GB).
- New reader `io/nearfield_json.py` (`meta`, `freq`, `data.t1r6` …) → `MWIDataset` with `reference_S` and `ground_truth`. Keep the archive outside the repo.
- Accept: reader test with a small hand-made file; hit rate and grades of 20 scans and 20 empty pairs written to `CHANGELOG.md`, whatever they are.
- Less suited: [UM-BMID](https://zenodo.org/records/5120981) (breast phantoms, 1–8 GHz, CC BY 4.0, no login, 350 MB for part one): its documented arrays are reflections only, so it can test 5.5. The Institut Fresnel page needs an account and states no licence.

## Phase 2. Fix the confirmed faults

**2.1 DMAS family** (Opus). ✓ **done 25 Dec, see CHANGELOG.** Default `complex_mode="phasor"` in dmas and f_dmas; add it to ds_dmas_cf; make micf_dmas independent of phase and order. Accept: error ≤ 2 mm at 12 signal phases on clean data.

**2.2 Order dependence** (Opus). ✓ **done 25 Dec.** mvdr, robust_capon, eibmv: subspace smoothing must run over neighbouring antennas from the geometry, or be replaced by diagonal loading when there is no regular aperture. Accept: 1.3 passes.

**2.3 rytov and tv** (Opus). ✓ **done 25 Dec.** rytov: normalise by the incident field so phase and scale cancel, or refuse without a reference. tv: rotation-neutral gradient.

**2.4 Never blank, never silent** (Sonnet). ✓ **done 25 Dec, see CHANGELOG.**
- One check in `algorithms/registry.py: execute_algorithm`: blank, non-finite or edge-only images get a warning and `metadata["failed_reason"]`.
- Opus for the cause in level_set (start value) and mr_gni (start from the lowest frequency, warn when the data misfit stays high).

**2.5 Scale of quantitative maps** (Opus). ✓ **done 25 Dec (warnings + relative label; full empty-scan complex factor calibration optional).** Calibrate measured data to the model with the empty scan: one complex factor per frequency from direct wave against modelled incident field. Without a reference label the map "relative, not εr". Warn when εr leaves 1–100. Accept: gain ×30 and ×0.01 give the same εr map within 5 %.

**2.6 Small ones** (Sonnet). ✓ **done 25 Dec, see CHANGELOG.**
- `optimization/sweeps.py`: skip failed or NaN rows, no "best" when none is valid, one failing row must not stop the sweep.
- `geometry/grid.py: suggest_domain`: cover the ring up to 90 % of its radius; warn when the strongest spot touches the mask.
- `hann_apodized` DAS: ignore the taper below 8 paths (with 3 it keeps only the middle one).
- Conductivity: store S/m, not ε″ (`_core/results.py`, `export/writers.py`) (read).
- `validation_panel.py`: find the channel through `tx_rx_pairs`, 1-based labels (read).

## Phase 3. Speed and Cancel

**3.1 Fast back-projection** (Opus). ✓ **done 25 Dec.** New `algorithms/_core/backprojection.py`, used by bpa, clean, holography, the robust image and the evidence test. Uneven frequency grids keep the direct sum. Accept: relative difference to the old bpa below 0.5 %, at least 10× faster.

```python
n=16*256; fc=f[len(f)//2]; df=f[1]-f[0]                      # X=[channels, freqs], tau=[pixels, channels]
z=np.fft.ifft(np.roll(np.pad(X,((0,0),(0,n-X.shape[1]))),-(len(f)//2),axis=1),axis=1)*n
u=tau*df*n; i0=np.floor(u).astype(int); fr=u-i0; c=np.arange(X.shape[0])[None]
B=(z[c,i0%n]*(1-fr)+z[c,(i0+1)%n]*fr)*np.exp(2j*np.pi*fc*tau)  # picture per channel; image=abs(B.sum(1))**2
```

**3.2 Real Cancel and progress** (Sonnet). ✓ **done 25 Dec.** Pass `task_context` from `_on_run_algorithm` and Quick Image through `run_and_record` and `execute_algorithm` to solvers whose `run` accepts it; call `check_cancelled()` once per iteration or frequency. Accept: csi stops within 2 s.

## Phase 4. Evidence: is there really something?

**4.1 Evidence grade** (Opus, after 3.1). ✓ **done 25 Dec.** It is worked out by Quick Image only and shown as text under the picture; sign, colours and rings are 9.3. New `src/mwi_lab/metrics/evidence.py`, Qt-free.
- Scale every channel to equal energy and make one picture per channel, `B`, for each εr tried.
- **Scramble test:** give each channel a random phase, 400 times, and count how often the strongest pixel beats the real one. **Every choice made from the data (εr, drift filter, band) must be repeated inside this loop**, otherwise chance finds pass.
- **Leave one path out:** the spot must stay. In every picture without one path, the brightest pixel within 10 mm of the spot keeps at least 0.8 of that picture's maximum. (Demanding that the maximum itself stays put loses about half of the scans with two equal targets.)
- Grades: *supported* = p ≤ 0.01 and stays ≥ 0.8; *weak* = p ≤ 0.05 and stays ≥ 0.8; *not supported* = the rest. Below 7 paths the best grade is *weak*, unless the user confirmed εr. 10 mm is 0.37 wavelengths at the band centre; scale it that way for other setups.
- The third value returned is the chance level: only 1 % of the scrambled pictures have a pixel above it. 9.3 uses it for the colours.
- Do not use random delays as the only test: 29–62 % false alarms when the direct wave drifted.

```python
def evidence(Bs, G, K=400, rng=None):   # Bs: one [pixels, channels] array per εr, channels at equal energy; G: pixel positions [m]
    rng=rng or np.random.default_rng(0); C=Bs[0].shape[1]; ph=np.exp(2j*np.pi*rng.random((C,K))).astype(np.complex64)
    top=[(abs(B.sum(1))**2).max() for B in Bs]; T=max(top); best=Bs[int(np.argmax(top))]; s=best.sum(1)
    null=np.max([(abs(B@ph)**2).max(0) for B in Bs],axis=0); p=(1+(null>=T).sum())/(K+1)
    peak=G[int((abs(s)**2).argmax())]; near=np.linalg.norm(G-peak,axis=1)<=0.0101
    L=abs(s[:,None]-best)**2; stays=float((L[near].max(0)/L.max(0)).min())
    return p, stays, float(np.quantile(null,.99)), peak
```

Share graded "supported" with this code, εr searched / known:

| Paths | target scans | empty scans |
|---|---|---|
| 28 | 95 / 96 % | 0.2 / 0.9 % |
| 15 | 81 / 85 % | 0.6 / 0.2 % |
| 7 | 40 / 57 % | 1.0 / 0.4 % |
| 3 (before the cap) | 9 / 15 % | 0.8 / 0.4 % |

Accept: T1 on 1,000 empty and 300 target scans; the 3 December repeat is "not supported".

**4.2 More than one target** (Opus). ✓ **done 25 Dec.** After a supported spot, take its echo out of every channel, test the rest again, stop at the first spot that is not supported. Rules that worked in the test: refine the place to 0.5 mm first, ignore 12 mm around spots already found, and ask of a next spot at least 0.2 of the first one's strength.

```python
P=np.stack([np.ones(nf),u,u*u],1)       # u = -1..1 over the band; t = delay of this channel to the spot [s]; x = its signal [nf]
q=np.linalg.qr(np.exp(-1j*w*t)[:,None]*P)[0]; y=x-q@(q.conj().T@x)
```
Invented spots: none in 450 scans with one target, 0.2 % of 1,800 with two. Second target found, when it has 0.3 / 0.5 / 0.7 / 1.0 of the first one's strength:

| Paths | no leftovers | leftovers as strong as the target |
|---|---|---|
| 28 | 67 / 97 / 100 / 100 % | 27 / 67 / 77 / 97 % |
| 15 | 68 / 85 / 92 / 90 % | 0 / 28 / 35 / 62 % |
| 7 | 18 / 30 / 32 / 32 % | 8 / 5 / 15 / 28 % |
| 3 | at most 12 % | at most 12 % |

So below 15 paths the text must say "a second target could be missed", never "one target". Accept: these numbers within 5 points; invented spots below 1 %.

**4.3 Sham test and agreement** (Sonnet). ✓ **done 25 Dec.** With a repeated empty scan, image repeat minus empty: if its peak is as strong as the target scan's, cap the grade at "not supported". Also show how many independent **families** put the spot in the same place (delay-and-sum, Capon, subspace, linear inverse, sparse, nonlinear). It informs the user but never raises the grade.

## Phase 5. Better images

**5.1 Robust image** (Opus). ✓ **done 25 Dec, see CHANGELOG.** New algorithm `robust_image`: equal-energy channels, back-projection, times the coherence factor. Accept: beats DAS in the drifted cases of 1.4 and is nowhere more than 3 points worse.

**5.2 εr search** (Sonnet, after 5.1). ✓ **done 25 Dec.** Rebuild `autofocus_velocity_sweep` on 3.1: choose the εr with the strongest coherent peak on equal-energy channels. Medium confirmed: no search. Medium picked from a list: ±25 % (not tested on its own). "Not sure": 0.5–2× the set value. Do not use sharpness or entropy (they fail on few paths). Warn when the best value lies at the end of the range or the curve is flat.

**5.3 Drift-aware subtraction** (Opus). ✓ **done 25 Dec.** New mode of the recipe step `subtract` in `preprocessing/reference.py`: per channel remove from the difference what looks like a gain or delay change of the empty scan `D`:

```python
b=np.stack([D,1j*w*D,-w**2*D],1); b/=np.linalg.norm(b,axis=0); Q=np.linalg.qr(b)[0]; y=x-Q@(Q.conj().T@x)
```
It hurts when the leftovers are echoes, so decide by the median over the channels of the energy it removes (target alone 20–31 %, empty without drift 4–9 %, drift 74–100 %):
- From 7 paths up: use it above 80 %.
- Below 7 paths: make both pictures and take the one with the higher coherent peak, both inside the scramble loop (3 clean paths: 98 against 85 % hits).

**5.4 Use repeats** (Sonnet). ✓ **done 25 Dec.** `io/multi_s2p.py` keeps one of two files with the same pair. Keep all: average them, store the difference as repeatability per frequency, and let `usable_band` drop frequencies where the repeat differs more than the target signal. Change the note in `import_dialog.py: coverage` ("only one of them will be kept").

**5.5 Use the reflections** (Opus). ✓ **done 25 Dec.** S11 and S22 of two-port files are kept only in metadata. Offer them as extra paths (antenna to itself) after calibration. Keep only if 1.4 improves.

**5.6 Automatic λ** (Sonnet). ✓ **done 25 Dec (`tv_regularization` and `fista`; `born_tikhonov` already had it).** `lambda_rule` exists only in born_tikhonov. Offer it in wiener, tsvd, tv, fista and ista through `_core/regularization.py: choose_lambda`, and make it the default where 1.4 improves (born 5 mm, wiener 7 mm, tv 9 mm off at today's defaults).

**5.7 Multi-frequency nonlinear methods** (Opus, last). Cards in `docs/algo_cards`: `mf_mr_csi`, then `dbim`. Only after 1.5 and 2.5.

## Phase 6. Auto Image: always a picture, always a grade

**6.1 Engine** (Opus, after 4.1, 5.1–5.3). ✓ **done 25 Dec.** New `src/mwi_lab/pipelines/auto_image.py`: `auto_image(ds, registry, manager, domain, context, budget_s=60, task_context=None) -> AutoImage(dataset, record, grade, reasons, candidates, advice, steps)`.

1. Check with `check_scan`; leave out dead or non-finite channels and say which.
2. Subtract: plain, or drift-aware when 5.3 calls for it. Without an empty scan, gate the common late signal and say so.
3. Search εr unless the user confirmed the medium (ranges in 5.2).
4. Make `robust_image` first; it is fast and becomes the result.
5. While time is left, run the best two or three other families (from 7.1, else pci, bpa, omp), each caught on its own. Blank or failed ones are listed with the reason.
6. Grade with 4.1, including steps 2 and 3 inside the scramble loop.
7. Show another method's picture instead only if it agrees with a supported spot and scored better in the simulation of 7.1.
8. **Last resorts:** antenna positions missing → arrival-time picture per path plus "set the positions for a map"; everything else failed → plain back-projection of the usable channels, grade "not supported".

`steps` are recipe `Step`s, so the Workbench can show and change what was done.

- Accept: T2, T3, T4. Tests feed NaN channels, one channel, no positions, uneven frequencies, reflections only, all-zero data (a clear message, no picture) and an algorithm that raises.

**6.2 Switch Quick Image over** (Sonnet). ✓ **done 25 Dec (GUI Quick Image calls `auto_image`; `quick_image` kept for compatibility).** `_on_quick_image` calls the engine; keep `quick_image` as "Simple image". One undo step, as today. It ends in the Workbench (9.1). Same engine for the CLI (`mwi_lab/cli/main.py`) and `experiments/batch.py`.

## Phase 7. Help choosing the algorithm

**7.1 Rank by the user's own setup** (Opus, after 1.1, 3.1). ✓ **done 25 Dec.** New `recommender/simulate.py`: take the loaded antennas, pairs, band, εr and conductivity; estimate noise (`noise_level`) and leftovers from the data; simulate about 30 scans with 1.1; run each compatible algorithm; rank by hit rate, then false spots, then time. Cache by geometry, band and noise.
- `recommend_algorithms` uses this ranking and keeps the rules only as a filter.
- The reason is a sentence with numbers: "Found the target in 27 of 30 simulated scans like yours; DAS in 21."
- Accept: different rankings for clean and hard data; the first choice is within 5 points of the true best on held-out seeds.

**7.2 What to measure next** (Sonnet, after 7.1). ✓ **done 25 Dec.** Simulate the same setup with all pairs, with a better repeat and with a wider band, and state the gain of each. This is often the most useful advice: for 3 paths, measuring all 28 beats every algorithm change.

## Phase 8. Machine learning

What exists is sound where it counts: `ml/studies.py` splits by phantom, gives ranges and says when learning adds nothing. The seven entries in `algorithms/learned/` are untrained placeholders, and nothing learns to choose an algorithm.

**8.1 Learned selector** (Sonnet, after 7.1). ✓ **done 26 Dec (`recommender/learned_selector.py`).** Save every 7.1 sweep as a table (paths, band, SNR, leftover level, loss, εr error → hit rate per algorithm) and train a gradient-boosting model from scikit-learn, split by setup. Ship it only if it comes within 3 points of 7.1 on unseen setups; its use is an instant first answer while 7.1 runs.

**8.2 Learned clean-up, optional** (Opus). A small U-Net from back-projection to target map, trained on 1.1 with random antennas, media and drift. Needs `torch` (not installed). Conditions: compared with `robust_image` on held-out setups **and** on measured data, shown as a second picture labelled "learned", never used for the grade, and switched off outside its training range.

**8.3 Placeholders** (Sonnet). ✓ **done 26 Dec (`algorithms_panel.py`).** Hide the seven unavailable entries behind "Show unavailable".

## Phase 9. GUI

Every page was opened on 25 Dec on a copy: demo scan (8 antennas), the real 3 December files, a large scan (16 antennas, 256 channels × 801 frequencies), light and dark theme, windows of 1280×672 (a 1920×1080 laptop at 150 %) and 1420×880. Another session was changing the GUI the same day; G2–G6, G12 and G13 were measured again on its state of 10:46. What it already has is not planned again: import window with antenna drawing and missing pairs, command palette, readable side panel, new dialog heads. **Check that a finding still exists before fixing it.**

| # | Finding | Evidence |
|---|---|---|
| G1 | ✗ A picture without support looks like a success | real scan: nearly even picture, target marker, steps 1–5 green, "Compatible", no warning |
| G2 | ✗ The picture is the smallest thing on its page | Algorithms: 227×227 px at every window size = 3.4 % of a 1280×672 window with 57 % of it in view, 4.1 % at 1420×880; layout "full": nothing in view. Workbench: 9.8 and 19.1 % |
| G3 | ✗ Comparison hides its pictures | 1420×880: all five below the edge; 1920×1030: about 60 px each, axis ±338 mm for a picture of ±75 mm |
| G4 | ✗ Quick Image on an empty window ends without a picture | after the import it stays on Home; a second press is needed |
| G5 | ✗ Values that ruin the picture slip through | import starts with 80 mm and εr 1.00 and cannot say "4 of 8 places used" (F17, F18) |
| G6 | ✗ One press replaces good antenna positions | Geometry shows 36 antennas / 80 mm while 8 / 100 mm are loaded; "Attach to Dataset" overwrites them without a question |
| G7 | ✗ The window freezes and starts slowly | every data change redraws all pages: 0.33 s (28 paths × 51), 0.62 s (256 × 801). Quick Image freezes it for 0.36 and 1.56 s. Start 3.8 s, 1.6 s of that for 32 plots |
| G8 | ✗ Undo keeps a full copy per step, without limit | 33 MB per step at 256 × 801 (`gui/state.py`) |
| G9 | ✗ The step bar turns green for any change, any positions and any picture | `shell/stepper.py: compute_steps` |
| G10 | Five guides for one path, 176 px of bars above each page | Home buttons and list, step bar, next-step bar, tutorial, Quick Image |
| G11 | ✗ Antennas counted from 0 | `dsp_panel.py`, `sparam_panel.py`, `validation_panel.py`, `controllers/data.py` |
| G12 | ✗ Raw names and raw errors | `localize_target`, `balanced`, `glass_borosilicate`, `sparam_to_time {'mode': 'bandpass', …}` on Hybrid Pipelines, every scan made of several files is called `assembled_multi_s2p`; 14 message boxes show `str(exc)` |
| G13 | ✗ Cut text at 1280 px | descriptions on 10 of 16 pages, "Average of all channels" |
| G14 | ✗ Empty plots show axes without a word | Optimization, ML, PSF |
| G15 | ✗ The Data page starts with the simulator; the import card lies below the edge | |
| G16 | ✗ Tab never reaches the left bar, three buttons of the top bar and the side panel; an algorithm's state is a coloured dot only | |

**Rules for every GUI task**
1. The picture is the largest thing on every page that has one.
2. Colour, marker and words never promise more than the grade.
3. One main button per page; the rest is secondary or under "More".
4. The user confirms every value that can ruin the picture (radius, order, places, εr). It is never silently assumed.
5. Plain words, antennas from 1, mm, dB, GHz. An error says what happened and what to do.
6. The window never stands still for more than 0.1 s on a normal scan.
7. Parts come from `widgets.py`, `dialog_kit.py` and the theme, no own colours. The Workbench is the model.

**Where it should end up** (the Workbench, grown into the main screen):

```text
 File  Edit  View  Help                                              Simple | All tools
 ✓ Scan   ✓ Positions   ! Medium   ● Picture   ○ Report     Medium not confirmed  [Set it]
┌ What was done ─────┬ ✓ Supported: 26 of 28 paths agree ─────────┬ Spots ─────────────┐
│ ✓ Empty scan off   │                                            │ 1   26, −19 mm     │
│ ✓ To time          │      picture with antennas, phantom        │ Why?      Paths    │
│ ✓ Image            │      outline and a ring on the spot        │ εr  ───●───  10.2  │
│ + Add step         │                                            │ Which algorithm?   │
│                    │  last pictures  ▣ ▣ ▣     hold to flip     │ Report             │
└────────────────────┴────────────────────────────────────────────┴────────────────────┘
```

**9.0 Text check of the window** (Sonnet, first). ✓ **done 25 Dec.** `/gui-audit` and `docs/gui_test/GUI_TASKS.md` call `tools/gui_audit.py`. Built as task G0 there says, plus the checks that found real faults here:
- share of the window the picture takes, and how much of it is in view;
- raw names in visible text (`\b[a-z]+(?:_[a-z0-9]+)+\b`) and antennas counted from 0;
- rows in view per table, sideways scrolling, plots without data and without a hint;
- controls without Tab or spoken name; longest freeze during Quick Image.
- Accept: reports G2, G3, G7, G11–G14 and G16 on today's code in under 60 s. Save the output as `docs/gui_test/audit_baseline.txt`; later tasks make that list shorter, never longer.

**9.1 The picture first** (Opus: layout, Sonnet: wiring).
- Quick Image, later Auto Image, ends in the Workbench instead of the Algorithms page (`_show_algorithms_page`).
- Algorithms page: run bar and band bar move into the left column, "Numbers" becomes a second tab beside the picture, the run note one line with "more". Guide bars and side panel are put away as `controllers/workbench.py: _sync_page_bars` does for the Workbench.
- Accept: whole picture in view and at least 8 % of a 1280×672 and 17 % of a 1420×880 window (tried by hiding those parts: 8.4 and 17.5 %). Only taking away the minimum height makes it worse (97 px).

**9.2 From files to picture in one go** (Sonnet). ✓ **done 25 Dec.** Gel is entered as an own value, because its εr depends on the recipe.
- G4: several files are read in the background. `_on_quick_image` sets a flag, the end of `controllers/data.py: _report_assembly` reads it and calls `_on_quick_image` again. Clear the flag when the window is cancelled or the import fails. Tried: one press, one window, picture after 1.5 s, one undo step.
- Import window: "Places on the ring" beside the radius, and which place each antenna had. The medium becomes a list (air, water, oil, gel, own value, **not sure: search**). Radius and medium count as confirmed only when the user has typed or picked them or pressed "Same as last time".
- What `check_scan` finds goes to the next-step bar right after the import, not only to the Data page.
- Accept: the 3 December files give a picture with one press and one window; antennas 1–4 on places 1–4 of 8 get the right positions; Import stays off until radius and medium are confirmed.

**9.3 Trust at a glance** (Opus: rule, with 4.1; Sonnet: display).
- One line above every picture (Algorithms, Workbench, comparison, own window, report): *Supported*, *Weak* or *Not supported* with a sign and one sentence, for example "26 of 28 paths agree (by chance about 15). Chance gives a spot like this in fewer than 1 of 100 cases." The count is the paths in step of 9.4; leave it out below 7 paths. Stored in `ReconstructionResult.metadata["evidence"]`.
- `robust_image` gets colour only above the chance level of 4.1 and is grey below. Measured, εr known: 51 % of 1,680 target scans show colour, and in 99.4 % of those all of it lies within 10 mm of the target; of 1,680 empty scans 1.1 % show any. With εr searched: 57 and 0.9 % of 1,960 each. Today's scale colours 98 % of every picture. "Show everything" brings it back.
- Supported spot: ring of the resolution's size with coordinates. Weak: dashed ring. Not supported: no marker. Other algorithms keep their normal colours and take grade and ring from `robust_image`, because their own pixels were not tested.
- Step bar: "Picture" is green only when supported, amber when weak, hollow otherwise; "Preprocess" only when the empty scan is subtracted or not needed; "Geometry" only when the positions were confirmed or read from a file. "Compatible with this scan" becomes "Can run on this scan".
- Accept (headless): 3 December scan: no colour, no marker, no green picture step, one sentence why. Demo scan: supported, one ring.

**9.4 On the picture** (Sonnet; path view: Opus).
- Antennas with numbers, phantom outline (radius from Geometry), true target if known. Crosshair only while the mouse is over the picture.
- Pixels of at most 2 mm when the run takes under 1 s (today 3.75 mm; DAS with 81×81 pixels on the large scan: 0.5 s).
- Spot table: place in mm, dB below the strongest, width, grade.
- **Paths at this spot** (click a spot): one bar per antenna pair from `B[peak]`, in step or against. Pointing at a bar draws that path on the picture; clicking it opens its time signal with a line at the expected arrival. Paths in step (within 60°): 28 paths 79–100 % with a target, 54 % without; 7 paths 85–100 against 71 %. With 3 paths chance looks the same (87 %), so show it from 7 paths up.
- **Focus slider** (after 3.1): εr from half to double with a live picture, the curve of 5.2 below it, and "Use this value" as a recipe step. One picture takes 27 ms (28 paths × 51), 98 ms (64 × 201, 61×61 pixels) or 238 ms (256 × 801): redraw while dragging when it is under 0.1 s, else on release.

**9.5 "Which algorithm?"** (Sonnet, after 7.1). `recommender_panel.py` becomes a view on the Algorithms page.
- Goals in plain words ("Where is it?", "How large is it?", "What is it made of?"), one bar per algorithm with its hit rate on simulated scans like the user's, time, one sentence why.
- "Run" and "Run the best three"; the second ends in 9.6.
- `RECOMMENDED` in `algorithms_panel.py` (today fixed, with DMAS in it, see F4) is filled from the same ranking.

**9.6 Compare pictures** (Opus: layout, Sonnet).
- Rebuild `comparison_panel.py`: pictures first, equal size, one shared scale and colour bar, axes locked to the picture, no side curves. Under each: name, grade, place, time. Numbers in a second tab. Choose with "Best three for this scan", "Last pictures" or a search field instead of 35 boxes.
- Strip of the last pictures under the main one, each with its grade: click shows it, holding it flips to it and back at the same place and scale, a pin collects up to five for the page above.
- "Where do they agree": one picture that counts how many families put their strongest spot within 10 mm (4.3). For information, it never raises the grade.
- Accept: five algorithms at 1280×672: all five in view, each at least 180 px wide, axis range = picture range.

**9.7 When the picture is not good** (Sonnet, after 4.1 and 7.2).
- One Qt-free function `diagnose(ds, result)` in `pipelines/guidance.py` lists the reasons, worst first: sentence with a number, button text, action. "Why?" beside the grade shows all of them, the next-step bar the first, so the two never disagree.
- Reasons: too few paths → which pairs to measure (7.2); the empty scan does not repeat → which files to repeat (5.4); medium not confirmed → focus slider; positions not confirmed → antenna layout; the same strong signal on all paths → time gate; drifting direct wave → 5.3; spot at the edge → larger area; dead or noisy channels → leave them out.
- Accept: one test per reason with 1.1; for the 3 December scan the first two name "3 of 6 pairs" and "two scans of the empty beaker differ by 73 %".

**9.8 Fewer bars, two modes** (Opus decides the details, Sonnet builds).
- Step bar and next-step bar become one row: steps left, sentence and button right. Home: one large "Make an image", recent scans below, the rest under "More"; the 7-step list moves into the tutorial.
- Switch "Simple / All tools" in the top bar, remembered. Simple shows Home, Data, Picture (Workbench) and Report; "All tools" shows today's pages. First start: Simple. The command palette finds everything in both.
- Side panel closed on pages without settings of their own.
- Accept: the page gets at least 75 % of a 1280×672 window (today 52 %); every function is reachable in "All tools"; `tests/test_gui_compat_surface.py` passes.

**9.9 A window that does not freeze** (Sonnet; design tested). ✓ **done 25 Dec.** Plots are still built at the start (not needed for the 2.5 s). Open: on a very large scan the first visit to S-parameters after a change takes about half a second.
- `app.py: _refresh_all_views` refreshes the visible page at once and the others when they are shown:

```python
self._stale_pages = set(self._page_jobs())           # {page: function that refreshes it}
for page in list(self._stale_pages):
    if page.isVisible() or not self.isVisible():     # window not shown (tests): everything at once, as today
        self._refresh_page(page)                     # eventFilter calls it too, on QEvent.Type.Show
```
- Runs read the imaging area from `geometry_panel`, so split its `refresh`: values always at once, drawing when shown.
- `state.py: dataset_hash` keeps its result per `(generation, id(dataset))`; one Quick Image computes it five times.
- Undo: full copies of the last 3 steps, older ones only as recipe, rebuilt from the raw scan with `RecipeRunner.run` (0.1–0.2 s at 256 × 801, identical result).
- Plots are built when their page is first shown.
- Measured with a prototype: Quick Image 0.59 → 0.25 s, longest freeze 361 → 69 ms; large scan 2.51 → 0.78 s, 1,558 → 307 ms. Without splitting the geometry page the freezes stay at 195 and 576 ms.
- Accept: freeze at most 100 ms (28 paths × 51) and 350 ms (256 × 801); start at most 2.5 s; at most 120 MB for 20 undo steps of the large scan; one new test with a visible window.

**9.10 Progress and Cancel at the picture** (Sonnet, after 3.2). During a run the old picture is dimmed and marked "old"; percent, elapsed and usual time (from earlier runs) and Cancel stand on it. Iterative methods show their picture so far about once a second. Runs over 10 s end with a note. Accept: csi cancelled from there within 2 s, the old picture comes back.

**9.11 Plain words** (Sonnet). New Qt-free `gui/words.py`: `pair_label(tx, rx)` → "1 → 2", `nice_name(key)` for algorithms, tissues, goals and steps.
- Use both for G11 and G12 and in the run table (name instead of id). A scan is called after its files ("Phantom_Metal").
- The 14 boxes with `str(exc)` go through `_show_error` and `explain_error`: `controllers/{algorithms,data,export,preprocessing,studies}.py`, `geometry_panel.py`, `tissue_panel.py`.
- Each number card gets one sentence on what it means, the width also the best value this band can reach.
- "PyTorch: No | XGBoost: No" moves from the status bar to About.
- Accept: 9.0 finds no raw name and no antenna 0.

**9.12 Page repairs** (Sonnet; one page per session is fine).
- Geometry: the builder starts with the loaded ring. "Attach to Dataset" asks when positions exist ("Replace 8 antennas at 100 mm by 36 at 80 mm?") and is one undo step. The drawing fills its card, no sideways scrolling.
- Data: import card first, simulator under "Practice data", at least 8 rows of the pair table in view.
- Page heads (`widgets.py: make_page_header`): descriptions wrap to a second line.
- Empty plots: `EmptyStateWidget` with a sentence and a button.
- Optimization: number fields (from, to, steps) made from `PARAMS` instead of typed JSON; the best row can be shown as a picture.
- Preprocessing: one card "Empty scan" with its state ("subtracted" or "not yet") instead of "Subtract Empty" beside "Apply".
- Markers and cuts: a unit on every value.

**9.13 Keyboard, sight and size** (Sonnet). Tab reaches the left bar, the top bar and the side panel in reading order; every icon button has a spoken name; an algorithm's state shows a sign besides its colour. Run 9.0 at 100, 125 and 150 % scaling. Accept: no line about these in 9.0.

**9.14 Report and session** (Sonnet, after 9.3). "Report" beside the picture: one press writes HTML and PDF with picture, grade, reasons, setup, steps and what was not confirmed (`export/lab_report.py`). A picture that is not supported says so across its top. A session keeps the list of runs with their pictures (today only the last result), so 9.6 works after reopening. Accept: save, reopen and compare two runs in a test.

**9.15 Series of scans** (Sonnet, last). A table scan × picture × grade on `experiments/batch.py: run_batch`: same settings and empty scan for all, sorted by grade, the spots of repeated scans side by side, one report. Accept: ten simulated scans with one damaged file give nine pictures and one sentence.

Order inside this phase: 9.0, 9.2, 9.9, 9.1, 9.12 and 9.11 need nothing from the other phases and can start at once. 9.3, 9.4 and 9.10 follow phases 3, 4 and 6; 9.5–9.7 follow phase 7; 9.8 and 9.13–9.15 come last.

Accept for the phase: a headless test per new handler, 9.0 shorter than its baseline at both window sizes and in both themes. The user looks at the result by eye.

## Phase 10. Finish

**10.1 Measurement guide** (Sonnet). Add to `docs/MEASUREMENT_CHECKLIST.md`: measure all pairs; repeat the empty scan at the start and the end; do not touch the cables between scans; write down radius, antenna order and medium; prefer the band that repeats.

**10.2 Docs** (Sonnet). Update `GUI_FEATURE_MATRIX.md`, `CHANGELOG.md` and the algorithm docs; add one page on what the grades mean.

## 5. Order

| Step | Tasks | Why |
|---|---|---|
| 1 | 0.1, 1.1–1.4 ✓, 9.0 ✓ | without these no improvement can be proven |
| 2 | 2.1, 2.4, 2.6, 3.1 ✓, 9.2 ✓, 9.9 ✓ | wrong pictures, wrong inputs, freezes: quickly fixed |
| 3 | 4.1 ✓, 5.1–5.3, 9.1 | trust, better and larger pictures |
| 4 | 6.1, 6.2, 9.3, 9.4 | the user sees the result |
| 5 | 7.1, 7.2, 9.5–9.7 | help with the choice |
| 6 | 1.6, 3.2, 9.10–9.12 | measured proof, Cancel, tidy pages |
| 7 | the rest | |

**GUI first?** 9.0 → 9.2 → 9.9 → 9.1 → 9.12 → 9.11 need nothing from the other phases. Only the grade (9.3) has to wait for 4.1; until then no text may suggest that a picture is reliable.

Can run side by side in separate worktrees: 1.3 with 1.1; 2.1 with 3.1; any GUI task with any task that touches no GUI file. Never two sessions in `gui/app.py`.

## 6. Finish with (every task)

1. The task's acceptance tests pass; name any that do not.
2. `tools/run_benchmark.py --compare benchmarks/baseline.json` for anything that changes pictures: list what got worse too.
3. Full suite once per phase. Algorithm docs regenerated if a `SPEC` changed.
4. One line in `CHANGELOG.md`. Commit only when the user asks.

## 7. Not checked in the review

- csi, mr_gni and level_set are tested for invariance on a small scan only (17×17 pixels, 5 frequencies).
- The calibration modules `solt`, `trl`, `two_x_thru` and `afr`.
- Measured data with known target positions: the project has none, and the public scans of 1.6 were not downloaded, only their pages read. Auto Image as a whole was tested in simulation with a prototype outside the app.
- The ±25 % range of 5.2, and 4.2 together with the εr search.
- The GUI on a real screen with a mouse: it was measured and looked at in pictures taken off screen, and no other person has tried it. 9.3, 9.4 and 9.6 are designs whose single parts were measured, not a finished screen.
