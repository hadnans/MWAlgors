# mwi_lab — Improvement Prompt (v1)

> **How to use:** Read and edit this file, then send it back to Claude as the task. Sections are
> ordered by dependency: §0 → §1 → §2 → §3 → §4 → §5 → §6. Each section ends with **Done when**
> checks. Tick or strike out anything you do **not** want before sending.

---

## Role and context

You are working on `mwi_lab`, a PySide6 + pyqtgraph (0.14) desktop lab for microwave imaging
(`src/mwi_lab`, launched with `run_app.py`). The scientific reference is
`Qwen algorithms Explanation.md` (39 numbered algorithms, plus §0.6 PSF, §0.7 regularization,
§1.8 "which method eats which data", and §10 unified view). Keep every one of the 39 algorithms and
the extensions already registered. Never change an algorithm's math silently: if you change a
formulation, log it in `docs/REFERENCE_AUDIT.md`.

Constraints:
- Python 3.12, `.venv`. Keep the existing dependencies. Optional additions are allowed only where
  stated (e.g. `qtawesome` for icons).
- All existing tests must still pass (`.venv\Scripts\python.exe -m pytest`). Update tests only where
  an API moved on purpose.
- Work in small, reviewable steps. Run the tests after each section.

---

## §0 — Safety net first

1. The folder is **not a git repository**. Run `git init`, add a `.gitignore` (`.venv/`, `build/`,
   `dist/`, `logs/`, `__pycache__/`, `.pytest_cache/`), and commit the current state as the baseline
   before touching anything.
2. Run the full test suite and save the result as the baseline.
3. Take baseline screenshots of every sidebar page (the dark theme is enough), and store them in
   `docs/screenshots/before/`.

**Done when:** there is a baseline commit, the test result is recorded, and the screenshots exist.

---

## §1 — Correct domain placement of every algorithm (the "data lanes")

**Problem:** the GUI shows one flat list. It does not say what each algorithm consumes (time traces,
complex S(f), the multistatic matrix, an image), what role it plays (preprocessing, reconstruction,
regularized inverse, post-processing), or what it outputs (a qualitative energy map or quantitative
χ/ε). The registry also mislabels some entries.

### 1.1 Add three explicit classification fields to every algorithm

| Field | Allowed values |
|---|---|
| `input_lane` | `time_traces` · `freq_complex` · `multistatic_K` · `image` · `features` · `any` |
| `role` | `calibration` · `preprocessing` · `reconstruction` · `regularized_inverse` · `nonlinear_inverse` · `postprocessing` · `feature_extraction` · `learned` |
| `output_kind` | `qualitative_map` (energy or where) · `quantitative_contrast` (χ, ε, σ) · `processed_signal` · `features` · `mask` |

Also add `regularizer` (`none`, `tikhonov`, `tsvd`, `l1`, `tv`, `multiplicative`, `early_stopping`,
`diagonal_loading`, `learned_prior`) and `regularization_param` (the name of the λ-like knob, if any).

### 1.2 Target classification (check against the code and fix where reality differs)

Sources: Qwen §1.8 and §10.1. The general literature agrees on the split: radar or synthetic-focusing
methods (DAS family, time reversal) are *qualitative* and can run in the time or frequency domain,
while tomography is a *quantitative*, ill-posed inverse problem that needs regularization.

| Lane | Role | Algorithms (Qwen # / registry id) | Regularizer |
|---|---|---|---|
| **Time traces s(t)** | reconstruction (qualitative) | 1 `das`, `weighted_das`, 2 `dmas`, `f_dmas`, 36 `cf_das` `gcf_das` `micf_dmas`, 3 `itdas` `itdmas` | itDAS: early stopping |
| Time traces | reconstruction (adaptive) | 4 `mvdr`, `robust_capon` (delayed snapshots; Qwen also lists it under multistatic K) | diagonal loading δ |
| Time traces | preprocessing | 17 TDR (from S11), 18 TDG, 19 pulse compression, 34 simple gating, 37 background subtraction, 27 wavelet denoising, 39 self-adaptive filter | — |
| **Complex S(f)** | reconstruction (qualitative) | 5 `bpa`, `bpa_dispersive`, 12 `rma` (uniform planar grid), 15 `huygens` | — |
| Complex S(f) | calibration / metrology | 20 SOLT, 21 TRL, 22 TDG de-embedding, 23 2x-Thru, 24 AFR, 13 `holography` | — |
| **Multistatic K(f)** | reconstruction (subspace) | 35 `tr_music` | rank / noise subspace |
| Multistatic K(f) | linear inverse (adjoint) | 14 `adjoint` (no regularization; it is Aᴴd) | none |
| Multistatic K(f) | **regularized inverse** | 6 `born_tikhonov`, `rytov`, 16 `tsvd`, `wiener_deconvolution`, `ista`/`fista` (ℓ1), `omp` (sparsity, greedy), `tv_regularization` | Tikhonov λ / truncation k / ℓ1 λ / sparsity K / TV λ |
| Multistatic K(f) | **nonlinear inverse** (quantitative) | 7 `csi`, 8 `mr_gni`, 9 `level_set` | multiplicative / shape prior |
| **Image** | postprocessing | `clean` (PSF deconvolution on an image; currently labelled "frequency"), 29 Otsu masking, 38 dual-channel clutter | — |
| Features / image | feature extraction | 25 PCA, 26 KPCA, 28 cyclostationarity (slow-time) | — |
| any | learned | 10 ANN, 11 BIM-CNN, 30 CNN, 31 LSTM, 32 latent diffusion, 33 DPDCNet | learned prior |

Decisions to confirm (I suggest the option marked *):
- `mvdr` sits in the time lane* (that matches the implementation) and gets a "multistatic variant"
  note.
- `adjoint`: Qwen lists #14 under time traces; the implementation uses frequency multistatic data.
  Keep frequency* and document the time form.
- `clean` moves to the image / postprocessing lane*.

### 1.3 Fix status honesty in `registry.py`

- `tdr`, `tdg` and `pulse_compression` are marked `implemented`, but their runner is
  `_not_yet_implemented_runner`. Either wire them to `preprocessing/time_domain.py` and
  `time_conversion.py`, or set their status to what is actually true.
- PCA, KPCA, wavelet, cyclostationarity, Otsu, gating, background subtraction and the self-adaptive
  filter are `implemented` but cannot run from the registry. Give them real runners (they return
  `processed_signal` or `features`, not an image).
- `docs/REFERENCE_AUDIT.md` cites files that do not exist (`algorithms/signal/pca.py`,
  `metrics/clutter.py`). Fix the paths or create the modules.

**Done when:** every manifest has `input_lane`, `role`, `output_kind` and `regularizer`; there are
no "implemented" entries that raise `NotImplementedError`; a test asserts both of these.

---

## §2 — One algorithm = one standalone file (easy to edit)

**Problem:** `registry.py` is a 1,053-line monolith that mixes metadata, docs and defaults, and the
algorithms are bundled several to a file (`core_beamformers.py`, `solvers.py`, …). To edit one
algorithm you have to touch three places.

### 2.1 New layout

```
src/mwi_lab/algorithms/
  README.md                 ← how the plugin system works (§2.4)
  _core/                    ← shared helpers only (no algorithms)
    spec.py                 ← AlgorithmSpec, ParamSpec dataclasses
    delays.py               ← compute_bistatic_delays, interpolate_traces_at_delays
    results.py              ← _make_result, _finalize_chi_result
    operators.py            ← forward-operator access, data extraction
    regularization.py       ← L-curve, GCV, discrepancy principle (§5)
    psf.py                  ← PSF harness (§4)
  registry.py               ← ~60 lines: auto-discovers modules, no hard-coded entries
  time_domain/      README.md  das.py  weighted_das.py  dmas.py  f_dmas.py  cf_das.py
                               gcf_das.py  micf_dmas.py  itdas.py  itdmas.py  mvdr.py  robust_capon.py
  frequency_domain/ README.md  bpa.py  bpa_dispersive.py  rma.py  huygens.py
  multistatic/      README.md  tr_music.py  adjoint.py
  regularized_inverse/ README.md  born_tikhonov.py  rytov.py  tsvd.py  wiener.py
                               fista_l1.py  ista_l1.py  omp.py  tv.py
  nonlinear_inverse/ README.md  csi.py  mr_gni.py  level_set.py
  preprocessing/    README.md  tdr.py  tdg.py  pulse_compression.py  gating.py
                               background_subtraction.py  wavelet_denoise.py  self_adaptive.py
  calibration/      README.md  solt.py  trl.py  two_x_thru.py  afr.py  holography.py
  postprocessing/   README.md  clean.py  otsu_mask.py  dual_channel.py
  features/         README.md  pca.py  kpca.py  cyclostationarity.py
  learned/          README.md  ann.py  bim_cnn.py  cnn.py  lstm.py  latent_diffusion.py  dpdcnet.py
```

Variants that share math (DAS/weighted DAS, DMAS/F-DMAS, MVDR/Robust Capon) each get their own
small file that imports the shared kernel from the sibling file, so each variant is still listed and
editable on its own.

### 2.2 The file contract (same skeleton in every algorithm file)

```python
"""#1 Delay-and-Sum (DAS). Principle: <one paragraph>. Ref: Qwen §PART 2, [R?]."""
from mwi_lab.algorithms._core.spec import AlgorithmSpec, ParamSpec

SPEC = AlgorithmSpec(
    id="das", name="Delay-and-Sum (DAS)", qwen_number=1,
    input_lane="time_traces", role="reconstruction", output_kind="qualitative_map",
    regularizer="none", requires_geometry=True, compute_cost="low",
    principle="I(r) = |Σ_m w_m s_m(τ_m(r))|², τ_m = (R_tx+R_rx)/v",
    assumptions="...", failure_modes="...", complexity="O(P·M)",
)
PARAMS = [
    ParamSpec("weighting", "choice", "uniform", choices=["uniform", "radial_spreading", "hann"],
              help="Per-channel apodization"),
    ParamSpec("attenuation_alpha", "float", 0.0, min=0, max=200, step=1, unit="Np/m"),
]

def run(ds, domain, **params) -> ReconstructionResult: ...

def psf_theory(ds, domain, **params) -> dict:   # optional, used by the PSF tab (§4)
    """Expected axial / cross-range FWHM, PSL, etc. for this algorithm."""
```

- `ParamSpec` drives the GUI form automatically: sliders and spin boxes with units, ranges and
  tooltips, **replacing the raw JSON text box**. Keep a collapsible "Advanced: JSON" view.
- The registry discovers the modules with `pkgutil.walk_packages`, imports each `SPEC`/`PARAMS`/`run`,
  and validates them. A broken module logs an error and is skipped; it must not crash the app.
- Keep `execute_algorithm()` and the existing ids working, so the tests and CLI need no changes.

### 2.3 Revise each algorithm's working principle (review pass)

For each file, check the code against Qwen and write the result in its module docstring and the
folder README. Known items to check or fix:

- **DMAS:** for complex input it silently uses `samp.real`. Document this, and add a `complex_mode`
  param (`real_rf` / `phasor`) so the user can choose.
- **MVDR:** a Python per-pixel loop over `np.linalg.solve`. Batch it: stack R matrices `[P,M,M]` and
  call `np.linalg.solve` once per chunk. Peak memory of `X_all [P,M,K]` should be chunked as well. The
  steering vector is all ones after delay alignment; state this in the docs.
- **Inverse solvers** use only `freq_index=0`. Add multi-frequency stacking and frequency hopping
  (low→high, as Qwen recommends for Born/DBIM/CSI).
- **CF / GCF / MICF:** confirm the bounded ICF ∈ [0,1] formulation logged in REFERENCE_AUDIT.
- **itDAS:** confirm MLEM non-negativity and expose `n_iter` (Qwen: optimum ≈ 6) as the regularizer.
- **TR-MUSIC:** expose the signal-subspace rank and show the singular-value plot.
- **RMA:** keep the uniform-planar-grid gate and give a clear GUI message when it fails.

Each algorithm also gets a **principle test** in `tests/algorithms/test_<id>.py`. For imaging
algorithms: a synthetic point target is localized within one resolution cell. For regularized
inverses: the residual decreases and the solution norm decreases as λ increases. For preprocessing:
the known gate or window effect holds.

### 2.4 A README.md in every folder

Each folder README states: what this lane consumes and produces, a table of the files in it (id, Qwen
#, one-line principle), and a **"How to edit"** section that answers:
1. How do I change a formula? (edit `run()` in `<id>.py`; nothing else)
2. How do I add or change a parameter? (edit `PARAMS`; the GUI updates by itself)
3. How do I add a new algorithm here? (copy `_TEMPLATE.py`, rename it, fill in `SPEC`; it is
   discovered automatically)
4. Which test proves it still works? (`tests/algorithms/test_<id>.py`)

Also add `algorithms/_TEMPLATE.py` and a top-level `CONTRIBUTING_ALGORITHMS.md`. Put READMEs in
`gui/`, `gui/panels/`, `preprocessing/`, `physics/`, `core/` and `io/` too, so every folder explains
itself.

**Done when:** `registry.py` is under ~100 lines; every algorithm is its own file with `SPEC` +
`PARAMS` + `run`; every folder has a README; every id from before still runs; the principle tests
pass.

---

## §3 — GUI overhaul (less rigid, more task-oriented)

Problems seen in `docs/screenshots/algorithms_cuts_dark.png`: list items are cut off; parameters are
raw JSON; the educational text is a monospace dump; nested scrollbars inside cards; the marker table
shows raw seconds (`8.73968e-11`) and scrolls sideways; metrics are a JSON blob; uniform grey cards
with no hierarchy.

### 3.1 Layout and workflow

- Add a **workflow bar** across the top: `Data → Calibrate → Preprocess → Reconstruct → Regularize →
  Post-process → Evaluate`. Each step shows ✓/•/✕ for the current dataset, and clicking a step opens
  its page. This is where users *see* where each algorithm sits.
- Restructure the **Algorithms page** into three resizable zones (QSplitter, with sizes saved in the
  session):
  1. **Left: algorithm browser** as a `QTreeView` grouped by **lane → role** (§1), colour-coded lane
     chips (Time = blue, Complex S(f) = violet, Multistatic = teal, Image = amber, Learned = grey), a
     status dot (compatible / warning / blocked), search, and lane, role and "only runnable" filters.
     Full names with no clipping; elide text and show it in a tooltip.
  2. **Centre: result**: image, cuts, and a compact **metrics card grid** (SCR, FWHM, PSL, runtime,
     memory, localization error) instead of JSON.
  3. **Right: inspector tabs**: *Parameters* (an auto form from `ParamSpec`), *Principle* (rendered
     Markdown/HTML of the docstring with formula, assumptions and failure modes), *Requirements*
     ("needs complex S(f) ✓, needs geometry ✓, needs multistatic ✕ → Fix: …" with a jump button),
     *PSF* (§4).
- Add an **algorithm header strip**: name · Qwen # · lane chip · role chip · output kind ·
  regularizer badge (e.g. `Tikhonov λ = 1e-3`).
- Collapsible sections instead of nested scroll areas; one scroll per column at most.
- Command palette (already exists): add "Run <algorithm>" and "Go to lane …" entries.

### 3.2 Visual system (`gui/theme.py`)

- Use design tokens: spacing 4/8/12/16/24, radius 8 for cards and 6 for inputs, a type scale (H1 15pt
  semi-bold, H2 12pt, body 10pt, caption 9pt), and two surface elevations (cards visibly lifted from
  the background).
- Distinguish primary, secondary and ghost button styles; make hover and focus states visible (a
  focus ring); give disabled controls a reason in their tooltip.
- Optional: `qtawesome` icons in place of `QStyle.StandardPixmap` (add only if allowed; fall back if
  it is missing).
- Use a colour-blind-safe series palette (Okabe–Ito / Tableau-10) shared by all plots, defined once.

### 3.3 Legend (all `MarkerPlotWidget`s)

pyqtgraph 0.14 `LegendItem` supports `colCount`, `labelTextSize`, `brush`, `pen` and a custom
`sampleType`. Use them:
- A semi-transparent rounded background with padding; text in the theme colour, 9pt.
- **Click an entry to toggle the curve**; double-click to isolate it; the hidden state is greyed out.
- Auto `colCount` (1–3) from the number of curves; draggable, with the position remembered; a
  "Legend: inside / outside right / hidden" option.
- Sample swatch = line style + marker symbol, so curves stay distinguishable in greyscale and prints.
- Legend entries sync with the curve visibility checkboxes that already exist.

### 3.4 Markers

- **Engineering-unit formatting everywhere** (labels, table, chips): `87.40 ps`, `2.450 GHz`,
  `-18.6 dB`, `13.1 mm`. Add one `format_si(value, unit)` helper and use it everywhere.
- The marker label is a small rounded "chip" (`M1 · 2.450 GHz · −12.3 dB`) that **avoids
  overlapping** other chips (vertical stacking or leader lines) and stays inside the view.
- Selected marker: thicker line plus a halo; others are thinner. Marker colour matches its table row
  swatch.
- **Δ-marker** readout as a floating chip between M_ref and M_n (Δx, Δy, 1/Δx, distance v·Δt/2).
- Marker table: grouped by plot (collapsible), columns `Swatch | Marker | X | Y | Curve | Δ to ref`,
  per-row 👁 / 🗑 buttons, no horizontal scrollbar (stretch the last column), and unit-aware
  copy/export.
- Snap modes shown on the toolbar: free · nearest sample · peak · valley.
- Image markers: a crosshair with a value chip, a ground-truth marker (◇) versus a detected marker
  (✕), and a distance-error line between them.

### 3.5 Every other component

- The S-param, DSP, tissue and comparison pages get the same card, legend and marker treatment.
- Long operations show inline progress and a Cancel button on the card, not only in the task manager.
- Empty states: an illustrated hint plus a call-to-action button ("Load data" / "Generate a point
  target").
- Filter the Qt `registerTimer ... coarse` warning spam out of the log (it fills `mwi_lab.log`).
- Keyboard: `F5` runs the selected algorithm, `Ctrl+F` searches algorithms, and `1–9` jump to
  workflow steps.

**Done when:** "after" screenshots show no clipped text, no raw JSON in the default view, a lane-grouped
browser, SI-formatted markers, and click-to-toggle legends; the GUI smoke tests pass.

---

## §4 — New "PSF" tab: the point-spread function each algorithm implies, and its link to t and f

Basis: Qwen §0.6. The PSF is the image of a point target. Its axial mainlobe comes from the pulse
duration (~1/B, giving δR = v/(2B)); its cross-range mainlobe comes from the aperture; its sidelobes
come from the spectral window and the apodization; grating lobes come from spacing > λ_min/2; the
unambiguous range is R_max = v/(2Δf).

### 4.1 Harness (`algorithms/_core/psf.py`)

`compute_psf(algorithm_id, geometry, freqs, medium, r0, window, params) -> PSFResult`:
1. Synthesize a point scatterer at `r0` with the **current** array geometry, frequency grid and
   medium (reuse `synthetic/generator.py`).
2. Run the same preprocessing chain the user selected (window, IFFT), so the PSF matches reality.
3. Run the selected algorithm and normalize the result.
4. Measure: axial and cross-range FWHM, PSL, ISLR, mainlobe position error, and grating-lobe
   presence.
5. Compute the theory values from `SPEC` / `psf_theory()`: δR = v/(2B)·k_window, cross-range ≈
   λ_c·R/(2L), R_max = v/(2Δf), and the grating-lobe condition.

### 4.2 Tab layout: four linked rows (f → t → image → numbers)

| Panel | Shows | Markers / annotations |
|---|---|---|
| **f: spectrum** | \|S(f)\| of the point target and the applied window W(f) | B, f_c, Δf, N_f |
| **t: pulse** | s(t) (RF and envelope) after IFFT | −3 dB pulse width τ ≈ 1/B, with τ·v/2 shown as a distance |
| **Image: PSF** | 2D PSF in dB, with axial and cross-range cuts | FWHM and PSL markers on the cuts |
| **Numbers** | table of theory vs measured, with a ratio column | red when measured > 1.5× theory, plus a hint (interpolation, v error, window) |

Controls: algorithm (multi-select to overlay up to 4 algorithms' cuts), target position r0 (drag on
the image), window (rect / Hann / Hamming / Kaiser β), bandwidth and Δf sliders (*what-if*, using the
synthetic data only), and a depth sweep (PSF FWHM vs depth plot, since the PSF is not shift-invariant
in real media).

### 4.3 Per-lane PSF meaning (show the correct one, with an explanatory banner)

- **Linear beamformers** (DAS, BPA, RMA, Huygens, adjoint): a true PSF, shift-variant with depth.
- **Nonlinear or adaptive** (DMAS, CF family, MVDR, itDAS, MUSIC, CLEAN): an *effective* PSF that
  depends on the data and target count. Label it "effective PSF, data-dependent" and offer a 2-target
  test (resolve two points at distance d, sweeping d).
- **Regularized inverses** (Tikhonov, TSVD, Wiener, ℓ1, TV): show the **resolution kernel**, i.e. the
  row of the model-resolution matrix R = V·F·Vᴴ at r0, plus the **filter-factor plot** σ_n²/(σ_n²+λ²)
  (or the TSVD step), and how FWHM changes with λ. This is the "regularization ↔ PSF" link.
- **Nonlinear inverse** (CSI, MR-GNI, level set) and **learned**: no PSF; show a point-target and
  two-target reconstruction instead, and say why.
- **Preprocessing / calibration**: show the effect on the *time pulse* (f/t rows only); there is no
  image PSF.

Export: a PNG plus a CSV of the cuts and the numbers table; add it to the report builder.

**Done when:** for DAS on the default synthetic set, the measured axial FWHM is within ±25% of
v/(2B)·k_window; switching the window visibly widens the mainlobe and lowers the PSL; and there is a
test for `compute_psf`.

---

## §5 — Other improvements found in the code

1. **`gui/app.py` is 1,912 lines** (a "god object"). Split it into controllers
   (`controllers/data.py`, `preprocessing.py`, `algorithms.py`, `export.py`) and keep
   `MWILabMainWindow` to layout and wiring only.
2. **Shared regularization-parameter selection** (`_core/regularization.py`): L-curve corner, GCV and
   the discrepancy principle. The GUI gets an "Auto λ" button with an L-curve plot on every
   regularized inverse.
3. **Typed param validation** from `ParamSpec`: range and type errors appear inline instead of as
   exceptions.
4. **Performance:** batch MVDR (§2.3); cache delay tables `tau[P,M]` per (geometry, grid, v) across
   runs; run on worker threads with cancellation tokens checked inside the iterative loops (CSI,
   MR-GNI, FISTA, itDAS).
5. **Golden-image regression tests:** store a small `.npz` of the normalized output per algorithm on
   a fixed synthetic seed; the test fails if the output changes beyond a tolerance. This makes edits
   to an algorithm safe.
6. Type checking with `ty` (configured in `.claude`) on `src/mwi_lab/algorithms` and `core`.
7. **Docs drift:** regenerate the algorithm tables in `docs/*.md` from the registry with
   `python -m mwi_lab.cli.main docs-gen`, so the docs can never disagree with the code.
8. **CLI:** `list-algorithms --lane time_traces --role regularized_inverse`, and a `psf <id>` command.

---

## §6 — Deliverables and order of work

1. §0 baseline commit → 2. §2 skeleton (`_core`, spec, auto-registry), moving the algorithms one lane
   at a time with tests passing after each lane → 3. §1 classification fields and status fixes →
   4. §2.3 principle review and tests → 5. §4 PSF harness, then the PSF tab → 6. §3 GUI overhaul →
   7. §5 extras → 8. "after" screenshots, an updated `CHANGELOG.md`, and READMEs everywhere.

At the end, report: which files were created or moved, which algorithm behaviours changed (and why),
test results before and after, the before/after screenshots, and the open questions.

---

## Open decisions for me (fill in before sending)

- [ ] Lane for `mvdr`: time* / multistatic
- [ ] Lane for `adjoint`: frequency multistatic* / time
- [ ] `clean` → image post-processing*: yes / no
- [ ] Allow the optional dependency `qtawesome` for icons: yes* / no
- [ ] Remove the raw JSON param box entirely, or keep it as "Advanced"*
- [ ] Scope for this round: all sections / only §0–§2 / only §3–§4
