# `algorithms/_core/`: shared building blocks

No algorithms live here, only the pieces several algorithm files reuse. When two algorithm files
need the same math, move it here instead of copying it.

| File | What it gives you | Used by |
|---|---|---|
| `spec.py` | `ParamSpec` (typed knob → GUI form + validation), the `AlgorithmManifest` re-export, `LANES` / `ROLES` / `KINDS` / `REGULARIZERS` vocabularies with GUI labels and colours | every plugin, GUI, CLI, docs generator |
| `delays.py` | `compute_bistatic_delays(ds, domain)` → τ, R_tx, R_rx; `interpolate_traces_at_delays` | time-domain beamformers |
| `operators.py` | `extract_data_and_operator` (one frequency, negative index = from the end), `select_frequency_indices`, `build_linear_system(ds, domain, freq_index, n_freqs)` stacking Born systems | regularized and nonlinear inverses, PSF harness |
| `results.py` | `make_result` (qualitative maps), `finalize_chi_result` (contrast → permittivity), `otsu_window_mask` | all image plugins |
| `regularization.py` | `choose_lambda(A, d, rule)` with `l_curve`, `gcv`, `discrepancy` on a single SVD | Born-Tikhonov "Auto lambda", PSF filter factors |
| `psf.py` | `compute_psf(...)` → `PSFResult` (2D PSF, cuts, FWHM / PSL vs theory, f and t views, filter factors), `psf_vs_depth`, `theory_values` | PSF tab, `mwi-lab psf`, tests |

## PSF conventions (`psf.py`)

- Axial FWHM theory: k_w·v/(2B), where k_w is the window's −3 dB width in units of 1/B (rect 0.886, Hann 1.44, Hamming 1.30, Blackman 1.68).
- Cross-range theory: 0.886·λ_c·R/(2L), with L the aperture projected perpendicular to the range direction.
- Measured widths are taken at half power (−3 dB) on cuts through the image peak.
- A full-view aperture (> 180° around r0) gets a note: wavelength then sets the resolution, so the axial width can beat v/(2B).
- For `resolution_kernel` algorithms, the multistatic data are exactly A·δ(r0), so the image is one row of R = V F Vᴴ.
