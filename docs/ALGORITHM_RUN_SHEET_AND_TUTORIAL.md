# `docs/ALGORITHM_RUN_SHEET_AND_TUTORIAL.md` — Quick-Run Cheat Sheet & Tutorials

---

## 1. Quick-Run Cheat Sheet Table

All CLI commands run from the repository root with `.\.venv\Scripts\python.exe -m mwi_lab.cli.main ...`.

| Algorithm ID | Qwen # | Category | Required Input | Minimal CLI Command | Starter Parameters | Expected Output |
|---|---|---|---|---|---|---|
| `das` | 1 | Beamforming | `time_signals`, geometry | `run-synthetic --algorithm das` | `weighting="uniform"` | Intensity map `I(r)` + peak `(x, y)` |
| `weighted_das` | - | Beamforming | `time_signals`, geometry | `run-synthetic --algorithm weighted_das` | `weighting="radial_spreading"` | Spreading-compensated `I(r)` |
| `dmas` | 2 | Beamforming | Complex/RF `time_signals` | `run-synthetic --algorithm dmas` | `filtered=False` | Sharp pairwise coherent `I(r)` |
| `f_dmas` | - | Beamforming | Complex/RF `time_signals`, 2D grid | `run-synthetic --algorithm f_dmas` | `filtered=True, bandpass_low_frac=0.2` | DC-haze-free DMAS `I(r)` |
| `cf_das` | 36 | Beamforming | `time_signals`, $\ge 2$ ch | `run-synthetic --algorithm cf_das` | `generalized_radius=0` | Coherence-weighted `I(r)` |
| `gcf_das` | - | Beamforming | `time_signals`, 2D grid | `run-synthetic --algorithm gcf_das` | `generalized_radius=1` | Smoothed-CF DAS `I(r)` |
| `micf_dmas` | 36 | Beamforming | Complex/RF `time_signals`, $\ge 2$ ch | `run-synthetic --algorithm micf_dmas` | `window_half_samples=3, max_pairs=60` | High-SCR multiplicative CF DMAS |
| `mvdr` | 4 | Beamforming | Complex/RF `time_signals`, $\ge 2$ ch | `run-synthetic --algorithm mvdr` | `diagonal_loading=0.05` | Adaptive Capon pseudospectrum |
| `robust_capon` | - | Beamforming | Complex/RF `time_signals`, $\ge 2$ ch | `run-synthetic --algorithm robust_capon` | `robust_uncertainty_eps=0.15` | Steering-tolerant Capon map |
| `bpa` | 5 | Frequency-Domain | Complex `S`, `frequencies`, geometry | `run-synthetic --algorithm bpa` | `chunk_size=16384` | Exact complex matched-filter image |
| `itdas` | 3 | Beamforming | Nonnegative `time_signals` | `run-synthetic --algorithm itdas` | `n_iter=6` | MLEM-deconvolved image + residuals |
| `itdmas` | 3 | Beamforming | Nonnegative `time_signals` | `run-synthetic --algorithm itdmas` | `n_iter=6` | MLEM-DMAS deconvolved image |
| `rma` | 12 | Tomographic | Complex `S` on uniform planar grid | Python / GUI Tab 5 | `oversample=2` | Fast Stolt-migrated 2D slice |
| `holography` | 13 | Metrology | Complex `S` on angular/planar grid | Python / GUI Tab 5 | `freq_index=-1` | Aperture field & `surface_error_m` |
| `huygens` | 15 | Tomographic | Complex `S`, `frequencies`, geometry | `run-synthetic --algorithm huygens` | `freq_stride=2` | Backpropagated field intensity |
| `clean` | - | Beamforming | Complex `S`, `frequencies` | `run-synthetic --algorithm clean` | `max_components=8, loop_gain=0.3` | Sparse deconvolved point map |
| `tr_music` | 35 | Clutter Suppression | Multistatic `S[tx,rx,f]` | `run-synthetic --algorithm tr_music` | `energy_threshold=0.90` | Super-resolution MUSIC spectrum |
| `adjoint` | 14 | Inverse Scattering | Multistatic `S` + forward model | Python / GUI Tab 5 | `freq_index=0` | Qualitative $\chi$ adjoint map |
| `tsvd` | 16 | Inverse Scattering | Multistatic `S` + forward model | Python / GUI Tab 5 | `energy_ratio=0.99` | $\varepsilon_r$ map + singular values |
| `born_tikhonov` | 6 | Inverse Scattering | Multistatic `S` + forward model | Python / GUI Tab 5 | `reg_lambda=1e-2` | Regularized $\varepsilon_r$ map |
| `rytov` | 6 | Inverse Scattering | Multistatic `S` + forward model | Python / GUI Tab 5 | `reg_lambda=1e-2` | Log-phase $\varepsilon_r$ map |
| `ista` / `fista` | - | Inverse Scattering | Multistatic `S` + forward model | Python / GUI Tab 5 | `reg_lambda=0.05, n_iter=80` | L1 sparse contrast $\chi$ map |
| `omp` | - | Inverse Scattering | Multistatic `S` + forward model | Python / GUI Tab 5 | `sparsity_k=5` | Greedy $k$-sparse contrast map |
| `tv_regularization` | - | Inverse Scattering | Multistatic `S` + forward model | Python / GUI Tab 5 | `reg_lambda=0.02, n_iter=12` | Edge-preserving TV $\varepsilon_r$ map |
| `wiener_deconvolution` | - | Inverse Scattering | Multistatic `S` + forward model | Python / GUI Tab 5 | `noise_to_signal=0.05` | MMSE linear $\varepsilon_r$ map |
| `csi` | 7 | Inverse Scattering | Multistatic `S` + forward model | Python / GUI Tab 5 | `n_iter=25` | Quantitative nonlinear $\varepsilon_r, \sigma$ |
| `mr_gni` | 8 | Inverse Scattering | Multistatic `S` + forward model | Python / GUI Tab 5 | `n_iter=8` | Multiplicative-reg $\varepsilon_r, \sigma$ |
| `level_set` | 9 | Inverse Scattering | Multistatic `S` + forward model + $\chi_{\text{in}}$ | Python / GUI Tab 5 | `n_iter=20` | Implicit zero-level-set shape $\phi$ |

### Minimal 5-Line Python Snippet (Any Beamformer)

```python
from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers
from mwi_lab.preprocessing.time_conversion import sparam_to_time
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.algorithms.registry import build_algorithm_registry, execute_algorithm

ds = sparam_to_time(simulate_point_scatterers([PointScatterer(0.02, -0.01)]), mode="bandpass")
domain = ImagingDomain(x_range=(-0.06, 0.06), y_range=(-0.06, 0.06), nx=61, ny=61)
res = execute_algorithm(build_algorithm_registry(), "cf_das", ds, domain)
print(res.normalized_image.shape, res.runtime_s)
```

---

## 2. Step-by-Step Hands-On Tutorials

### Tutorial 1: First Run with Synthetic Point-Scatterer Data (Zero External Files)
1. Launch the GUI: `.\.venv\Scripts\python.exe run_app.py`.
2. In **Tab 1 (`1. Data & Multi-S2P`)**, leave Target X = `0.02`, Target Y = `-0.015`, Antennas = `36`, Mode = `monostatic`, and click **Generate Point-Scatterer Dataset**.
3. Open **Tab 3 (`3. Preprocessing`)**, keep `bandpass` + `Preserve Complex/RF Phase` checked, and click **Convert Frequency -> Time**.
4. Open **Tab 5 (`5. Algorithms & Education`)**, select `das`, click **Run Selected Algorithm**, and inspect the localized peak and Educational Panel.
5. Alternatively, run from CLI:
   ```powershell
   .\.venv\Scripts\python.exe -m mwi_lab.cli.main run-synthetic --algorithm das --export-dir experiments/tutorial1_das
   ```

### Tutorial 2: Assembling a Real Multi-File `.s2p` Session + Geometry CSV
1. Prepare a folder containing `.s2p` files named e.g. `tx1_rx1.s2p`, `tx1_rx2.s2p`, ..., and an optional `coords.csv` with `x,y,z` columns (in meters).
2. In Python:
   ```python
   from mwi_lab.io.multi_s2p import assemble_multi_s2p
   from mwi_lab.core.validation import validate_dataset

   ds, rep = assemble_multi_s2p("path/to/s2p_folder", coord_path="path/to/coords.csv")
   print("Missing pairs:", rep.missing_pairs, "Max reciprocity err:", rep.reciprocity_max_rel_error)
   print("\n".join(validate_dataset(ds).summary_lines()))
   ```
3. Or in the GUI **Tab 1**, click **Assemble Multi-S2P Folder + Optional Coords** and inspect **Tab 2 (`2. Validation & Diagnostics`)**.

### Tutorial 3: Running & Comparing DAS, DMAS, F-DMAS, and CF-DAS on a Common Scale
```python
from mwi_lab.algorithms.registry import build_algorithm_registry
from mwi_lab.experiments.manager import ExperimentManager
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.preprocessing.time_conversion import sparam_to_time
from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers

ds = sparam_to_time(simulate_point_scatterers([PointScatterer(0.02, -0.015)], n_antennas=36))
domain = ImagingDomain(x_range=(-0.06, 0.06), y_range=(-0.06, 0.06), nx=61, ny=61, phantom_radius_m=0.055)
mgr = ExperimentManager(build_algorithm_registry())

recs = [mgr.run_and_record(ds, domain, aid) for aid in ("das", "dmas", "f_dmas", "cf_das")]
df, warnings = mgr.compare_records(recs, intended_independent_var="algorithm_id")
print(df.to_string(index=False))
```
All runs share the exact same dataset, preprocessing history, phantom mask, and amplitude/power SCR equation (`20*log10` by default).

### Tutorial 4: Running a Channel Reduction Experiment
```powershell
.\.venv\Scripts\python.exe -m mwi_lab.cli.main channel-reduction --algorithms das,dmas,cf_das --counts 36,18,12,8
```
Or in GUI **Tab 7 (`7. Comparison & Channel Reduction`)**, click **Run Channel Reduction Study**.

### Tutorial 5: Building & Saving a Custom Hybrid Pipeline
```python
from mwi_lab.pipelines.builder import get_preset_pipelines, execute_pipeline, save_pipeline
from mwi_lab.algorithms.registry import build_algorithm_registry
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers

ds = simulate_point_scatterers([PointScatterer(0.02, -0.01)], n_antennas=24)
domain = ImagingDomain(x_range=(-0.06, 0.06), y_range=(-0.06, 0.06), nx=49, ny=49, phantom_radius_m=0.055)
pipe = get_preset_pipelines()["DAS + DMAS Weighted Fusion"]
save_pipeline(pipe, "my_fusion.yaml")
fused, branches, report = execute_pipeline(pipe, ds, domain, build_algorithm_registry())
print("Pipeline valid:", report.is_valid, "Runtime:", fused.runtime_s)
```

### Tutorial 6: Running an Inverse-Scattering / Regularized Reconstruction & Checking Metrics
```python
from mwi_lab.algorithms.registry import build_algorithm_registry
from mwi_lab.experiments.manager import ExperimentManager
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.synthetic.forward_2d import simulate_2d_dielectric_phantom

domain = ImagingDomain(x_range=(-0.04, 0.04), y_range=(-0.04, 0.04), nx=15, ny=15, phantom_radius_m=0.038)
ds, chi_true, _ = simulate_2d_dielectric_phantom(domain=domain)
mgr = ExperimentManager(build_algorithm_registry())
for aid in ("born_tikhonov", "tv_regularization", "csi", "mr_gni"):
    rec = mgr.run_and_record(ds, domain, aid, context={"has_forward_model": True})
    print(aid, "loc_err_mm=", rec.metrics["localization_error_m"] * 1e3, "CORR_er=", rec.metrics["CORR_er"])
```
