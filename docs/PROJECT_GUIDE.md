# `docs/PROJECT_GUIDE.md` — File-by-File Repository Walkthrough

This guide maps every directory and module in `mwi_lab` so you can trace data from raw `.s2p` / `.sNp` / CSV / HDF5 files through preprocessing, reconstruction, metrics, and final reports, and know exactly where to add new algorithms.

---

## 1. Top-Level Files

| File | Purpose |
|---|---|
| [`pyproject.toml`](../pyproject.toml) | Package metadata, core dependencies, optional `[dl]`, `[dev]`, `[packaging]` extras, CLI entry point (`mwi-lab`), and `pytest` configuration. |
| [`requirements.txt`](../requirements.txt) | Pinned minimum CPU dependencies. |
| [`run_app.py`](../run_app.py) | Desktop entry point launching the PySide6 GUI (`mwi_lab.gui.startup.launch_gui`, which shows the loading screen). |
| [`Qwen algorithms Explanation.md`](../md%20files/Qwen%20algorithms%20Explanation.md) | Primary 39-algorithm reference specification. |
| [`README.md`](../README.md) | Installation and quickstart commands. |

---

## 2. Scientific Core Package (`src/mwi_lab/`)

### `core/` — Data Structures, Validation & Compatibility Engine
- [`dataset.py`](../src/mwi_lab/core/dataset.py): Defines `MWIDataset` (`S [n_tx, n_rx, n_freq]`, `time_signals [n_channels, n_time]`, `antenna_positions [n_antennas, 3]`, `tx_rx_pairs [n_channels, 2]`), `ReconstructionResult`, `validate_dataset_shapes`, and `select_channel_indices`.
- [`validation.py`](../src/mwi_lab/core/validation.py): `validate_dataset` produces a `ValidationReport` checking NaN/Inf, frequency ordering/uniformity/harmonic grid, geometry spacing, channel imbalance, dynamic range, passivity, and reciprocity (`Sij` vs `Sji`).
- [`compatibility.py`](../src/mwi_lab/core/compatibility.py): `AlgorithmManifest` and `check_algorithm_compatibility` classify algorithms as `Compatible`, `Compatible with Warnings`, `Requires Additional Input`, or `Not Applicable`.

### `io/` — Loaders & Multi-S2P Assembler
- [`loader.py`](../src/mwi_lab/io/loader.py): Loads Touchstone (`.s1p`..`.sNp` via `scikit-rf`), explicit schema-mapped CSV/TXT (`CSVColumnMapping`), `.npy`/`.npz`, `.mat`, `.h5`/`.hdf5`, and coordinate files (`load_coordinates`).
- [`multi_s2p.py`](../src/mwi_lab/io/multi_s2p.py): `assemble_multi_s2p` imports folders, file lists, or `.zip` archives of `.s2p` files, parses Tx/Rx indices (with manual `pair_overrides`), builds the measurement-pair matrix, checks frequency alignment, preserves `S11/S21/S12/S22` independently, and measures reciprocity error.

### `preprocessing/` — VNA Pipeline Stages
- [`frequency.py`](../src/mwi_lab/preprocessing/frequency.py): `crop_frequency_band`, `resample_uniform_frequency`, `apply_frequency_window` (with double-windowing guard), `subtract_frequency_reference`, `remove_frequency_outliers`, `detrend_linear_phase`, `normalize_channel_amplitudes`.
- [`time_conversion.py`](../src/mwi_lab/preprocessing/time_conversion.py): `sparam_to_time` (harmonic-grid guarded lowpass impulse/step & bandpass analytic), `iczt_to_time`, `compute_hilbert_envelope`, `compute_group_delay`, and `run_tdr` (#17).
- [`time_domain.py`](../src/mwi_lab/preprocessing/time_domain.py): `apply_time_gate` (#18, #22, #34), `subtract_time_background` (#37), and `pulse_compression_matched_filter` (#19).
- [`calibration.py`](../src/mwi_lab/preprocessing/calibration.py): `apply_solt_calibration` (#20), `apply_trl_calibration` (#21), `apply_2x_thru_deembedding` (#23 IEEE P370), `apply_afr_deembedding` (#24), and `apply_reference_plane_extension`.
- [`propagation.py`](../src/mwi_lab/preprocessing/propagation.py): `velocity_from_permittivity`, `debye_permittivity`, `complex_wavenumber`, `set_propagation_medium`, and `autofocus_velocity_sweep`.

### `geometry/` — Apertures & Grids
- [`arrays.py`](../src/mwi_lab/geometry/arrays.py): `make_linear_array`, `make_circular_array`, `make_planar_array`, `make_cylindrical_array`.
- [`grid.py`](../src/mwi_lab/geometry/grid.py): `ImagingDomain` and `check_aperture_and_sampling` ($\lambda_{\min}/2$ spatial sampling, $\delta R = v/(2B)$).

### `algorithms/` — Modular Algorithm Implementations
- [`base.py`](../src/mwi_lab/algorithms/base.py): `profile_execution`, `compute_bistatic_delays`, `interpolate_traces_at_delays` (chunked, zero-masked out-of-range).
- [`registry.py`](../src/mwi_lab/algorithms/registry.py): `build_algorithm_registry()` and `execute_algorithm()` registering all 39 Qwen algorithms + additions with full educational metadata.
- One file per algorithm, grouped by the data it reads: [`time_domain/`](../src/mwi_lab/algorithms/time_domain/README.md) (DAS, DMAS, CF, MVDR, itDAS), [`frequency_domain/`](../src/mwi_lab/algorithms/frequency_domain/README.md) (BPA, RMA, Huygens, CLEAN), [`multistatic/`](../src/mwi_lab/algorithms/multistatic/README.md) (TR-MUSIC, adjoint), [`regularized_inverse/`](../src/mwi_lab/algorithms/regularized_inverse/README.md) (Tikhonov, TSVD, L1, TV, Wiener), [`nonlinear_inverse/`](../src/mwi_lab/algorithms/nonlinear_inverse/README.md) (CSI, MR-GNI, level set), plus `calibration/`, `preprocessing/`, `features/`, `postprocessing/`, `learned/`.
- Full table: [`docs/ALGORITHM_CATALOG.md`](ALGORITHM_CATALOG.md). How to edit or add one: [`CONTRIBUTING_ALGORITHMS.md`](../md%20files/CONTRIBUTING_ALGORITHMS.md).
- The legacy modules `beamforming/*.py`, `inverse/solvers.py` and `clutter/subspace.py` only re-export from the new files; `signal/features.py` and `ml/lab.py` remain shared libraries.
- [`ml/lab.py`](../src/mwi_lab/algorithms/ml/lab.py): `run_supervised_classifier` (leakage-free `GroupShuffleSplit`), `run_unsupervised_learning`, PyTorch builders (`build_ann_direct_inversion`, `build_cnn_classifier`, `build_lstm_classifier`), and `select_diffusion_candidate_by_forward_model`.

### `pipelines/`, `postprocessing/`, `metrics/`, `experiments/`, `optimization/`, `recommender/`, `synthetic/`, `export/`, `cli/`, `gui/`
- [`pipelines/builder.py`](../src/mwi_lab/pipelines/builder.py): `HybridPipeline`, `validate_pipeline`, `execute_pipeline`, `get_preset_pipelines`, JSON/YAML save/load.
- [`postprocessing/blobs.py`](../src/mwi_lab/postprocessing/blobs.py): `otsu_threshold_2d`, `detect_targets` (prior-masked vs blind tags).
- [`metrics/evaluation.py`](../src/mwi_lab/metrics/evaluation.py): `compute_clutter_metrics` (explicit `amplitude_20log10` vs `power_10log10` equations), `compute_fwhm_2d`, `evaluate_reconstruction`.
- [`experiments/manager.py`](../src/mwi_lab/experiments/manager.py): `ExperimentManager` with Fairness Guard and `run_channel_reduction_study`.
- [`optimization/sweeps.py`](../src/mwi_lab/optimization/sweeps.py): `run_parameter_sweep` (`grid`, `random`, `bayesian_gp`).
- [`recommender/assistant.py`](../src/mwi_lab/recommender/assistant.py): `recommend_algorithms`.
- [`synthetic/generator.py`](../src/mwi_lab/synthetic/generator.py) & [`synthetic/forward_2d.py`](../src/mwi_lab/synthetic/forward_2d.py): Scalar Born point-scatterer generator and full-wave 2D TM Method of Moments (`Forward2DTMOperator`) simulator.
- [`export/writers.py`](../src/mwi_lab/export/writers.py): Exports `.npz`, `.mat`, `.h5`, `.csv`, `.json`, `.png`, `.svg`, interactive Plotly `.html`, and `REPORT.md`.
- [`cli/main.py`](../src/mwi_lab/cli/main.py): Click CLI (`list-algorithms`, `run-synthetic`, `validate`, `channel-reduction`).
- [`gui/app.py`](../src/mwi_lab/gui/app.py) & [`gui/workers.py`](../src/mwi_lab/gui/workers.py): PySide6 10-tab laboratory with non-blocking `QThreadPool` workers.

---

## 3. Data Flow Diagram

```text
Raw .s2p / .sNp / CSV / HDF5 / Synthetic
  -> io.loader / io.multi_s2p  ==>  MWIDataset (S[tx,rx,f], positions, tx_rx_pairs)
  -> core.validation.validate_dataset  ==>  ValidationReport (Valid / Warning / Critical)
  -> preprocessing.* (crop, window, bg_sub, sparam_to_time / iczt, time_gate, medium v)
  -> core.compatibility.check_algorithm_compatibility
  -> algorithms.* / pipelines.builder  ==>  ReconstructionResult (intensity, log_dB, eps_r)
  -> postprocessing.blobs + metrics.evaluation  ==>  Metrics + Explicit Equations
  -> export.writers  ==>  NPZ, CSV, JSON, PNG, SVG, interactive HTML, REPORT.md
```

---

## 4. How to Add a New Algorithm
1. Create a function `run_my_algo(ds: MWIDataset, domain: ImagingDomain, **params) -> ReconstructionResult` inside the appropriate `src/mwi_lab/algorithms/<family>/` module.
2. Register its `AlgorithmManifest` (declaring exact domain, phase, geometry, forward-model, or training-data requirements) inside `build_algorithm_registry()` in `src/mwi_lab/algorithms/registry.py`.
3. Add a known-answer synthetic test in `tests/` and run `pytest -v`. The CLI, Compatibility Engine, Recommender, and PySide6 GUI pick it up automatically.
