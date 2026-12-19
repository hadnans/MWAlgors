# `core/`: data model and rules

| File | Contents |
|---|---|
| `dataset.py` | `MWIDataset`, the single container for S-parameters `S[tx, rx, f]`, `frequencies`, antenna positions, optional `time` / `time_signals` with `time_signal_kind` (`rf_real`, `complex_analytic`, `envelope`, `none`), medium (`permittivity_bg`, `propagation_velocity`), `ground_truth` and `processing_history`. Helpers: `get_channel_S`, `get_tx_rx_positions`, `is_multistatic`, `has_phase`, `copy`. Also `ReconstructionResult` (intensity, normalized / complex image, grid, localization, config, runtime). |
| `compatibility.py` | `AlgorithmManifest` (requirements plus the classification fields `input_lane`, `role`, `output_kind`, `regularizer`, `regularization_param`, `principle`, `psf_kind`) and `check_algorithm_compatibility(manifest, ds)`, the rules that block or warn in the GUI, pipelines and experiments. |
| `validation.py` | `validate_dataset` → `ValidationReport` with the checks shown on the *Validation* page (data presence, finite values, frequency grid, antenna geometry, time axis). |

Rule of thumb: an algorithm states what it needs in its `SPEC`, and `compatibility.py` decides
whether a dataset meets it. Add a requirement flag here, not as an ad-hoc check inside a GUI panel.
