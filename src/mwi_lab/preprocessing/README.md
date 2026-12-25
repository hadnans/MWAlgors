# `preprocessing/`: signal preparation library

These are plain functions that take an `MWIDataset` and return a new one. They never modify the input
in place, and each call appends a step to `ds.processing_history`. The GUI's *Preprocessing* and *DSP
Toolbox* pages call them directly. The registered transform algorithms in
`algorithms/preprocessing/` and `algorithms/calibration/` wrap several of them, so pipelines can use them
as stages.

| File | Functions | Domain |
|---|---|---|
| `frequency.py` | `crop_frequency_band`, `resample_uniform_frequency`, `build_spectral_window` / `apply_frequency_window` (none, hann, hamming, kaiser, tukey, blackman), `subtract_frequency_reference`, `remove_frequency_outliers`, `detrend_linear_phase`, `normalize_channel_amplitudes` | S(f) |
| `conditioning.py` | `remove_spikes`, `calibrate_system` (delay and gain of antennas and cables from the direct signals of the empty scan), `keep_delays` (drop echoes that cannot come from the imaging area), `to_harmonic_grid` (add the missing points down to 0 Hz for step responses), `resample_trace`, `time_quality`, `suggest_steps` | S(f), judged in s(t) |
| `time_conversion.py` | `sparam_to_time` (IFFT, baseband / bandpass, padding, window, analytic output), `iczt_to_time`, `compute_hilbert_envelope`, `compute_group_delay`, `run_tdr`, `check_harmonic_grid` | S(f) → s(t) |
| `time_domain.py` | `build_time_gate` / `apply_time_gate`, `subtract_time_background`, `pulse_compression_matched_filter` | s(t) |
| `calibration.py` | `apply_solt_calibration`, `apply_trl_calibration`, `apply_sol_1port_calibration`, `apply_2x_thru_deembedding`, `apply_afr_deembedding`, `apply_reference_plane_extension`; `standard_on_grid` moves a standard measured at other frequencies to those of the scan | S(f) |
| `propagation.py` | `velocity_from_permittivity`, `debye_permittivity`, `complex_wavenumber`, `set_propagation_medium(_from_tissue)`, `autofocus_velocity_sweep`, `compensate_dispersion` | medium / v |

## How t and f are linked here

The window you choose in `sparam_to_time` / `apply_frequency_window` sets the pulse shape: its
−3 dB width is about k_w / B and its sidelobes follow the window. Every time-domain image inherits
this as its axial PSF (PSF tab). The frequency step sets the unambiguous range v/(2Δf).

**Resampling S(f)**: the phase of an echo turns once per 1/delay, so drawing straight lines between frequency points
loses the far echoes. `resample_trace` takes out the main delay first; use it, not `np.interp`.

To add a step, write `def my_step(ds, ...) -> MWIDataset` here (copy, change, append to the history).
To expose it to pipelines and the Algorithms page, also add a transform plugin in
`algorithms/preprocessing/`.
