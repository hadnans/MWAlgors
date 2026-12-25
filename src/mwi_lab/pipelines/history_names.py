"""Readable names for processing-history entries, for display only (Qt-free)."""

from __future__ import annotations

import re

_NAMES = {
    "assemble_multi_s2p": "Assembled Touchstone files",
    "load_touchstone": "Loaded a Touchstone file",
    "load_csv_s_params": "Loaded S-parameters from CSV",
    "load_scientific_array": "Loaded arrays from file",
    "load_empty_reference": "Attached the empty scan",
    "sparam_to_time": "Converted to time domain",
    "apply_frequency_window": "Applied a spectral window",
    "crop_frequency_band": "Cropped the frequency band",
    "remove_frequency_outliers": "Removed frequency outliers",
    "resample_uniform_frequency": "Resampled the frequencies",
    "detrend_linear_phase": "Removed the linear phase trend",
    "normalize_channel_amplitudes": "Normalized channel amplitudes",
    "compute_hilbert_envelope": "Computed the envelope",
    "pulse_compression_matched_filter": "Matched-filtered the traces",
    "wavelet_denoise": "Wavelet denoising",
    "keep_delays": "Kept only possible echoes",
    "calibrate_system": "Calibrated antennas and cables",
    "to_harmonic_grid": "Extended the sweep to DC",
    "reference_plane_extension": "Moved the reference plane",
    "SOL_1port_calibrated": "Calibrated (SOL, 1 port)",
    "subtract_background": "Subtracted the background",
    "background_subtraction": "Subtracted the background",
    "expand_channels": "Added reverse channels",
    "subset_channels": "Kept a subset of channels",
    "select_antennas": "Selected antennas",
    "remap_file_pairs": "Changed the file mapping",
    "attach_antenna_array": "Set antenna positions",
    "set_antenna_positions": "Set antenna positions",
    "svd_clutter_projection": "Removed clutter (SVD)",
    "self_adaptive_filter": "Self-adaptive clutter filter",
    "skin_artifact_removal_har": "Removed the skin reflection",
    "simulate_point_scatterers": "Simulated point scatterers",
    "simulate_2d_dielectric_phantom": "Simulated a 2-D phantom",
    "simulate_tissue_phantom": "Simulated a tissue phantom",
}
_SUBTRACTIONS = (
    ("empty_reference", "Subtracted the empty scan"),
    ("spatial_average", "Subtracted the average of all channels"),
    ("rotational_differential", "Rotation subtraction: one step"),
    ("mean_rotation", "Rotation subtraction: mean"),
)


def friendly_step(step: str) -> str:
    """E.g. "sparam_to_time(mode=bandpass, …)" -> "Converted to time domain"; unknown text is kept."""
    head = re.split(r"[(\[:]", step, maxsplit=1)[0].strip()
    if "subtract" in step.lower():
        for mode, name in _SUBTRACTIONS:
            if mode in step:
                return name
    return _NAMES.get(head, step)
