"""Documented forward-model synthetic data generators for known-answer validation.

Physical assumptions are explicitly recorded in dataset.metadata["physical_assumptions"].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional
import numpy as np

from mwi_lab import C0
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.geometry.arrays import (
    make_circular_array,
    make_linear_array,
    make_planar_array,
)


@dataclass
class PointScatterer:
    """Idealized point target for known-answer radar/beamforming verification."""

    x: float
    y: float
    z: float = 0.0
    reflectivity: complex = 1.0 + 0.0j
    radius_m: float = 0.004
    tissue: Optional[str] = None  # if set (with a background medium): reflectivity *= Gamma_bg->tissue(f)


def simulate_point_scatterers(
    targets: list[PointScatterer],
    antenna_positions: Optional[np.ndarray] = None,
    aperture_type: Literal["circular", "linear", "planar"] = "circular",
    n_antennas: int = 36,
    radius_or_length_m: float = 0.10,
    f_min_hz: float = 1.0e9,
    f_max_hz: float = 6.0e9,
    n_freq: int = 201,
    permittivity_bg: float = 1.0,
    measurement_mode: Literal["monostatic", "multistatic"] = "monostatic",
    snr_db: Optional[float] = None,
    static_clutter_amp: float = 0.0,
    gain_jitter_std: float = 0.0,
    phase_jitter_rad: float = 0.0,
    pos_jitter_m: float = 0.0,
    include_empty_reference: bool = False,
    seed: int = 42,
    name: str = "synthetic_point_scatterers",
    background_medium: Optional[str] = None,
) -> MWIDataset:
    """Generate complex frequency-domain S-parameters using single-scattering Green's propagation.

    Model (exp(+jwt) convention):
        S(tx, rx, f) = sum_q sigma_q / sqrt(R_tx_q * R_rx_q) * exp(-j * k(f) * (R_tx_q + R_rx_q))
                       + static_clutter + noise
    """
    rng = np.random.default_rng(seed)
    if antenna_positions is None:
        if aperture_type == "circular":
            antenna_positions = make_circular_array(n_antennas, radius_or_length_m)
        elif aperture_type == "linear":
            antenna_positions = make_linear_array(n_antennas, radius_or_length_m, y_offset_m=-0.10)
        elif aperture_type == "planar":
            side = int(round(np.sqrt(n_antennas)))
            antenna_positions = make_planar_array(
                max(2, side), max(2, side), radius_or_length_m, radius_or_length_m, z_m=-0.10
            )
        else:
            raise ValueError(f"Unknown aperture_type: {aperture_type}")

    n_ant = antenna_positions.shape[0]
    true_positions = antenna_positions.copy()
    if pos_jitter_m > 0.0:
        true_positions = true_positions + rng.normal(0.0, pos_jitter_m, size=true_positions.shape)

    freqs = np.linspace(f_min_hz, f_max_hz, n_freq, dtype=np.float64)
    bg_info = None
    if background_medium:
        # Dispersive, lossy background: k(f) = beta - j alpha from the tissue model (exp(+jwt)).
        from mwi_lab.physics.tissue import complex_wavenumber, get_tissue, tissue_properties

        bg_model = get_tissue(background_medium)
        bg_eps = bg_model.complex_permittivity(freqs)
        k = complex_wavenumber(freqs, bg_eps)
        f_c = 0.5 * (f_min_hz + f_max_hz)
        p_c = tissue_properties(bg_model, f_c)
        v = float(p_c.phase_velocity_m_s[0])
        permittivity_bg = float(p_c.eps_real[0])
        bg_info = {"name": bg_model.name, "f_ref_hz": f_c, "eps_r": permittivity_bg,
                   "sigma_s_m": float(p_c.sigma_s_m[0]), "velocity_m_s": v,
                   "citation": getattr(bg_model, "citation", "")}
    else:
        v = C0 / float(np.sqrt(permittivity_bg))
        k = 2.0 * np.pi * freqs / v

    if measurement_mode == "monostatic":
        pairs = np.column_stack([np.arange(n_ant), np.arange(n_ant)])
    else:
        pairs = np.array([(i, j) for i in range(n_ant) for j in range(n_ant)], dtype=np.int64)

    S = np.zeros((n_ant, n_ant, n_freq), dtype=np.complex128)
    S_clutter = np.zeros_like(S)

    # Optional static antenna/skin reflection clutter
    if static_clutter_amp > 0.0:
        # Early-time common-mode antenna self-reflection around ~0.3 ns
        tau_c = 0.3e-9
        clutter_wave = static_clutter_amp * np.exp(-1j * 2.0 * np.pi * freqs * tau_c)
        for tx, rx in pairs:
            S_clutter[tx, rx, :] = clutter_wave if tx == rx else 0.25 * clutter_wave

    for tgt in targets:
        t_pos = np.array([tgt.x, tgt.y, tgt.z], dtype=np.float64)
        dists = np.linalg.norm(true_positions - t_pos[None, :], axis=-1)
        dists = np.maximum(dists, 1e-4)
        refl = np.full(freqs.shape, complex(tgt.reflectivity), dtype=np.complex128)
        if tgt.tissue and background_medium:
            from mwi_lab.physics.tissue import fresnel_coefficients, get_tissue

            g, _ = fresnel_coefficients(
                get_tissue(background_medium).complex_permittivity(freqs),
                get_tissue(tgt.tissue).complex_permittivity(freqs), freqs)
            refl = refl * g
        for tx, rx in pairs:
            r_tot = dists[tx] + dists[rx]
            amp = refl / np.sqrt(dists[tx] * dists[rx]) * 0.05
            S[tx, rx, :] += amp * np.exp(-1j * k * r_tot)

    S_total = S + S_clutter

    # Per-channel gain & phase errors
    if gain_jitter_std > 0.0 or phase_jitter_rad > 0.0:
        g_err = 1.0 + rng.normal(0.0, gain_jitter_std, size=(n_ant, n_ant, 1))
        p_err = np.exp(1j * rng.normal(0.0, phase_jitter_rad, size=(n_ant, n_ant, 1)))
        S_total = S_total * g_err * p_err

    # Additive complex white Gaussian noise calibrated to signal power
    if snr_db is not None:
        sig_power = float(np.mean(np.abs(S[pairs[:, 0], pairs[:, 1], :]) ** 2))
        if sig_power > 0.0:
            noise_power = sig_power / (10.0 ** (snr_db / 10.0))
            sigma_n = np.sqrt(noise_power / 2.0)
            noise = sigma_n * (
                rng.standard_normal(S_total.shape) + 1j * rng.standard_normal(S_total.shape)
            )
            S_total = S_total + noise

    gt_targets = [
        {"x": t.x, "y": t.y, "z": t.z, "reflectivity": complex(t.reflectivity), "radius_m": t.radius_m,
         "tissue": t.tissue}
        for t in targets
    ]
    assumptions = (
        "Scalar single-scattering Born point-scatterer model in homogeneous lossless "
        "background (exp(+jwt) convention, 1/sqrt(R_tx*R_rx) geometric spreading)."
    )
    extra_meta: dict = {}
    if bg_info is not None:
        extra_meta["background_medium"] = bg_info
        assumptions = (
            f"Scalar single-scattering point-scatterer model in a homogeneous DISPERSIVE, LOSSY background "
            f"({bg_info['name']}, k(f) from its Cole-Cole model; exp(+jwt); 1/sqrt(R_tx*R_rx) spreading). "
            "Tissue targets scale reflectivity by the normal-incidence Fresnel coefficient (heuristic)."
        )
    return MWIDataset(
        name=name,
        S=S_total,
        frequencies=freqs,
        antenna_positions=antenna_positions,
        tx_rx_pairs=pairs,
        measurement_mode=measurement_mode,
        propagation_velocity=v,
        permittivity_bg=permittivity_bg,
        reference_S=S_clutter if include_empty_reference else None,
        calibration_status="ideal_simulated",
        ground_truth={"targets": gt_targets},
        provenance="simulated",
        processing_history=[f"simulate_point_scatterers(N_tgt={len(targets)}, mode={measurement_mode})"],
        metadata={
            "seed": seed,
            "physical_assumptions": assumptions,
            **extra_meta,
        },
    )
