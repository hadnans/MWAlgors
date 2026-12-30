"""How deep can we see? Estimate only: plane waves, flat layers, 0 dBi antennas (Qt-free)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from mwi_lab.physics.tissue import Layer, fresnel_coefficients, resolve_model, tissue_properties

NEEDED_DB = 10.0  # signal over noise that must be left
SAR_LIMIT_1G = 1.6  # W/kg, FCC 47 CFR 1.1310
SAR_LIMIT_10G = 2.0  # W/kg, ICNIRP 2020 (not checked against the original text)


@dataclass
class DepthBudget:
    depths_m: np.ndarray
    freqs_hz: np.ndarray
    snr_db: np.ndarray            # (depth, frequency)
    deepest_m: np.ndarray         # per frequency, deepest place with NEEDED_DB left (0: none)


def depth_budget(layers: Sequence[Layer], freqs, tx_dbm: float, noise_floor_dbm: float,
                 target_dbsm: float = -40.0, max_depth_m: float = 0.15) -> DepthBudget:
    """Signal over noise of a small target at each depth, measured from the antenna.

    layers: from the antenna inward; the last one goes on to max_depth_m.
    Estimate only: plane waves, flat layers, far-field spreading, one reflection path.
    """
    if not layers:
        raise ValueError("Give at least one layer.")
    f = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
    models = [resolve_model(layer.medium) for layer in layers]
    props = [tissue_properties(m, f) for m in models]
    edges = np.cumsum([layer.thickness_m for layer in layers[:-1]])
    starts = np.concatenate([[0.0], edges])
    ends = np.concatenate([edges, [np.inf]])
    depths = np.linspace(0.005, max_depth_m, 146)
    inside = np.clip(depths[:, None] - starts[None], 0.0, ends - starts)       # (depth, layer) metres travelled
    loss_db = 2.0 * inside @ np.array([p.attenuation_db_cm * 100.0 for p in props])
    for i, edge in enumerate(edges):                                           # loss at each crossed surface, both ways
        gamma, _ = fresnel_coefficients(models[i].complex_permittivity(f), models[i + 1].complex_permittivity(f), f)
        passed = np.clip(np.abs(1.0 - gamma**2), 1e-12, 1.0)
        loss_db[depths > edge] -= 20.0 * np.log10(passed)
    wavelength = props[0].phase_velocity_m_s / f
    received = (tx_dbm + 20.0 * np.log10(wavelength)[None] + target_dbsm - 30.0 * np.log10(4.0 * np.pi)
                - 40.0 * np.log10(depths)[:, None] - loss_db)
    snr = received - noise_floor_dbm
    good = snr >= NEEDED_DB
    deepest = np.where(good.any(0), np.max(np.where(good, depths[:, None], 0.0), axis=0), 0.0)
    return DepthBudget(depths, f, snr, deepest)


def exposure_check(tx_dbm: float) -> dict:
    """Upper bound SAR <= P / mass, as if all power went into 1 g or 10 g of tissue."""
    watts = 10.0 ** ((tx_dbm - 30.0) / 10.0)
    sar_1g, sar_10g = watts / 0.001, watts / 0.010
    return {
        "sar_1g": sar_1g,
        "sar_10g": sar_10g,
        "within": bool(sar_1g <= SAR_LIMIT_1G and sar_10g <= SAR_LIMIT_10G),
        "text": f"At most {sar_1g:.3g} W/kg in 1 g and {sar_10g:.3g} W/kg in 10 g. "
                "Estimate for planning, not a safety approval.",
    }
