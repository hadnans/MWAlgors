"""Is the phantom like tissue? The measured medium against every material of the library (Qt-free).

Permittivity comes from arrival time against distance (`estimate_medium`). Loss comes from strength against
distance with spherical spreading; antenna patterns disturb it, so it is rough and left out if it does not fit.
"""

from __future__ import annotations

import numpy as np

from mwi_lab.physics.measurement_setup import estimate_medium
from mwi_lab.physics.tissue import list_tissues, tissue_properties


def measured_loss(ds, band) -> float | None:
    """Attenuation in dB/cm from the direct signals, or None when strength does not follow distance."""
    S = ds.S if ds.reference_S is None else ds.reference_S
    pos, f = ds.antenna_positions, ds.frequencies
    use = (f >= band[0]) & (f <= band[1])
    n = min(S.shape[0], S.shape[1], len(pos))
    i, j = np.nonzero(~np.eye(n, dtype=bool) & np.any(S[:n, :n] != 0, axis=2))
    dist = np.linalg.norm(pos[i] - pos[j], axis=1)
    level = 20 * np.log10(np.maximum(np.sqrt(np.mean(np.abs(S[i, j][:, use]) ** 2, axis=1)), 1e-12) * np.maximum(dist, 1e-6))
    slope, start = np.polyfit(dist, level, 1)
    var = float(np.sum((level - level.mean()) ** 2))
    r2 = 1.0 - float(np.sum((level - slope * dist - start) ** 2)) / var if var > 0 else 0.0
    return float(-slope / 100.0) if r2 >= 0.8 and slope < 0 else None


def match_tissues(ds, f_low: float = 1e9, f_high: float = 4e9) -> dict:
    """{"eps", "loss_db_cm" (or None), "nearest": three rows, "sentence"}. Raises ValueError with a reason."""
    estimate = estimate_medium(ds)
    if not estimate["reliable"]:
        raise ValueError("No clear answer: arrival time does not follow antenna distance.")
    band = (max(f_low, float(ds.frequencies.min())), min(f_high, float(ds.frequencies.max())))
    if band[1] <= band[0]:
        raise ValueError("The scan has no frequencies from 1 to 4 GHz.")
    eps, loss = estimate["eps_eff"], measured_loss(ds, band)
    f = np.linspace(*band, 31)
    rows = []
    for name in list_tissues():
        p = tissue_properties(name, f)
        their_eps = float(np.mean((299792458.0 / p.phase_velocity_m_s) ** 2))
        their_loss = float(np.mean(p.attenuation_db_cm))
        eps_off = 100.0 * (eps / their_eps - 1.0)
        loss_off = 100.0 * (loss / their_loss - 1.0) if loss is not None and their_loss > 0.01 else None
        score = abs(eps_off) + (0.25 * min(abs(loss_off), 200.0) if loss_off is not None else 0.0)
        rows.append({"name": name, "eps": their_eps, "loss_db_cm": their_loss,
                     "eps_off_percent": eps_off, "loss_off_percent": loss_off, "score": score})
    nearest = sorted(rows, key=lambda r: r["score"])[:3]
    span = f"from {band[0] / 1e9:.1f} to {band[1] / 1e9:.1f} GHz"
    best = nearest[0]
    sentence = (f"Your phantom behaves like {best['name']} {span}."
                if abs(best["eps_off_percent"]) <= 15 else
                f"No library material is within 15 % of your phantom {span}; {best['name']} is closest.")
    return {"eps": eps, "loss_db_cm": loss, "nearest": nearest, "sentence": sentence}


def match_text(result: dict) -> str:
    """The sentence and the three nearest materials with their differences."""
    parts = []
    for r in result["nearest"]:
        loss = f", loss {r['loss_off_percent']:+.0f} %" if r["loss_off_percent"] is not None else ""
        parts.append(f"{r['name']} (permittivity {r['eps_off_percent']:+.0f} %{loss})")
    note = "" if result["loss_db_cm"] is not None else " Loss could not be read from this scan."
    return f"{result['sentence']} Nearest, yours compared with each: {'; '.join(parts)}.{note}"
