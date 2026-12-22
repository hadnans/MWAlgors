"""Antenna Phase-Center & Radiation-Pattern Compensation. Lane: freq_complex | Role: calibration | Output: processed_signal. Principle: S_comp = S_meas exp(+jk(d_tx+d_rx)) / (G_tx G_rx)."""
from __future__ import annotations

from typing import Any

import numpy as np

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset

KIND = "transform"
SPEC = AlgorithmManifest(
    algorithm_id="antenna_phase_center_comp", name="Antenna Phase-Center & Radiation-Pattern Compensation",
    original_number=None, category="D", implementation_status="implemented",
    requires_domain="frequency", input_lane="freq_complex", role="calibration", output_kind="processed_signal",
    regularizer="none", regularization_param=None, psf_kind="none",
    principle="S_comp(tx, rx, f) = S_meas(tx, rx, f) * exp(+j k(f) [d_pc,tx(f) + d_pc,rx(f)]) / [G_tx G_rx]",
    requires_complex_phase=True, requires_geometry=True, compute_cost="low",
    documentation={
        "physical_intuition": "Removes the dispersive electrical length (phase-center drift) of each antenna and optionally divides out its element gain.",
        "math_summary": "S_comp,mn = S_meas,mn exp(+jk(f)[d_m(f)+d_n(f)]) / (G_m G_n + eps_G), k = 2 pi f / v.",
        "symbols": "d_m: phase-center offset [m]; G_m: element gain toward the imaging region; eps_G: pattern_floor.",
        "assumptions": "Offsets d_m given as constant, polynomial in f (ds.metadata['phase_center_poly_mm']) or table (ds.metadata['phase_center_table']).",
        "pros_cons": "Pros: cheap, restores range accuracy. Cons: needs known offsets; wrong sign doubles range error.",
        "complexity": "O(M^2 * F)",
        "failure_modes": "Wrong sign on electrical length doubles range error; dividing by unregularized pattern nulls amplifies thermal noise.",
    },
)
PARAMS = [
    ParamSpec("phase_center_mode", "choice", "constant_offset", choices=("constant_offset", "poly_freq", "table_file"),
              help="constant_offset | poly_freq | table_file"),
    ParamSpec("electrical_length_mm", "float", 0.0, min=-100.0, max=100.0, unit="mm", help="Fixed electrical length offset per antenna"),
    ParamSpec("pattern_floor", "float", 0.1, min=0.01, max=1.0, help="Gain floor epsilon_G preventing noise blow-up in pattern nulls"),
]


def _offsets(ds: MWIDataset, mode: str, base_mm: float, f: np.ndarray) -> np.ndarray:
    """Phase-center offset d(f) [m] -> [n_ant|1, F]."""
    md = ds.metadata or {}
    if mode == "constant_offset":
        return np.full((1, f.size), base_mm * 1e-3)
    if mode == "poly_freq":
        c = md.get("phase_center_poly_mm")
        if c is None:
            raise ValueError("poly_freq needs ds.metadata['phase_center_poly_mm'] = polynomial coeffs (highest order first) in mm vs GHz.")
        c = np.atleast_2d(np.asarray(c, float))
        return np.stack([np.polyval(r, f / 1e9) for r in c]) * 1e-3 + base_mm * 1e-3
    t = md.get("phase_center_table")
    if t is None:
        raise ValueError("table_file needs ds.metadata['phase_center_table'] = CSV path or array with columns f_hz, d_mm.")
    t = np.loadtxt(t, delimiter=",", ndmin=2) if isinstance(t, str) else np.asarray(t, float)
    return (np.interp(f, t[:, 0], t[:, 1]) * 1e-3 + base_mm * 1e-3)[None, :]


def apply(ds: MWIDataset, **params: Any) -> MWIDataset:
    """Apply per-antenna phase-center delay compensation and optional gain normalization."""
    if ds.S is None or ds.frequencies is None:
        raise ValueError("S-parameters required: load a frequency-domain dataset first.")
    p = {s.name: s.default for s in PARAMS} | params
    f = np.asarray(ds.frequencies, float)
    v = float(getattr(ds, "propagation_velocity", None) or 299792458.0)
    k = 2 * np.pi * f / v
    d = _offsets(ds, p["phase_center_mode"], p["electrical_length_mm"], f)  # [A|1,F]
    n_tx, n_rx = ds.S.shape[:2]
    d_tx = np.broadcast_to(d, (n_tx, f.size)) if d.shape[0] in (1, n_tx) else None
    d_rx = np.broadcast_to(d, (n_rx, f.size)) if d.shape[0] in (1, n_rx) else None
    if d_tx is None or d_rx is None:
        raise ValueError(f"offset table has {d.shape[0]} antennas but S is {n_tx}x{n_rx}.")
    out = ds.copy()
    S = ds.S * np.exp(1j * k[None, None, :] * (d_tx[:, None, :] + d_rx[None, :, :]))
    G = (ds.metadata or {}).get("element_gain")  # optional [n_ant, F] or [n_ant] magnitude toward region
    if G is not None:
        G = np.abs(np.asarray(G, float))
        G = G[:, None] * np.ones(f.size) if G.ndim == 1 else G
        S = S / (G[:n_tx, None, :] * G[None, :n_rx, :] + p["pattern_floor"])
    out.S = S
    out.provenance = "derived"
    out.processing_history.append(f"antenna_phase_center_comp({p['phase_center_mode']}, {p['electrical_length_mm']} mm)")
    return out
