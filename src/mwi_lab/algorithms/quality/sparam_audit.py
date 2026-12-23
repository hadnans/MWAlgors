"""S-Parameter Passivity, Reciprocity, Causality & SNR Audit. Lane: freq_complex | Role: data_quality | Output: quality_report. Principle: sigma_max(S)<=1, S~S^T, causal IFFT."""
from __future__ import annotations

from typing import Any

import numpy as np

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.core.reciprocity import matrix_errors

KIND = "analysis"
SPEC = AlgorithmManifest(
    algorithm_id="sparam_physicality_audit", name="S-Parameter Passivity, Reciprocity, Causality & SNR/Drift Audit",
    original_number=None, category="Data Quality", implementation_status="implemented",
    requires_domain="frequency", input_lane="freq_complex", role="data_quality", output_kind="quality_report",
    regularizer="none", regularization_param=None, psf_kind="none",
    principle="sigma_max(S(f)) <= 1, ||S-S^T||_F small, Hilbert/Kramers-Kronig residual small",
    requires_complex_phase=True, compute_cost="low",
    documentation={
        "physical_intuition": "Checks that measured S-parameters obey passivity, reciprocity and causality and have adequate SNR before imaging.",
        "math_summary": "max_f sigma_max(S(f)) <= 1+tau_p; max_f ||S-S^T||_F/||S||_F <= tau_r; negative-time IFFT energy ratio (causality); peak/late-time-noise SNR.",
        "symbols": "S(f): port matrix; sigma_max: largest singular value; tau_p, tau_r: tolerances.",
        "assumptions": "Uniform frequency grid; passive reciprocal antenna network (square S).",
        "pros_cons": "Pros: cheap, catches sign/swap/scale errors. Cons: heuristic causality/SNR on band-limited data.",
        "complexity": "O(F * M^3 + M^2 * F log F)",
        "failure_modes": "Active amplifiers intentionally violate passivity; finite bandwidth causes edge artifacts in discrete Hilbert transforms (warn rather than hard-fail).",
    },
)
PARAMS = [
    ParamSpec("passivity_tol", "float", 1e-2, min=1e-5, max=0.1, help="Tolerance above unity singular value", log_scale=True),
    ParamSpec("reciprocity_tol", "float", 5e-2, min=1e-4, max=0.5, unit="ratio", help="Max relative ||S - S^T||_F over pairs measured both ways", log_scale=True),
    ParamSpec("causality_tail_ratio", "float", 0.05, min=0.0, max=0.5, unit="ratio", help="Acceptable negative-time energy ratio"),
    ParamSpec("snr_warn_db", "float", 15.0, min=0.0, max=50.0, unit="dB", help="Minimum acceptable per-channel SNR"),
]


def analyze(ds: MWIDataset, **params: Any) -> dict:
    """Return pass/fail flags and metrics for passivity, reciprocity, causality and SNR."""
    if ds.S is None or ds.frequencies is None:
        raise ValueError("S-parameters required: load a Touchstone/frequency-domain dataset first.")
    p = {s.name: s.default for s in PARAMS} | params
    S = np.asarray(ds.S, dtype=complex)
    n_tx, n_rx, F = S.shape
    f = np.asarray(ds.frequencies, float)
    warns: list[str] = []
    df = np.diff(f)
    if F > 1 and not np.allclose(df, df[0], rtol=1e-3):
        warns.append("non-uniform frequency grid: causality/SNR metrics unreliable")
    out: dict[str, Any] = {"warnings": warns}
    Sf = np.moveaxis(S, 2, 0)  # [F,tx,rx]
    if n_tx == n_rx:
        smax = np.linalg.svd(Sf, compute_uv=False)[:, 0]
        out["passivity_max_sigma"] = float(smax.max())
        out["passivity_ok"] = bool(smax.max() <= 1 + p["passivity_tol"])
        both_ways = list(matrix_errors(S))  # an unmeasured direction is zeros, not a reciprocity error
        if both_ways:
            i, j = np.array(both_ways).T
            fwd, rev = S[i, j], S[j, i]  # [pairs, F]
            scale = np.sqrt((np.linalg.norm(fwd, axis=0) ** 2 + np.linalg.norm(rev, axis=0) ** 2) / 2)
            rel = np.linalg.norm(fwd - rev, axis=0) / np.maximum(scale, 1e-30)
            out["reciprocity_max_rel"] = float(rel.max())
            out["reciprocity_ok"] = bool(rel.max() <= p["reciprocity_tol"])
        else:
            warns.append("no antenna pair measured in both directions: reciprocity skipped")
    else:
        warns.append("non-square S: passivity/reciprocity skipped")
    # causality + SNR from zero-padded IFFT (x4); negative time = last quarter, noise = central region
    N = 4 * F
    h = np.fft.ifft(S, n=N, axis=2)
    e = np.abs(h) ** 2
    neg = e[..., 3 * N // 4:].sum(-1) / np.maximum(e.sum(-1), 1e-300)
    out["causality_tail_ratio"] = float(neg.max())
    out["causality_ok"] = bool(neg.max() <= p["causality_tail_ratio"])
    noise = np.sqrt(np.mean(e[..., 3 * N // 8: 5 * N // 8], axis=-1))
    snr = 20 * np.log10(np.maximum(np.abs(h).max(-1), 1e-300) / np.maximum(noise, 1e-300))
    snr = np.where(np.abs(h).max(-1) > 1e-12, snr, np.nan)  # ignore empty channels
    out["snr_db_per_channel"] = snr
    lo = np.nanmin(snr) if np.isfinite(snr).any() else np.inf
    out["snr_min_db"] = float(lo)
    out["snr_ok"] = bool(lo >= p["snr_warn_db"])
    flags = [v for k, v in out.items() if k.endswith("_ok")]
    out["all_ok"] = bool(all(flags))
    for k in ("passivity", "reciprocity", "causality", "snr"):
        if out.get(f"{k}_ok") is False:
            warns.append(f"{k} check failed")
    ds.processing_history.append(f"sparam_physicality_audit(all_ok={out['all_ok']})")
    return out
