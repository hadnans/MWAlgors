"""Double-Stage & fast O(M) DMAS with coherence factor (DS-DMAS / DMAS-CF).
Lane: Time traces s(t) | Role: Imaging (qualitative) | Output: Qualitative energy / focus map.
Principle: O(M) identity sum_{i<j} y_i y_j = ((sum y)^2 - sum y^2)/2, optional second stage, 2*f0 band-pass and CF.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from mwi_lab.algorithms._core.delays import compute_bistatic_delays, interpolate_traces_at_delays
from mwi_lab.algorithms._core.results import make_result
from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain

KIND = "image"
_LAGS = 12  # half-length (samples) of the per-pixel lag series that the band-pass acts on

SPEC = AlgorithmManifest(
    algorithm_id="ds_dmas_cf",
    name="Double-Stage & Fast O(M) DMAS with Coherence Factor (DS-DMAS / DMAS-CF)",
    original_number=None, category="Beamforming", implementation_status="implemented",
    requires_domain="time", input_lane="time_traces", role="reconstruction", output_kind="qualitative_map",
    regularizer="none", regularization_param=None, psf_kind="effective",
    principle="Algebraic O(M) reformulation of DMAS pairwise products plus second-stage spatial correlation and CF weighting",
    requires_complex_phase=False, min_channels=4, compute_cost="low",
    documentation={
        "physical_intuition": "DMAS pair products at O(M) cost; a second stage and CF weighting further suppress sidelobes.",
        "math_summary": "y=sgn(x)sqrt|x|; y_DMAS=((sum y)^2 - sum y^2)/2; DS stage: d_i=y_i+y_{i+1}, DMAS over d, BPF at 2 f0.",
        "symbols": "x_m: delayed sample; y_m: signed root; d_i: first-stage coherent sub-sums; f0: centre frequency.",
        "assumptions": "Echoes are coherent across channels after delay compensation.",
        "pros_cons": "Pros: O(M) and lower sidelobes. Cons: nonlinear, distorts relative amplitudes.",
        "complexity": "O(P * M) (down from O(P * M^2) for naive DMAS)",
        "failure_modes": "Nonlinear product distorts relative target amplitudes (weak scatterer suppression next to strong reflector); requires BPF centered at 2*f0 to remove DC component.",
    },
)

PARAMS = [
    ParamSpec("stage_mode", "choice", "fast_dmas_cf", choices=("fast_dmas_cf", "ds_dmas", "f_dmas"), help="fast_dmas_cf | ds_dmas | f_dmas"),
    ParamSpec("bpf_low_frac", "float", 1.4, min=0.5, max=2.0, step=0.05, unit="f0", help="Lower bandpass cutoff as multiple of center freq f0"),
    ParamSpec("bpf_high_frac", "float", 2.6, min=1.5, max=4.0, step=0.05, unit="f0", help="Upper bandpass cutoff as multiple of center freq f0"),
    ParamSpec("apply_cf", "bool", True, help="Multiply output by O(M) pairwise coherence factor"),
]


def _dmas_fast(y: np.ndarray) -> np.ndarray:
    """O(M) DMAS over the last axis."""
    return 0.5 * (y.sum(-1) ** 2 - (y**2).sum(-1))


def run(ds: MWIDataset, domain: ImagingDomain, stage_mode: str = "fast_dmas_cf", bpf_low_frac: float = 1.4,
        bpf_high_frac: float = 2.6, apply_cf: bool = True, **_: Any) -> ReconstructionResult:
    if ds.time_signals is None or ds.time is None:
        raise ValueError("DS-DMAS needs time_signals and a time axis; load or convert time-domain data.")
    if stage_mode not in ("fast_dmas_cf", "ds_dmas", "f_dmas"):
        raise ValueError("stage_mode must be fast_dmas_cf | ds_dmas | f_dmas")
    sig, t = ds.time_signals, np.asarray(ds.time, float)
    dt = float(t[1] - t[0])
    tau, _, _ = compute_bistatic_delays(ds, domain)
    use_bpf = stage_mode != "fast_dmas_cf"
    lags = np.arange(-_LAGS, _LAGS + 1) if use_bpf else np.array([0])
    series = []
    for k in lags:
        x = interpolate_traces_at_delays(sig, t, tau + k * dt)
        x = np.real(x)  # [P, M]
        y = np.sign(x) * np.sqrt(np.abs(x))
        if stage_mode == "ds_dmas":
            y = y[:, :-1] + y[:, 1:]
            y = np.sign(y) * np.sqrt(np.abs(y))
        series.append(_dmas_fast(y))
        if k == 0:
            x0 = x
    s = np.stack(series, axis=1)  # [P, n_lag]
    if use_bpf:
        spec = np.abs(np.fft.rfft(np.real(sig), axis=-1)) ** 2
        f = np.fft.rfftfreq(sig.shape[-1], dt)
        pw = spec.sum(0)
        f0 = float((f * pw).sum() / max(pw.sum(), 1e-30))
        fl = np.fft.rfftfreq(s.shape[1], dt)
        mask = (fl >= bpf_low_frac * f0) & (fl <= bpf_high_frac * f0)
        s = np.fft.irfft(np.fft.rfft(s, axis=1) * mask[None], n=s.shape[1], axis=1)
    inten = np.mean(s**2, axis=1)
    if apply_cf:
        m = x0.shape[1]
        inten = inten * np.clip(x0.sum(1) ** 2 / (m * (x0**2).sum(1) + 1e-18), 0.0, 1.0)
    return make_result("ds_dmas_cf", SPEC.name, domain, ds, inten,
                       {"stage_mode": stage_mode, "bpf_low_frac": bpf_low_frac, "bpf_high_frac": bpf_high_frac, "apply_cf": apply_cf})
