"""Neyman-Pearson Weibull / K-distribution / Rayleigh Adaptive Clutter Threshold.
Lane: image | Role: detection | Output: detection_report. Principle: T* = F_clutter^{-1}(1 - P_fa | theta_hat)."""
from __future__ import annotations

import copy

import numpy as np
from scipy import stats
from scipy.optimize import brentq
from scipy.special import kve, gammaln, polygamma, digamma

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain

KIND = "postprocess"
SPEC = AlgorithmManifest(
    algorithm_id="clutter_adaptive_np_threshold", name="Neyman-Pearson K-Distribution & Weibull Adaptive Clutter Threshold", original_number=None,
    category="Detection & Decision", implementation_status="implemented", requires_domain="image", input_lane="image",
    role="detection", output_kind="detection_report", regularizer="none", regularization_param=None, psf_kind="none",
    principle="T* = F_clutter^{-1}(1 - P_fa | theta_hat)", requires_complex_phase=False, compute_cost="low",
    documentation={
        "physical_intuition": "Fits a clutter statistics model to the background pixels and sets the detection threshold that yields the requested false-alarm probability.",
        "math_summary": "Weibull: T = b(-ln P_fa)^(1/c). K (intensity): Q(T) = 2/Gamma(nu) (nu T/mu)^(nu/2) K_nu(2 sqrt(nu T/mu)) = P_fa, nu from log-variance. Rayleigh: T = -mu ln P_fa.",
        "symbols": "c, b: Weibull shape/scale; nu, mu: K shape and mean intensity; P_fa: false-alarm probability.",
        "assumptions": "Background dominates the image once the brightest pixels are trimmed.",
        "pros_cons": "Pros: statistically principled threshold. Cons: sensitive to unmasked large targets.",
        "complexity": "O(P log P)",
        "failure_modes": "Small background pixel count or unmasked large target biases shape parameter nu/c.",
    },
)
PARAMS = [
    ParamSpec("distribution", "choice", "weibull", choices=("weibull", "k_distribution", "rayleigh"), help="weibull | k_distribution | rayleigh"),
    ParamSpec("p_fa", "float", 1e-3, min=1e-6, max=1e-1, unit="prob", log_scale=True, help="Target false-alarm probability"),
    ParamSpec("trim_top_pct", "float", 5.0, min=0.0, max=20.0, step=0.5, unit="pct", help="Top brightest pixels trimmed before background fit"),
]


def fit_threshold(x: np.ndarray, distribution: str, p_fa: float, trim_top_pct: float = 5.0) -> tuple[float, dict]:
    """Fit clutter model on trimmed intensity samples x>0; return (threshold, fitted params)."""
    x = np.sort(np.asarray(x, dtype=np.float64).ravel())
    x = x[x > 0]
    if x.size < 20:
        raise ValueError("too few positive background pixels: lower trim_top_pct or use a larger image.")
    bg = x[: max(int(round(x.size * (1 - trim_top_pct / 100.0))), 10)]
    if distribution == "weibull":
        c, _, b = stats.weibull_min.fit(bg, floc=0)
        return float(b * (-np.log(p_fa)) ** (1 / c)), {"c": float(c), "b": float(b)}
    if distribution == "rayleigh":
        mu = float(np.median(bg) / np.log(2) if trim_top_pct > 0 else bg.mean())  # exponential mean, robust to trimming
        return float(-mu * np.log(p_fa)), {"mu": mu}
    if distribution == "k_distribution":
        lx = np.log(bg)
        v = max(lx.var() - np.pi**2 / 6, 1e-4)
        nu = brentq(lambda n: polygamma(1, n) - v, 1e-2, 1e4) if polygamma(1, 1e4) < v < polygamma(1, 1e-2) else (1e4 if v <= polygamma(1, 1e4) else 1e-2)
        mu = float(np.exp(lx.mean() - digamma(1) - digamma(nu) + np.log(nu)))
        if nu >= 500:  # texture negligible: K -> exponential intensity
            return float(-mu * np.log(p_fa)), {"nu": float(nu), "mu": mu}

        def Q(T: float) -> float:
            z = 2 * np.sqrt(nu * T / mu)
            return float(np.exp(np.log(2) - gammaln(nu) + (nu / 2) * np.log(nu * T / mu) + np.log(kve(nu, z) + 1e-300) - z) - p_fa)
        T = brentq(Q, mu * 1e-3, mu * 1e4)
        return float(T), {"nu": float(nu), "mu": mu}
    raise ValueError(f"unknown distribution '{distribution}': use weibull | k_distribution | rayleigh")


def process(result: ReconstructionResult, domain: ImagingDomain, distribution: str = "weibull", p_fa: float = 1e-3, trim_top_pct: float = 5.0) -> ReconstructionResult:
    """Threshold the last image's intensity at the Neyman-Pearson level for the fitted clutter model."""
    I = np.asarray(result.intensity, dtype=np.float64)
    T, par = fit_threshold(I, distribution, p_fa, trim_top_pct)
    m = I > T
    out = copy.copy(result)
    out.algorithm_id, out.algorithm_name = "clutter_adaptive_np_threshold", f"NP {distribution} threshold of {result.algorithm_name}"
    out.complex_image, out.magnitude = None, None
    out.intensity = m.astype(np.float64)
    out.config = {"distribution": distribution, "p_fa": p_fa, "trim_top_pct": trim_top_pct, "threshold": T, "fit": par, "n_detections_px": int(m.sum())}
    out.processing_history = list(result.processing_history) + [f"clutter_adaptive_np_threshold({distribution})"]
    out.finalize_representations()
    return out
