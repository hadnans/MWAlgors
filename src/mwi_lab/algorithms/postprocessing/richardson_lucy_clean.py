"""Cyclic Richardson-Lucy & Sparsity-Promoted CLEAN Deconvolution.
Lane: image | Role: postprocessing | Output: qualitative_map. Principle: x^(k+1) = x^(k) * [H^T(y / (H x^(k) + eps))]."""
from __future__ import annotations

import copy

import numpy as np
from scipy.signal import fftconvolve

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.postprocessing.slicing import apply_slicewise

KIND = "postprocess"
SPEC = AlgorithmManifest(
    algorithm_id="richardson_lucy_clean", name="Cyclic Richardson-Lucy & Sparsity-Promoted CLEAN Deconvolution", original_number=None,
    category="A->Beamforming", implementation_status="implemented", requires_domain="image", input_lane="image",
    role="postprocessing", output_kind="qualitative_map", regularizer="early_stopping", regularization_param=None, psf_kind="effective",
    principle="x^(k+1) = x^(k) * [ H^T ( y / (H x^(k) + eps) ) ] using theoretical or measured PSF kernel H",
    requires_complex_phase=False, compute_cost="low",
    documentation={
        "physical_intuition": "Iteratively sharpens a beamformed image by undoing the point-spread blur while keeping it non-negative.",
        "math_summary": "x^(k+1) = x^(k) * ((y / (h*x^(k) + eps)) * h(-r)); clean_sparse subtracts damping*peak*PSF per iteration and restores components with a clean beam.",
        "symbols": "y: input image, h: PSF kernel, x: deconvolved image, eps: small constant.",
        "assumptions": "Non-negative image and a roughly space-invariant Gaussian PSF.",
        "pros_cons": "Pros: no negative ringing, sharper peaks. Cons: noise amplification when over-iterated.",
        "complexity": "O(I * P log P)",
        "failure_modes": "Over-iteration amplifies high-frequency noise into granular spikes; degrades if PSF is strongly space-variant.",
    },
)
PARAMS = [
    ParamSpec("method", "choice", "richardson_lucy", choices=("richardson_lucy", "cyclic_rl", "clean_sparse"), help="richardson_lucy | cyclic_rl | clean_sparse"),
    ParamSpec("n_iter", "int", 20, min=1, max=200, step=1, help="Iteration count (early-stopping regularization)"),
    ParamSpec("damping", "float", 0.1, min=0.01, max=1.0, step=0.01, help="Loop gain / relaxation factor"),
    ParamSpec("psf_fwhm_mm", "optional_float", None, min=0.5, max=50.0, unit="mm", help="Override PSF kernel FWHM if not supplied by psf_theory"),
]


def _gauss(shape, fwhm_px: float, center=None) -> np.ndarray:
    s = max(fwhm_px, 0.5) / 2.3548
    cy, cx = center if center is not None else ((shape[0] - 1) / 2, (shape[1] - 1) / 2)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    return np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s * s))


def process(result: ReconstructionResult, domain: ImagingDomain, method: str = "richardson_lucy", n_iter: int = 20, damping: float = 0.1, psf_fwhm_mm: float | None = None) -> ReconstructionResult:
    """Deconvolve the last image with a Gaussian PSF (RL / cyclic RL / Hogbom-style sparse CLEAN)."""
    grid = tuple(int(s) for s in domain.grid_shape)
    y = np.clip(np.nan_to_num(np.asarray(result.intensity, dtype=np.float64)), 0, None).reshape(grid)
    shape = grid[:2]
    dx = float(np.mean([domain.dx, domain.dy]) * 1000.0) or 1.0  # m -> mm per pixel
    fwhm = (psf_fwhm_mm / dx) if psf_fwhm_mm else 4.0  # px
    scale = float(y.max()) or 1.0  # one normalization for the whole volume
    if method not in ("richardson_lucy", "cyclic_rl", "clean_sparse"):
        raise ValueError(f"unknown method '{method}': use richardson_lucy | cyclic_rl | clean_sparse")
    k = max(3, int(2 * np.ceil(fwhm * 1.5) + 1))
    kern = lambda f: (lambda g: g / g.sum())(_gauss((k, k), f))  # noqa: E731

    def _slice(yn: np.ndarray) -> np.ndarray:
        if method in ("richardson_lucy", "cyclic_rl"):
            x, eps = np.full(shape, max(yn.mean(), 1e-6)), 1e-6
            widths = [1.0] if method == "richardson_lucy" else [1.0, 0.8, 0.6]
            for i in range(n_iter):
                h = kern(fwhm * widths[i % len(widths)])
                ratio = yn / (fftconvolve(x, h, mode="same") + eps)
                x = x * fftconvolve(ratio, h[::-1, ::-1], mode="same")
            return x
        res, comp = yn.copy(), np.zeros(shape)
        for _ in range(max(n_iter * 5, 1)):
            py, px = np.unravel_index(np.argmax(res), shape)
            pk = res[py, px] * damping
            if pk <= 1e-6:
                break
            comp[py, px] += pk
            res = res - pk * _gauss(shape, fwhm, (py, px))
        return fftconvolve(comp, _gauss((k, k), fwhm * 0.5), mode="same")

    out_img = apply_slicewise(y / scale, grid, _slice)
    out_img = np.clip(out_img, 0, None)
    out_img *= scale / (out_img.max() or 1.0)
    out = copy.copy(result)
    out.algorithm_id, out.algorithm_name = "richardson_lucy_clean", f"{method} of {result.algorithm_name}"
    out.complex_image, out.magnitude = None, None
    out.intensity = out_img
    out.image_shape = grid
    out.normalized_image = out.log_image_db = None
    out.config = {"method": method, "n_iter": n_iter, "damping": damping, "psf_fwhm_px": float(fwhm)}
    out.processing_history = list(result.processing_history) + [f"richardson_lucy_clean({method})"]
    out.finalize_representations()
    return out
