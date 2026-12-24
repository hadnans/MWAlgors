"""2-D CA / OS / GO / SO CFAR Detector.
Lane: image | Role: detection | Output: mask. Principle: I(x,y) > alpha * Z(x,y), Z = mean(R) [CA] or R_(k) [OS]."""
from __future__ import annotations

import copy

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import uniform_filter
from scipy.optimize import brentq
from scipy.special import gammaln

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.postprocessing.slicing import apply_slicewise

KIND = "postprocess"
SPEC = AlgorithmManifest(
    algorithm_id="cfar_2d_ca_os", name="2-D Cell-Averaging & Order-Statistic CFAR Detector (CA/OS-CFAR)", original_number=None,
    category="Detection & Decision", implementation_status="implemented", requires_domain="image", input_lane="image",
    role="detection", output_kind="mask", regularizer="none", regularization_param=None, psf_kind="none",
    principle="I(x,y) > alpha * Z(x,y), Z = mean(R) [CA] or R_{(k)} [OS]", requires_complex_phase=False, compute_cost="low",
    documentation={
        "physical_intuition": "Compares each pixel with the local background level estimated from a ring around it, so the false-alarm rate stays constant under varying clutter.",
        "math_summary": "CA: Z = mean(r_i), alpha = N(P_fa^(-1/N) - 1). OS (Rohling): Z = r_(k), alpha solves P_fa = prod_{i<k} (N-i)/(N-i+alpha).",
        "symbols": "N: reference cells, k: order-statistic rank, P_fa: false-alarm probability, alpha: threshold multiplier.",
        "assumptions": "Exponentially distributed (power) clutter locally homogeneous in the ring.",
        "pros_cons": "Pros: adaptive, constant false-alarm rate. Cons: OS is costlier; CA suffers at clutter edges.",
        "complexity": "O(P) for CA-CFAR via box filter; O(P * N log N) for OS-CFAR",
        "failure_modes": "Guard window smaller than mainlobe PSF leaks target energy into reference ring (self-masking); heterogeneous boundaries elevate P_fa in CA-CFAR.",
    },
)
PARAMS = [
    ParamSpec("variant", "choice", "os_cfar", choices=("ca_cfar", "os_cfar", "go_cfar", "so_cfar"), help="ca_cfar | os_cfar | go_cfar | so_cfar"),
    ParamSpec("p_fa", "float", 1e-3, min=1e-6, max=1e-1, unit="prob", log_scale=True, help="Target constant false-alarm probability"),
    ParamSpec("guard_cells", "int", 2, min=1, max=10, step=1, unit="pixels", help="Guard-band half-width (match PSF half-width)"),
    ParamSpec("ref_cells", "int", 5, min=2, max=20, step=1, unit="pixels", help="Reference ring half-width"),
    ParamSpec("os_rank_frac", "float", 0.75, min=0.5, max=0.95, step=0.01, unit="frac", help="Order statistic rank fraction k/N"),
]


def _alpha_os(N: int, k: int, p_fa: float) -> float:
    def f(a: float) -> float:
        return (np.log(k) + gammaln(N + 1) - gammaln(k + 1) - gammaln(N - k + 1) + gammaln(N - k + 1 + a) + gammaln(k) - gammaln(N + 1 + a)) - np.log(p_fa)
    return float(brentq(f, 1e-9, 1e6))


def _alpha_split(n: int, p_fa: float, greatest: bool) -> float:
    """Multiplier on the greater / smaller of two n-cell means for exponential clutter (Gandhi & Kassam 1988)."""
    j = np.arange(n)
    log_c = gammaln(n + j) - gammaln(j + 1) - gammaln(n)

    def f(a: float) -> float:
        t = a / n
        smaller = 2.0 * float(np.sum(np.exp(log_c - (n + j) * np.log(2.0 + t))))
        return (2.0 * (1.0 + t) ** -n - smaller if greatest else smaller) - p_fa

    return float(brentq(f, 0.0, 1e6))


def cfar_mask(img2d: np.ndarray, variant: str = "os_cfar", p_fa: float = 1e-3, guard: int = 2, ref: int = 5, k_frac: float = 0.75) -> np.ndarray:
    """Boolean detection mask of a non-negative 2-D power map (edge-padded)."""
    I = np.clip(np.asarray(img2d, dtype=np.float64), 0, None)
    w = guard + ref
    ring = np.ones((2 * w + 1, 2 * w + 1), bool)
    ring[ref:ref + 2 * guard + 1, ref:ref + 2 * guard + 1] = False
    N = int(ring.sum())
    P = np.pad(I, w, mode="edge")
    if variant == "ca_cfar":
        full, inner = (2 * w + 1) ** 2, (2 * guard + 1) ** 2
        s = uniform_filter(P, 2 * w + 1, mode="nearest") * full - uniform_filter(P, 2 * guard + 1, mode="nearest") * inner
        Z, alpha = (s / N)[w:-w, w:-w], N * (p_fa ** (-1.0 / N) - 1)
    elif variant == "os_cfar":
        k = int(np.clip(round(k_frac * N), 1, N))
        win = sliding_window_view(P, (2 * w + 1, 2 * w + 1))[:, :, ring]
        Z, alpha = np.partition(win, k - 1, axis=-1)[..., k - 1], _alpha_os(N, k, p_fa)
    elif variant in ("go_cfar", "so_cfar"):
        win = sliding_window_view(P, (2 * w + 1, 2 * w + 1))
        left, right = ring.copy(), ring.copy()
        left[:, w:], right[:, :w + 1] = False, False
        Nh = int(left.sum())
        ml, mr = win[:, :, left].mean(-1), win[:, :, right].mean(-1)
        Z, alpha = (np.maximum(ml, mr) if variant == "go_cfar" else np.minimum(ml, mr)), _alpha_split(Nh, p_fa, variant == "go_cfar")
    else:
        raise ValueError(f"unknown variant '{variant}': use ca_cfar | os_cfar | go_cfar | so_cfar")
    return I > alpha * Z


def process(result: ReconstructionResult, domain: ImagingDomain, variant: str = "os_cfar", p_fa: float = 1e-3, guard_cells: int = 2, ref_cells: int = 5, os_rank_frac: float = 0.75) -> ReconstructionResult:
    """CFAR-detect on the last image's intensity; output is a 0/1 mask."""
    grid = tuple(int(s) for s in domain.grid_shape)
    I = np.asarray(result.intensity, dtype=np.float64).reshape(grid)
    m = apply_slicewise(I, grid, lambda img: cfar_mask(img, variant, p_fa, guard_cells, ref_cells, os_rank_frac))
    out = copy.copy(result)
    out.algorithm_id, out.algorithm_name = "cfar_2d_ca_os", f"{variant} mask of {result.algorithm_name}"
    out.complex_image, out.magnitude = None, None
    out.intensity = m.astype(np.float64)
    out.image_shape = grid
    out.config = {"variant": variant, "p_fa": p_fa, "guard_cells": guard_cells, "ref_cells": ref_cells, "os_rank_frac": os_rank_frac, "n_detections_px": int(m.sum())}
    out.processing_history = list(result.processing_history) + [f"cfar_2d_ca_os({variant})"]
    out.finalize_representations()
    return out
