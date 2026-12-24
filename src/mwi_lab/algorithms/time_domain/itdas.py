"""#3 Iterative DAS (itDAS).

Lane: Time traces s(t) | Role: Imaging (qualitative) | Output: Qualitative energy / focus map

Principle: I^(n+1) = (I^(n) / B[U]) * B[D * F[U] / F[I^(n)]]

MLEM iterative deconvolution using radar forward-projection and DAS backprojection.

Assumptions: Single scattering, constant velocity, early stopping (default 6 iterations).
Failure modes: Iterating beyond ~6-10 steps creates checkerboard noise; sharpens artifacts if v is wrong.

How to edit: change the math in the kernel / ``run()`` below; add or change a knob in ``PARAMS``
(the GUI form updates itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from scipy.ndimage import gaussian_filter1d

from mwi_lab.algorithms._core.delays import compute_bistatic_delays, interpolate_traces_at_delays
from mwi_lab.algorithms._core.results import make_result

KIND = "image"

#: Parameters this file fixes (they select this variant of the shared kernel).
FIXED = {'use_dmas': False}

SPEC = AlgorithmManifest(
    algorithm_id="itdas",
    name="Iterative DAS (itDAS)",
    original_number=3,
    category="Beamforming",
    implementation_status="implemented",
    requires_domain="time",
    input_lane="time_traces",
    role="reconstruction",
    output_kind="qualitative_map",
    regularizer="early_stopping",
    regularization_param="n_iter",
    psf_kind="effective",
    principle="I^(n+1) = (I^(n) / B[U]) * B[D * F[U] / F[I^(n)]]",
    requires_nonnegative_data=True,
    compute_cost="high",
    documentation={
        "physical_intuition": "MLEM iterative deconvolution using radar forward-projection and DAS backprojection.",
        "math_summary": "I^(n+1) = (I^(n) / B[U]) * B[D * F[U] / F[I^(n)]]",
        "symbols": "F: forward splat, B: DAS backprojector, D: nonnegative trace magnitudes",
        "assumptions": "Single scattering, constant velocity, early stopping (default 6 iterations).",
        "pros_cons": "Pros: boosts SMR/SCR substantially. Cons: over-iteration amplifies noise.",
        "complexity": "O(K * P * M)",
        "failure_modes": "Iterating beyond ~6-10 steps creates checkerboard noise; sharpens artifacts if v is wrong.",
    },
)

PARAMS = [
    ParamSpec("n_iter", "int", 6, min=1, max=500, step=1, help="Iterations. For MLEM/early-stopping methods this IS the regularizer (Qwen: ~6 optimal for itDAS)."),
]


def pulse_sigma_samples(env: np.ndarray) -> float:
    """Gaussian width of the echo pulse in samples, from the half-height width of the strongest echoes.

    The narrower channels are used, because overlapping echoes only ever widen a pulse.
    """
    widths = []
    for trace in env:
        i = int(np.argmax(trace))
        below = trace < 0.5 * trace[i]
        if trace[i] <= 0 or not below[:i].any() or not below[i:].any():
            continue
        widths.append(int(np.argmax(below[i:])) + int(np.argmax(below[: i + 1][::-1])) - 1)
    return max(float(np.percentile(widths, 25)), 1.0) / 2.3548 if widths else 0.0


def run_itdas(
    ds: MWIDataset,
    domain: ImagingDomain,
    n_iter: int = 6,
    use_dmas: bool = False,
) -> ReconstructionResult:
    """Algorithm #3: Iterative DAS (itDAS) and Iterative DMAS (itDMAS) via MLEM updates.

    Implements Reimer et al. [R1] with strict non-negative envelope data D = |s(t)|
    and positivity floor epsilon = 1e-12 to prevent division by zero in F[I^(n)].
    Optimal default n_iter = 6 per reference specification.
    """
    if ds.time_signals is None or ds.time is None:
        raise ValueError("itDAS/itDMAS require time_signals and time axis.")
    warnings: list[str] = []
    if np.iscomplexobj(ds.time_signals) or np.any(ds.time_signals < 0):
        warnings.append(
            "MLEM ratio requires nonnegative trace amplitudes; converted time_signals via |s(t)|."
        )
    D = np.maximum(np.abs(ds.time_signals), 0.0)  # [M, Nt]
    t = ds.time
    t0 = float(t[0])
    dt = float(t[1] - t[0]) if t.size > 1 else 1.0
    n_t = t.size
    m = D.shape[0]
    tau, _, _ = compute_bistatic_delays(ds, domain)  # [P, M]
    n_pix = tau.shape[0]
    valid = (tau >= t[0]) & (tau <= t[-1])
    idx_bin = np.clip(np.rint((tau - t0) / dt).astype(np.int64), 0, n_t - 1)  # [P, M]

    sigma = pulse_sigma_samples(D)

    def blur(traces: np.ndarray) -> np.ndarray:
        """Give a point echo the width of the measured pulse; MLEM needs it to match the data."""
        return gaussian_filter1d(traces, sigma, axis=1, mode="constant") if sigma > 0 else traces

    def forward_project(img_flat: np.ndarray) -> np.ndarray:
        """Splat pixel intensities into time-domain channels at round-trip delays."""
        sim = np.zeros((m, n_t), dtype=np.float64)
        for ch in range(m):
            v_ch = valid[:, ch]
            if np.any(v_ch):
                sim[ch] = np.bincount(idx_bin[v_ch, ch], weights=img_flat[v_ch], minlength=n_t)
        return blur(sim)

    def backproject(traces: np.ndarray) -> np.ndarray:
        """Backproject nonnegative traces using DAS or rectified DMAS."""
        samp = interpolate_traces_at_delays(blur(traces), t, tau)
        if not use_dmas:
            return np.maximum(np.sum(samp, axis=1), 0.0)
        s_root = np.sqrt(np.maximum(samp, 0.0))
        b = 0.5 * ((np.sum(s_root, axis=1) ** 2) - np.sum(np.maximum(samp, 0.0), axis=1))
        return np.maximum(b, 0.0)

    U_img = np.ones(n_pix, dtype=np.float64)
    F_U = np.maximum(forward_project(U_img), 1e-12)
    B_U = np.maximum(backproject(np.ones_like(D)), 1e-12)

    # Any positive start is valid for MLEM. The coherent image uses the phase that |s(t)| throws away,
    # which keeps the crossing points of two echoes' envelopes from starting out as false targets.
    aligned = interpolate_traces_at_delays(ds.time_signals, t, tau)
    img = np.abs(np.sum(aligned, axis=1)).astype(np.float64)
    if use_dmas:
        root = np.sqrt(np.abs(aligned)) * np.exp(1j * np.angle(aligned))
        img = 0.5 * np.abs(np.sum(root, axis=1) ** 2 - np.sum(root ** 2, axis=1))
    img = np.maximum(img, 1e-6 * float(np.max(img)) + 1e-30)
    history: list[float] = []
    for _ in range(max(1, n_iter)):
        F_I = np.maximum(forward_project(img), 1e-12)
        ratio_data = D * (F_U / F_I)
        correction = backproject(ratio_data) / B_U
        img = np.maximum(img * correction, 0.0)
        history.append(float(np.linalg.norm(D - F_I)))

    algo_id = "itdmas" if use_dmas else "itdas"
    algo_name = "Iterative DMAS (itDMAS)" if use_dmas else "Iterative DAS (itDAS)"
    res = make_result(
        algo_id,
        algo_name,
        domain,
        ds,
        img ** 2,
        {"n_iter": n_iter, "use_dmas": use_dmas, "pulse_sigma_samples": sigma},
        warnings=warnings,
    )
    res.convergence_history = history
    return res


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    return run_itdas(ds, domain, **{**params, **FIXED})
