"""#36 MICF-DMAS (Multiplicative Improved Coherence Factor DMAS).

Lane: Time traces s(t) | Role: Imaging (qualitative) | Output: Qualitative energy / focus map

Principle: ICF_ij = sum((win*(s_i+s_j))^2)/(2*sum(s_i^2+s_j^2)), I = prod(ICF) * I_DMAS

Multiplies pairwise Otsu-windowed improved coherence factors across channel pairs to weight
DMAS.

Assumptions: Coherent RF signals with accurate delay model.
Failure modes: Underflow on many pairs (guarded via scaled log-sum) or velocity mismatch.

How to edit: change the math in the kernel / ``run()`` below; add or change a knob in ``PARAMS``
(the GUI form updates itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.algorithms._core.delays import compute_bistatic_delays, interpolate_traces_at_delays
from mwi_lab.algorithms._core.results import make_result, otsu_window_mask

KIND = "image"

SPEC = AlgorithmManifest(
    algorithm_id="micf_dmas",
    name="MICF-DMAS (Multiplicative Improved Coherence Factor DMAS)",
    original_number=36,
    category="Beamforming",
    implementation_status="implemented",
    requires_domain="time",
    input_lane="time_traces",
    role="reconstruction",
    output_kind="qualitative_map",
    regularizer="none",
    regularization_param=None,
    psf_kind="effective",
    principle="ICF_ij = sum((win*(s_i+s_j))^2)/(2*sum(s_i^2+s_j^2)), I = prod(ICF) * I_DMAS",
    requires_complex_phase=True,
    min_channels=2,
    compute_cost="medium",
    documentation={
        "physical_intuition": "Multiplies pairwise Otsu-windowed improved coherence factors across channel pairs to weight DMAS.",
        "math_summary": "ICF_ij = sum((win*(s_i+s_j))^2)/(2*sum(s_i^2+s_j^2)), I = prod(ICF) * I_DMAS",
        "symbols": "win: Otsu echo window; normalized denominator 2*(s_i^2+s_j^2) logged in REFERENCE_AUDIT.md",
        "assumptions": "Coherent RF signals with accurate delay model.",
        "pros_cons": "Pros: very high SCR/CR on point targets. Cons: aggressive suppression if v is slightly off.",
        "complexity": "O(P * N_pairs * Nw)",
        "failure_modes": "Underflow on many pairs (guarded via scaled log-sum) or velocity mismatch.",
    },
)

PARAMS = [
    ParamSpec("window_half_samples", "int", 3, min=1, max=64, step=1, unit="samples", help="Half-length of the local time window used around each delay."),
    ParamSpec("max_pairs", "int", 5000, min=1, max=5000, step=10, help="Maximum channel pairs evaluated (cost vs accuracy)."),
]


def run_micf_dmas(
    ds: MWIDataset,
    domain: ImagingDomain,
    window_half_samples: int = 3,
    max_pairs: int = 5000,
) -> ReconstructionResult:
    """Algorithm #36b: Multiplicative Improved Coherence Factor DMAS (MICF-DMAS).

    Per docs/REFERENCE_AUDIT.md, uses normalized ICF in [0, 1] with factor 2 in
    the denominator: ICF = sum((win*(s_p+s_q))^2) / (2 * sum(s_p^2 + s_q^2) + eps),
    computed in log-space over up to `max_pairs` channel pairs for numerical stability.
    """
    if ds.time_signals is None or ds.time is None:
        raise ValueError("MICF-DMAS requires time_signals and time axis.")
    sig = ds.time_signals  # with its phase: the real part alone changes with the signal phase
    tau, _, _ = compute_bistatic_delays(ds, domain)
    n_pix, m = tau.shape
    if m < 2:
        raise ValueError("MICF-DMAS requires at least 2 channels.")

    # Compute base DMAS value
    samp = interpolate_traces_at_delays(sig, ds.time, tau)
    size = np.abs(samp)
    s_root = samp / np.sqrt(np.where(size > 0.0, size, 1.0))  # root of the size, sign or phase stays
    b_dmas = 0.5 * ((np.sum(s_root, axis=1) ** 2) - np.sum(s_root**2, axis=1))

    # Extract short local time window around each pixel's delay [P, M, 2W+1]
    offsets = np.arange(-window_half_samples, window_half_samples + 1, dtype=np.int64)
    t0 = float(ds.time[0])
    dt = float(ds.time[1] - ds.time[0]) if ds.time.size > 1 else 1.0
    center_idx = np.rint((tau - t0) / dt).astype(np.int64)  # [P, M]
    idx_win = np.clip(center_idx[:, :, None] + offsets[None, None, :], 0, ds.time.size - 1)
    ch_idx = np.arange(m, dtype=np.int64)[None, :, None]
    seg = sig[ch_idx, idx_win]  # [P, M, Nw]

    # Otsu echo-support mask across channel traces
    otsu_masks = np.array([otsu_window_mask(np.abs(sig[c]) ** 2) for c in range(m)])  # [M, Nt]
    seg_masks = otsu_masks[ch_idx, idx_win]  # [P, M, Nw]

    # Select pair subset cleanly (all pairs if m*(m-1)/2 <= max_pairs, else evenly strided)
    all_i, all_j = np.triu_indices(m, k=1)
    n_pairs = all_i.size
    if n_pairs > max_pairs:
        sel = np.linspace(0, n_pairs - 1, max_pairs, dtype=np.int64)
        # counted by antenna place, so the order of the files does not matter
        place = np.round(np.hstack(ds.get_tx_rx_positions()), 6)
        order = np.lexsort(place.T)
        all_i, all_j = order[all_i[sel]], order[all_j[sel]]

    # Evaluate pairwise ICF in [0, 1] and accumulate geometric mean / scaled log-product
    # Using mean log(ICF) * min(n_used, 12) prevents floating-point underflow to 0 on large arrays
    log_icf_sum = np.zeros(n_pix, dtype=np.float64)
    for p_i, p_j in zip(all_i, all_j):
        s_i = seg[:, p_i, :]
        s_j = seg[:, p_j, :]
        w_pair = (seg_masks[:, p_i, :] | seg_masks[:, p_j, :]).astype(np.float64)
        if np.all(w_pair == 0):
            w_pair = np.ones(s_i.shape)
        num = np.sum(w_pair * np.abs(s_i + s_j) ** 2, axis=1)
        den = 2.0 * np.sum(np.abs(s_i) ** 2 + np.abs(s_j) ** 2, axis=1) + 1e-18
        icf = np.clip(num / den, 1e-6, 1.0)
        log_icf_sum += np.log(icf)

    # Scale exponent cap keeps multiplicative sharpness without underflowing 64-bit floats
    eff_pairs = min(len(all_i), 10)
    micf = np.exp((log_icf_sum / max(1, len(all_i))) * eff_pairs)
    intensity = micf * (np.abs(b_dmas) ** 2)
    return make_result(
        "micf_dmas",
        "MICF-DMAS (Coherence Factor DMAS)",
        domain,
        ds,
        intensity,
        {"window_half_samples": window_half_samples, "pairs_evaluated": int(len(all_i))},
    )


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    return run_micf_dmas(ds, domain, **params)
