"""Phase 1 Core Beamforming & Radar Reconstruction Algorithms.

Implements:
- #1 Delay-and-Sum (DAS) + Weighted DAS + Adaptive DAS
- #2 Delay-Multiply-And-Sum (DMAS) + Filtered-DMAS (F-DMAS)
- #36 Coherence Factor (CF-DAS), Generalized CF (GCF-DAS), and MICF-DMAS
- #5 Backprojection Algorithm (BPA, exact frequency-domain matched filter)
- #4 Minimum Variance (MVDR-Capon) & Robust Capon
"""

from __future__ import annotations

from typing import Any, Literal, Optional
import numpy as np
from scipy.ndimage import uniform_filter

from mwi_lab.algorithms.base import (
    compute_bistatic_delays,
    interpolate_traces_at_delays,
)
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain


def _make_result(
    algo_id: str,
    algo_name: str,
    domain: ImagingDomain,
    ds: MWIDataset,
    intensity: np.ndarray,
    config: dict[str, Any],
    complex_image: Optional[np.ndarray] = None,
    warnings: Optional[list[str]] = None,
) -> ReconstructionResult:
    res = ReconstructionResult(
        algorithm_id=algo_id,
        algorithm_name=algo_name,
        image_shape=domain.grid_shape,
        grid_x=domain.x,
        grid_y=domain.y,
        grid_z=domain.z if domain.nz > 1 else None,
        complex_image=complex_image.reshape(domain.grid_shape) if complex_image is not None else None,
        intensity=np.maximum(intensity.reshape(domain.grid_shape).real, 0.0),
        config=config,
        processing_history=list(ds.processing_history) + [f"run({algo_id})"],
        warnings=warnings or [],
    )
    res.finalize_representations()
    return res


def run_das(
    ds: MWIDataset,
    domain: ImagingDomain,
    weighting: Literal["uniform", "radial_spreading", "hann_apodized"] = "uniform",
    attenuation_alpha: float = 0.0,
) -> ReconstructionResult:
    """Algorithm #1: Delay-and-Sum (DAS) & Weighted DAS Beamforming."""
    if ds.time_signals is None or ds.time is None:
        raise ValueError("DAS requires time_signals and time axis.")
    tau, r_tx, r_rx = compute_bistatic_delays(ds, domain)
    samp = interpolate_traces_at_delays(ds.time_signals, ds.time, tau)

    if weighting == "uniform":
        w = np.ones_like(r_tx, dtype=np.float64)
    elif weighting == "radial_spreading":
        w = np.sqrt(np.maximum(r_tx * r_rx, 1e-8))
    elif weighting == "hann_apodized":
        m = r_tx.shape[1]
        w = np.hanning(m)[None, :] * np.ones((r_tx.shape[0], 1))
    else:
        raise ValueError(f"Unknown weighting: {weighting}")

    if attenuation_alpha > 0.0:
        w = w * np.exp(attenuation_alpha * (r_tx + r_rx))

    coherent_sum = np.sum(w * samp, axis=1)
    intensity = np.abs(coherent_sum) ** 2
    algo_id = "das" if weighting == "uniform" and attenuation_alpha == 0.0 else "weighted_das"
    algo_name = "Delay-and-Sum (DAS)" if algo_id == "das" else "Weighted DAS"
    return _make_result(
        algo_id,
        algo_name,
        domain,
        ds,
        intensity,
        {"weighting": weighting, "attenuation_alpha": attenuation_alpha},
        complex_image=coherent_sum if np.iscomplexobj(coherent_sum) else None,
    )


def run_dmas(
    ds: MWIDataset,
    domain: ImagingDomain,
    filtered: bool = False,
    bandpass_low_frac: float = 0.2,
) -> ReconstructionResult:
    """Algorithm #2: Delay-Multiply-And-Sum (DMAS) and Filtered-DMAS (F-DMAS).

    Uses RF/complex traces when available. Warns explicitly if envelope-only input
    is supplied, because non-negative envelopes collapse the pairwise coherence advantage.
    """
    if ds.time_signals is None or ds.time is None:
        raise ValueError("DMAS requires time_signals and time axis.")
    warnings: list[str] = []
    if ds.time_signal_kind == "envelope":
        warnings.append(
            "Input time_signals are envelope-only; DMAS loses signed/complex phase corroboration."
        )

    tau, _, _ = compute_bistatic_delays(ds, domain)
    samp = interpolate_traces_at_delays(ds.time_signals, ds.time, tau)  # [P, M]
    n_pix, m = samp.shape
    if m < 2:
        raise ValueError("DMAS requires at least 2 measurement channels.")

    # Vectorized algebraic identity for signed-sqrt pairwise sum without O(M^2) memory blowup:
    # For real traces, signed_sqrt(s) = sign(s) * sqrt(|s|).
    # Then sum_{i<j} sign(s_i s_j) sqrt(|s_i s_j|) = 0.5 * ((sum_i signed_sqrt(s_i))^2 - sum_i |s_i|)
    # Note: for complex analytic traces, real part carries the RF oscillation cos(wc*t),
    # or complex phasor product sqrt(|s_i|) * exp(j*angle(s_i)) preserves phase coherence!
    if np.iscomplexobj(samp):
        # Use RF real component for classic signed-sqrt DMAS when carrier is present,
        # which directly produces the DC + 2*f0 components described in the reference.
        s_rf = samp.real
    else:
        s_rf = samp

    s_root = np.sign(s_rf) * np.sqrt(np.abs(s_rf))
    b = 0.5 * ((np.sum(s_root, axis=1) ** 2) - np.sum(np.abs(s_rf), axis=1))

    if filtered:
        # F-DMAS: suppress the DC/low-frequency spatial pedestal across the 2D/3D grid
        b_grid = b.reshape(domain.grid_shape)
        if b_grid.ndim == 2:
            # Remove broad low-frequency spatial DC pedestal via 2D FFT high-pass mask
            F_b = np.fft.fftshift(np.fft.fft2(b_grid))
            ky = np.fft.fftshift(np.fft.fftfreq(b_grid.shape[0]))
            kx = np.fft.fftshift(np.fft.fftfreq(b_grid.shape[1]))
            KY, KX = np.meshgrid(ky, kx, indexing="ij")
            r_k = np.sqrt(KX ** 2 + KY ** 2)
            r_cut = bandpass_low_frac * 0.5
            hp = 1.0 - np.exp(-0.5 * (r_k / max(r_cut, 1e-4)) ** 2)
            b_filt = np.fft.ifft2(np.fft.ifftshift(F_b * hp)).real
            b = b_filt.ravel()
        else:
            b = b - np.mean(b)

    intensity = np.abs(b) ** 2
    algo_id = "f_dmas" if filtered else "dmas"
    algo_name = "Filtered DMAS (F-DMAS)" if filtered else "Delay-Multiply-and-Sum (DMAS)"
    return _make_result(
        algo_id,
        algo_name,
        domain,
        ds,
        intensity,
        {"filtered": filtered, "bandpass_low_frac": bandpass_low_frac},
        warnings=warnings,
    )


def run_cf_das(
    ds: MWIDataset,
    domain: ImagingDomain,
    generalized_radius: int = 0,
) -> ReconstructionResult:
    """Algorithm #36a: Coherence Factor DAS (CF-DAS) and Generalized CF (GCF-DAS)."""
    if ds.time_signals is None or ds.time is None:
        raise ValueError("CF-DAS requires time_signals and time axis.")
    tau, _, _ = compute_bistatic_delays(ds, domain)
    samp = interpolate_traces_at_delays(ds.time_signals, ds.time, tau)  # [P, M]
    m = samp.shape[1]

    num = np.abs(np.sum(samp, axis=1)) ** 2
    den = m * np.sum(np.abs(samp) ** 2, axis=1) + 1e-18
    cf = np.clip(num / den, 0.0, 1.0)
    i_das = num

    if generalized_radius > 0 and len(domain.grid_shape) == 2:
        size = 2 * generalized_radius + 1
        cf_2d = cf.reshape(domain.grid_shape)
        cf = uniform_filter(cf_2d, size=size, mode="nearest").ravel()
        algo_id = "gcf_das"
        algo_name = "Generalized Coherence Factor DAS (GCF-DAS)"
    else:
        algo_id = "cf_das"
        algo_name = "Coherence Factor DAS (CF-DAS)"

    intensity = cf * i_das
    return _make_result(
        algo_id,
        algo_name,
        domain,
        ds,
        intensity,
        {"generalized_radius": generalized_radius},
    )


def _otsu_window_mask(energy_trace: np.ndarray) -> np.ndarray:
    """1D Otsu threshold on trace energy to extract active echo ROI window."""
    if energy_trace.size < 4 or np.max(energy_trace) <= 0:
        return np.ones_like(energy_trace, dtype=bool)
    hist, bin_edges = np.histogram(energy_trace, bins=64)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    w1 = np.cumsum(hist).astype(np.float64)
    w2 = np.cumsum(hist[::-1])[::-1].astype(np.float64)
    m1 = np.cumsum(hist * centers) / np.maximum(w1, 1e-12)
    m2 = (np.cumsum((hist * centers)[::-1]) / np.maximum(w2[::-1], 1e-12))[::-1]
    var_between = w1[:-1] * w2[1:] * (m1[:-1] - m2[1:]) ** 2
    thresh = centers[int(np.argmax(var_between))]
    mask = energy_trace >= thresh
    return mask if np.any(mask) else np.ones_like(energy_trace, dtype=bool)


def run_micf_dmas(
    ds: MWIDataset,
    domain: ImagingDomain,
    window_half_samples: int = 3,
    max_pairs: int = 60,
) -> ReconstructionResult:
    """Algorithm #36b: Multiplicative Improved Coherence Factor DMAS (MICF-DMAS).

    Per docs/REFERENCE_AUDIT.md, uses normalized ICF in [0, 1] with factor 2 in
    the denominator: ICF = sum((win*(s_p+s_q))^2) / (2 * sum(s_p^2 + s_q^2) + eps),
    computed in log-space over up to `max_pairs` channel pairs for numerical stability.
    """
    if ds.time_signals is None or ds.time is None:
        raise ValueError("MICF-DMAS requires time_signals and time axis.")
    sig = ds.time_signals.real if np.iscomplexobj(ds.time_signals) else ds.time_signals
    tau, _, _ = compute_bistatic_delays(ds, domain)
    n_pix, m = tau.shape
    if m < 2:
        raise ValueError("MICF-DMAS requires at least 2 channels.")

    # Compute base DMAS value
    samp = interpolate_traces_at_delays(sig, ds.time, tau)
    s_root = np.sign(samp) * np.sqrt(np.abs(samp))
    b_dmas = 0.5 * ((np.sum(s_root, axis=1) ** 2) - np.sum(np.abs(samp), axis=1))

    # Extract short local time window around each pixel's delay [P, M, 2W+1]
    offsets = np.arange(-window_half_samples, window_half_samples + 1, dtype=np.int64)
    t0 = float(ds.time[0])
    dt = float(ds.time[1] - ds.time[0]) if ds.time.size > 1 else 1.0
    center_idx = np.rint((tau - t0) / dt).astype(np.int64)  # [P, M]
    idx_win = np.clip(center_idx[:, :, None] + offsets[None, None, :], 0, ds.time.size - 1)
    ch_idx = np.arange(m, dtype=np.int64)[None, :, None]
    seg = sig[ch_idx, idx_win]  # [P, M, Nw]

    # Otsu echo-support mask across channel traces
    otsu_masks = np.array([_otsu_window_mask(sig[c] ** 2) for c in range(m)])  # [M, Nt]
    seg_masks = otsu_masks[ch_idx, idx_win]  # [P, M, Nw]

    # Select pair subset cleanly (all pairs if m*(m-1)/2 <= max_pairs, else evenly strided)
    all_i, all_j = np.triu_indices(m, k=1)
    n_pairs = all_i.size
    if n_pairs > max_pairs:
        sel = np.linspace(0, n_pairs - 1, max_pairs, dtype=np.int64)
        all_i, all_j = all_i[sel], all_j[sel]

    # Evaluate pairwise ICF in [0, 1] and accumulate geometric mean / scaled log-product
    # Using mean log(ICF) * min(n_used, 12) prevents floating-point underflow to 0 on large arrays
    log_icf_sum = np.zeros(n_pix, dtype=np.float64)
    for p_i, p_j in zip(all_i, all_j):
        s_i = seg[:, p_i, :]
        s_j = seg[:, p_j, :]
        w_pair = (seg_masks[:, p_i, :] | seg_masks[:, p_j, :]).astype(np.float64)
        if np.all(w_pair == 0):
            w_pair = np.ones_like(s_i)
        num = np.sum((w_pair * (s_i + s_j)) ** 2, axis=1)
        den = 2.0 * np.sum(s_i ** 2 + s_j ** 2, axis=1) + 1e-18
        icf = np.clip(num / den, 1e-6, 1.0)
        log_icf_sum += np.log(icf)

    # Scale exponent cap keeps multiplicative sharpness without underflowing 64-bit floats
    eff_pairs = min(len(all_i), 10)
    micf = np.exp((log_icf_sum / max(1, len(all_i))) * eff_pairs)
    intensity = micf * (np.abs(b_dmas) ** 2)
    return _make_result(
        "micf_dmas",
        "MICF-DMAS (Coherence Factor DMAS)",
        domain,
        ds,
        intensity,
        {"window_half_samples": window_half_samples, "pairs_evaluated": int(len(all_i))},
    )


def run_bpa(
    ds: MWIDataset,
    domain: ImagingDomain,
    chunk_size: int = 2048,
) -> ReconstructionResult:
    """Algorithm #5: Exact Frequency-Domain Backprojection Algorithm (BPA).

    I_BPA(r) = | sum_{m,n} S(f_n, r_m) * exp(+j * k_n * (R_tx + R_rx)) |^2
    Works on arbitrary 1D/2D/3D apertures and non-uniform frequency grids.
    """
    if ds.S is None or ds.frequencies is None:
        raise ValueError("BPA requires complex frequency-domain S and frequencies.")
    ch_S = ds.get_channel_S()  # [M, Nf]
    assert ch_S is not None
    tx_pos, rx_pos = ds.get_tx_rx_positions()  # [M, 3]
    k = 2.0 * np.pi * ds.frequencies / float(ds.propagation_velocity)  # [Nf]
    pts = domain.points  # [P, 3]
    n_pix = pts.shape[0]
    img_complex = np.zeros(n_pix, dtype=np.complex128)

    for start in range(0, n_pix, chunk_size):
        end = min(start + chunk_size, n_pix)
        p_c = pts[start:end]  # [Pc, 3]
        r_tot = (
            np.linalg.norm(p_c[:, None, :] - tx_pos[None, :, :], axis=-1)
            + np.linalg.norm(p_c[:, None, :] - rx_pos[None, :, :], axis=-1)
        )  # [Pc, M]
        # Sum over channels and frequencies: sum_n sum_m S[m, n] * exp(+j * k[n] * r_tot[p, m])
        # Compute per-channel sum efficiently: for each freq n or vectorized [Pc, M, Nf] in small chunks
        pc = end - start
        acc = np.zeros(pc, dtype=np.complex128)
        for m_idx in range(ch_S.shape[0]):
            # phase: [Pc, Nf]
            phase = np.exp(1j * r_tot[:, m_idx : m_idx + 1] * k[None, :])
            acc += phase @ ch_S[m_idx, :]
        img_complex[start:end] = acc

    intensity = np.abs(img_complex) ** 2
    return _make_result(
        "bpa",
        "Backprojection Algorithm (BPA)",
        domain,
        ds,
        intensity,
        {"chunk_size": chunk_size},
        complex_image=img_complex,
    )


def run_mvdr(
    ds: MWIDataset,
    domain: ImagingDomain,
    diagonal_loading: float = 0.05,
    window_half_samples: int = 4,
    forward_backward: bool = True,
    robust_uncertainty_eps: float = 0.0,
) -> ReconstructionResult:
    """Algorithm #4: Minimum Variance Distortionless Response (MVDR / Capon & Robust Capon).

    Uses local delayed time snapshots across channels to build the sample covariance
    R = (1/K) X X^H + delta * I (+ optional forward-backward averaging), then solves
    R w = a via regularized linear solve (never raw matrix inversion).
    """
    if ds.time_signals is None or ds.time is None:
        raise ValueError("MVDR requires time_signals and time axis.")
    if not ds.has_phase:
        raise ValueError("MVDR requires phase-preserving RF or complex analytic signals (not envelope).")

    sig = ds.time_signals
    tau, _, _ = compute_bistatic_delays(ds, domain)
    n_pix, m = tau.shape
    if m < 2:
        raise ValueError("MVDR requires at least 2 channels.")

    t0 = float(ds.time[0])
    dt = float(ds.time[1] - ds.time[0]) if ds.time.size > 1 else 1.0
    offsets = np.arange(-window_half_samples, window_half_samples + 1, dtype=np.int64)
    center_idx = np.rint((tau - t0) / dt).astype(np.int64)
    valid = (tau >= ds.time[0]) & (tau <= ds.time[-1])
    idx_win = np.clip(center_idx[:, :, None] + offsets[None, None, :], 0, ds.time.size - 1)
    ch_idx = np.arange(m, dtype=np.int64)[None, :, None]
    X_all = sig[ch_idx, idx_win]  # [P, M, K]
    X_all[~valid, :] = 0.0

    a = np.ones((m, 1), dtype=np.complex128)
    eye_m = np.eye(m, dtype=np.complex128)
    intensity = np.zeros(n_pix, dtype=np.float64)
    n_snap = offsets.size

    for p in range(n_pix):
        X = X_all[p].astype(np.complex128, copy=False)  # [M, K]
        R = (X @ X.conj().T) / max(1, n_snap)
        if forward_backward:
            J = np.fliplr(eye_m)
            R = 0.5 * (R + J @ R.conj() @ J)
        tr = float(np.trace(R).real)
        if tr <= 1e-24:
            intensity[p] = 0.0
            continue
        delta = diagonal_loading * (tr / m) + robust_uncertainty_eps * (tr / m)
        R_reg = R + delta * eye_m
        # Solve R_reg * z = a
        z = np.linalg.solve(R_reg, a)
        denom = float(np.real((a.conj().T @ z)[0, 0]))
        intensity[p] = 1.0 / max(denom, 1e-18)

    algo_id = "robust_capon" if robust_uncertainty_eps > 0.0 else "mvdr"
    algo_name = "Robust Capon" if robust_uncertainty_eps > 0.0 else "MVDR / Capon Beamforming"
    return _make_result(
        algo_id,
        algo_name,
        domain,
        ds,
        intensity,
        {
            "diagonal_loading": diagonal_loading,
            "window_half_samples": window_half_samples,
            "forward_backward": forward_backward,
            "robust_uncertainty_eps": robust_uncertainty_eps,
        },
    )
