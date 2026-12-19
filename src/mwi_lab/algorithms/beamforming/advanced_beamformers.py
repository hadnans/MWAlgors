"""Phase 3 Advanced Radar, Iterative, Fourier & Holographic Reconstruction.

Implements:
- #3 Iterative DAS (itDAS) and Iterative DMAS (itDMAS) (MLEM-style radar deconvolution)
- #12 Range Migration Algorithm (RMA, 2D/3D Stolt migration on uniform planar apertures)
- #13 Microwave Antenna Holography
- #15 Huygens' Principle (HP) Based Reconstruction
- Additions: CLEAN deconvolution, Time-Reversal Imaging
"""

from __future__ import annotations

from typing import Optional
import numpy as np
from scipy.special import hankel2

from mwi_lab import C0
from mwi_lab.algorithms.base import compute_bistatic_delays, interpolate_traces_at_delays
from mwi_lab.algorithms.beamforming.core_beamformers import _make_result
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain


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

    def forward_project(img_flat: np.ndarray) -> np.ndarray:
        """Splat pixel intensities into time-domain channels at round-trip delays."""
        sim = np.zeros((m, n_t), dtype=np.float64)
        for ch in range(m):
            v_ch = valid[:, ch]
            if np.any(v_ch):
                np.add.at(sim[ch], idx_bin[v_ch, ch], img_flat[v_ch])
        return sim

    def backproject(traces: np.ndarray) -> np.ndarray:
        """Backproject nonnegative traces using DAS or rectified DMAS."""
        samp = interpolate_traces_at_delays(traces, t, tau)
        if not use_dmas:
            return np.maximum(np.sum(samp, axis=1), 0.0)
        s_root = np.sqrt(np.maximum(samp, 0.0))
        b = 0.5 * ((np.sum(s_root, axis=1) ** 2) - np.sum(np.maximum(samp, 0.0), axis=1))
        return np.maximum(b, 0.0)

    U_img = np.ones(n_pix, dtype=np.float64)
    F_U = np.maximum(forward_project(U_img), 1e-12)
    B_U = np.maximum(backproject(np.ones_like(D)), 1e-12)

    img = np.maximum(backproject(D), 1e-12)
    history: list[float] = []
    for _ in range(max(1, n_iter)):
        F_I = np.maximum(forward_project(img), 1e-12)
        ratio_data = D * (F_U / F_I)
        correction = backproject(ratio_data) / B_U
        img = np.maximum(img * correction, 0.0)
        history.append(float(np.linalg.norm(D - F_I)))

    algo_id = "itdmas" if use_dmas else "itdas"
    algo_name = "Iterative DMAS (itDMAS)" if use_dmas else "Iterative DAS (itDAS)"
    res = _make_result(
        algo_id,
        algo_name,
        domain,
        ds,
        img ** 2,
        {"n_iter": n_iter, "use_dmas": use_dmas},
        warnings=warnings,
    )
    res.convergence_history = history
    return res


def run_rma(
    ds: MWIDataset,
    domain: ImagingDomain,
    oversample: int = 2,
) -> ReconstructionResult:
    """Algorithm #12: Range Migration Algorithm (RMA) with Stolt k -> kz interpolation.

    Requires a uniform 2D planar rectilinear aperture (nx * ny antennas at constant z_0)
    and uniformly spaced ascending frequencies.
    """
    if ds.S is None or ds.frequencies is None or ds.antenna_positions is None:
        raise ValueError("RMA requires S, frequencies, and uniform planar antenna_positions.")

    pos = ds.antenna_positions
    xs = np.unique(np.round(pos[:, 0], 6))
    ys = np.unique(np.round(pos[:, 1], 6))
    zs = np.unique(np.round(pos[:, 2], 6))
    if zs.size > 1 or xs.size * ys.size != pos.shape[0] or xs.size < 2 or ys.size < 2:
        raise ValueError("RMA requires a uniform 2D planar rectilinear antenna grid.")

    z0 = float(zs[0])
    nx_a, ny_a = xs.size, ys.size
    ch_S = ds.get_channel_S()
    assert ch_S is not None
    # Sort antennas explicitly into (ny_a, nx_a, Nf) grid order without silent transposition
    sort_idx = np.lexsort((np.round(pos[:, 0], 6), np.round(pos[:, 1], 6)))
    S_grid = ch_S[sort_idx, :].reshape(ny_a, nx_a, ds.n_freq)

    dx_a = float(xs[1] - xs[0])
    dy_a = float(ys[1] - ys[0])
    pad_x = max(nx_a * oversample, domain.nx)
    pad_y = max(ny_a * oversample, domain.ny)

    # 1. Centered 2D FFT over planar aperture -> S(ky, kx, f)
    # Center-pad S_grid cleanly so origin (0,0) stays at the center of the padded array
    S_pad = np.zeros((pad_y, pad_x, ds.n_freq), dtype=np.complex128)
    y_off = (pad_y - ny_a) // 2
    x_off = (pad_x - nx_a) // 2
    S_pad[y_off : y_off + ny_a, x_off : x_off + nx_a, :] = S_grid

    S_kxy = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(S_pad, axes=(0, 1)), axes=(0, 1)), axes=(0, 1))
    kx = 2.0 * np.pi * np.fft.fftshift(np.fft.fftfreq(pad_x, d=dx_a))
    ky = 2.0 * np.pi * np.fft.fftshift(np.fft.fftfreq(pad_y, d=dy_a))
    KY, KX = np.meshgrid(ky, kx, indexing="ij")
    k = 2.0 * np.pi * ds.frequencies / float(ds.propagation_velocity)  # [Nf]

    # 2. Stolt resampling: kz = sqrt(4*k^2 - kx^2 - ky^2)
    kz_min = float(np.sqrt(max(4.0 * k[0] ** 2 - np.max(KX ** 2 + KY ** 2), 0.0)))
    kz_max = float(2.0 * k[-1])
    n_kz = max(ds.n_freq, 64)
    kz_uniform = np.linspace(max(kz_min, 1e-3), kz_max, n_kz, dtype=np.float64)

    # Target plane z_tgt (use imaging z0 or mean z of domain)
    z_tgt = float(np.mean(domain.z))
    dz = abs(z_tgt - z0)

    S_stolt = np.zeros((pad_y, pad_x, n_kz), dtype=np.complex128)
    kr2 = KX ** 2 + KY ** 2
    for iy in range(pad_y):
        for ix in range(pad_x):
            k_req = 0.5 * np.sqrt(kz_uniform ** 2 + kr2[iy, ix])
            valid = (k_req >= k[0]) & (k_req <= k[-1])
            if not np.any(valid):
                continue
            spec = S_kxy[iy, ix, :]
            interp_re = np.interp(k_req[valid], k, spec.real)
            interp_im = np.interp(k_req[valid], k, spec.imag)
            # Phase shift to target slice plane z_tgt
            S_stolt[iy, ix, valid] = (interp_re + 1j * interp_im) * np.exp(+1j * kz_uniform[valid] * dz)

    # 3. Centered Inverse FFT in (kx, ky) and coherent sum over kz at z_tgt
    img_pad = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(S_stolt, axes=(0, 1)), axes=(0, 1)), axes=(0, 1))
    img_centered = np.sum(img_pad, axis=-1)

    # Centered spatial coordinates matching the padded grid
    cx = 0.5 * (xs[0] + xs[-1])
    cy = 0.5 * (ys[0] + ys[-1])
    ax_x = (np.arange(pad_x) - (y_off * 0 + x_off + (nx_a - 1) / 2.0)) * dx_a + cx
    ax_y = (np.arange(pad_y) - (y_off + (ny_a - 1) / 2.0)) * dy_a + cy

    from scipy.interpolate import RegularGridInterpolator
    interp_r = RegularGridInterpolator((ax_y, ax_x), img_centered.real, bounds_error=False, fill_value=0.0)
    interp_i = RegularGridInterpolator((ax_y, ax_x), img_centered.imag, bounds_error=False, fill_value=0.0)
    pts_2d = domain.points[:, [1, 0]]
    complex_img = (interp_r(pts_2d) + 1j * interp_i(pts_2d)).reshape(domain.grid_shape)

    return _make_result(
        "rma",
        "Range Migration Algorithm (RMA)",
        domain,
        ds,
        np.abs(complex_img) ** 2,
        {"oversample": oversample, "z_slice_m": z_tgt},
        complex_image=complex_img,
    )


def run_holography(
    ds: MWIDataset,
    domain: ImagingDomain,
    freq_index: int = -1,
) -> ReconstructionResult:
    """Algorithm #13: Microwave Antenna Holography (2D IFFT of far-field pattern F(u,v)).

    Reconstructs aperture amplitude |A(x,y)| and surface pathlength error delta = (lambda/4pi)*arg(A).
    """
    if ds.S is None or ds.frequencies is None or ds.antenna_positions is None:
        raise ValueError("Holography requires complex S, frequencies, and angular/planar grid coordinates.")
    ch_S = ds.get_channel_S()
    assert ch_S is not None
    fi = freq_index if freq_index >= 0 else ds.n_freq // 2
    freq = float(ds.frequencies[fi])
    lam = float(ds.propagation_velocity) / freq

    # Interpret 2D coordinates on a rectilinear grid (u, v) or (x, y)
    pos = ds.antenna_positions
    ux = np.unique(np.round(pos[:, 0], 6))
    uy = np.unique(np.round(pos[:, 1], 6))
    if ux.size * uy.size == pos.shape[0] and ux.size >= 2 and uy.size >= 2:
        sort_idx = np.lexsort((np.round(pos[:, 0], 6), np.round(pos[:, 1], 6)))
        F_uv = ch_S[sort_idx, fi].reshape(uy.size, ux.size)
        A_xy = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(F_uv)))
        from scipy.ndimage import zoom
        zoom_y = domain.ny / A_xy.shape[0]
        zoom_x = domain.nx / A_xy.shape[1]
        A_res = zoom(A_xy.real, (zoom_y, zoom_x), order=1) + 1j * zoom(A_xy.imag, (zoom_y, zoom_x), order=1)
    else:
        # Direct 2D Fourier transform on arbitrary (u, v) samples
        u = pos[:, 0]
        v_coord = pos[:, 1]
        pts = domain.points[:, :2]
        basis = np.exp(+1j * 2.0 * np.pi * (pts[:, 0:1] * u[None, :] + pts[:, 1:2] * v_coord[None, :]) / lam)
        A_res = (basis @ ch_S[:, fi]).reshape(domain.grid_shape)

    surface_error_m = (lam / (4.0 * np.pi)) * np.angle(A_res)
    res = _make_result(
        "holography",
        "Microwave Antenna Holography",
        domain,
        ds,
        np.abs(A_res) ** 2,
        {"freq_hz": freq, "wavelength_m": lam},
        complex_image=A_res,
    )
    res.metadata["surface_error_m"] = surface_error_m
    return res


def run_huygens_principle(
    ds: MWIDataset,
    domain: ImagingDomain,
    freq_stride: int = 1,
) -> ReconstructionResult:
    """Algorithm #15: Huygens' Principle (HP) Based Reconstruction.

    Superposes secondary fields re-radiated backwards with conjugate 2D Green's function:
        E_HP(r) = sum_{m, f} S_m(f) * conj( (-j/4) * H0^(2)(k_b * |r - r_m|) )
    """
    if ds.S is None or ds.frequencies is None or ds.antenna_positions is None:
        raise ValueError("Huygens' Principle reconstruction requires S, frequencies, and antenna_positions.")
    ch_S = ds.get_channel_S()
    assert ch_S is not None
    tx_pos, rx_pos = ds.get_tx_rx_positions()
    pts = domain.points[:, :2]
    d_tx = np.maximum(np.linalg.norm(pts[:, None, :] - tx_pos[None, :, :2], axis=-1), 1e-5)  # [P, M]
    d_rx = np.maximum(np.linalg.norm(pts[:, None, :] - rx_pos[None, :, :2], axis=-1), 1e-5)  # [P, M]
    is_mono = ds.measurement_mode == "monostatic" or np.allclose(tx_pos, rx_pos)

    img_c = np.zeros(pts.shape[0], dtype=np.complex128)
    f_idx = np.arange(0, ds.n_freq, max(1, freq_stride))
    for fi in f_idx:
        k_b = 2.0 * np.pi * float(ds.frequencies[fi]) / float(ds.propagation_velocity)
        if is_mono:
            # Monostatic reflection carries round-trip phase 2 * k_b * R_m
            G_conj = np.conj((-1j / 4.0) * hankel2(0, 2.0 * k_b * d_rx))
        else:
            # Bistatic/multistatic field equivalence backpropagates Tx-Rx Green's product
            G_conj = np.conj(((-1j / 4.0) * hankel2(0, k_b * d_tx)) * ((-1j / 4.0) * hankel2(0, k_b * d_rx)))
        img_c += G_conj @ ch_S[:, fi]

    return _make_result(
        "huygens",
        "Huygens' Principle Reconstruction",
        domain,
        ds,
        np.abs(img_c) ** 2,
        {"freq_stride": freq_stride},
        complex_image=img_c,
    )


def run_clean(
    ds: MWIDataset,
    domain: ImagingDomain,
    max_components: int = 10,
    loop_gain: float = 0.3,
    stop_ratio: float = 0.05,
) -> ReconstructionResult:
    """CLEAN iterative PSF deconvolution for sparse point targets."""
    if ds.S is None or ds.frequencies is None:
        raise ValueError("CLEAN requires frequency-domain S and frequencies.")
    ch_S = ds.get_channel_S()
    assert ch_S is not None
    tx_pos, rx_pos = ds.get_tx_rx_positions()
    k = 2.0 * np.pi * ds.frequencies / float(ds.propagation_velocity)
    pts = domain.points
    r_tot = (
        np.linalg.norm(pts[:, None, :] - tx_pos[None, :, :], axis=-1)
        + np.linalg.norm(pts[:, None, :] - rx_pos[None, :, :], axis=-1)
    )  # [P, M]

    def bp(s_mat: np.ndarray) -> np.ndarray:
        acc = np.zeros(pts.shape[0], dtype=np.complex128)
        for m_i in range(s_mat.shape[0]):
            acc += np.exp(1j * r_tot[:, m_i : m_i + 1] * k[None, :]) @ s_mat[m_i, :]
        return acc

    res_S = ch_S.copy()
    clean_map = np.zeros(pts.shape[0], dtype=np.float64)
    dirty_0 = bp(res_S)
    init_peak = float(np.max(np.abs(dirty_0))) + 1e-18

    for _ in range(max_components):
        dirty = bp(res_S)
        peak_idx = int(np.argmax(np.abs(dirty)))
        peak_val = dirty[peak_idx]
        if abs(peak_val) < stop_ratio * init_peak:
            break
        # Subtract predicted unit scatterer response at peak_idx
        atom = np.exp(-1j * r_tot[peak_idx, :, None] * k[None, :])
        atom_bp = bp(atom)[peak_idx]
        alpha = loop_gain * peak_val / (atom_bp + 1e-18)
        res_S -= alpha * atom
        clean_map[peak_idx] += abs(alpha)

    # Smooth delta peaks lightly with Gaussian PSF core for visualization
    from scipy.ndimage import gaussian_filter
    clean_2d = gaussian_filter(clean_map.reshape(domain.grid_shape), sigma=1.0)
    return _make_result(
        "clean",
        "CLEAN Deconvolution",
        domain,
        ds,
        clean_2d ** 2,
        {"max_components": max_components, "loop_gain": loop_gain},
    )
