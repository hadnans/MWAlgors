"""#12 Range Migration Algorithm (RMA).

Lane: Complex spectrum S(f) | Role: Imaging (qualitative) | Output: Qualitative energy / focus map

Principle: kz = sqrt(4*k^2 - kx^2 - ky^2)

2D FFT over planar aperture + Stolt k -> kz resampling + IFFT focusing.

Assumptions: Uniform 2D rectilinear planar aperture and uniform ascending frequencies.
Failure modes: Non-planar apertures or Stolt interpolation aliasing on coarse grids.

How to edit: change the math in the kernel / ``run()`` below; add or change a knob in ``PARAMS``
(the GUI form updates itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.algorithms._core.results import make_result

KIND = "image"

SPEC = AlgorithmManifest(
    algorithm_id="rma",
    name="Range Migration Algorithm (RMA)",
    original_number=12,
    category="Tomographic Reconstruction",
    implementation_status="implemented",
    requires_domain="frequency",
    input_lane="freq_complex",
    role="reconstruction",
    output_kind="qualitative_map",
    regularizer="none",
    regularization_param=None,
    psf_kind="linear",
    principle="kz = sqrt(4*k^2 - kx^2 - ky^2)",
    requires_complex_phase=True,
    requires_uniform_planar_grid=True,
    requires_uniform_frequency_grid=True,
    compute_cost="medium",
    documentation={
        "physical_intuition": "2D FFT over planar aperture + Stolt k -> kz resampling + IFFT focusing.",
        "math_summary": "kz = sqrt(4*k^2 - kx^2 - ky^2)",
        "symbols": "kx, ky: spatial wavenumbers; kz: depth wavenumber",
        "assumptions": "Uniform 2D rectilinear planar aperture and uniform ascending frequencies.",
        "pros_cons": "Pros: O(N^3 log N) fast focusing on planar arrays. Cons: invalid on circular/non-uniform scans.",
        "complexity": "O(N^3 log N)",
        "failure_modes": "Non-planar apertures or Stolt interpolation aliasing on coarse grids.",
    },
)

PARAMS = [
    ParamSpec("oversample", "int", 2, min=1, max=8, step=1, help="Spatial FFT oversampling factor."),
]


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
    # One reflection per antenna, stored in any order: sort the channels by the place of their antenna
    # into (ny_a, nx_a, Nf).
    pairs = np.arange(ch_S.shape[0])[:, None].repeat(2, axis=1) if ds.tx_rx_pairs is None else np.asarray(ds.tx_rx_pairs)
    own = np.flatnonzero(pairs[:, 0] == pairs[:, 1])
    if not np.array_equal(np.sort(pairs[own, 0]), np.arange(pos.shape[0])):
        raise ValueError("RMA needs the reflection (Sii) of every antenna of the grid.")
    place = np.round(pos[pairs[own, 0]], 6)
    S_grid = ch_S[own[np.lexsort((place[:, 0], place[:, 1]))], :].reshape(ny_a, nx_a, ds.n_freq)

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

    # Remove the delay to the middle of the image before interpolating over k. What is left varies
    # slowly with k, so linear interpolation is accurate even with few frequencies.
    depth = np.abs(np.atleast_1d(np.asarray(domain.z, dtype=np.float64)) - z0)
    d_ref = float(np.mean(depth))
    kr2 = KX ** 2 + KY ** 2
    kz_meas = np.sqrt(np.maximum(4.0 * k ** 2 - kr2[..., None], 0.0))
    S_ref = S_kxy * np.exp(1j * kz_meas * d_ref)
    S_stolt = np.zeros((pad_y, pad_x, n_kz), dtype=np.complex128)
    for iy in range(pad_y):
        for ix in range(pad_x):
            k_req = 0.5 * np.sqrt(kz_uniform ** 2 + kr2[iy, ix])
            valid = (k_req >= k[0]) & (k_req <= k[-1])
            if np.any(valid):
                S_stolt[iy, ix, valid] = np.interp(k_req[valid], k, S_ref[iy, ix])

    # 3. Inverse transform straight onto the image grid, for every depth. Evaluating the Fourier sum
    # at the pixels avoids interpolating an image sampled only as finely as the antenna spacing.
    ax_x = xs[0] + (np.arange(pad_x) - x_off) * dx_a
    ax_y = ys[0] + (np.arange(pad_y) - y_off) * dy_a
    x_img, y_img = np.asarray(domain.x, dtype=np.float64), np.asarray(domain.y, dtype=np.float64)
    to_x = np.exp(1j * np.outer(x_img - ax_x[pad_x // 2], kx)) / pad_x
    to_y = np.exp(1j * np.outer(y_img - ax_y[pad_y // 2], ky)) / pad_y
    to_x[(x_img < ax_x[0]) | (x_img > ax_x[-1])] = 0.0  # the transform repeats outside the padded aperture
    to_y[(y_img < ax_y[0]) | (y_img > ax_y[-1])] = 0.0
    slices = S_stolt @ np.exp(1j * np.outer(kz_uniform, depth - d_ref))  # [ky, kx, nz]
    complex_img = np.einsum("yk,kqz,xq->yxz", to_y, slices, to_x, optimize=True).reshape(domain.grid_shape)

    return make_result(
        "rma",
        "Range Migration Algorithm (RMA)",
        domain,
        ds,
        np.abs(complex_img) ** 2,
        {"oversample": oversample, "z_slice_m": float(np.mean(domain.z))},
        complex_image=complex_img,
    )


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    return run_rma(ds, domain, **params)
