"""#13 Microwave Antenna Holography.

Lane: Complex spectrum S(f) | Role: Calibration & metrology | Output: Qualitative energy / focus map

Principle: A(x,y) = IFFT2{F(u,v)}, delta = (lambda / 4pi) * arg(A)

2D Fourier inversion of complex far-field pattern to recover aperture field & surface error.

Assumptions: Phase-coherent angular/planar measurement with phase reference.
Failure modes: Missing phase reference or coarse angular sampling (> lambda/D).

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
    algorithm_id="holography",
    name="Microwave Antenna Holography",
    original_number=13,
    category="Metrology & Calibration",
    implementation_status="implemented",
    requires_domain="frequency",
    input_lane="freq_complex",
    role="calibration",
    output_kind="qualitative_map",
    regularizer="none",
    regularization_param=None,
    psf_kind="none",
    principle="A(x,y) = IFFT2{F(u,v)}, delta = (lambda / 4pi) * arg(A)",
    requires_complex_phase=True,
    documentation={
        "physical_intuition": "2D Fourier inversion of complex far-field pattern to recover aperture field & surface error.",
        "math_summary": "A(x,y) = IFFT2{F(u,v)}, delta = (lambda / 4pi) * arg(A)",
        "symbols": "F(u,v): complex far-field samples, delta: reflector surface error",
        "assumptions": "Phase-coherent angular/planar measurement with phase reference.",
        "pros_cons": "Pros: direct surface metrology. Cons: phase drift masquerades as panel deformation.",
        "complexity": "O(N^2 log N)",
        "failure_modes": "Missing phase reference or coarse angular sampling (> lambda/D).",
    },
)

PARAMS = [
    ParamSpec("freq_index", "int", -1, min=-4096, max=4096, step=1, help="Frequency sample used (negative counts from the end: -1 = last)."),
    ParamSpec("mode", "choice", "auto", choices=("auto", "far_field", "near_field"), help="far_field = 2D IFFT of angular F(u,v); near_field = phase backpropagation; auto picks near_field when target plane differs in Z from the aperture."),
]


def run_holography(
    ds: MWIDataset,
    domain: ImagingDomain,
    freq_index: int = -1,
    mode: str = "auto",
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
    use_near_field = (mode == "near_field") or (
        mode == "auto" and pos.shape[1] >= 3 and np.ptp(pos[:, 2]) < 1e-4
        and abs(float(np.mean(domain.z)) - float(np.mean(pos[:, 2]))) > 1e-4
    )
    if use_near_field:
        # Near-field wideband phase backpropagation (coherent monostatic matched filter)
        pts = domain.points
        R = np.linalg.norm(pos[:, None, :] - pts[None, :, :], axis=-1)  # [M, P]
        vel = float(ds.propagation_velocity)
        if ds.n_freq > 1 and freq_index < 0:
            acc = np.zeros(pts.shape[0], dtype=np.complex128)
            for k_idx in range(ds.n_freq):
                kw = 2.0 * np.pi * float(ds.frequencies[k_idx]) / vel
                acc += ch_S[:, k_idx] @ np.exp(+1j * 2.0 * kw * R)
            A_res = (acc / ds.n_freq).reshape(domain.grid_shape)
        else:
            kw = 2.0 * np.pi * freq / vel
            A_res = (ch_S[:, fi] @ np.exp(+1j * 2.0 * kw * R)).reshape(domain.grid_shape)
    elif mode != "near_field" and ux.size * uy.size == pos.shape[0] and ux.size >= 2 and uy.size >= 2:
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
    res = make_result(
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


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    return run_holography(ds, domain, **params)
