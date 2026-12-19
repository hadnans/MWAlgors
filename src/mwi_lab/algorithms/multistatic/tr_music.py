"""#35 Subspace Projection / TR-MUSIC.

Lane: Multistatic matrix K(f) | Role: Imaging (qualitative) | Output: Qualitative energy / focus map

Principle: P_MUSIC(r) = 1 / sum_{n>L} |u_n^H g(r)|^2

Eigendecomposes the time-reversal operator K K^H and projects Green's steering vectors onto the
noise subspace.

Assumptions: Multistatic complex S-matrix, accurate background Green's function.
Failure modes: Inaccurate background permittivity or wrong scatterer count L.

How to edit: change the math in the kernel / ``run()`` below; add or change a knob in ``PARAMS``
(the GUI form updates itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from scipy.special import hankel2

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab import C0
from mwi_lab.algorithms._core.results import make_result

KIND = "image"

SPEC = AlgorithmManifest(
    algorithm_id="tr_music",
    name="Subspace Projection / TR-MUSIC",
    original_number=35,
    category="Clutter Suppression",
    implementation_status="implemented",
    requires_domain="multistatic",
    input_lane="multistatic_K",
    role="reconstruction",
    output_kind="qualitative_map",
    regularizer="subspace_rank",
    regularization_param="n_scatterers",
    psf_kind="effective",
    principle="P_MUSIC(r) = 1 / sum_{n>L} |u_n^H g(r)|^2",
    requires_complex_phase=True,
    requires_multistatic=True,
    min_channels=4,
    compute_cost="medium",
    documentation={
        "physical_intuition": "Eigendecomposes the time-reversal operator K K^H and projects Green's steering vectors onto the noise subspace.",
        "math_summary": "P_MUSIC(r) = 1 / sum_{n>L} |u_n^H g(r)|^2",
        "symbols": "K(f): multistatic matrix, u_n: noise eigenvectors, g(r): 2D background Green's vector",
        "assumptions": "Multistatic complex S-matrix, accurate background Green's function.",
        "pros_cons": "Pros: sub-wavelength localization for point-like targets. Cons: sensitive to assumed eps_b and subspace rank L.",
        "complexity": "O(Nf * (M^3 + P*M^2))",
        "failure_modes": "Inaccurate background permittivity or wrong scatterer count L.",
    },
)

PARAMS = [
    ParamSpec("n_scatterers", "optional_int", None, min=1, max=64, step=1, help="Signal-subspace rank (number of scatterers); empty = from energy threshold."),
    ParamSpec("energy_threshold", "float", 0.9, min=0.5, max=0.9999, step=0.01, help="Fraction of singular-value energy kept in the signal subspace."),
    ParamSpec("freq_stride", "int", 4, min=1, max=64, step=1, help="Use every k-th frequency (speed vs SNR)."),
]


def run_tr_music(
    ds: MWIDataset,
    domain: ImagingDomain,
    n_scatterers: Optional[int] = None,
    energy_threshold: float = 0.90,
    freq_stride: int = 4,
) -> ReconstructionResult:
    """Algorithm #35b: Time-Reversal MUSIC (TR-MUSIC) super-resolution localization.

    Builds the multistatic response matrix K(f) [n_rx, n_tx], eigendecomposes
    the time-reversal operator T = K K^H, isolates the noise subspace U_noise,
    and evaluates P_MUSIC(r) = 1 / sum_{n>L} |u_n^H g(r)|^2 across selected frequencies.
    """
    if ds.S is None or ds.frequencies is None:
        raise ValueError("TR-MUSIC requires frequency-domain multistatic S and frequencies.")
    if not ds.is_multistatic:
        raise ValueError("TR-MUSIC requires a multistatic S[n_tx, n_rx, n_freq] matrix (n_tx>1, n_rx>1).")
    if ds.antenna_positions is None:
        raise ValueError("TR-MUSIC requires antenna_positions.")

    pos = ds.antenna_positions[:, :2]
    pts = domain.points[:, :2]
    dists = np.maximum(np.linalg.norm(pos[:, None, :] - pts[None, :, :], axis=-1), 1e-5)  # [M, P]
    n_rx = ds.S.shape[1]
    if pos.shape[0] != n_rx:
        raise ValueError(
            f"TR-MUSIC expects antenna_positions ({pos.shape[0]}) to match Rx matrix size ({n_rx})."
        )

    f_indices = np.arange(0, ds.frequencies.size, max(1, freq_stride))
    pseudo_accum = np.zeros(pts.shape[0], dtype=np.float64)

    for fi in f_indices:
        freq = float(ds.frequencies[fi])
        k_b = 2.0 * np.pi * freq * np.sqrt(ds.permittivity_bg) / C0
        # K[rx, tx] = S[tx, rx, fi]
        K = ds.S[:, :, fi].T
        TRO = K @ K.conj().T
        eigvals, eigvecs = np.linalg.eigh(TRO)
        # Sort descending
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order].real, 0.0)
        eigvecs = eigvecs[:, order]

        if n_scatterers is not None:
            L = min(max(1, n_scatterers), eigvecs.shape[1] - 1)
        else:
            cum = np.cumsum(eigvals) / (np.sum(eigvals) + 1e-18)
            L = int(np.searchsorted(cum, energy_threshold)) + 1
            L = min(max(1, L), eigvecs.shape[1] - 1)

        U_noise = eigvecs[:, L:]  # [M, M-L]
        # 2D Green's steering vector g(r) = (-j/4) H0^(2)(k_b * |r_m - r|), column-normalized
        G = (-1j / 4.0) * hankel2(0, k_b * dists)  # [M, P]
        G_norm = G / (np.linalg.norm(G, axis=0, keepdims=True) + 1e-18)
        proj = U_noise.conj().T @ G_norm  # [M-L, P]
        denom = np.sum(np.abs(proj) ** 2, axis=0)
        pseudo_accum += 1.0 / np.maximum(denom, 1e-12)

    pseudo_avg = pseudo_accum / max(1, f_indices.size)
    return make_result(
        "tr_music",
        "TR-MUSIC Subspace Localization",
        domain,
        ds,
        pseudo_avg,
        {
            "n_scatterers": n_scatterers,
            "energy_threshold": energy_threshold,
            "freq_stride": freq_stride,
        },
    )


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    return run_tr_music(ds, domain, **params)
