"""#2 Delay-Multiply-And-Sum (DMAS) Beamforming.

Lane: Time traces s(t) | Role: Imaging (qualitative) | Output: Qualitative energy / focus map

Principle: b(r) = sum_{i<j} sgn(s_i s_j) sqrt(|s_i s_j|), I_DMAS = |b|^2

Multiplies pairs of delayed channel signals so only corroborated echoes survive.

Assumptions: RF/complex traces with coherent carrier phase; constant velocity v.
Failure modes: Envelope-only inputs or half-cycle delay errors collapse coherence.

How to edit: change the math in the kernel / ``run()`` below; add or change a knob in ``PARAMS``
(the GUI form updates itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.algorithms._core.delays import compute_bistatic_delays, interpolate_traces_at_delays
from mwi_lab.algorithms._core.results import make_result

KIND = "image"

#: Parameters this file fixes (they select this variant of the shared kernel).
FIXED = {'filtered': False}

SPEC = AlgorithmManifest(
    algorithm_id="dmas",
    name="Delay-Multiply-And-Sum (DMAS) Beamforming",
    original_number=2,
    category="Beamforming",
    implementation_status="implemented",
    requires_domain="time",
    input_lane="time_traces",
    role="reconstruction",
    output_kind="qualitative_map",
    regularizer="none",
    regularization_param=None,
    psf_kind="effective",
    principle="b(r) = sum_{i<j} sgn(s_i s_j) sqrt(|s_i s_j|), I_DMAS = |b|^2",
    requires_complex_phase=True,
    min_channels=2,
    compute_cost="medium",
    documentation={
        "physical_intuition": "Multiplies pairs of delayed channel signals so only corroborated echoes survive.",
        "math_summary": "b(r) = sum_{i<j} sgn(s_i s_j) sqrt(|s_i s_j|), I_DMAS = |b|^2",
        "symbols": "s_i: delayed RF sample at channel i",
        "assumptions": "RF/complex traces with coherent carrier phase; constant velocity v.",
        "pros_cons": "Pros: narrower mainlobe, suppresses single-channel clutter. Cons: nonlinear amplitudes, DC haze.",
        "complexity": "O(P * M) via vectorized algebraic identity (equivalent to O(P * M^2) pairwise)",
        "failure_modes": "Envelope-only inputs or half-cycle delay errors collapse coherence.",
    },
)

PARAMS = [
    ParamSpec("bandpass_low_frac", "float", 0.2, min=0.01, max=0.9, step=0.01, help="F-DMAS spatial high-pass cutoff (fraction of the spatial Nyquist)."),
    ParamSpec("complex_mode", "choice", "phasor", choices=("phasor", "real_rf"), help="phasor: sqrt(|s|) e^{j angle(s)} keeps the phase. real_rf: classic signed-sqrt DMAS on Re{s}; its picture changes with the signal phase."),
]


def run_dmas(
    ds: MWIDataset,
    domain: ImagingDomain,
    filtered: bool = False,
    bandpass_low_frac: float = 0.2,
    complex_mode: Literal["real_rf", "phasor"] = "phasor",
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

    # Vectorized identity for the pairwise sum without O(M^2) memory:
    #   sum_{i<j} r_i r_j = 0.5 * ((sum_i r_i)^2 - sum_i r_i^2)
    # real_rf : r_i = sign(s_i) sqrt(|s_i|) on Re{s}  -> r_i^2 = |s_i|  (classic DMAS, DC + 2 f0 terms)
    # phasor  : r_i = sqrt(|s_i|) exp(j angle s_i)   -> complex generalization that keeps phase
    if complex_mode == "phasor" and np.iscomplexobj(samp):
        s_root = np.sqrt(np.abs(samp)) * np.exp(1j * np.angle(samp))
        b = 0.5 * ((np.sum(s_root, axis=1) ** 2) - np.sum(s_root ** 2, axis=1))
    else:
        if complex_mode == "phasor":
            warnings.append("The time signals are real-valued, so the classic form (real_rf) was used.")
        s_rf = samp.real if np.iscomplexobj(samp) else samp
        s_root = np.sign(s_rf) * np.sqrt(np.abs(s_rf))
        b = 0.5 * ((np.sum(s_root, axis=1) ** 2) - np.sum(np.abs(s_rf), axis=1))

    if filtered:
        # F-DMAS: suppress the DC/low-frequency spatial pedestal across the 2D/3D grid
        b_grid = b.reshape(domain.grid_shape)
        if b_grid.ndim == 2:
            # Remove broad low-frequency spatial DC pedestal via 2D FFT high-pass mask
            # Mirror the borders first: the FFT is periodic and would mix opposite edges.
            py, px = b_grid.shape[0] // 2, b_grid.shape[1] // 2
            padded = np.pad(b_grid, ((py, py), (px, px)), mode="symmetric")
            F_b = np.fft.fftshift(np.fft.fft2(padded))
            ky = np.fft.fftshift(np.fft.fftfreq(padded.shape[0]))
            kx = np.fft.fftshift(np.fft.fftfreq(padded.shape[1]))
            KY, KX = np.meshgrid(ky, kx, indexing="ij")
            r_k = np.sqrt(KX ** 2 + KY ** 2)
            r_cut = bandpass_low_frac * 0.5
            hp = 1.0 - np.exp(-0.5 * (r_k / max(r_cut, 1e-4)) ** 2)
            b_filt = np.fft.ifft2(np.fft.ifftshift(F_b * hp))[py : py + b_grid.shape[0], px : px + b_grid.shape[1]]
            if not np.iscomplexobj(b):
                b_filt = np.maximum(b_filt.real, 0.0)  # filter undershoot is not an echo
            b = b_filt.ravel()
        else:
            b = b - np.mean(b)

    intensity = np.abs(b) ** 2
    algo_id = "f_dmas" if filtered else "dmas"
    algo_name = "Filtered DMAS (F-DMAS)" if filtered else "Delay-Multiply-and-Sum (DMAS)"
    return make_result(
        algo_id,
        algo_name,
        domain,
        ds,
        intensity,
        {"filtered": filtered, "bandpass_low_frac": bandpass_low_frac, "complex_mode": complex_mode},
        warnings=warnings,
    )


def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    return run_dmas(ds, domain, **{**params, **FIXED})
