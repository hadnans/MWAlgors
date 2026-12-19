"""Phase / Sign / Circular / Vector Coherence Factor weighting (PCF, SCF, CCF, VCF).
Lane: Time traces s(t) | Role: Imaging (qualitative) | Output: Qualitative energy / focus map.
Principle: I(r) = W(r) * I_DAS(r), W in [0, 1] = instantaneous phase concentration across channels.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import hilbert

from mwi_lab.algorithms._core.delays import compute_bistatic_delays, interpolate_traces_at_delays
from mwi_lab.algorithms._core.results import make_result
from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain

KIND = "image"
_SIG0 = np.pi / np.sqrt(3.0)

SPEC = AlgorithmManifest(
    algorithm_id="pci_coherence_weighting",
    name="Phase / Sign / Circular / Vector Coherence Factor Weighting (PCF, SCF, CCF, VCF)",
    original_number=None, category="Beamforming", implementation_status="implemented",
    requires_domain="time", input_lane="time_traces", role="reconstruction", output_kind="qualitative_map",
    regularizer="none", regularization_param=None, psf_kind="effective",
    principle="I_PCI(r) = W(r) * I_DAS(r), where W(r) in [0, 1] measures instantaneous phase concentration across channels",
    requires_complex_phase=True, min_channels=4, compute_cost="low",
    documentation={
        "physical_intuition": "Down-weights pixels whose delayed channel phases disagree, suppressing sidelobes and incoherent noise.",
        "math_summary": "PCF=max(0,1-(g/s0)std(phi_aux)), s0=pi/sqrt(3); SCF=|1-sqrt(1-mean(b)^2)|^p; VCF=|mean(z/|z|)|^p; CCF=circular-std analogue.",
        "symbols": "z_m: delayed analytic sample; phi_m: its phase; b_m: sign of Re z_m; p: exponent; g: gamma.",
        "assumptions": "True scatterer echoes are phase-aligned across channels after delay compensation.",
        "pros_cons": "Pros: strong sidelobe suppression, cheap. Cons: kills weak diffuse targets under velocity error.",
        "complexity": "O(P * M)",
        "failure_modes": "Over-suppresses weak diffuse scatterers when channels are misaligned by velocity errors or phase-center offsets; SCF shows binarization speckle without smoothing.",
    },
)

PARAMS = [
    ParamSpec("mode", "choice", "vcf", choices=("pcf", "scf", "ccf", "vcf"), help="Coherence factor variant: pcf, scf, ccf, or vcf"),
    ParamSpec("exponent", "float", 1.0, min=0.25, max=4.0, step=0.05, help="Sensitivity exponent p (or gamma for PCF)"),
    ParamSpec("smooth_sigma", "float", 0.0, min=0.0, max=3.0, step=0.1, unit="px", help="Optional Gaussian smoothing for SCF binarization artifacts"),
]


def run(ds: MWIDataset, domain: ImagingDomain, mode: str = "vcf", exponent: float = 1.0,
        smooth_sigma: float = 0.0, **_: Any) -> ReconstructionResult:
    if ds.time_signals is None or ds.time is None:
        raise ValueError("PCI coherence needs time_signals and a time axis; load or convert time-domain data.")
    sig = ds.time_signals
    if not np.iscomplexobj(sig):
        sig = hilbert(sig, axis=-1)
    tau, _, _ = compute_bistatic_delays(ds, domain)
    z = np.asarray(interpolate_traces_at_delays(sig, ds.time, tau), dtype=np.complex128)  # [P, M]
    m, p, eps = z.shape[1], float(exponent), 1e-18
    if mode == "pcf":
        ph = np.angle(z)
        aux = np.where(ph < 0, ph + np.pi, ph - np.pi)
        w = np.maximum(0.0, 1.0 - p / _SIG0 * np.minimum(ph.std(axis=1), aux.std(axis=1)))
    elif mode == "scf":
        b = np.sign(z.real).mean(axis=1)
        w = np.abs(1.0 - np.sqrt(np.clip(1.0 - b**2, 0.0, 1.0))) ** p
    elif mode == "ccf":
        r = np.abs(np.exp(1j * np.angle(z)).mean(axis=1))
        w = np.maximum(0.0, 1.0 - p * np.sqrt(-2.0 * np.log(np.clip(r, 1e-12, 1.0))) / _SIG0)
    elif mode == "vcf":
        w = np.abs((z / (np.abs(z) + eps)).mean(axis=1)) ** p
    else:
        raise ValueError("mode must be one of pcf | scf | ccf | vcf")
    if smooth_sigma > 0 and len(domain.grid_shape) == 2:
        w = gaussian_filter(w.reshape(domain.grid_shape), smooth_sigma, mode="nearest").ravel()
    intensity = np.clip(w, 0.0, 1.0) * np.abs(z.sum(axis=1)) ** 2 / m**2
    return make_result("pci_coherence_weighting", SPEC.name, domain, ds, intensity,
                       {"mode": mode, "exponent": p, "smooth_sigma": smooth_sigma})
