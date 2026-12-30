"""Robust Image: back-projection for few paths and scans that drifted.

Lane: Complex spectrum S(f) | Role: Imaging (qualitative) | Output: Qualitative energy / focus map

Principle: I(r) = |sum_m b_m(r)|^2 * CF(r), b_m(r) = sum_n S_m(f_n) / ||S_m|| * exp(+j k_n (R_tx + R_rx)),
CF(r) = |sum_m b_m|^2 / (M * sum_m |b_m|^2)

What is left of the direct wave after a drift is strong on a few paths. With every path at the same energy no single
one can draw the picture, and the coherence factor keeps the places where the paths agree.

Assumptions: Phase-coherent frequency data under exp(+jwt) convention; known antenna coordinates.
Failure modes: With many paths in absorbing material it lifts paths that hold only noise; use BPA there.

How to edit: change the math in ``run()`` below; add or change a knob in ``PARAMS`` (the GUI form updates itself).
Test: ``tests/test_no_silent_failure.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mwi_lab.algorithms._core.backprojection import backproject_channels, path_delays
from mwi_lab.algorithms._core.results import make_result
from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain

KIND = "image"

SPEC = AlgorithmManifest(
    algorithm_id="robust_image",
    name="Robust Image",
    original_number=None,
    category="Frequency-Domain Reconstruction",
    implementation_status="implemented",
    requires_domain="frequency",
    input_lane="freq_complex",
    role="reconstruction",
    output_kind="qualitative_map",
    regularizer="none",
    regularization_param=None,
    psf_kind="effective",
    principle="I(r) = |sum_m b_m(r)|^2 * CF(r), b_m: back-projection of path m at unit energy",
    requires_complex_phase=True,
    compute_cost="medium",
    documentation={
        "physical_intuition": "Every antenna pair gets the same say, and only places where the pairs agree stay bright.",
        "math_summary": "I(r) = |sum_m b_m|^2 * CF, b_m = sum_n S_m(f_n)/||S_m|| exp(+j k_n (R_tx + R_rx)), CF = |sum_m b_m|^2 / (M sum_m |b_m|^2)",
        "symbols": "b_m: image of path m alone, M: number of paths, CF: coherence factor in [0, 1]",
        "assumptions": "Phase-coherent frequency data under exp(+jwt) convention; known antenna coordinates.",
        "pros_cons": "Pros: best choice for up to 7 paths and for scans that drifted. Cons: with many paths in absorbing material BPA is better.",
        "complexity": "O(P * M * Nf)",
        "failure_modes": "Many paths in absorbing material: paths that hold only noise count as much as good ones.",
    },
)

PARAMS = [
    ParamSpec("chunk_size", "int", 16384, min=64, max=65536, step=256, unit="px", help="Pixels processed per block (memory vs speed)."),
]


def run(ds: MWIDataset, domain: ImagingDomain, chunk_size: int = 16384, **_: Any) -> ReconstructionResult:
    """Entry point used by the registry. ``params`` are the merged ``PARAMS`` defaults + user values."""
    if ds.S is None or ds.frequencies is None:
        raise ValueError("Robust Image requires complex frequency-domain S and frequencies.")
    signals = ds.get_channel_S()  # [M, Nf]
    assert signals is not None
    tx, rx = ds.get_tx_rx_positions()  # [M, 3]
    energy = np.linalg.norm(signals, axis=1)
    used = energy > 0.0
    if not used.any():
        raise ValueError("Every path is empty, so there is nothing to image.")
    signals, tx, rx = signals[used] / energy[used, None], tx[used], rx[used]
    image = np.zeros(domain.points.shape[0], dtype=np.complex128)
    for start in range(0, image.size, chunk_size):
        block = slice(start, start + chunk_size)
        paths = backproject_channels(signals, ds.frequencies, path_delays(domain.points[block], tx, rx, ds.propagation_velocity))
        total = paths.sum(axis=1)
        agree = np.abs(total) ** 2 / (len(tx) * np.sum(np.abs(paths) ** 2, axis=1) + 1e-300)
        image[block] = total * np.sqrt(agree)
    return make_result(
        "robust_image", SPEC.name, domain, ds, np.abs(image) ** 2, {"chunk_size": chunk_size}, complex_image=image
    )
