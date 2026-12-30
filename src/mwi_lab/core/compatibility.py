"""Algorithm Compatibility Engine enforcing scientific & physical preconditions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional
import numpy as np

from mwi_lab import HAS_TORCH
from mwi_lab.core.dataset import MWIDataset

CompatibilityStatus = Literal[
    "Compatible",
    "Compatible with Warnings",
    "Requires Additional Input",
    "Not Applicable",
]

ImplementationStatus = Literal[
    "implemented",
    "partial",
    "requires_external_standards",
    "requires_forward_model",
    "requires_training_data",
    "not_implemented",
]


@dataclass(frozen=True)
class AlgorithmManifest:
    """Formal requirement specification for a single algorithm."""

    algorithm_id: str
    name: str
    original_number: Optional[int]  # 1..39 for Qwen spec, None for additions
    category: str
    implementation_status: ImplementationStatus
    requires_domain: Literal["time", "frequency", "multistatic", "image", "feature", "any"]
    requires_complex_phase: bool = False
    requires_nonnegative_data: bool = False
    requires_geometry: bool = True
    requires_multistatic: bool = False
    requires_uniform_planar_grid: bool = False
    requires_uniform_frequency_grid: bool = False
    requires_background_reference: bool = False
    requires_forward_model: bool = False
    requires_calibration_standards: bool = False
    requires_training_data: bool = False
    requires_torch: bool = False
    min_channels: int = 1
    min_ports: int = 1  # antennas on each side of a square S[tx, rx, f]
    min_frequencies: int = 1
    compute_cost: Literal["trivial", "low", "medium", "high", "very_high"] = "low"
    documentation: dict[str, Any] = field(default_factory=dict)
    # ---- Classification (see algorithms/_core/spec.py for allowed values & labels) ----
    input_lane: str = "any"            # time_traces | freq_complex | multistatic_K | image | features | any
    role: str = "reconstruction"       # calibration | preprocessing | reconstruction | regularized_inverse | ...
    output_kind: str = "qualitative_map"  # qualitative_map | quantitative_contrast | processed_signal | features | mask
    regularizer: str = "none"          # none | tikhonov | tsvd | l1 | tv | multiplicative | early_stopping | ...
    regularization_param: Optional[str] = None  # name of the lambda-like knob in PARAMS, if any
    principle: str = ""                # one-line formula / working principle
    psf_kind: str = "none"             # linear | effective | resolution_kernel | none (see PSF tab)


@dataclass
class CompatibilityResult:
    algorithm_id: str
    status: CompatibilityStatus
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def can_run(self) -> bool:
        return self.status in ("Compatible", "Compatible with Warnings")


def is_planar_grid(positions: np.ndarray) -> bool:
    """Whether the antennas form a full rectangular grid in one plane of constant z."""
    ux, uy, uz = (np.unique(np.round(positions[:, k], 6)).size for k in range(3))
    return uz == 1 and ux >= 2 and uy >= 2 and ux * uy == positions.shape[0]


def check_algorithm_compatibility(
    manifest: AlgorithmManifest,
    dataset: MWIDataset,
    context: Optional[dict[str, Any]] = None,
) -> CompatibilityResult:
    """Classify whether `manifest` can execute validly on `dataset` + `context`."""
    ctx = context or {}
    reasons: list[str] = []
    warnings: list[str] = []

    if manifest.implementation_status == "not_implemented":
        return CompatibilityResult(
            manifest.algorithm_id,
            "Not Applicable",
            reasons=["Algorithm is not implemented."],
        )

    if manifest.requires_torch and not HAS_TORCH:
        reasons.append("Optional dependency 'torch' is not installed in this environment.")

    if manifest.requires_calibration_standards and not ctx.get("has_calibration_standards", False):
        reasons.append(
            "Requires measured calibration/fixture standards (e.g., SOLT, TRL, or 2x-Thru)."
        )

    if manifest.requires_forward_model and not ctx.get("has_forward_model", False):
        reasons.append(
            "Requires a configured forward electromagnetic operator (Green's function + background medium)."
        )

    if manifest.requires_training_data and not (
        ctx.get("has_training_data", False) or ctx.get("has_pretrained_model", False)
    ):
        reasons.append(
            "Requires labeled/paired training dataset or a compatible pretrained checkpoint."
        )

    if manifest.requires_forward_model and ctx.get("forward_model_kind") == "homogeneous":
        warnings.append(
            f"Assumes a homogeneous background, εr = {dataset.permittivity_bg:.3g}; set it in Preprocessing"
        )

    # Geometry checks
    if manifest.requires_geometry and dataset.antenna_positions is None:
        reasons.append("Requires antenna_positions geometry.")

    if manifest.requires_uniform_planar_grid:
        if dataset.antenna_positions is None:
            reasons.append("Requires uniform planar rectilinear antenna grid.")
        else:
            if not is_planar_grid(dataset.antenna_positions):
                reasons.append(
                    "RMA requires a uniform 2D rectilinear planar grid (constant z, N_x * N_y == n_antennas)."
                )

    # Domain & data availability
    dom = manifest.requires_domain
    if dom == "time" and dataset.time_signals is None:
        if dataset.S is not None and dataset.frequencies is not None:
            warnings.append(
                "Dataset is in frequency domain; convert S -> time_signals via Preprocessing IFFT before running."
            )
            reasons.append("Requires time_signals (run Frequency-to-Time conversion first).")
        else:
            reasons.append("Requires time_signals.")
    elif dom in ("frequency", "multistatic") and (dataset.S is None or dataset.frequencies is None):
        reasons.append("Requires complex frequency-domain S-parameters and frequencies.")

    if manifest.requires_multistatic and not dataset.is_multistatic:
        reasons.append(
            "Requires a multistatic measurement matrix S[n_tx, n_rx, n_freq] with n_tx > 1 and n_rx > 1."
        )

    if manifest.requires_complex_phase:
        if dom == "time":
            if dataset.time_signal_kind == "envelope" or (
                dataset.time_signals is not None and dataset.time_signal_kind == "none"
            ):
                reasons.append(
                    "Requires complex/RF phase information; envelope-only time signals destroy coherent phase."
                )
        elif not dataset.has_phase:
            reasons.append(
                "Requires complex/RF phase information; envelope-only signals destroy coherent phase."
            )

    if manifest.requires_nonnegative_data and dataset.time_signals is not None:
        if np.iscomplexobj(dataset.time_signals) or np.any(dataset.time_signals < 0):
            warnings.append(
                "MLEM/itDAS expects nonnegative trace magnitudes/energies; algorithm will convert traces via |s(t)| or warn."
            )

    if manifest.requires_uniform_frequency_grid and dataset.frequencies is not None:
        if dataset.frequencies.size >= 2:
            diffs = np.diff(dataset.frequencies)
            if np.any(diffs <= 0) or (np.max(diffs) - np.min(diffs)) / np.mean(diffs) > 1e-3:
                reasons.append("Requires uniformly spaced ascending frequency grid.")

    if manifest.requires_background_reference:
        has_ref = dataset.reference_S is not None or dataset.reference_time_signals is not None
        if not has_ref and not ctx.get("allow_average_reference", False):
            warnings.append(
                "No explicit empty-scene reference attached; will fall back to spatial average subtraction if enabled."
            )

    if manifest.min_ports > 1 and dataset.S is not None:
        n_tx, n_rx = dataset.S.shape[:2]
        if n_tx != n_rx or n_tx < manifest.min_ports:
            reasons.append(f"Requires at least {manifest.min_ports} antennas used as both Tx and Rx, got {n_tx} x {n_rx}.")

    if dataset.n_channels < manifest.min_channels:
        reasons.append(
            f"Requires at least {manifest.min_channels} channels, got {dataset.n_channels}."
        )
    if dataset.n_freq > 0 and dataset.n_freq < manifest.min_frequencies:
        reasons.append(
            f"Requires at least {manifest.min_frequencies} frequencies, got {dataset.n_freq}."
        )

    if reasons:
        status: CompatibilityStatus = (
            "Requires Additional Input"
            if any(
                k in r.lower()
                for r in reasons
                for k in ("standards", "forward", "training", "time_signals", "geometry", "multistatic")
            )
            else "Not Applicable"
        )
        return CompatibilityResult(manifest.algorithm_id, status, reasons=reasons, warnings=warnings)

    if warnings:
        return CompatibilityResult(
            manifest.algorithm_id, "Compatible with Warnings", warnings=warnings
        )
    return CompatibilityResult(manifest.algorithm_id, "Compatible")
