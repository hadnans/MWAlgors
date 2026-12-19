"""Algorithm specification types: ParamSpec (typed GUI parameters) and the lane/role taxonomy.

Every algorithm file exposes::

    SPEC   = AlgorithmManifest(...)   # identity, classification, requirements, documentation
    PARAMS = [ParamSpec(...), ...]    # typed parameters -> auto-generated GUI form
    KIND   = "image" | "transform" | "analysis" | "postprocess" | "unavailable"
    run(ds, domain, **params)   -> ReconstructionResult        (KIND == "image")
    apply(ds, **params)         -> MWIDataset                  (KIND == "transform")
    analyze(ds, **params)       -> dict[str, Any]              (KIND == "analysis")
    process(result, domain, **params) -> ReconstructionResult  (KIND == "postprocess")
    psf_theory(ds, domain, **params) -> dict  (optional; used by the PSF tab)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

from mwi_lab.core.compatibility import AlgorithmManifest

__all__ = [
    "AlgorithmManifest",
    "ParamSpec",
    "LANES",
    "ROLES",
    "OUTPUT_KINDS",
    "REGULARIZERS",
    "KINDS",
    "lane_label",
    "lane_color",
    "role_label",
    "default_params_from",
]

ParamType = Literal["float", "int", "bool", "choice", "str", "complex", "optional_int", "optional_float"]


@dataclass(frozen=True)
class ParamSpec:
    """One typed, documented algorithm parameter. Drives the GUI form, validation and docs."""

    name: str
    type: ParamType
    default: Any
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: Sequence[str] = field(default_factory=tuple)
    unit: str = ""
    label: str = ""
    help: str = ""
    log_scale: bool = False  # suggest log stepping (e.g. regularization lambda)

    @property
    def display_label(self) -> str:
        return self.label or self.name.replace("_", " ").capitalize()

    def validate(self, value: Any) -> Any:
        """Coerce `value` to this parameter's type and check its range. Raises ValueError."""
        if self.type in ("optional_int", "optional_float") and (value is None or value == ""):
            return None
        try:
            if self.type in ("float", "optional_float"):
                v: Any = float(value)
            elif self.type in ("int", "optional_int"):
                v = int(round(float(value)))
            elif self.type == "bool":
                v = value if isinstance(value, bool) else str(value).strip().lower() in ("1", "true", "yes", "on")
            elif self.type == "complex":
                v = complex(str(value).replace(" ", "")) if not isinstance(value, complex) else value
            elif self.type == "choice":
                v = str(value)
                if self.choices and v not in self.choices:
                    raise ValueError(f"must be one of {list(self.choices)}")
            else:
                v = str(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Parameter '{self.name}': invalid value {value!r} ({exc})") from exc
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if self.min is not None and v < self.min:
                raise ValueError(f"Parameter '{self.name}' = {v} is below the minimum {self.min} {self.unit}".strip())
            if self.max is not None and v > self.max:
                raise ValueError(f"Parameter '{self.name}' = {v} is above the maximum {self.max} {self.unit}".strip())
        return v


def default_params_from(params: Sequence[ParamSpec]) -> dict[str, Any]:
    return {p.name: p.default for p in params}


# --------------------------------------------------------------------------------------
# Taxonomy. Order matters: it is the display order in the GUI tree and docs.
# --------------------------------------------------------------------------------------

#: What the algorithm consumes. (label, colour, short description)
LANES: dict[str, tuple[str, str, str]] = {
    "time_traces": ("Time traces s(t)", "#3B82F6", "Real/complex time-domain echoes per channel (after IFFT)."),
    "freq_complex": ("Complex spectrum S(f)", "#8B5CF6", "Calibrated complex S-parameters vs frequency."),
    "multistatic_K": ("Multistatic matrix K(f)", "#14B8A6", "Full Tx x Rx complex matrix per frequency."),
    "multistatic_K_pair": ("Multistatic K, per Tx-Rx pair", "#0D9488", "Tx x Rx matrix K(f) processed pair by pair."),
    "multistatic_K_stack": ("Multistatic K, stacked snapshots", "#0EA5E9", "Stack of K(f) snapshots over time or realisations."),
    "array_geometry_spec": ("Array geometry spec", "#84CC16", "Antenna layout / array parameters, not measured data."),
    "image": ("Reconstructed image", "#F59E0B", "A 2D/3D map produced by another algorithm."),
    "features": ("Feature matrix", "#EC4899", "Samples x features (signals, images or statistics)."),
    "any": ("Learned / any input", "#94A3B8", "Trained models; input depends on the network."),
}

#: What the algorithm does in the processing chain. (label, workflow stage index, description)
ROLES: dict[str, tuple[str, int, str]] = {
    "experiment_design": ("Experiment design", 0, "Plan array, frequencies and sampling before measuring."),
    "data_quality": ("Data quality", 1, "Check data health, SNR and consistency before imaging."),
    "calibration": ("Calibration & metrology", 1, "Remove system errors so the forward model is right."),
    "preprocessing": ("Preprocessing", 2, "Gate, denoise, subtract background, compress pulses."),
    "reconstruction": ("Imaging (qualitative)", 3, "Where are the scatterers? Energy / focus maps."),
    "regularized_inverse": ("Regularized inverse", 4, "Linearized inverse with an explicit regularizer (lambda)."),
    "nonlinear_inverse": ("Nonlinear inverse (quantitative)", 4, "Recover permittivity / contrast numbers."),
    "postprocessing": ("Post-processing", 5, "Deconvolve, threshold or clean an image."),
    "detection": ("Detection & decision", 5, "Decide whether and where a target exists (CFAR, tests)."),
    "feature_extraction": ("Feature extraction", 6, "Describe data for classification instead of imaging."),
    "learned": ("Learned (ML / DL)", 6, "Neural or statistical models; need training data."),
}

#: Workflow stages shown in the GUI workflow bar.
WORKFLOW_STAGES: list[str] = [
    "Data",
    "Calibrate",
    "Preprocess",
    "Reconstruct",
    "Regularize",
    "Post-process",
    "Evaluate",
]

OUTPUT_KINDS: dict[str, str] = {
    "qualitative_map": "Qualitative energy / focus map",
    "quantitative_contrast": "Quantitative contrast chi / permittivity",
    "processed_signal": "Processed dataset (signals)",
    "features": "Feature arrays / analysis curves",
    "mask": "Binary / labelled mask",
    "detection_report": "Detection decisions / statistics",
    "uncertainty_map": "Per-pixel uncertainty / confidence map",
    "quality_report": "Data-quality metrics report",
}

REGULARIZERS: dict[str, str] = {
    "none": "None",
    "tikhonov": "Tikhonov (L2) lambda",
    "tsvd": "Truncated SVD (rank k)",
    "l1": "Sparsity L1 lambda",
    "sparsity_k": "Greedy sparsity K",
    "tv": "Total variation lambda",
    "wiener": "Wiener noise-to-signal ratio",
    "multiplicative": "Multiplicative (self-tuning)",
    "shape_prior": "Shape prior (level set)",
    "early_stopping": "Early stopping (iterations)",
    "diagonal_loading": "Diagonal loading delta",
    "subspace_rank": "Signal-subspace rank",
    "learned_prior": "Learned prior (network)",
}

#: How the GUI executes the algorithm.
KINDS: dict[str, str] = {
    "image": "Produces an image (Run)",
    "transform": "Transforms the dataset (Apply)",
    "analysis": "Returns analysis curves (Analyze)",
    "postprocess": "Post-processes the last image (Apply to image)",
    "unavailable": "Needs external input (see status)",
}


def lane_label(lane: str) -> str:
    return LANES.get(lane, (lane, "#94A3B8", ""))[0]


def lane_color(lane: str) -> str:
    return LANES.get(lane, (lane, "#94A3B8", ""))[1]


def role_label(role: str) -> str:
    return ROLES.get(role, (role, 9, ""))[0]
