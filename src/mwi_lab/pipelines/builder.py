"""Hybrid Algorithm Pipeline Builder, Stage Compatibility Validator & Fusion Engine."""

from __future__ import annotations

from dataclasses import dataclass, field
import copy
import dataclasses
from pathlib import Path
from typing import Any, Literal, Optional
import json
import numpy as np
import yaml
from scipy.ndimage import gaussian_filter

from mwi_lab.algorithms.registry import RegisteredAlgorithm, execute_algorithm, run_entry
from mwi_lab.core.compatibility import check_algorithm_compatibility
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.core.fingerprint import stamp_result
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.metrics.evaluation import evaluate_reconstruction
from mwi_lab.postprocessing.blobs import detect_targets
from mwi_lab.preprocessing.frequency import apply_frequency_window, subtract_frequency_reference
from mwi_lab.preprocessing.time_conversion import compute_hilbert_envelope, sparam_to_time
from mwi_lab.preprocessing.time_domain import (
    apply_time_gate,
    pulse_compression_matched_filter,
    subtract_time_background,
)


@dataclass
class PipelineStage:
    stage_type: Literal["preprocessing", "clutter", "reconstruction", "postprocessing"]
    op_name: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class HybridPipeline:
    """Sequential or parallel-branch + fusion processing pipeline."""

    name: str
    preprocess_stages: list[PipelineStage] = field(default_factory=list)
    reconstruction_branches: list[PipelineStage] = field(default_factory=list)
    fusion_method: Literal["none", "weighted_sum", "coherence_weighted", "product", "mean", "max", "min"] = "none"
    fusion_weights: list[float] = field(default_factory=list)
    postprocess_stages: list[PipelineStage] = field(default_factory=list)


@dataclass
class PipelineValidationReport:
    is_valid: bool
    stage_trace: list[dict[str, str]]
    errors: list[str]
    warnings: list[str]


#: Old / GUI stage names mapped to the canonical op names handled below.
_STAGE_ALIASES = {
    "ml_contrast_enhancer": "contrast_enhance",
    "time_background_subtraction": "time_background_sub",
    "svd_clutter_removal": "svd_clutter",
}


def _with_forward_model(context: Optional[dict[str, Any]], dataset: MWIDataset) -> dict[str, Any]:
    """Apply AppState's forward-model rule for callers without an AppState; an explicit False still blocks."""
    ctx = dict(context or {})
    if "has_forward_model" not in ctx:
        ctx["has_forward_model"] = (
            dataset.S is not None and dataset.frequencies is not None and dataset.antenna_positions is not None
        )
        ctx["forward_model_kind"] = "homogeneous"
    return ctx


#: Built-in preprocessing / clutter stages; any registry "transform" (without standards) also works.
BUILTIN_STAGES = (
    "frequency_window", "freq_background_sub", "sparam_to_time", "hilbert_envelope",
    "time_background_sub", "time_gate", "pulse_compression", "svd_clutter",
)
_TIME_STAGES = ("time_background_sub", "time_gate", "pulse_compression", "hilbert_envelope")
#: Built-in image stages next to the registry's "postprocess" entries.
BUILTIN_POST = ("contrast_enhance", "detect_targets")


def contrast_enhance(
    result: ReconstructionResult, sigma: float = 1.2, contrast_gain: float = 1.5, noise_quantile: float = 0.55
) -> ReconstructionResult:
    """Unsharp mask plus a soft threshold. Display only: nothing is learned and metrics must not use it."""
    arr = np.asarray(result.normalized_image, dtype=np.float64)
    smooth = gaussian_filter(arr, sigma=float(sigma))
    enh = np.maximum(smooth + float(contrast_gain) * (arr - smooth), 0.0)
    tau = float(np.quantile(enh, np.clip(noise_quantile, 0.0, 0.95))) * 0.65
    out = copy.copy(result)
    out.intensity = np.maximum(enh - tau, 0.0)
    out.complex_image = out.magnitude = None
    out.algorithm_name = f"{result.algorithm_name} (contrast enhanced, display only)"
    out.processing_history = list(result.processing_history) + ["post:contrast_enhance"]
    out.metadata = {**(result.metadata or {}), "display_only": True}
    out.finalize_representations()
    return out


def stage_needs_time(op: str, registry: dict[str, RegisteredAlgorithm]) -> bool:
    if op in _TIME_STAGES:
        return True
    return op not in BUILTIN_STAGES and op in registry and registry[op].manifest.requires_domain == "time"


def with_auto_ifft(
    pipeline: HybridPipeline, dataset: MWIDataset, registry: dict[str, RegisteredAlgorithm]
) -> tuple[HybridPipeline, bool]:
    """Insert sparam_to_time when a time-domain stage or branch needs it and nothing provides it."""
    if dataset.time_signals is not None or dataset.S is None or dataset.frequencies is None:
        return pipeline, False
    stages = list(pipeline.preprocess_stages)
    ops = [_STAGE_ALIASES.get(s.op_name, s.op_name) for s in stages]
    if "sparam_to_time" in ops:
        return pipeline, False
    first_time = next((i for i, op in enumerate(ops) if stage_needs_time(op, registry)), None)
    branch_needs = any(
        b.op_name in registry and registry[b.op_name].manifest.requires_domain == "time"
        for b in pipeline.reconstruction_branches
    )
    if first_time is None and not branch_needs:
        return pipeline, False
    auto = PipelineStage(
        "preprocessing", "sparam_to_time", {"mode": "bandpass", "pad_factor": 4, "keep_complex": True}
    )
    stages.insert(len(stages) if first_time is None else first_time, auto)
    return dataclasses.replace(pipeline, preprocess_stages=stages), True


def validate_pipeline(
    pipeline: HybridPipeline,
    dataset: MWIDataset,
    registry: dict[str, RegisteredAlgorithm],
    context: Optional[dict[str, Any]] = None,
) -> PipelineValidationReport:
    """Validate stage-to-stage domain, tensor shapes, phase preservation, and double-op guards."""
    errors: list[str] = []
    warnings: list[str] = []
    trace: list[dict[str, str]] = []

    pipeline, inserted = with_auto_ifft(pipeline, dataset, registry)
    if inserted:
        warnings.append("sparam_to_time was inserted automatically for the time-domain stages.")

    has_S = dataset.S is not None
    has_time = dataset.time_signals is not None
    has_phase = dataset.has_phase
    windowed = any("apply_frequency_window" in h for h in dataset.processing_history)
    bg_subtracted = any("subtract" in h for h in dataset.processing_history)

    for st in pipeline.preprocess_stages + [
        s for s in pipeline.reconstruction_branches if s.stage_type == "clutter"
    ]:
        op = _STAGE_ALIASES.get(st.op_name, st.op_name)
        if op not in BUILTIN_STAGES:
            entry = registry.get(op)
            if entry is None or entry.kind != "transform":
                errors.append(f"Unknown preprocessing stage '{st.op_name}'.")
            elif entry.manifest.requires_calibration_standards:
                errors.append(f"Stage '{op}' needs measured calibration standards; run it from Calibration.")
            elif entry.manifest.requires_domain == "time" and not has_time:
                errors.append(f"Stage '{op}' requires time_signals.")
        if op == "frequency_window":
            if not has_S:
                errors.append("Stage 'frequency_window' requires S-parameters.")
            if windowed:
                errors.append("Double spectral windowing blocked by Pipeline Guard.")
            windowed = True
            trace.append({"stage": op, "output_domain": "frequency (windowed)"})
        elif op in ("freq_background_sub", "time_background_sub"):
            if bg_subtracted:
                warnings.append(f"Stage '{op}' follows an earlier background subtraction (double subtraction risk).")
            if op == "time_background_sub" and not has_time:
                errors.append("Stage 'time_background_sub' requires time_signals.")
            bg_subtracted = True
            trace.append({"stage": op, "output_domain": "time" if "time" in op else "frequency"})
        elif op == "sparam_to_time":
            if not has_S:
                errors.append("Stage 'sparam_to_time' requires frequency-domain S-parameters.")
            has_time = True
            keep_c = st.params.get("keep_complex", True)
            has_phase = bool(keep_c)
            trace.append(
                {
                    "stage": op,
                    "output_domain": f"time ({'complex' if keep_c else 'envelope'}) [ch={dataset.n_channels}]",
                }
            )
        elif op == "hilbert_envelope":
            if not has_time:
                errors.append("Stage 'hilbert_envelope' requires time_signals.")
            has_phase = False
            trace.append({"stage": op, "output_domain": "time (envelope - phase stripped)"})
        elif op in ("time_gate", "pulse_compression", "svd_clutter"):
            if op != "svd_clutter" and not has_time:
                errors.append(f"Stage '{op}' requires time_signals.")
            trace.append({"stage": op, "output_domain": "time" if has_time else "frequency"})
        else:
            trace.append({"stage": op, "output_domain": "time" if has_time else "frequency"})

    recon_branches = [s for s in pipeline.reconstruction_branches if s.stage_type == "reconstruction"]
    if not recon_branches:
        errors.append("Pipeline must contain at least one reconstruction branch.")

    # Simulate virtual dataset domain state for compatibility check on each reconstruction branch
    sim_ds = dataset.copy()
    if has_time and sim_ds.time_signals is None and sim_ds.S is not None and sim_ds.frequencies is not None:
        try:
            sim_ds = sparam_to_time(sim_ds, mode="bandpass", pad_factor=4, keep_complex=has_phase)
        except ValueError as exc:  # e.g. a single frequency point
            errors.append(f"Frequency-to-time conversion is not possible: {exc}")
    if not has_phase and sim_ds.time_signals is not None:
        sim_ds = compute_hilbert_envelope(sim_ds)

    for br in recon_branches:
        if br.op_name not in registry:
            errors.append(f"Unknown reconstruction algorithm '{br.op_name}'.")
            continue
        comp = check_algorithm_compatibility(
            registry[br.op_name].manifest, sim_ds, context=_with_forward_model(context, sim_ds)
        )
        if not comp.can_run:
            errors.append(f"Branch '{br.op_name}' incompatible: {'; '.join(comp.reasons)}")
        warnings.extend(comp.warnings)
        trace.append({"stage": f"recon:{br.op_name}", "output_domain": "image [ny, nx]"})

    if len(recon_branches) > 1 and pipeline.fusion_method == "none":
        errors.append("Multiple reconstruction branches require an explicit fusion_method.")
    if len(recon_branches) > 1:
        trace.append({"stage": f"fusion:{pipeline.fusion_method}", "output_domain": "image [ny, nx]"})

    for post in pipeline.postprocess_stages:
        op = _STAGE_ALIASES.get(post.op_name, post.op_name)
        if op not in BUILTIN_POST and not (op in registry and registry[op].kind == "postprocess"):
            errors.append(f"Unknown post-processing stage '{post.op_name}'.")
            continue
        trace.append({"stage": f"post:{op}", "output_domain": "image (display only)" if op == "contrast_enhance" else "image"})

    return PipelineValidationReport(
        is_valid=(len(errors) == 0),
        stage_trace=trace,
        errors=errors,
        warnings=warnings,
    )


def execute_pipeline(
    pipeline: HybridPipeline,
    dataset: MWIDataset,
    domain: ImagingDomain,
    registry: dict[str, RegisteredAlgorithm],
    context: Optional[dict[str, Any]] = None,
) -> tuple[ReconstructionResult, list[ReconstructionResult], PipelineValidationReport]:
    """Validate and execute a HybridPipeline, returning (fused_result, branch_results, report)."""
    report = validate_pipeline(pipeline, dataset, registry, context=context)
    if not report.is_valid:
        raise ValueError("Invalid pipeline: " + " | ".join(report.errors))

    pipeline, _inserted = with_auto_ifft(pipeline, dataset, registry)
    ds = dataset.copy()
    for st in pipeline.preprocess_stages:
        op = _STAGE_ALIASES.get(st.op_name, st.op_name)
        p = st.params
        if op == "frequency_window":
            ds = apply_frequency_window(ds, **p)
        elif op == "freq_background_sub":
            ds = subtract_frequency_reference(ds, **p)
        elif op == "sparam_to_time":
            ds = sparam_to_time(ds, **p)
        elif op == "hilbert_envelope":
            ds = compute_hilbert_envelope(ds)
        elif op == "time_background_sub":
            ds = subtract_time_background(ds, **p)
        elif op == "time_gate":
            ds = apply_time_gate(ds, **p)
        elif op == "pulse_compression":
            ds = pulse_compression_matched_filter(ds, **p)
        elif op == "svd_clutter":
            from mwi_lab.algorithms.preprocessing.svd_clutter import svd_clutter_projection
            ds = svd_clutter_projection(ds, **p)
        elif op in registry and registry[op].kind == "transform":
            # Any registered preprocessing/calibration plugin can be a pipeline stage.
            ds = registry[op].runner(ds, **{**registry[op].default_params, **p})
        else:
            raise ValueError(f"Unknown pipeline stage '{st.op_name}'.")

    branch_results: list[ReconstructionResult] = []
    for br in pipeline.reconstruction_branches:
        if br.stage_type != "reconstruction":
            continue
        res = execute_algorithm(registry, br.op_name, ds, domain, params=br.params)
        branch_results.append(res)

    if len(branch_results) == 1:
        fused = branch_results[0]
    else:
        norms = [np.asarray(r.normalized_image, dtype=np.float64) for r in branch_results]
        method = pipeline.fusion_method
        if method == "mean":
            comb = np.mean(norms, axis=0)
        elif method == "weighted_sum":
            w = pipeline.fusion_weights or [1.0 / len(norms)] * len(norms)
            if len(w) != len(norms):
                raise ValueError("fusion_weights length must match number of reconstruction branches.")
            w_arr = np.asarray(w, dtype=np.float64)
            w_arr = w_arr / (np.sum(w_arr) + 1e-18)
            comb = sum(wi * ni for wi, ni in zip(w_arr, norms))
        elif method in ("product", "coherence_weighted"):
            comb = np.ones_like(norms[0])
            for ni in norms:
                comb = comb * np.maximum(ni, 0.0)
        elif method == "max":
            comb = np.max(norms, axis=0)
        elif method == "min":
            comb = np.min(norms, axis=0)
        else:
            raise ValueError(f"Unsupported fusion_method: {method}")

        fused = ReconstructionResult(
            algorithm_id=f"pipeline:{pipeline.name}",
            algorithm_name=f"Hybrid Pipeline ({pipeline.name})",
            image_shape=domain.grid_shape,
            grid_x=domain.x,
            grid_y=domain.y,
            intensity=np.maximum(comb, 0.0),
            runtime_s=sum(r.runtime_s for r in branch_results),
            peak_memory_mb=max(r.peak_memory_mb for r in branch_results),
            config={"fusion_method": method, "branches": [r.algorithm_id for r in branch_results]},
            processing_history=list(ds.processing_history) + [f"fuse({method})"],
        )
        fused.finalize_representations()

    measured = fused  # last image before any display-only stage: detection and metrics use it
    for post in pipeline.postprocess_stages:
        op_p = _STAGE_ALIASES.get(post.op_name, post.op_name)
        if op_p == "detect_targets":
            detect_targets(measured, domain, **post.params)
            fused.target_localization = measured.target_localization
        elif op_p == "contrast_enhance":
            fused = contrast_enhance(fused, **post.params)
        elif op_p in registry and registry[op_p].kind == "postprocess":
            fused = run_entry(registry, op_p, ds, domain, post.params, last_result=fused)
            if not fused.metadata.get("display_only"):
                measured = fused
        else:
            raise ValueError(f"Unknown post-processing stage '{post.op_name}'.")

    stamp_result(fused, dataset, domain)
    if fused is not measured and fused.metadata.get("display_only"):
        fused.metadata["metrics"] = evaluate_reconstruction(measured, domain, dataset=ds)
    return fused, branch_results, report


def save_pipeline(pipeline: HybridPipeline, path: str | Path) -> Path:
    """Serialize HybridPipeline to JSON or YAML."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "name": pipeline.name,
        "preprocess_stages": [vars(s) for s in pipeline.preprocess_stages],
        "reconstruction_branches": [vars(s) for s in pipeline.reconstruction_branches],
        "fusion_method": pipeline.fusion_method,
        "fusion_weights": pipeline.fusion_weights,
        "postprocess_stages": [vars(s) for s in pipeline.postprocess_stages],
    }
    if p.suffix.lower() in (".yml", ".yaml"):
        p.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    else:
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return p


def load_pipeline(path: str | Path) -> HybridPipeline:
    """Load HybridPipeline from JSON or YAML."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    data = yaml.safe_load(text) if p.suffix.lower() in (".yml", ".yaml") else json.loads(text)
    return HybridPipeline(
        name=data["name"],
        preprocess_stages=[PipelineStage(**s) for s in data.get("preprocess_stages", [])],
        reconstruction_branches=[PipelineStage(**s) for s in data.get("reconstruction_branches", [])],
        fusion_method=data.get("fusion_method", "none"),
        fusion_weights=data.get("fusion_weights", []),
        postprocess_stages=[PipelineStage(**s) for s in data.get("postprocess_stages", [])],
    )


def get_preset_pipelines() -> dict[str, HybridPipeline]:
    """Verified candidate hybrid presets (matching Section 12 of the prompt)."""
    return {
        "DAS + DMAS Weighted Fusion": HybridPipeline(
            name="DAS_DMAS_Fusion",
            preprocess_stages=[
                PipelineStage("preprocessing", "sparam_to_time", {"mode": "bandpass", "pad_factor": 8, "keep_complex": True})
            ],
            reconstruction_branches=[
                PipelineStage("reconstruction", "das", {}),
                PipelineStage("reconstruction", "dmas", {"filtered": False}),
            ],
            fusion_method="weighted_sum",
            fusion_weights=[0.4, 0.6],
            postprocess_stages=[PipelineStage("postprocessing", "detect_targets", {})],
        ),
        "Background Sub -> DAS": HybridPipeline(
            name="BgSub_DAS",
            preprocess_stages=[
                PipelineStage("preprocessing", "sparam_to_time", {"mode": "bandpass", "pad_factor": 8, "keep_complex": True}),
                PipelineStage("clutter", "time_background_sub", {"mode": "spatial_average"}),
            ],
            reconstruction_branches=[PipelineStage("reconstruction", "das", {})],
            fusion_method="none",
        ),
        "Time Gate -> Matched Filter -> Backprojection": HybridPipeline(
            name="Gate_MF_BPA",
            preprocess_stages=[
                PipelineStage("preprocessing", "sparam_to_time", {"mode": "bandpass", "pad_factor": 8, "keep_complex": True}),
                PipelineStage("clutter", "pulse_compression", {}),
            ],
            reconstruction_branches=[PipelineStage("reconstruction", "bpa", {})],
            fusion_method="none",
        ),
        "SVD Clutter Removal -> CF-DAS": HybridPipeline(
            name="SVD_CF_DAS",
            preprocess_stages=[
                PipelineStage("preprocessing", "sparam_to_time", {"mode": "bandpass", "pad_factor": 8, "keep_complex": True}),
                PipelineStage("clutter", "svd_clutter", {"n_clutter_components": 1, "domain_target": "time"}),
            ],
            reconstruction_branches=[PipelineStage("reconstruction", "cf_das", {})],
            fusion_method="none",
        ),
        "DAS x CF-DAS Coherence Product": HybridPipeline(
            name="DAS_CF_Product",
            preprocess_stages=[
                PipelineStage("preprocessing", "sparam_to_time", {"mode": "bandpass", "pad_factor": 8, "keep_complex": True})
            ],
            reconstruction_branches=[
                PipelineStage("reconstruction", "das", {}),
                PipelineStage("reconstruction", "cf_das", {}),
            ],
            fusion_method="product",
        ),
        "Guided: SVD Clutter -> CF-DAS -> CLEAN Deconvolution": HybridPipeline(
            name="Guided_SVD_CFDAS_CLEAN",
            preprocess_stages=[
                PipelineStage("preprocessing", "sparam_to_time", {"mode": "bandpass", "pad_factor": 8, "keep_complex": True}),
                PipelineStage("clutter", "svd_clutter", {"n_clutter_components": 1, "domain_target": "time"}),
            ],
            reconstruction_branches=[
                PipelineStage("reconstruction", "cf_das", {}),
            ],
            fusion_method="none",
            postprocess_stages=[
                PipelineStage("postprocessing", "richardson_lucy_clean", {}),
            ],
        ),
    }


def get_multistatic_presets() -> dict[str, HybridPipeline]:
    """Presets with a regularized inverse branch: they need multistatic data.

    The inverse solver outputs an image, so it cannot feed DAS; the two run as parallel
    branches and their images are fused.
    """
    return {
        "Guided: Tikhonov fused with DAS -> Contrast Enhance": HybridPipeline(
            name="Guided_Tikhonov_DAS_Contrast",
            preprocess_stages=[
                PipelineStage("preprocessing", "sparam_to_time", {"mode": "bandpass", "pad_factor": 8, "keep_complex": True}),
                PipelineStage("clutter", "time_background_sub", {"mode": "spatial_average"}),
            ],
            reconstruction_branches=[
                PipelineStage("reconstruction", "born_tikhonov", {}),
                PipelineStage("reconstruction", "das", {}),
            ],
            fusion_method="weighted_sum",
            fusion_weights=[0.5, 0.5],
            postprocess_stages=[
                PipelineStage("postprocessing", "contrast_enhance", {"sigma": 1.2, "contrast_gain": 1.5}),
                PipelineStage("postprocessing", "detect_targets", {}),
            ],
        ),
        "Guided: TV fused with DMAS -> Otsu Mask": HybridPipeline(
            name="Guided_TV_DMAS_Otsu",
            preprocess_stages=[
                PipelineStage("preprocessing", "sparam_to_time", {"mode": "bandpass", "pad_factor": 8, "keep_complex": True}),
            ],
            reconstruction_branches=[
                PipelineStage("reconstruction", "tv_regularization", {}),
                PipelineStage("reconstruction", "dmas", {"filtered": False}),
            ],
            fusion_method="product",
            postprocess_stages=[
                PipelineStage("postprocessing", "adaptive_otsu", {}),
            ],
        ),
    }
