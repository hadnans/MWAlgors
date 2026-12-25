"""Guided chaining: dataset steps (0..n) -> one image former -> image post-processing (0..n).

Compatibility is always checked against the current intermediate data, so only steps that
can actually run next are enabled. Qt-free.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from mwi_lab.algorithms.registry import RegisteredAlgorithm, run_entry
from mwi_lab.core.compatibility import check_algorithm_compatibility
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.core.fingerprint import dataset_fingerprint, stamp_result
from mwi_lab.experiments.manager import ExperimentManager
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.pipelines.builder import HybridPipeline, PipelineStage, contrast_enhance
from mwi_lab.postprocessing.blobs import detect_targets
from mwi_lab.preprocessing.time_conversion import AUTO_TIME_SETTINGS, sparam_to_time

_IFFT = AUTO_TIME_SETTINGS
_BUILTIN_NAMES = {"contrast_enhance": "Contrast enhance (display only)", "detect_targets": "Detect targets"}
#: Headings for the kinds of a step, in the order of a chain.
KIND_HEADINGS = {
    "transform": "Clean the signals", "image": "Make an image", "postprocess": "Work on the image", "analysis": "Measure",
}


def grouped_options(options: list["ChainOption"]) -> list[tuple[str, list["ChainOption"]]]:
    """`options` under readable headings; steps that cannot run now come last, together."""
    groups = [(head, [o for o in options if o.enabled and o.kind == kind]) for kind, head in KIND_HEADINGS.items()]
    groups.append(("Other", [o for o in options if o.enabled and o.kind not in KIND_HEADINGS]))
    groups.append(("Not possible now", [o for o in options if not o.enabled]))
    return [(head, group) for head, group in groups if group]


@dataclass
class ChainOption:
    id: str
    name: str
    kind: str  # transform | image | postprocess | analysis
    enabled: bool
    reason: str = ""


class ChainSession:
    """One interactive chain on a copy of `dataset`; the caller's data is never changed."""

    def __init__(
        self,
        registry: dict[str, RegisteredAlgorithm],
        dataset: MWIDataset,
        domain: ImagingDomain,
        context: Optional[dict[str, Any]] = None,
        manager: Optional[ExperimentManager] = None,
        result: Optional[ReconstructionResult] = None,
    ) -> None:
        self.registry = registry
        self.source = dataset
        self.domain = domain
        self.context = dict(context or {})
        if "has_forward_model" not in self.context:
            self.context["has_forward_model"] = (
                dataset.S is not None and dataset.antenna_positions is not None and dataset.frequencies is not None
            )
            self.context["forward_model_kind"] = "homogeneous"
        self.manager = manager or ExperimentManager(registry)
        self.dataset = dataset
        self.result = result  # an existing image: only post-processing is left
        self.record: Any = None
        self.analysis: Optional[dict[str, Any]] = None
        self.stages: list[PipelineStage] = []
        self._undo: list[tuple[MWIDataset, Optional[ReconstructionResult], Any, int]] = []

    # ---- what can run next ----
    def _check(self, entry: RegisteredAlgorithm) -> tuple[bool, str]:
        m = entry.manifest
        if m.requires_calibration_standards:
            return False, "Needs measured calibration standards (use the calibration dialog)."
        comp = check_algorithm_compatibility(m, self.dataset, context=self.context)
        if comp.can_run:
            return True, "; ".join(comp.warnings)
        ds = self.dataset
        if (
            ds.time_signals is None
            and ds.S is not None
            and ds.frequencies is not None
            and comp.reasons
            and all("time_signals" in r for r in comp.reasons)
        ):
            return True, "s(t) is computed from S(f) first."
        return False, "; ".join(comp.reasons)

    def options(self) -> list[ChainOption]:
        out: list[ChainOption] = []
        for aid, entry in self.registry.items():
            kind = entry.kind
            if kind == "postprocess":
                ok = self.result is not None
                out.append(ChainOption(aid, entry.manifest.name, kind, ok, "" if ok else "Run an imaging step first."))
            elif kind in ("transform", "image", "analysis"):
                if kind != "analysis" and self.result is not None:
                    ok, why = False, "An image already exists; only post-processing can follow."
                else:
                    ok, why = self._check(entry)
                out.append(ChainOption(aid, entry.manifest.name, kind, ok, why))
        for aid, name in _BUILTIN_NAMES.items():
            ok = self.result is not None
            out.append(ChainOption(aid, name, "postprocess", ok, "" if ok else "Run an imaging step first."))
        return out

    # ---- run ----
    def run_step(self, aid: str, params: Optional[dict[str, Any]] = None) -> Any:
        option = next((o for o in self.options() if o.id == aid), None)
        if option is None:
            raise ValueError(f"Unknown step '{aid}'.")
        if not option.enabled:
            raise ValueError(f"'{aid}' cannot run now: {option.reason}")
        params = dict(params or {})
        state = (self.dataset, self.result, self.record, len(self.stages))

        ds = self.dataset
        entry = self.registry.get(aid)
        added: list[PipelineStage] = []
        if entry is not None and entry.manifest.requires_domain == "time" and ds.time_signals is None:
            ds = sparam_to_time(ds, **_IFFT)
            added.append(PipelineStage("preprocessing", "sparam_to_time", dict(_IFFT)))

        out: Any
        if option.kind == "analysis":
            self.analysis = run_entry(self.registry, aid, ds, self.domain, params)
            return self.analysis
        if option.kind == "transform":
            out = run_entry(self.registry, aid, ds, self.domain, params)
            ds = out
            added.append(PipelineStage("preprocessing", aid, params))
        elif option.kind == "image":
            self.record = self.manager.run_and_record(ds, self.domain, aid, params=params, context=self.context)
            out = self.result = self.record.result
            # The chain works on a copy of `source`: that is the data the image belongs to.
            self.result.metadata["dataset_hash"] = dataset_fingerprint(self.source)
            added.append(PipelineStage("reconstruction", aid, params))
        else:
            assert self.result is not None
            if aid == "contrast_enhance":
                out = contrast_enhance(self.result, **params)
            elif aid == "detect_targets":
                out = self.result
                detect_targets(out, self.domain, **params)
            else:
                out = run_entry(self.registry, aid, ds, self.domain, params, last_result=self.result)
            if out is not self.result and not out.metadata:
                stamp_result(out, self.source, self.domain)
            self.result = out
            added.append(PipelineStage("postprocessing", aid, params))

        self.dataset = ds
        self.stages.extend(added)
        self._undo.append(state)
        return out

    def undo(self) -> bool:
        if not self._undo:
            return False
        self.dataset, self.result, self.record, n = self._undo.pop()
        del self.stages[n:]
        return True

    def to_pipeline(self, name: str = "Guided_chain") -> HybridPipeline:
        return HybridPipeline(
            name=name,
            preprocess_stages=[s for s in self.stages if s.stage_type == "preprocessing"],
            reconstruction_branches=[s for s in self.stages if s.stage_type == "reconstruction"],
            fusion_method="none",
            postprocess_stages=[s for s in self.stages if s.stage_type == "postprocessing"],
        )
