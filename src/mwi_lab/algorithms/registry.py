"""Auto-discovering algorithm registry.

Every ``*.py`` file (not starting with ``_``) inside the lane packages below is an algorithm plugin
that exposes ``SPEC``, ``PARAMS``, ``KIND`` and one entry function (see ``_core/spec.py``).
Adding an algorithm = dropping a new file into the right folder. Nothing here needs editing.
"""

from __future__ import annotations

import importlib
import logging
import pkgutil
from types import ModuleType
import numpy as np
from typing import Any

from mwi_lab.algorithms._core.spec import LANES, ROLES, ParamSpec, default_params_from
from mwi_lab.algorithms.base import RegisteredAlgorithm, profile_execution
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain

log = logging.getLogger(__name__)

#: Lane / role packages scanned for plugins (display order follows LANES / ROLES, not this list).
PLUGIN_PACKAGES: list[str] = [
    "time_domain",
    "frequency_domain",
    "multistatic",
    "regularized_inverse",
    "nonlinear_inverse",
    "preprocessing",
    "calibration",
    "postprocessing",
    "features",
    "learned",
    "detection",
    "uncertainty",
    "temporal",
    "design",
    "quality",
]

#: Entry-function name per KIND.
ENTRY_FUNCTION = {
    "image": "run",
    "transform": "apply",
    "analysis": "analyze",
    "postprocess": "process",
    "unavailable": "apply",
}

#: Modules that failed to import or validate (shown in the GUI log instead of crashing the app).
DISCOVERY_ERRORS: dict[str, str] = {}


def _iter_plugin_modules() -> list[ModuleType]:
    mods: list[ModuleType] = []
    for pkg_name in PLUGIN_PACKAGES:
        full = f"mwi_lab.algorithms.{pkg_name}"
        try:
            pkg = importlib.import_module(full)
        except Exception as exc:  # noqa: BLE001 - a broken folder must not break the app
            DISCOVERY_ERRORS[full] = repr(exc)
            log.error("Algorithm package %s failed to import: %s", full, exc)
            continue
        for info in pkgutil.iter_modules(pkg.__path__):
            if info.name.startswith("_") or info.ispkg:
                continue
            name = f"{full}.{info.name}"
            try:
                mods.append(importlib.import_module(name))
            except Exception as exc:  # noqa: BLE001
                DISCOVERY_ERRORS[name] = repr(exc)
                log.error("Algorithm plugin %s failed to import: %s", name, exc)
    return mods


def _entry_from_module(mod: ModuleType) -> RegisteredAlgorithm:
    spec = getattr(mod, "SPEC", None)
    if spec is None:
        raise AttributeError("missing SPEC")
    kind = getattr(mod, "KIND", "image")
    if kind not in ENTRY_FUNCTION:
        raise ValueError(f"unknown KIND {kind!r}")
    fn = getattr(mod, ENTRY_FUNCTION[kind], None)
    if fn is None:
        raise AttributeError(f"KIND={kind!r} requires a function named {ENTRY_FUNCTION[kind]}()")
    params: list[ParamSpec] = list(getattr(mod, "PARAMS", []))
    if spec.input_lane not in LANES:
        raise ValueError(f"unknown input_lane {spec.input_lane!r}")
    if spec.role not in ROLES:
        raise ValueError(f"unknown role {spec.role!r}")
    if kind == "unavailable" and spec.implementation_status == "implemented":
        raise ValueError("KIND='unavailable' cannot have implementation_status='implemented'")
    return RegisteredAlgorithm(
        manifest=spec,
        runner=fn,
        default_params=default_params_from(params),
        params=params,
        kind=kind,
        module=mod.__name__,
        psf_theory=getattr(mod, "psf_theory", None),
    )


def _sort_key(entry: RegisteredAlgorithm) -> tuple[int, int, int, str]:
    m = entry.manifest
    lane_i = list(LANES).index(m.input_lane) if m.input_lane in LANES else 99
    role_i = list(ROLES).index(m.role) if m.role in ROLES else 99
    return (role_i, lane_i, m.original_number or 999, m.algorithm_id)


def build_algorithm_registry() -> dict[str, RegisteredAlgorithm]:
    """Discover every algorithm plugin and return ``{algorithm_id: RegisteredAlgorithm}``."""
    entries: list[RegisteredAlgorithm] = []
    for mod in _iter_plugin_modules():
        try:
            entries.append(_entry_from_module(mod))
        except Exception as exc:  # noqa: BLE001
            DISCOVERY_ERRORS[mod.__name__] = repr(exc)
            log.error("Algorithm plugin %s is invalid: %s", mod.__name__, exc)
    reg: dict[str, RegisteredAlgorithm] = {}
    for e in sorted(entries, key=_sort_key):
        aid = e.manifest.algorithm_id
        if aid in reg:
            DISCOVERY_ERRORS[e.module] = f"duplicate algorithm_id {aid!r} (also in {reg[aid].module})"
            log.error(DISCOVERY_ERRORS[e.module])
            continue
        reg[aid] = e
    return reg


def validate_params(entry: RegisteredAlgorithm, params: dict[str, Any] | None) -> dict[str, Any]:
    """Merge defaults + user params and coerce/check each known parameter against its ParamSpec."""
    merged = dict(entry.default_params)
    if params:
        merged.update(params)
    specs = {p.name: p for p in entry.params}
    for k, v in list(merged.items()):
        if k in specs:
            merged[k] = specs[k].validate(v)
    return merged


def execute_algorithm(
    registry: dict[str, RegisteredAlgorithm],
    algorithm_id: str,
    dataset: MWIDataset,
    domain: ImagingDomain,
    params: dict[str, Any] | None = None,
) -> ReconstructionResult:
    """Run an image-producing algorithm (KIND == 'image') with runtime/memory profiling."""
    if algorithm_id not in registry:
        raise KeyError(f"Algorithm '{algorithm_id}' is not registered.")
    entry = registry[algorithm_id]
    if entry.kind != "image":
        raise TypeError(
            f"'{algorithm_id}' is a {entry.kind!r} algorithm, not an imaging one; use run_entry() instead."
        )
    return profile_execution(entry.runner, dataset, domain, **validate_params(entry, params))


def run_entry(
    registry: dict[str, RegisteredAlgorithm],
    algorithm_id: str,
    dataset: MWIDataset,
    domain: ImagingDomain | None = None,
    params: dict[str, Any] | None = None,
    last_result: ReconstructionResult | None = None,
) -> Any:
    """Run any algorithm kind. Returns a ReconstructionResult, an MWIDataset or an analysis dict."""
    entry = registry[algorithm_id]
    p = validate_params(entry, params)
    if entry.kind == "image":
        if domain is None:
            raise ValueError("Imaging algorithms need an ImagingDomain.")
        return execute_algorithm(registry, algorithm_id, dataset, domain, p)
    if entry.kind == "postprocess":
        if last_result is None or domain is None:
            raise ValueError(f"'{algorithm_id}' post-processes an image: run an imaging algorithm first.")
        out = entry.runner(last_result, domain, **p)
        if isinstance(out, ReconstructionResult) and np.shape(out.intensity) != tuple(domain.grid_shape):
            raise ValueError(
                f"'{algorithm_id}' returned an image of shape {np.shape(out.intensity)}, expected {tuple(domain.grid_shape)}."
            )
        return out
    return entry.runner(dataset, **p)
