"""Auto-discovering algorithm registry.

Every ``*.py`` file (not starting with ``_``) inside the lane packages below is an algorithm plugin
that exposes ``SPEC``, ``PARAMS``, ``KIND`` and one entry function (see ``_core/spec.py``).
Adding an algorithm = dropping a new file into the right folder. Nothing here needs editing.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
import importlib
import logging
import pkgutil
from types import ModuleType
import numpy as np
from scipy.ndimage import binary_erosion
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


def check_input(entry: RegisteredAlgorithm, ds: MWIDataset) -> MWIDataset:
    """Stop on data no algorithm can use, and return `ds` with ascending frequencies.

    One NaN spreads through every sum and leaves a blank or wrong image without any error, so it is
    caught here once for all algorithms.
    """
    lane = entry.manifest.requires_domain
    named = {"S-parameters": ds.S if lane != "time" else None,
             "time signals": ds.time_signals if lane != "frequency" else None}
    for name, arr in named.items():
        if arr is None:
            continue
        bad = ~np.isfinite(arr)
        if bad.any():
            first = np.argwhere(bad)[0]
            where = (f"Tx {first[0] + 1}, Rx {first[1] + 1}, frequency point {first[2] + 1}" if arr.ndim == 3
                     else f"channel {first[0] + 1}, sample {first[-1] + 1}")
            raise ValueError(f"The {name} contain {int(bad.sum())} invalid values (NaN or infinite), first at {where}.")
        if (entry.kind == "image" or entry.manifest.role == "calibration") and arr.size and not arr.any():
            raise ValueError(f"The {name} are all zero, so there is nothing to work with.")
    if ds.antenna_positions is not None and not np.all(np.isfinite(ds.antenna_positions)):
        raise ValueError("The antenna positions contain invalid values (NaN or infinite).")
    f = ds.frequencies
    if ds.S is not None and f is not None and f.size == ds.S.shape[-1] and f.size > 1 and np.any(np.diff(f) < 0):
        order = np.argsort(f, kind="stable")
        ref = ds.reference_S
        ds = replace(ds, frequencies=f[order], S=ds.S[..., order],
                     reference_S=ref[..., order] if ref is not None and ref.shape[-1] == f.size else ref)
    return ds


@contextmanager
def _plain_errors(entry: RegisteredAlgorithm) -> Iterator[None]:
    """Linear-algebra failures say what to change instead of 'Singular matrix'."""
    try:
        yield
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            f"{entry.manifest.name} has no stable solution with these settings ({exc}). "
            "Increase the loading or regularization setting, or use fewer frequencies."
        ) from exc


def _check_output(entry: RegisteredAlgorithm, out: Any) -> Any:
    names = {"image": ("intensity",), "postprocess": ("intensity",), "transform": ("S", "time_signals")}.get(entry.kind, ())
    for name in names:
        arr = getattr(out, name, None)
        if arr is not None and not np.all(np.isfinite(arr)):
            raise ValueError(f"{entry.manifest.name} gave invalid numbers with these settings. Reset the settings and try again.")
    return out


def _flag_useless(entry: RegisteredAlgorithm, result: ReconstructionResult, domain: ImagingDomain) -> None:
    """A picture that shows nothing says so and why; otherwise it looks like a result."""
    img = np.asarray(result.intensity, dtype=np.float64)
    inside = domain.get_phantom_mask()
    if img.shape != inside.shape or not inside.any():
        inside = np.ones(img.shape, dtype=bool)
    top = float(img[inside].max()) if img.size else 0.0
    reason = None
    if top <= 0.0 or float(np.ptp(img[inside])) <= 1e-9 * top:
        reason = f"The picture is blank: {entry.manifest.name} found nothing that explains this scan. Try Quick Image or other settings."
    elif img.ndim == 2:
        core = binary_erosion(inside, iterations=2)
        if core.any() and not np.any(img[core] >= 0.5 * top):
            reason = "The picture is bright only at its edge: the target may lie outside it, or εr or the antenna positions are wrong."
        elif core.any() and not np.any(img[core] >= top):
            result.warnings.append("The brightest spot touches the edge of the picture. The target may lie outside: enlarge the grid.")
    if reason is not None:
        result.metadata["failed_reason"] = reason
        result.warnings.append(reason)


def execute_algorithm(
    registry: dict[str, RegisteredAlgorithm],
    algorithm_id: str,
    dataset: MWIDataset,
    domain: ImagingDomain,
    params: dict[str, Any] | None = None,
    task_context: Any = None,
) -> ReconstructionResult:
    """Run an image-producing algorithm (KIND == 'image') with runtime/memory profiling."""
    if algorithm_id not in registry:
        raise KeyError(f"Algorithm '{algorithm_id}' is not registered.")
    entry = registry[algorithm_id]
    if entry.kind != "image":
        raise TypeError(
            f"'{algorithm_id}' is a {entry.kind!r} algorithm, not an imaging one; use run_entry() instead."
        )
    dataset = check_input(entry, dataset)
    call_params = validate_params(entry, params)
    if task_context is not None:
        import inspect
        sig = inspect.signature(entry.runner)
        if "task_context" in sig.parameters:
            call_params["task_context"] = task_context
    with _plain_errors(entry):
        result = profile_execution(entry.runner, dataset, domain, **call_params)
    result = _check_output(entry, result)
    _flag_useless(entry, result, domain)
    return result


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
        with _plain_errors(entry):
            out = _check_output(entry, entry.runner(last_result, domain, **p))
        if isinstance(out, ReconstructionResult) and np.shape(out.intensity) != tuple(domain.grid_shape):
            raise ValueError(
                f"'{algorithm_id}' returned an image of shape {np.shape(out.intensity)}, expected {tuple(domain.grid_shape)}."
            )
        return out
    dataset = check_input(entry, dataset)
    with _plain_errors(entry):
        return _check_output(entry, entry.runner(dataset, **p))
