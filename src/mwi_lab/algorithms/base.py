"""Registry entry type, runtime/memory profiler (delay helpers live in ``_core/delays.py``)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional
import time
import tracemalloc
import numpy as np

from mwi_lab.core.compatibility import AlgorithmManifest
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain


@dataclass
class RegisteredAlgorithm:
    manifest: AlgorithmManifest
    runner: Callable[..., Any]
    default_params: dict[str, Any]
    params: list[Any] = field(default_factory=list)  # list[ParamSpec]
    kind: str = "image"  # image | transform | analysis | unavailable
    module: str = ""
    psf_theory: Optional[Callable[..., dict[str, Any]]] = None


def profile_execution(fn: Callable[..., ReconstructionResult], *args: Any, **kwargs: Any) -> ReconstructionResult:
    """Execute an algorithm function while measuring wall-clock runtime and peak memory."""
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        res = fn(*args, **kwargs)
    finally:
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    res.runtime_s = float(time.perf_counter() - t0)
    res.peak_memory_mb = float(peak / (1024.0 * 1024.0))
    return res


# Re-exported for backward compatibility (old import path).
from mwi_lab.algorithms._core.delays import (  # noqa: E402,F401
    compute_bistatic_delays,
    interpolate_traces_at_delays,
)
