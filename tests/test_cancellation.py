"""Phase 3.2 test: cooperative cancellation stops nonlinear solvers promptly."""

from __future__ import annotations

import time

import numpy as np
import pytest

from mwi_lab.algorithms.registry import build_algorithm_registry, execute_algorithm
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.synthetic.forward_2d import simulate_2d_dielectric_phantom


class _CancelAfter:
    def __init__(self, limit: int = 1) -> None:
        self.limit = limit
        self.calls = 0

    def check_cancelled(self) -> None:
        self.calls += 1
        if self.calls >= self.limit:
            raise InterruptedError("cancelled")


@pytest.mark.parametrize("algo_id", ["csi", "mr_gni", "level_set"])
def test_nonlinear_solver_stops_on_cancel(algo_id: str):
    domain = ImagingDomain(x_range=(-0.04, 0.04), y_range=(-0.04, 0.04), nx=15, ny=15, phantom_radius_m=0.038)
    ds, _, _ = simulate_2d_dielectric_phantom(
        domain=domain,
        n_antennas=12,
        radius_m=0.08,
        frequencies_hz=np.array([2.5e9, 3.5e9]),
        inclusion_center=(0.012, -0.010),
        inclusion_radius_m=0.010,
        inclusion_chi=0.5 - 0.05j,
        snr_db=40.0,
    )
    reg = build_algorithm_registry()
    ctx = _CancelAfter(limit=1)
    t0 = time.perf_counter()
    with pytest.raises(InterruptedError):
        execute_algorithm(reg, algo_id, ds, domain, params={"n_iter": 50}, task_context=ctx)
    assert time.perf_counter() - t0 < 2.0
    assert ctx.calls == 1
