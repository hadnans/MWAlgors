"""Phase 6.1 tests: Auto Image engine edge cases and evidence grading."""

from __future__ import annotations

import numpy as np
import pytest

from mwi_lab.algorithms.registry import build_algorithm_registry
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.experiments.manager import ExperimentManager
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.pipelines.auto_image import auto_image
from mwi_lab.synthetic.hard_cases import HardCase, simulate


def test_auto_image_produces_picture_grade_and_steps():
    pair = simulate(HardCase(noise=0.02, n_freq=21), seed=4, targets=[(0.02, 0.01, 1.0)])
    ds = pair.target
    ds.metadata["eps_confirmed"] = True
    domain = ImagingDomain(x_range=(-0.05, 0.05), y_range=(-0.05, 0.05), nx=25, ny=25, phantom_radius_m=0.047)
    reg = build_algorithm_registry()
    mgr = ExperimentManager(reg)

    out = auto_image(ds, reg, mgr, domain, run_extras=True)
    assert out.record is not None
    assert out.grade in ("supported", "weak", "not supported")
    assert any(s.op == "image" for s in out.steps)
    assert len(out.candidates) >= 1


def test_auto_image_skips_nan_channel_and_rejects_all_zero():
    pair = simulate(HardCase(noise=0.02, n_freq=21), seed=5, targets=[(0.02, 0.01, 1.0)])
    ds = pair.target.copy()
    t0, r0 = ds.tx_rx_pairs[0]
    ds.S[t0, r0, :] = np.nan
    domain = ImagingDomain(x_range=(-0.05, 0.05), y_range=(-0.05, 0.05), nx=21, ny=21, phantom_radius_m=0.047)
    reg = build_algorithm_registry()
    mgr = ExperimentManager(reg)

    out = auto_image(ds, reg, mgr, domain, run_extras=False)
    assert any("dead/non-finite" in r for r in out.reasons)
    assert np.all(np.isfinite(out.record.result.intensity))

    # All-zero scan raises a clear ValueError
    z_ds = MWIDataset(
        S=np.zeros((4, 4, 11), dtype=np.complex128),
        frequencies=np.linspace(2e9, 4e9, 11),
        tx_rx_pairs=np.array([[0, 1], [0, 2]], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="no usable signal"):
        auto_image(z_ds, reg, mgr, domain, run_extras=False)
