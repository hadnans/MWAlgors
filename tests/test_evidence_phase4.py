"""Phase 4.2 and 4.3 tests: multi-target iterative echo removal, sham test, and family agreement."""

from __future__ import annotations

import numpy as np

from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.metrics.evidence import (
    apply_sham_test,
    assess_evidence,
    assess_multiple_targets,
    family_agreement,
)
from mwi_lab.preprocessing.reference import subtract_background
from mwi_lab.synthetic.hard_cases import HardCase, simulate


def test_multi_target_finds_two_targets_and_stops_on_noise():
    pair = simulate(
        HardCase(noise=0.01, n_freq=31),
        seed=7,
        targets=[(0.022, 0.005, 1.0), (-0.018, -0.012, 0.85)],
    )
    ds = subtract_background(pair.target, "empty_reference")
    domain = ImagingDomain(x_range=(-0.05, 0.05), y_range=(-0.05, 0.05), nx=33, ny=33, phantom_radius_m=0.047)
    found = assess_multiple_targets(ds, domain, eps_confirmed=True, scrambles=120, max_targets=3)
    supported = [e for e in found if e.grade == "supported"]
    assert len(supported) == 2
    d0 = min(
        np.hypot(e.x_m - 0.022, e.y_m - 0.005)
        for e in supported
    )
    d1 = min(
        np.hypot(e.x_m + 0.018, e.y_m + 0.012)
        for e in supported
    )
    assert d0 < 0.012 and d1 < 0.012


def test_sham_test_caps_grade_when_empty_repeat_is_stronger():
    pair_weak = simulate(HardCase(noise=0.01, n_freq=31), seed=1, targets=[(0.02, 0.01, 0.5)])
    pair_strong = simulate(HardCase(noise=0.01, n_freq=31), seed=2, targets=[(0.02, 0.01, 1.0)])
    domain = ImagingDomain(x_range=(-0.05, 0.05), y_range=(-0.05, 0.05), nx=33, ny=33, phantom_radius_m=0.047)
    ev = assess_evidence(pair_weak.target, domain, eps_confirmed=True, scrambles=80)
    capped = apply_sham_test(ev, pair_weak.target, pair_strong.target, domain)
    assert capped.grade == "not supported"


def test_family_agreement_counts_independent_families():
    res = family_agreement(
        (0.020, 0.010),
        {
            "delay_and_sum": (0.021, 0.009),
            "capon": (0.019, 0.012),
            "subspace": (-0.030, 0.000),
            "linear_inverse": (0.022, 0.011),
        },
        tol_m=0.010,
    )
    assert res["n_agree"] == 3 and res["n_families"] == 4
