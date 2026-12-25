"""Phase 7 tests: simulation-based algorithm ranking (7.1) and what-to-measure-next advice (7.2)."""

from __future__ import annotations

from mwi_lab.algorithms.registry import build_algorithm_registry
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.recommender.simulate import rank_by_simulation, what_to_measure_next
from mwi_lab.synthetic.hard_cases import HardCase, simulate


def test_rank_by_simulation_returns_sorted_ranks_and_reasons():
    pair = simulate(HardCase(noise=0.03, n_freq=21), seed=0, targets=[(0.02, 0.01, 1.0)])
    domain = ImagingDomain(x_range=(-0.05, 0.05), y_range=(-0.05, 0.05), nx=21, ny=21, phantom_radius_m=0.047)
    reg = build_algorithm_registry()

    ranks = rank_by_simulation(pair.target, reg, domain, algorithms=("robust_image", "bpa"), n_scans=4, noise=0.03)
    assert len(ranks) == 2
    assert ranks[0].hit_rate >= ranks[1].hit_rate
    assert "of 4 simulated scans" in ranks[0].reason


def test_what_to_measure_next_returns_ranked_advice():
    pair = simulate(HardCase(noise=0.05, n_freq=21), seed=1, targets=[(0.02, 0.01, 1.0)])
    domain = ImagingDomain(x_range=(-0.05, 0.05), y_range=(-0.05, 0.05), nx=21, ny=21, phantom_radius_m=0.047)
    reg = build_algorithm_registry()

    advice = what_to_measure_next(pair.target, reg, domain, algorithm="robust_image", n_scans=3, noise=0.05)
    assert len(advice) == 3
    assert advice[0]["gain_pts"] >= advice[1]["gain_pts"]
    assert "hits" in advice[0]["advice"]
