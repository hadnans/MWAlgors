"""The evidence grade: right on clear scans, silent on empty ones, and never better than the data allow."""

from pathlib import Path

import numpy as np
import pytest

from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.geometry.lengths import array_positions
from mwi_lab.metrics.evidence import assess_evidence, grade, permittivity_range, spot_evidence
from mwi_lab.synthetic.hard_cases import HardCase, simulate

DOMAIN = ImagingDomain(x_range=(-0.05, 0.05), y_range=(-0.05, 0.05), nx=41, ny=41, phantom_radius_m=0.047)
REAL = Path(__file__).resolve().parents[1] / "Test_data" / "VNA_measurement 3 Dec"


def off_target(e, ds):
    return min(np.hypot(e.x_m - t["x"], e.y_m - t["y"]) for t in ds.ground_truth["targets"])


def test_rule():
    assert grade(0.01, 0.8, 7, False) == "supported"
    assert grade(0.02, 1.0, 28, True) == "weak"
    assert grade(0.06, 1.0, 28, True) == "not supported"
    assert grade(0.001, 0.79, 28, True) == "not supported"
    assert grade(0.001, 1.0, 6, False) == "weak" and grade(0.001, 1.0, 6, True) == "supported"
    assert grade(0.001, 1.0, 28, True, subtracted=False) == "weak"


@pytest.mark.parametrize("case", ["clean", "low_snr", "wrong_eps", "drifted", "two_targets"])
def test_clear_scans_are_supported_at_the_target(case):
    ds = simulate(case, seed=1).target
    e = assess_evidence(ds, DOMAIN)
    assert e.grade == "supported" and off_target(e, ds) <= 0.010
    assert e.sentence.startswith("Supported:") and f"of {e.n_paths} paths agree" in e.sentence
    assert e.as_dict()["sentence"] == e.sentence


def test_empty_scans_are_rarely_supported_and_targets_are_right():
    empties = [
        simulate(HardCase(n_targets=0, paths=p, drift=d, changed_echoes=1.0), seed=s).target
        for p in ("7", "15", "28") for d in (0.0, 1.0) for s in range(4)
    ]
    assert sum(assess_evidence(ds, DOMAIN).grade == "supported" for ds in empties) <= 2
    hits = [simulate(HardCase(paths=p, changed_echoes=0.5), seed=s).target for p in ("7", "15", "28") for s in range(4)]
    graded = [(assess_evidence(ds, DOMAIN), ds) for ds in hits]
    good = [off_target(e, ds) for e, ds in graded if e.grade == "supported"]
    assert len(good) >= 8 and max(good) <= 0.010


def test_both_directions_count_once():
    one = simulate(HardCase(paths="28"), seed=2).target
    both = one.copy()
    both.tx_rx_pairs = np.vstack([one.tx_rx_pairs, one.tx_rx_pairs[:, ::-1]])
    a, b = assess_evidence(one, DOMAIN), assess_evidence(both, DOMAIN)
    assert a.n_paths == b.n_paths == 28 and a.p == b.p


def test_without_an_empty_scan_at_most_weak():
    ds = simulate(HardCase(direct=0.0, static_echoes=0.0, has_reference=False), seed=1).target
    e = assess_evidence(ds, DOMAIN)
    assert e.p <= 0.01 and e.grade == "weak" and "No empty scan" in e.sentence


def test_three_paths_need_a_confirmed_medium():
    ds = simulate(HardCase(paths="3", noise=0.01), seed=11).target
    searched, known = assess_evidence(ds, DOMAIN), assess_evidence(ds, DOMAIN, eps_confirmed=True)
    assert searched.p <= 0.01 and searched.grade == "weak" and "medium is confirmed" in searched.sentence
    assert known.p <= 0.01 and known.grade == "supported"


def test_equal_paths_with_random_phases_are_chance():
    rng = np.random.default_rng(5)
    points = np.column_stack([np.arange(200) * 1e-3, np.zeros(200)])
    p = [spot_evidence([np.exp(2j * np.pi * rng.random((200, 12)))], points, 0.01, 200, s)[0] for s in range(40)]
    assert np.mean(np.array(p) <= 0.05) <= 0.2 and np.median(p) > 0.2


def test_permittivity_range_stays_physical():
    assert min(permittivity_range(1.0)) == 1.0 and max(permittivity_range(1.0)) == 2.0
    assert permittivity_range(10.0)[0] == 5.0 and len(permittivity_range(10.0)) == 13


@pytest.mark.skipif(not REAL.is_dir(), reason="the measured scan is not on this computer")
@pytest.mark.parametrize("target, empty", [("Phantom_Metal", "Phantom_Beaker"), ("Phantom_Beaker", "EmptyBeakerA")])
def test_measured_scan_with_three_paths_is_not_supported(target, empty):
    from mwi_lab.io.multi_s2p import assemble_multi_s2p
    from mwi_lab.preprocessing.reference import attach_reference

    ring = array_positions("ring", 8, 0.08)[:4]
    scans = [
        assemble_multi_s2p([str(REAL / f"{name}_T1_R{r}.s2p") for r in (2, 3, 4)], antenna_positions=ring)[0]
        for name in (target, empty)
    ]
    ds = attach_reference(*scans)
    keep = (ds.frequencies >= 1e9) & (ds.frequencies <= 6e9)
    ds.S, ds.reference_S, ds.frequencies = ds.S[:, :, keep], ds.reference_S[:, :, keep], ds.frequencies[keep]
    e = assess_evidence(ds, DOMAIN, eps_values=list(np.geomspace(1, 20, 17)))
    assert e.n_paths == 3 and e.grade == "not supported"
    assert "do not agree" in e.sentence or "single path" in e.sentence
