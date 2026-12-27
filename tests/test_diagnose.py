"""9.7: one test per reason a picture cannot be trusted more."""

import numpy as np

from mwi_lab.pipelines.guidance import diagnose
from mwi_lab.synthetic.hard_cases import HardCase, simulate


def _scan():
    ds = simulate(HardCase(), 0).target
    ds.metadata.pop("empty_repeat", None)
    return ds


def _keys(ds, result=None):
    return [r[0] for r in diagnose(ds, result)]


def _pairs(ds):
    return [(a, b) for a in range(ds.S.shape[0]) for b in range(a + 1, ds.S.shape[1])]


def test_few_paths_names_the_missing_pairs():
    ds = _scan()
    for a, b in _pairs(ds)[3:]:
        ds.S[a, b] = ds.S[b, a] = 0
    ds.tx_rx_pairs = None
    reason = diagnose(ds)[0]
    assert reason[0] == "few_paths" and "Only 3 of" in reason[1] and "→" in reason[1]


def test_an_empty_scan_that_does_not_repeat():
    ds = _scan()
    ds.metadata["empty_repeat"] = {"1→2": 0.73, "1→3": 0.73}
    assert any(k == "empty_repeat" and "73 %" in s for k, s, _, _ in diagnose(ds))


def test_no_empty_scan_unconfirmed_medium_dead_channel_and_positions():
    ds = _scan()
    ds.reference_S, ds.provenance = None, "measured"
    ds.metadata.pop("eps_confirmed", None)
    a, b = _pairs(ds)[0]
    ds.S[a, b] *= 1e-4
    ds.S[b, a] *= 1e-4
    ds.antenna_positions = None
    assert {"no_empty", "medium", "bad_channel", "positions"} <= set(_keys(ds))


def test_the_same_late_signal_on_every_path():
    ds = _scan()
    late = 0.5 * np.abs(ds.S).max() * np.exp(-2j * np.pi * ds.frequencies * 9e-9)
    ds.S = ds.S + late * (ds.S != 0)
    assert "common_signal" in _keys(ds)


def test_drift_against_the_empty_scan():
    ds = _scan()
    ds.reference_S = ds.S * np.exp(1j)
    assert "drift" in _keys(ds)


def test_a_spot_at_the_edge():
    ds = _scan()
    grid = np.linspace(-0.05, 0.05, 11)

    class Result:
        grid_x = grid_y = grid
        metadata = {"evidence": {"grade": "weak", "x_m": 0.049, "y_m": 0.0}}

    assert "edge" in _keys(ds, Result())
