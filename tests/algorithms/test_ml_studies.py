"""ML studies on cases whose truth is known: injected faults, no structure, random labels, real separation."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score

from mwi_lab.algorithms.ml.lab import run_supervised_classifier
from mwi_lab.algorithms.ml.studies import (
    _out_of_fold,
    check_channels,
    cross_validate,
    detectability_study,
    group_channels,
    load_scan_table,
    spectrum_features,
)
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers


def _scan(seed: int = 1, n: int = 10, snr_db: float = 30.0) -> MWIDataset:
    """Direct coupling between ring antennas plus a weak target."""
    ds = simulate_point_scatterers(
        [PointScatterer(0.02, 0.01, 0.0, 1.0)], n_antennas=n, n_freq=101, measurement_mode="multistatic", snr_db=snr_db, seed=seed
    )
    tx, rx = ds.get_tx_rx_positions()
    d = np.linalg.norm(tx - rx, axis=1)
    k = 2 * np.pi * ds.frequencies / ds.propagation_velocity
    for (t, r), dist in zip(ds.tx_rx_pairs, d):
        if t != r:
            ds.S[t, r] += 40.0 * np.exp(-1j * k * dist) / dist * 0.1
    pairs = ds.tx_rx_pairs
    ds.tx_rx_pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    ds.time_signals = None
    return ds


def test_features_measure_level_tilt_and_delay() -> None:
    f = np.linspace(1e9, 5e9, 401)
    s = 10 ** ((-20 - 3 * (f / 1e9 - 3)) / 20) * np.exp(-2j * np.pi * f * 2e-9)
    level, tilt, rough, delay, spread, ranges = spectrum_features(s, f)[0]
    assert tilt == pytest.approx(-3.0, abs=0.01)
    assert delay == pytest.approx(2.0, abs=0.01)
    assert rough < 0.3 and spread < 0.01
    assert ranges == pytest.approx(10.8, abs=0.2)
    assert -20 < level < -17


def test_healthy_scans_are_not_flagged() -> None:
    assert sum(check_channels(_scan(seed)).flagged.size for seed in range(8)) == 0


@pytest.mark.parametrize("fault,word", [("weak", "level"), ("late", "delay"), ("dead", "no signal")])
def test_a_faulty_channel_is_found_and_explained(fault, word) -> None:
    ds = _scan()
    t, r = ds.tx_rx_pairs[17]
    if fault == "weak":
        ds.S[t, r] *= 10 ** (-15 / 20)
    elif fault == "late":
        ds.S[t, r] = ds.S[t, r] * np.exp(-2j * np.pi * ds.frequencies * 1.5e-9)
    else:
        ds.S[t, r] = 0
    res = check_channels(ds)
    assert res.flagged.tolist() == [17]
    assert word in res.reason[17]


def test_groups_found_only_when_they_exist() -> None:
    f = np.linspace(1e9, 5e9, 101)
    rng = np.random.default_rng(3)
    level = rng.normal(-30, 2, 40)
    tau = rng.normal(2.0, 0.2, 40)
    plain = 10 ** (level[:, None] / 20) * np.exp(-2j * np.pi * f * tau[:, None] * 1e-9)
    assert not group_channels(MWIDataset(S=plain[None], frequencies=f)).clear
    split = plain.copy()
    split[20:] *= 10 ** (-25 / 20)
    split[20:] *= np.exp(-2j * np.pi * f * 3e-9)
    res = group_channels(MWIDataset(S=split[None], frequencies=f))
    assert res.clear and len(res.describe) == 2
    assert np.unique(res.labels[:20]).size == 1 and res.labels[0] != res.labels[-1]


def test_random_labels_do_not_look_like_success() -> None:
    """Every phantom has a strong fingerprint, so a split that leaked it would score high here."""
    accs = []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        groups = np.repeat(np.arange(20), 3)
        x = rng.normal(size=(60, 8)) + rng.normal(size=(20, 8))[groups] * 3  # strong phantom fingerprint
        y = rng.permutation(np.repeat([0, 1], 10))[groups]
        accs.append(balanced_accuracy_score(y, _out_of_fold(x, y, groups, 5, "logistic", 0)[0]))
    assert 0.43 < np.mean(accs) < 0.57
    res = cross_validate(x, y, groups, n_permutations=30)
    assert res.p_value > 0.05 and res.verdict[0] == "warn"


@pytest.mark.parametrize("model", ["logistic", "svm", "random_forest"])
def test_real_difference_is_found(model) -> None:
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(20), 3)
    y = (groups % 2).astype(int)
    x = rng.normal(size=(60, 6)) + 2.5 * y[:, None] * np.array([1, 1, 0, 0, 0, 0])
    res = cross_validate(x, y, groups, model=model, n_permutations=20)
    assert res.balanced_accuracy > 0.85 and res.auc > 0.9 and res.p_value < 0.05
    assert res.verdict[0] == "good" and res.confusion.sum() == 60


def test_too_few_groups_is_refused() -> None:
    x = np.random.default_rng(0).normal(size=(8, 2))
    with pytest.raises(ValueError, match="only one group"):
        cross_validate(x, [0, 0, 0, 0, 1, 1, 1, 1], ["a", "a", "a", "a", "b", "b", "c", "c"])
    with pytest.raises(ValueError, match="at least 2 groups"):
        run_supervised_classifier(x, np.array([0, 0, 0, 0, 1, 1, 1, 1]), np.array([0, 0, 0, 0, 1, 1, 2, 2]))


def test_detectability_goes_from_chance_to_certain() -> None:
    ds = _scan()
    res = detectability_study(ds, snr_db=(-50, -25, 0), clutter_db=-20, n_phantoms=50)
    assert 0.3 < res.auc_model[0] < 0.7
    assert res.auc_model[-1] > 0.95
    assert np.all(res.low <= res.auc_model + 1e-9) and np.all(res.auc_model <= res.high + 1e-9)
    assert res.snr_for(0.9) is not None and res.snr_for(0.9) > -50
    ds.antenna_positions = None
    with pytest.raises(ValueError, match="antenna positions"):
        detectability_study(ds)


def test_scan_table_uses_the_common_band(tmp_path) -> None:
    skrf = pytest.importorskip("skrf")
    paths = []
    for i, (lo, n) in enumerate([(1.0, 201), (2.0, 301)]):
        f = np.linspace(lo, 6.0, n)
        s = np.zeros((n, 2, 2), complex)
        s[:, 0, 0] = 0.3
        s[:, 1, 0] = 0.1 * np.exp(-2j * np.pi * f * (1 + i))
        net = skrf.Network(frequency=skrf.Frequency.from_f(f, unit="ghz"), s=s, z0=50)
        net.write_touchstone(str(tmp_path / f"scan{i}"))
        paths.append(tmp_path / f"scan{i}.s2p")
    table, notes = load_scan_table(paths)
    assert "2.00 to 6.00" in notes[0]
    np.testing.assert_allclose(table["transmission: Delay"], [1.0, 2.0], atol=0.02)
