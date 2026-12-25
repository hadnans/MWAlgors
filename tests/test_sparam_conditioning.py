"""Cleaning and calibration of S(f), against simulated scans whose clean answer is known."""

from __future__ import annotations

import numpy as np
import pytest

from mwi_lab import C0
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.pipelines.recipe import OPS, Step, RecipeRunner
from mwi_lab.preprocessing.conditioning import (
    calibrate_system,
    common_delay,
    keep_delays,
    limit_delays,
    remove_spikes,
    resample_trace,
    suggest_steps,
    time_quality,
    to_harmonic_grid,
    trace_delays,
    useful_delays,
)
from mwi_lab.preprocessing.frequency import remove_frequency_outliers, resample_uniform_frequency
from mwi_lab.preprocessing.time_conversion import sparam_to_time

F = np.linspace(1e9, 6e9, 501)
TARGET = np.array([0.03, 0.02, 0.0])


def _echo(tau, f=F):
    return np.exp(-2j * np.pi * f * tau)


def _antenna(f):
    """Uneven pass band that rings, like a small broadband antenna: two resonances."""
    q1 = 1 / (1 + 6j * (f / 2.2e9 - 2.2e9 / f))
    q2 = 1 / (1 + 7j * (f / 4.3e9 - 4.3e9 / f))
    return q1 + 0.8 * q2 + 0.05


def _ring(noise=0.0, seed=0, n=8, antenna=_antenna):
    """A scan with a target and its empty scan, measured through antennas and unequal cables; and the true echo times."""
    rng = np.random.default_rng(seed)
    a = 2 * np.pi * np.arange(n) / n
    pos = 0.1 * np.column_stack([np.cos(a), np.sin(a), np.zeros(n)])
    k = 2 * np.pi * F / C0
    t, r = np.nonzero(~np.eye(n, dtype=bool))
    d = np.linalg.norm(pos[t] - pos[r], axis=1)
    to = np.linalg.norm(pos - TARGET, axis=1)
    empty = np.exp(-1j * k * d[:, None]) / d[:, None]
    path = to[t] + to[r]
    echo = 0.02 * np.exp(-1j * k * path[:, None]) / (to[t] * to[r])[:, None]
    cable = 0.45e-9 + rng.uniform(-60e-12, 60e-12, n)
    gain = 10 ** (rng.uniform(-3, 3, n) / 20)
    h = antenna(F) ** 2 * (gain[t] * gain[r])[:, None] * np.exp(-2j * np.pi * F * (cable[t] + cable[r])[:, None])

    def cube(x):
        out = np.zeros((n, n, F.size), complex)
        level = noise * np.sqrt(np.mean(np.abs(empty * h) ** 2) / 2)
        out[t, r] = x * h + level * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape))
        return out

    ds = MWIDataset(S=cube(empty + echo), frequencies=F, antenna_positions=pos, tx_rx_pairs=np.column_stack([t, r]),
                    measurement_mode="multistatic", reference_S=cube(empty))
    return ds, path / C0


def _echo_only(ds):
    out = ds.copy()
    out.S = ds.S - ds.reference_S
    return out


# ---------------------------------------------------------------- cleaning
def test_spikes_are_removed_and_a_strong_band_is_kept() -> None:
    rng = np.random.default_rng(0)
    s = (0.02 + np.exp(-(((F - 1.8e9) / 2e8) ** 2))) * (_echo(3e-9) + 0.4 * _echo(5e-9))
    s = s + 1e-4 * (rng.standard_normal(F.size) + 1j * rng.standard_normal(F.size))
    hit = s.copy()
    hit[[90, 91, 300]] += [0.5, -0.4j, 0.1]
    fixed, bad = remove_spikes(F, hit)
    assert np.flatnonzero(bad[0]).tolist() == [90, 91, 300]
    assert np.max(np.abs(fixed - s)) < 0.02
    assert not remove_spikes(F, s)[1].any()  # the strong band is not a spike
    ds = MWIDataset(S=hit[None, None], frequencies=F, reference_S=hit[None, None].copy())
    out = remove_frequency_outliers(ds)
    np.testing.assert_allclose(out.S, out.reference_S)


def test_resampling_keeps_late_echoes() -> None:
    f = np.linspace(1e9, 6e9, 201)
    fine = np.linspace(1e9, 6e9, 1001)
    s = _echo(5e-9, f) + 0.3 * _echo(9e-9, f)
    err = resample_trace(fine, f, s)[0] - (_echo(5e-9, fine) + 0.3 * _echo(9e-9, fine))
    assert 20 * np.log10(np.sqrt(np.mean(np.abs(err) ** 2))) < -45  # straight lines give about -25 dB
    uneven = np.sort(np.random.default_rng(0).uniform(1e9, 6e9, 401))
    uneven[[0, -1]] = 1e9, 6e9
    out, _ = resample_uniform_frequency(MWIDataset(S=_echo(3e-9, uneven)[None, None], frequencies=uneven))
    np.testing.assert_allclose(out.S[0, 0], _echo(3e-9, out.frequencies), atol=0.02)


def test_delay_limit_keeps_the_echo_and_drops_noise_and_late_echoes() -> None:
    rng = np.random.default_rng(1)
    want = _echo(2e-9) + 0.5 * _echo(4.3e-9)
    noise = 0.1 * (rng.standard_normal(F.size) + 1j * rng.standard_normal(F.size))
    clean = limit_delays(F, want, 0.0, 6e-9)[0]
    assert np.max(np.abs(clean - want)) < 1e-3  # also at the ends of the band
    late = np.abs(limit_delays(F, 0.7 * _echo(30e-9), 0.0, 6e-9)[0]) * np.hanning(F.size)
    assert np.sqrt(np.mean(late**2)) < 0.007  # -40 dB; the rest sits at the ends of the band, where every window is small
    left = np.mean(np.abs(limit_delays(F, noise, 0.0, 6e-9)) ** 2) / np.mean(np.abs(noise) ** 2)
    assert left == pytest.approx(6 / 100, rel=0.5)


def test_useful_delays_hold_every_echo() -> None:
    ds, tau = _ring(noise=0.02)
    a, b = useful_delays(ds)
    assert a < tau.min() + 0.8e-9 and b > tau.max() + 1.1e-9
    kept = keep_delays(ds)
    assert time_quality(kept).floor_db < time_quality(ds).floor_db - 10
    assert np.linalg.norm(_echo_only(kept).S - _echo_only(ds).S) < 0.2 * np.linalg.norm(ds.S)


# ---------------------------------------------------------------- calibration
@pytest.mark.parametrize("mode", ["antenna", "pair"])
def test_calibration_puts_echoes_at_their_true_time_and_stops_the_ringing(mode) -> None:
    ds, tau = _ring(noise=0.002)
    pairs = ds.tx_rx_pairs
    before, after = _echo_only(ds), _echo_only(calibrate_system(ds, mode=mode))

    def error(d):
        return trace_delays(F, d.S[pairs[:, 0], pairs[:, 1]]) - tau

    assert np.median(np.abs(error(before))) > 0.8e-9  # two cables
    assert np.max(np.abs(error(after))) < 15e-12  # 4.5 mm of path
    q0, q1 = time_quality(before), time_quality(after)
    assert q0.ringing_s > 2e-9 and q1.ringing_s < 0.4 * q0.ringing_s
    assert q1.pulse_s == pytest.approx(1.44 / 5e9, rel=0.15)  # what a Hann window over 5 GHz allows
    level = np.linalg.norm(after.S[pairs[:, 0], pairs[:, 1]], axis=1)
    true = np.linalg.norm(ds.antenna_positions - TARGET, axis=1)
    level *= true[pairs[:, 0]] * true[pairs[:, 1]]
    assert 20 * np.log10(level.max() / level.min()) < 0.5  # unequal gains removed


def test_calibration_before_or_after_subtraction_is_the_same() -> None:
    ds, _ = _ring(noise=0.002)
    late = calibrate_system(_with_history(_echo_only(ds)))
    early = _echo_only(calibrate_system(ds))
    a, b = late.S / np.linalg.norm(late.S), early.S / np.linalg.norm(early.S)
    np.testing.assert_allclose(a, b, atol=1e-12)


def _with_history(ds):
    ds.processing_history.append("subtract_frequency_reference(empty_reference)")
    return ds


def test_calibration_improves_the_image() -> None:
    from mwi_lab.algorithms.registry import build_algorithm_registry, run_entry
    from mwi_lab.geometry.grid import ImagingDomain
    from mwi_lab.preprocessing.time_conversion import auto_time

    ds, _ = _ring(noise=0.005)
    axis = np.linspace(-0.08, 0.08, 65)
    domain = ImagingDomain(nx=axis.size, ny=axis.size)
    reg = build_algorithm_registry()

    def miss(d):
        img = run_entry(reg, "das", auto_time(_echo_only(d)), domain, {}).intensity
        iy, ix = np.unravel_index(int(np.argmax(img)), img.shape)
        return np.hypot(axis[ix] - TARGET[0], axis[iy] - TARGET[1])

    assert miss(ds) > 0.02  # the cable delay moves everything outwards
    assert miss(calibrate_system(ds)) < 0.004


def test_wrong_positions_are_reported_and_missing_data_refused() -> None:
    ds, _ = _ring()
    assert calibrate_system(ds).metadata["system_calibration"]["warnings"] == []
    swapped = ds.copy()
    swapped.antenna_positions = ds.antenna_positions[[0, 5, 2, 1, 4, 7, 6, 3]]
    assert "do not match" in " ".join(calibrate_system(swapped).metadata["system_calibration"]["warnings"])
    ds.reference_S = None
    with pytest.raises(ValueError, match="empty scan"):
        calibrate_system(ds)


def test_common_delay_without_an_empty_scan() -> None:
    ds, _ = _ring(antenna=np.ones_like)
    ds.reference_S = None
    assert common_delay(ds)[0] == pytest.approx(0.9e-9, abs=0.15e-9)


# ---------------------------------------------------------------- low-pass / TDR
def test_extension_to_dc_makes_the_step_response_right() -> None:
    f = np.arange(100, 1201) * 5e6 + 1.3e6  # 0.5 to 6 GHz, off the harmonic grid
    gamma = 0.2 * _echo(2e-9, f) + 0.3 * _echo(5e-9, f)
    ds = to_harmonic_grid(MWIDataset(S=gamma[None, None], frequencies=f, measurement_mode="monostatic"))
    want = 0.2 * _echo(2e-9, ds.frequencies) + 0.3 * _echo(5e-9, ds.frequencies)
    assert ds.frequencies[0] == 0
    np.testing.assert_allclose(ds.S[0, 0], want, atol=0.02)
    step = sparam_to_time(ds, mode="lowpass_step", window="hann")
    level = [float(np.interp(t, step.time, step.time_signals[0])) for t in (1e-9, 3.5e-9, 8e-9)]
    assert level[1] - level[0] == pytest.approx(0.2, abs=0.02)
    assert level[2] - level[1] == pytest.approx(0.3, abs=0.02)
    with pytest.raises(ValueError, match="too far from zero"):
        to_harmonic_grid(MWIDataset(S=np.ones((1, 1, 101)), frequencies=np.linspace(5e9, 6e9, 101)))


# ---------------------------------------------------------------- advice and recipe
def test_suggestions_follow_the_scan() -> None:
    ds, _ = _ring(noise=0.002)
    ops = {s.op: s for s in suggest_steps(ds)}
    assert ops["system_cal"].on and ops["keep_delays"].on and not ops["outliers"].on
    ds.reference_S = None
    ops = {s.op: s for s in suggest_steps(ds)}
    assert not ops["system_cal"].possible and "empty scan" in ops["system_cal"].reason
    assert ops["ref_plane"].on and ops["ref_plane"].params["delay_ps"] > 900  # cables and antennas together
    assert all(s.op in OPS for s in suggest_steps(ds))
    uneven = MWIDataset(S=ds.S[..., :50], frequencies=np.geomspace(1e9, 5e9, 50))
    assert [s.op for s in suggest_steps(uneven)] == ["resample"]


def test_steps_run_from_a_recipe_and_leave_the_raw_scan_alone() -> None:
    ds, _ = _ring(noise=0.002)
    raw = ds.S.copy()
    steps = [Step(s.op, s.params) for s in suggest_steps(ds) if s.on]
    out = RecipeRunner({}).run(ds, steps)
    np.testing.assert_array_equal(ds.S, raw)
    assert any(h.startswith("calibrate_system") for h in out.processing_history)
