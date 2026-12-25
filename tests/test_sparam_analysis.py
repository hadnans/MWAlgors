"""S-parameter analysis against circuits whose answers are known in closed form."""

from __future__ import annotations

import numpy as np
import pytest

from mwi_lab import C0
from mwi_lab.physics.sparam_analysis import (
    analyze_reflection,
    analyze_transmission,
    input_impedance,
    noise_level,
    resonance_shift,
    vswr,
)


def _resonator(f, f0, q0, kappa, delay=0.0):
    """Reflection of a parallel RLC coupled with factor kappa, behind a lossless line."""
    y = (1.0 + 1j * q0 * (f / f0 - f0 / f)) / kappa
    return (1 - y) / (1 + y) * np.exp(-2j * np.pi * f * delay)


@pytest.mark.parametrize("q0,kappa", [(200.0, 0.5), (200.0, 1.0), (400.0, 2.5)])
def test_resonance_and_q_of_a_known_resonator(q0, kappa) -> None:
    f = np.linspace(2.3e9, 2.6e9, 601)
    a = analyze_reflection(f, _resonator(f, 2.4504e9, q0, kappa, delay=0.2e-9))
    (r,) = a.resonances
    assert r.f0 == pytest.approx(2.4504e9, rel=3e-5)  # finer than the 0.5 MHz sample step
    assert r.q_fit is not None
    assert r.q_fit.q_unloaded == pytest.approx(q0, rel=0.05)
    assert r.q_fit.coupling == pytest.approx(kappa, rel=0.05)
    assert r.q_fit.q_loaded == pytest.approx(q0 / (1 + kappa), rel=0.05)


def test_broad_antenna_bandwidth_and_q() -> None:
    f = np.linspace(1e9, 4e9, 1001)
    s = _resonator(f, 2.4e9, 8.0, 1.0)
    r = analyze_reflection(f, s).main
    # |G| = x/2 / sqrt(1 + (x/2)^2) with x = Q0 (f/f0 - f0/f); the -10 dB edges follow exactly
    x = 2 * 10**-0.5 / np.sqrt(1 - 0.1)
    width = x / 8.0 * 2.4e9
    assert r.bandwidth == pytest.approx(width, rel=2e-3)
    assert r.q_match == pytest.approx(8.0, rel=0.03)
    assert r.vswr < 1.01 and r.z.real == pytest.approx(50, abs=1)


def test_impedance_and_vswr_match_textbook_values() -> None:
    s = np.array([0.0, 1 / 3, -1 / 3, 1j])
    np.testing.assert_allclose(input_impedance(s), [50, 100, 25, 50j], atol=1e-9)
    np.testing.assert_allclose(vswr(s)[:3], [1, 2, 2])
    assert np.isinf(vswr(s)[3])


def test_cable_ripple_is_not_reported_as_resonances() -> None:
    f = np.linspace(0.5e9, 6e9, 1005)
    antenna = _resonator(f, 3.0e9, 5.0, 1.0)
    length = 0.55  # m of cable at velocity factor 0.7 -> 191 MHz between dips
    ripple = 0.12 * np.exp(-2j * np.pi * f * 2 * length / (0.7 * C0))
    a = analyze_reflection(f, 0.85 * antenna + ripple)
    assert a.ripple is not None
    assert a.ripple.length_m(0.7) == pytest.approx(length, rel=0.03)
    assert len(a.resonances) == 1
    assert a.main.f0 == pytest.approx(3.0e9, rel=0.01)
    raw = analyze_reflection(f, 0.85 * antenna + ripple, prominence_db=1.0, remove_ripple=False)
    assert len(raw.resonances) > 5  # what a plain dip finder reports


def test_a_few_real_resonances_are_not_called_ripple() -> None:
    f = np.linspace(1e9, 6e9, 2001)
    s = np.prod([_resonator(f, f0, 60.0, 0.8) for f0 in (1.5e9, 2.1e9, 3.4e9, 4.6e9, 5.5e9)], axis=0)
    a = analyze_reflection(f, s)
    assert a.ripple is None
    np.testing.assert_allclose([r.f0 for r in a.resonances], [1.5e9, 2.1e9, 3.4e9, 4.6e9, 5.5e9], rtol=2e-3)


def test_harmonics_no_resonance_and_active_data() -> None:
    f = np.linspace(1e9, 6e9, 2001)
    s = _resonator(f, 1.6e9, 60.0, 0.8) * _resonator(f, 4.8e9, 60.0, 0.8)
    assert [r.harmonic for r in analyze_reflection(f, s).resonances] == ["", "3×"]
    flat = analyze_reflection(f, np.full(f.size, 0.9 + 0j))
    assert flat.main is None and "No clear resonance" in flat.findings[0][1]
    assert any("calibration" in t for k, t in analyze_reflection(f, np.full(f.size, 1.3 + 0j)).findings if k == "warn")


def test_transmission_delay_band_and_noise() -> None:
    f = np.linspace(1e9, 6e9, 1001)
    rng = np.random.default_rng(1)
    white = (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size)) / np.sqrt(2)
    tau, sigma = 1.5e-9, 1e-3
    shape = 0.1 * np.exp(-(((f - 3e9) / 1e9) ** 2) / 2)
    a = analyze_transmission(f, shape * np.exp(-2j * np.pi * f * tau) + sigma * white)
    assert a.delay_s == pytest.approx(tau, rel=0.02)
    assert a.path_m == pytest.approx(tau * C0, rel=0.02)
    assert a.peak_db == pytest.approx(-20, abs=0.3)
    half = 1e9 * np.sqrt(0.3 * np.log(10))  # |S| falls by 3 dB
    assert a.band[1] - a.band[0] == pytest.approx(2 * half, rel=0.1)
    assert a.noise_db == pytest.approx(-60, abs=1.0)
    assert a.snr_db > 25
    nothing = analyze_transmission(f, sigma * white)
    assert nothing.snr_db < 0 and "mostly noise" in nothing.findings[0][1] and nothing.notches == []


def test_noise_is_not_guessed_on_a_coarse_sweep() -> None:
    f = np.linspace(1e9, 6e9, 51)  # 0.1 GHz steps cannot follow a 4 ns delay
    assert noise_level(np.exp(-2j * np.pi * f * 4e-9)) is None


def test_shift_and_bad_input() -> None:
    assert resonance_shift(2.0e9, 1.0e9)["eps_eff_ratio"] == pytest.approx(4.0)
    with pytest.raises(ValueError, match="8 frequency points"):
        analyze_reflection(np.arange(1, 5) * 1e9, np.zeros(4))
    with pytest.raises(ValueError, match="samples"):
        analyze_reflection(np.arange(1, 20) * 1e9, np.zeros(4))
