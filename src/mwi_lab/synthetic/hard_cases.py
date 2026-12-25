"""Simulated scans that are as hard as real ones, to test algorithms on.

Two-dimensional waves with loss, G(r) = -j/4 H0(2)(k r) under exp(+jwt), instead of the ray model of `generator.py`.
A scan has a direct wave and fixed echoes that are much stronger than the target, and an empty scan that does not
repeat exactly: gain and delay of the direct wave drift, echoes change, noise differs. All levels are amplitudes
relative to the target's echo (rms over all paths and frequencies).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy.special import hankel2

from mwi_lab import C0
from mwi_lab.core.dataset import MWIDataset

EPS0 = 8.8541878128e-12
N_ANTENNAS = 8


@dataclass(frozen=True)
class HardCase:
    """One kind of difficulty. The defaults are a good scan: 28 paths, 5 % noise, nothing drifted."""

    paths: str = "28"  # "3", "7", "15", "28" (each pair once), "both" (both directions), "reflections"
    n_targets: int = 1  # 0 = nothing there
    second_strength: float = 0.5  # of the second target, relative to the first
    noise: float = 0.05
    direct: float = 20.0  # direct wave between the antennas
    static_echoes: float = 5.0  # reflections that are the same in both scans
    drift: float = 0.0  # what stays of the direct wave after subtraction
    changed_echoes: float = 0.0  # what stays of changed reflections after subtraction
    late_common: float = 0.0  # the same late signal on every path, in the target scan only (cables)
    eps_r: float = 10.0
    sigma: float = 0.3  # S/m
    assumed_eps_ratio: float = 1.0  # stated permittivity / true one
    position_error_m: float = 0.0  # rms error of the stated antenna positions
    has_reference: bool = True
    radius_m: float = 0.08
    f_min: float = 1e9
    f_max: float = 6e9
    n_freq: int = 61


CASES: dict[str, HardCase] = {
    "clean": HardCase(),
    "low_snr": HardCase(noise=2.0),
    "wrong_eps": HardCase(assumed_eps_ratio=1.3, changed_echoes=0.5),
    "drifted": HardCase(drift=2.0),
    "no_reference": HardCase(has_reference=False),
    "lossy": HardCase(sigma=1.5, noise=0.5, changed_echoes=1.0),
    "one_way": HardCase(paths="7", changed_echoes=1.0),
    "three_paths": HardCase(paths="3", changed_echoes=0.5),
    "two_targets": HardCase(n_targets=2, changed_echoes=0.5),
    "reflections_only": HardCase(paths="reflections", changed_echoes=0.5),
    "all_hard": HardCase(
        paths="7", noise=0.3, drift=1.0, changed_echoes=1.0, late_common=1.0, assumed_eps_ratio=1.2, position_error_m=0.001
    ),
    "empty": HardCase(n_targets=0, changed_echoes=1.0),
}


class HardScan(NamedTuple):
    """The scan with the object (empty scan attached), the empty scan, and the empty scan measured a second time."""

    target: MWIDataset
    empty: MWIDataset
    repeat: MWIDataset


def green(k: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Wave of a line source at distance r, [len(r), len(k)]."""
    return -0.25j * hankel2(0, np.asarray(r, dtype=np.float64)[:, None] * np.asarray(k)[None, :])


def wavenumber(freqs: np.ndarray, eps_r: float, sigma: float) -> np.ndarray:
    """Complex wavenumber of a lossy medium; the imaginary part is negative, so waves decay."""
    w = 2.0 * np.pi * np.asarray(freqs, dtype=np.float64)
    return w / C0 * np.sqrt(eps_r - 1j * sigma / (w * EPS0))


def antenna_pairs(paths: str, n: int = N_ANTENNAS) -> np.ndarray:
    """[channels, 2] antenna indices for a `HardCase.paths` value."""
    once = [(i, j) for i in range(n) for j in range(i + 1, n)]
    if paths == "3":
        return np.array(once[:3])
    if paths == "7":
        return np.array(once[: n - 1])
    if paths == "15":
        return np.array(once)[np.linspace(0, len(once) - 1, 15).astype(int)]
    if paths == "28":
        return np.array(once)
    if paths == "both":
        return np.array([(i, j) for i in range(n) for j in range(n) if i != j])
    if paths == "reflections":
        return np.array([(i, i) for i in range(n)])
    raise ValueError(f"Unknown paths {paths!r}: use 3, 7, 15, 28, both or reflections.")


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.abs(x) ** 2)))


def _normal(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2.0)


def _echoes(rng: np.random.Generator, w: np.ndarray, n_paths: int) -> np.ndarray:
    """Five reflections per path at random delays, rms 1."""
    out = np.zeros((n_paths, w.size), dtype=np.complex128)
    for _ in range(5):
        out += _normal(rng, (n_paths, 1)) * np.exp(-1j * w[None, :] * rng.uniform(0.2e-9, 4e-9, (n_paths, 1)))
    return out / _rms(out)


def simulate(
    case: str | HardCase, seed: int = 0, targets: list[tuple[float, float, float]] | None = None
) -> HardScan:
    """A scan of the case. `targets` = [(x, y, strength), ...] in metres; without it the places come from the seed."""
    name = case if isinstance(case, str) else "custom"
    c = CASES[case] if isinstance(case, str) else case
    rng = np.random.default_rng([seed, sum(map(ord, c.paths))])
    f = np.linspace(c.f_min, c.f_max, c.n_freq)
    w, k = 2.0 * np.pi * f, wavenumber(f, c.eps_r, c.sigma)
    ang = 2.0 * np.pi * np.arange(N_ANTENNAS) / N_ANTENNAS
    pos = c.radius_m * np.column_stack([np.cos(ang), np.sin(ang)])
    pairs = antenna_pairs(c.paths)
    # A pair measured in both directions is one physical path: simulate it once, then copy.
    paths, back = np.unique(np.sort(pairs, axis=1), axis=0, return_inverse=True)
    back = np.asarray(back).ravel()
    n = len(paths)

    if targets is None:
        targets = []
        while len(targets) < max(c.n_targets, 1):  # the empty case needs a place too, as the measure of all levels
            r, a = 0.5 * c.radius_m * np.sqrt(rng.random()), 2.0 * np.pi * rng.random()
            x, y = float(r * np.cos(a)), float(r * np.sin(a))
            if all(np.hypot(x - q[0], y - q[1]) >= 0.025 for q in targets):
                targets.append((x, y, 1.0 if not targets else c.second_strength))
    echo = np.zeros((n, f.size), dtype=np.complex128)
    unit = 0.0
    for i, (x, y, strength) in enumerate(targets):
        g = green(k, np.linalg.norm(pos - np.array([x, y]), axis=1))
        one = g[paths[:, 0]] * g[paths[:, 1]]
        if i == 0:
            unit = _rms(one)
        echo += strength * one
    if c.n_targets == 0:
        echo[:] = 0.0

    gap = np.linalg.norm(pos[paths[:, 0]] - pos[paths[:, 1]], axis=1)
    direct = np.exp(-1j * w[None, :] * 0.3e-9) * np.ones((n, 1))  # reflection at the antenna itself
    far = gap > 0
    if far.any():
        direct[far] = green(k, gap[far])
    direct = direct / np.sqrt(np.mean(np.abs(direct) ** 2, axis=1, keepdims=True))
    static = c.direct * direct + c.static_echoes * _echoes(rng, w, n)

    def scan(with_target: bool, changed: bool) -> np.ndarray:
        x = static * unit
        if with_target:
            x = x + echo + c.late_common * unit * np.exp(-1j * w * 5e-9)[None, :]
        if changed and c.drift:  # gain and delay of the direct wave moved a little on every path
            d = direct * (_normal(rng, (n, 1)) + 1j * (w / w.mean())[None, :] * rng.normal(size=(n, 1)))
            x = x + c.drift * unit * d / _rms(d)
        if changed and c.changed_echoes:
            x = x + c.changed_echoes * unit * _echoes(rng, w, n)
        return x + c.noise * unit * _normal(rng, x.shape)

    stated = pos + rng.normal(size=pos.shape) * c.position_error_m / np.sqrt(2.0)
    eps_stated = c.eps_r * c.assumed_eps_ratio
    truth = [
        {"x": x, "y": y, "z": 0.0, "radius_m": 0.005, "strength": s} for x, y, s in (targets if c.n_targets else [])
    ]

    def dataset(label: str, x: np.ndarray, reference: np.ndarray | None) -> MWIDataset:
        def matrix(values: np.ndarray) -> np.ndarray:
            s = np.zeros((N_ANTENNAS, N_ANTENNAS, f.size), dtype=np.complex128)
            s[paths[:, 0], paths[:, 1]] = values
            s[paths[:, 1], paths[:, 0]] = values
            return s

        return MWIDataset(
            name=f"{name} {seed}{label}",
            S=matrix(x),
            frequencies=f,
            antenna_positions=stated,
            tx_rx_pairs=pairs,
            measurement_mode="monostatic" if c.paths == "reflections" else "multistatic",
            propagation_velocity=C0 / float(np.sqrt(eps_stated)),
            permittivity_bg=eps_stated,
            conductivity_bg=c.sigma,
            reference_S=None if reference is None else matrix(reference),
            ground_truth={"targets": truth if not label else []},
            provenance="simulated",
            metadata={"hard_case": dataclasses.asdict(c), "seed": seed},
        )

    empty = scan(False, False)
    full = scan(True, True)
    again = scan(False, True)
    return HardScan(
        dataset("", full, empty if c.has_reference else None),
        dataset(" empty", empty, None),
        dataset(" empty again", again, empty),
    )
