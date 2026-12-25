"""Is the brightest spot real, or would data without any agreement between the paths look the same?

Every path (antenna pair) is brought to equal energy and imaged on its own. Then two questions:

- p: give each path a random phase, 400 times, and count how often the brightest point of these pictures is at least as
  bright as the real one. The scrambling keeps everything about the data except the agreement between the paths.
  Whatever was chosen by looking at the data (here the permittivity) is chosen again for every scrambled picture,
  otherwise chance finds would pass.
- stays: leave out one path at a time. What share of the brightest place does the spot keep, in the worst case?

The grade says that the paths agree on a place. It does not say what is there: without an empty scan a fixed reflector
looks the same, so the grade then stops at "weak".
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from mwi_lab.algorithms._core.backprojection import backproject_channels, path_delays
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.geometry.grid import ImagingDomain, suggest_domain
from mwi_lab.preprocessing.reference import has_subtraction, subtract_background

Grade = Literal["supported", "weak", "not supported"]

SPOT_RADIUS_WAVELENGTHS = 0.37  # a spot this close to the first one is the same spot (10 mm in the measured setup)
MIN_PATHS = 7  # with fewer paths three waves cross somewhere by chance


@dataclasses.dataclass(frozen=True)
class Evidence:
    grade: Grade
    p: float  # share of the scrambled pictures that are at least as bright somewhere
    stays: float  # 1 = the spot is the brightest place whichever path is left out
    x_m: float
    y_m: float
    z_m: float
    eps_r: float  # the permittivity with the brightest spot, or the only one tried
    n_paths: int
    paths_in_step: int  # paths whose wave at the spot is within 60 degrees of the sum
    chance_level: float  # only 1 % of the scrambled pictures reach this share of the spot's brightness
    limits: tuple[str, ...] = ()  # why the grade is not better, in plain words

    @property
    def sentence(self) -> str:
        """One sentence for the user."""
        chance = f"random data look this good in {max(100.0 * self.p, 1.0):.0f} of 100 cases"
        if self.p <= 0.01:
            chance = "random data look this good in fewer than 1 of 100 cases"
        place = f"x = {self.x_m * 1e3:.0f} mm, y = {self.y_m * 1e3:.0f} mm"
        if self.grade == "not supported":
            if self.p > 0.05:
                return f"Not supported: the paths do not agree on a spot, {chance}."
            return f"Not supported: the spot at {place} depends on a single path."
        agree = f"{self.paths_in_step} of {self.n_paths} paths agree on" if self.n_paths >= MIN_PATHS else "there is"
        text = f"{self.grade.capitalize()}: {agree} a spot at {place}; {chance}."
        return " ".join([text, *self.limits])

    def as_dict(self) -> dict[str, Any]:
        """Plain values for metadata and reports."""
        return {**dataclasses.asdict(self), "limits": list(self.limits), "sentence": self.sentence}


def grade(p: float, stays: float, n_paths: int, eps_confirmed: bool, subtracted: bool = True) -> Grade:
    """The rule that turns the two numbers into a word."""
    if stays < 0.8 or p > 0.05:
        return "not supported"
    if p > 0.01 or not subtracted or (n_paths < MIN_PATHS and not eps_confirmed):
        return "weak"
    return "supported"


def spot_evidence(
    pictures: Sequence[np.ndarray], points: np.ndarray, radius_m: float, scrambles: int = 400, seed: int = 0
) -> tuple[float, float, float, int, int]:
    """(p, stays, chance level, index of the spot's pixel, index of the best picture).

    `pictures` holds one [pixels, paths] array per value tried (permittivity, filter, band), all paths at equal energy.
    """
    n_paths = pictures[0].shape[1]
    phases = np.exp(2j * np.pi * np.random.default_rng(seed).random((n_paths, scrambles))).astype(np.complex64)
    power = [np.abs(b.sum(axis=1)) ** 2 for b in pictures]
    which = int(np.argmax([q.max() for q in power]))
    spot = int(power[which].argmax())
    peak = float(power[which][spot])
    chance = np.zeros(scrambles)
    for b in pictures:
        s = b.astype(np.complex64) @ phases
        chance = np.maximum(chance, (s.real**2 + s.imag**2).max(axis=0))
    p = float((1 + np.count_nonzero(chance >= peak)) / (scrambles + 1))

    best = pictures[which]
    without = np.abs(best.sum(axis=1)[:, None] - best) ** 2  # the picture without path c, [pixels, paths]
    near = np.linalg.norm(points - points[spot], axis=1) <= radius_m
    stays = float((without[near].max(axis=0) / np.maximum(without.max(axis=0), 1e-300)).min()) if n_paths > 1 else 0.0
    return p, stays, float(np.quantile(chance, 0.99) / peak) if peak > 0 else 1.0, spot, which


def permittivity_range(eps_r: float, factor: float = 2.0, count: int = 13) -> list[float]:
    """Values to try around a stated permittivity, never below 1."""
    centre = max(float(eps_r), 1.0)
    return sorted({round(float(e), 4) for e in np.maximum(centre * np.geomspace(1 / factor, factor, count), 1.0)})


def _paths(ds: MWIDataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Signals and end points of the physical paths: a pair measured in both directions counts once."""
    signals = ds.get_channel_S()
    if signals is None or ds.frequencies is None:
        raise ValueError("The evidence test needs frequency data.")
    tx, rx = ds.get_tx_rx_positions()
    if ds.tx_rx_pairs is not None:
        _, first, back = np.unique(np.sort(ds.tx_rx_pairs, axis=1), axis=0, return_index=True, return_inverse=True)
        merged = np.zeros((len(first), signals.shape[1]), dtype=np.complex128)
        np.add.at(merged, np.asarray(back).ravel(), signals)
        signals, tx, rx = merged, tx[first], rx[first]
    energy = np.sum(np.abs(signals) ** 2, axis=1)
    alive = np.isfinite(energy) & (energy > 0)
    if not alive.any():
        raise ValueError("The evidence test found no signal in any path.")
    return signals[alive], tx[alive], rx[alive]


def _test_grid(domain: ImagingDomain, wavelength_min: float) -> np.ndarray:
    """Points of the imaging area, fine enough for the shortest wave but not finer (the test repeats 400 times)."""

    def count(span: tuple[float, float], most: int) -> int:
        return int(np.clip(np.ceil((span[1] - span[0]) / (wavelength_min / 6.0)) + 1, 21, most))

    deep = domain.z_range is not None and domain.nz > 1
    coarse = dataclasses.replace(
        domain,
        nx=count(domain.x_range, 61 if not deep else 31),
        ny=count(domain.y_range, 61 if not deep else 31),
        nz=count(domain.z_range, 21) if deep and domain.z_range is not None else domain.nz,
    )
    return coarse.points[coarse.get_phantom_mask().ravel()]


def assess_evidence(
    ds: MWIDataset,
    domain: ImagingDomain,
    eps_confirmed: bool = False,
    eps_values: Sequence[float] | None = None,
    scrambles: int = 400,
    seed: int = 0,
) -> Evidence:
    """Grade the brightest spot of a scan.

    With a confirmed permittivity only that one is used; otherwise half to double of it is searched, which makes the
    test stricter. `eps_values` replaces that range.
    """
    if ds.reference_S is not None and not has_subtraction(ds):
        ds = subtract_background(ds, "empty_reference")
    signals, tx, rx = _paths(ds)
    freqs = np.asarray(ds.frequencies)
    signals = signals / np.sqrt(np.mean(np.abs(signals) ** 2, axis=1, keepdims=True))
    signals = signals * np.hanning(freqs.size + 2)[1:-1]
    stated = float(ds.permittivity_bg)
    values = list(eps_values) if eps_values is not None else [stated] if eps_confirmed else permittivity_range(stated)

    def velocity(eps: float) -> float:
        return float(ds.propagation_velocity) * float(np.sqrt(stated / eps))

    points = _test_grid(domain, velocity(max(values)) / float(freqs.max()))
    pictures = [backproject_channels(signals, freqs, path_delays(points, tx, rx, velocity(e))) for e in values]
    radii = [SPOT_RADIUS_WAVELENGTHS * velocity(e) / float(freqs.mean()) for e in values]
    best = int(np.argmax([np.max(np.abs(b.sum(axis=1))) for b in pictures]))
    p, stays, level, spot, which = spot_evidence(pictures, points, 1.01 * radii[best], scrambles, seed)
    waves = pictures[which][spot]
    in_step = int(np.count_nonzero(np.abs(np.angle(waves * np.conj(waves.sum()))) <= np.pi / 3))

    subtracted = has_subtraction(ds)
    limits = []
    if not subtracted:
        limits.append("No empty scan was subtracted, so a fixed reflector would look the same.")
    if len(signals) < MIN_PATHS and not eps_confirmed:
        limits.append(f"With {len(signals)} paths more is only possible when the medium is confirmed.")
    x, y, z = (float(v) for v in points[spot])
    return Evidence(
        grade=grade(p, stays, len(signals), eps_confirmed, subtracted),
        p=p,
        stays=stays,
        x_m=x,
        y_m=y,
        z_m=z,
        eps_r=float(values[which]),
        n_paths=len(signals),
        paths_in_step=in_step,
        chance_level=level,
        limits=tuple(limits),
    )


def search_permittivity(ds: MWIDataset, low: float = 1.0, high: float = 40.0) -> Evidence | None:
    """For an unknown medium: the value between air and wet tissue (`eps_r` of the result) where the paths agree best.

    None when the antennas span no area. Look at the grade: "not supported" means that no value fits.
    """
    if ds.antenna_positions is None or ds.frequencies is None:
        return None
    domain = suggest_domain(ds.antenna_positions, ds.propagation_velocity, float(np.max(ds.frequencies)))
    if domain is None:
        return None
    return assess_evidence(ds, domain, eps_values=[float(e) for e in np.geomspace(low, high, 33)])
