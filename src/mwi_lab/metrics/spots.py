"""What is in a picture: its spots, the paths behind one spot, and which permittivity focuses best (Qt-free)."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
from scipy import ndimage

from mwi_lab.algorithms._core.backprojection import backproject_channels, path_delays
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.preprocessing.reference import has_subtraction, measured_pairs, subtract_background

IN_STEP_RAD = np.pi / 3


@dataclasses.dataclass(frozen=True)
class Spot:
    x_m: float
    y_m: float
    db_below: float  # 0 for the strongest
    width_m: float  # full width along x, 6 dB below this spot


def find_spots(result: Any, count: int = 4, within_db: float = 12.0) -> list[Spot]:
    """Local maxima of a 2-D picture, strongest first."""
    img = np.asarray(result.normalized_image, dtype=np.float64)
    if img.ndim == 3:
        img = img.max(axis=2)
    gx, gy = np.asarray(result.grid_x), np.asarray(result.grid_y)
    top = float(np.nanmax(img))
    if not top > 0:
        return []
    peak = (img == ndimage.maximum_filter(img, size=max(3, img.shape[0] // 10))) & (img >= top * 10 ** (-within_db / 10))
    spots: list[Spot] = []
    for iy, ix in sorted(np.argwhere(peak), key=lambda p: -img[p[0], p[1]]):
        above = img[iy] >= img[iy, ix] * 10 ** -0.6
        left = right = int(ix)
        while left > 0 and above[left - 1]:
            left -= 1
        while right < len(gx) - 1 and above[right + 1]:
            right += 1
        spots.append(Spot(float(gx[ix]), float(gy[iy]), float(10 * np.log10(top / img[iy, ix])),
                          float(abs(gx[right] - gx[left]) + abs(gx[1] - gx[0]))))
        if len(spots) == count:
            break
    return spots


@dataclasses.dataclass(frozen=True)
class PathSet:
    pairs: list[tuple[int, int]]
    signals: np.ndarray  # [paths, frequencies], each at equal energy
    tx: np.ndarray
    rx: np.ndarray


def channels(ds: MWIDataset, signals: np.ndarray | None = None) -> tuple[list[tuple[int, int]], np.ndarray]:
    """(antenna pairs, [pairs, frequencies]): a pair measured in both directions counts once, as their mean."""
    source = ds
    if signals is not None:  # the same layout for another matrix, such as the empty scan
        source = ds.copy()
        source.S = signals
    if ds.tx_rx_pairs is None and np.asarray(source.S).ndim == 3:  # a full matrix without a list of pairs
        listed = measured_pairs(ds)
        rows = np.asarray(source.S, dtype=np.complex128)[listed[:, 0], listed[:, 1]]
    else:
        rows = np.asarray(source.get_channel_S(), dtype=np.complex128)
        listed = ds.tx_rx_pairs if ds.tx_rx_pairs is not None else np.tile(np.arange(len(rows))[:, None], (1, 2))
    keys, back = np.unique(np.sort(listed, axis=1), axis=0, return_inverse=True)
    merged = np.zeros((len(keys), rows.shape[1]), dtype=np.complex128)
    count = np.zeros(len(keys))
    for row, k in zip(rows, np.asarray(back).ravel()):
        if np.any(row):
            merged[k] += row
            count[k] += 1
    used = count > 0
    return [(int(a), int(b)) for a, b in keys[used]], merged[used] / count[used, None]


def _paths(ds: MWIDataset) -> PathSet:
    if ds.S is None or ds.frequencies is None or ds.antenna_positions is None:
        raise ValueError("Paths need frequency data and antenna positions.")
    if ds.reference_S is not None and not has_subtraction(ds):
        ds = subtract_background(ds, "empty_reference")
    pairs, rows = channels(ds)
    rows = rows / np.maximum(np.sqrt(np.mean(np.abs(rows) ** 2, axis=1, keepdims=True)), 1e-30)
    rows = rows * np.hanning(ds.frequencies.size + 2)[1:-1]
    pos = np.asarray(ds.antenna_positions, dtype=np.float64)
    return PathSet(pairs, rows, pos[[a for a, _ in pairs]], pos[[b for _, b in pairs]])


def paths_at(ds: MWIDataset, x_m: float, y_m: float) -> tuple[PathSet, np.ndarray]:
    """(paths, share) with share = strength of each path at the spot times cos of its phase against the sum.

    Positive: in step. A path is "in step" within 60 degrees (`in_step`).
    """
    p = _paths(ds)
    point = np.array([[x_m, y_m, 0.0]])
    waves = backproject_channels(p.signals, np.asarray(ds.frequencies), path_delays(point, p.tx, p.rx, ds.propagation_velocity))[0]
    phase = np.angle(waves * np.conj(waves.sum()))
    top = float(np.max(np.abs(waves))) or 1.0
    return p, np.abs(waves) / top * np.cos(phase)


def in_step(share: np.ndarray, strength: np.ndarray | None = None) -> np.ndarray:
    size = np.abs(share) if strength is None else strength
    return share >= np.cos(IN_STEP_RAD) * size


def path_trace(ds: MWIDataset, paths: PathSet, index: int, x_m: float, y_m: float) -> tuple[np.ndarray, np.ndarray, float]:
    """(time in ns, envelope, expected arrival in ns) of one path."""
    f = np.asarray(ds.frequencies)
    df = float(np.median(np.abs(np.diff(f))))
    n = 8 * f.size
    envelope = np.abs(np.fft.ifft(paths.signals[index], n=n))
    point = np.array([x_m, y_m, 0.0])
    delay = (np.linalg.norm(paths.tx[index] - point) + np.linalg.norm(paths.rx[index] - point)) / ds.propagation_velocity
    t = np.arange(n) / (n * df)
    keep = t <= max(15e-9, 2 * delay)
    return t[keep] * 1e9, envelope[keep] / (envelope.max() or 1.0), float(delay * 1e9)


@dataclasses.dataclass(frozen=True)
class Focus:
    eps: np.ndarray
    strength: np.ndarray  # strongest spot for each value, 1 = the best
    pictures: np.ndarray  # [values, ny, nx] of intensity, common scale
    grid_x: np.ndarray
    grid_y: np.ndarray


def focus_sweep(ds: MWIDataset, domain: ImagingDomain, count: int = 25, size: int = 61) -> Focus:
    """Back-projection for permittivities from half to double of the stated one (never below 1)."""
    p = _paths(ds)
    stated = float(ds.permittivity_bg)
    eps = np.unique(np.maximum(max(stated, 1.0) * np.geomspace(0.5, 2.0, count), 1.0))
    gx, gy = np.linspace(*domain.x_range, size), np.linspace(*domain.y_range, size)
    xx, yy = np.meshgrid(gx, gy)
    points = np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)])
    pictures = []
    for e in eps:
        v = ds.propagation_velocity * np.sqrt(stated / e)
        b = backproject_channels(p.signals, np.asarray(ds.frequencies), path_delays(points, p.tx, p.rx, v))
        pictures.append((np.abs(b.sum(axis=1)) ** 2).reshape(size, size))
    stack = np.array(pictures)
    stack /= stack.max() or 1.0
    return Focus(eps, stack.max(axis=(1, 2)), stack, gx, gy)
