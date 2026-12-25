"""A picture must not depend on things that say nothing about the object.

A constant phase, the amplifier's gain, the order of the channels, the numbers of the antennas: none may change the
normalised picture. When the whole array is turned by 90 degrees, the picture turns with it.
"""

from functools import lru_cache

import numpy as np
import pytest

from mwi_lab import C0
from mwi_lab.algorithms.registry import build_algorithm_registry, execute_algorithm
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.preprocessing.reference import subtract_background
from mwi_lab.preprocessing.time_conversion import auto_time
from mwi_lab.synthetic.hard_cases import HardCase, simulate

REGISTRY = build_algorithm_registry()
IMAGE_ALGORITHMS = sorted(k for k, entry in REGISTRY.items() if entry.kind == "image")
SLOW = {"csi", "mr_gni", "level_set"}  # solved on a small scan and a coarse grid
TOLERANCE = 1e-3

#: Known faults of the algorithms (F4-F6 in "md files/ENHANCEMENT_PLAN.md"). Phase 2 fixes them and removes the entries:
#: an entry that no longer fails makes its test fail.
_REAL_PART = "only the real part is used, so the picture depends on the phase of the signal (F4)"
_NEIGHBOURS = "smoothing over neighbouring channels takes their order for their place (F5)"
_ABSOLUTE = "quantitative: needs data calibrated to its model (task 2.5)"
KNOWN_FAULTS: dict[tuple[str, str], str] = {
    **{(a, "phase"): _REAL_PART for a in ("dmas", "ds_dmas_cf", "f_dmas", "micf_dmas")},
    **{(a, "order"): _NEIGHBOURS for a in ("mvdr", "robust_capon", "eibmv_rcb_auto", "micf_dmas")},
    **{(a, c): _ABSOLUTE for a in ("csi", "mr_gni", "level_set") for c in ("phase", "scale")},
    ("rytov", "phase"): "the incident field does not cancel (F6)",
    ("rytov", "scale"): "the incident field does not cancel (F6)",
    ("tv_regularization", "rotation"): "the gradient prefers one direction (F6)",
    ("mr_gni", "rotation"): "stops before it has converged",
}


def _domain(algorithm):
    n = 17 if algorithm in SLOW else 33
    if algorithm == "rma":
        return ImagingDomain(x_range=(-0.04, 0.04), y_range=(-0.04, 0.04), nx=n, ny=n, z_range=(0.06, 0.06))
    return ImagingDomain(x_range=(-0.05, 0.05), y_range=(-0.05, 0.05), nx=n, ny=n, phantom_radius_m=0.047)


@lru_cache(maxsize=None)
def _scan(n_freq):
    ds = simulate(HardCase(noise=0.03, n_freq=n_freq), seed=0, targets=[(0.02, 0.01, 1.0)]).target
    ds = subtract_background(ds, "empty_reference")
    ds.reference_S = None
    return ds


@lru_cache(maxsize=None)
def _plane_scan():
    """rma needs a flat, evenly spaced array: 9 x 9 positions, 60 mm in front of the object."""
    x = np.linspace(-0.04, 0.04, 9)
    positions = np.array([(a, b, 0.0) for b in x for a in x])
    freqs = np.linspace(4e9, 10e9, 21)
    r = np.linalg.norm(positions - np.array([0.02, 0.01, 0.06]), axis=1)
    s = np.zeros((81, 81, 21), dtype=complex)
    s[range(81), range(81)] = np.exp(-4j * np.pi * freqs[None, :] * r[:, None] / C0) / r[:, None] ** 2
    pairs = np.column_stack([np.arange(81)] * 2)
    return MWIDataset(S=s, frequencies=freqs, antenna_positions=positions, tx_rx_pairs=pairs, measurement_mode="monostatic")


def _phase(ds):
    ds.S = ds.S * np.exp(1j * np.deg2rad(73.0))


def _scale(ds):
    ds.S = ds.S * 1000.0


def _order(ds):
    ds.tx_rx_pairs = np.random.default_rng(3).permutation(ds.tx_rx_pairs, axis=0)


def _numbering(ds):
    new = np.random.default_rng(4).permutation(len(ds.antenna_positions))
    ds.S = ds.S[np.ix_(new, new)]
    ds.antenna_positions = ds.antenna_positions[new]
    ds.tx_rx_pairs = np.argsort(new)[ds.tx_rx_pairs]


def _rotation(ds):
    p = ds.antenna_positions
    ds.antenna_positions = np.column_stack([-p[:, 1], p[:, 0], p[:, 2]])


CHANGES = {"phase": _phase, "scale": _scale, "order": _order, "numbering": _numbering, "rotation": _rotation}


@lru_cache(maxsize=None)
def _picture(algorithm, change=None):
    ds = (_plane_scan() if algorithm == "rma" else _scan(5 if algorithm in SLOW else 31)).copy()
    if change is not None:
        CHANGES[change](ds)
    if REGISTRY[algorithm].manifest.requires_domain == "time":
        ds = auto_time(ds)
    image = np.nan_to_num(execute_algorithm(REGISTRY, algorithm, ds, _domain(algorithm)).intensity)
    assert image.max() > 0, "the picture is empty"
    image = image / image.max()
    return np.rot90(image) if change == "rotation" else image


@pytest.mark.parametrize("change", CHANGES)
@pytest.mark.parametrize("algorithm", IMAGE_ALGORITHMS)
def test_picture_does_not_depend_on(algorithm, change, request):
    if (algorithm, change) in KNOWN_FAULTS:
        request.applymarker(pytest.mark.xfail(reason=KNOWN_FAULTS[algorithm, change], strict=True))
    difference = float(np.max(np.abs(_picture(algorithm, change) - _picture(algorithm))))
    assert difference <= TOLERANCE, f"the picture changes by up to {100 * difference:.1f} % of its brightest point"
