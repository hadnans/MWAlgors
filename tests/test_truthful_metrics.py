"""Numbers that cannot hide a missed target or call an empty scan a success."""

import numpy as np
import pytest

from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.metrics.evaluation import evaluate_reconstruction
from mwi_lab.postprocessing.blobs import match_targets

DOMAIN = ImagingDomain(x_range=(-0.05, 0.05), y_range=(-0.05, 0.05), nx=101, ny=101)


def picture(*spots, floor=0.0):
    """An image with one round spot per (x, y, brightness)."""
    x, y = DOMAIN.points[:, 0], DOMAIN.points[:, 1]
    img = floor + sum(a * np.exp(-((x - px) ** 2 + (y - py) ** 2) / 2e-5) for px, py, a in spots)
    res = ReconstructionResult("das", "DAS", DOMAIN.grid_shape, DOMAIN.x, DOMAIN.y, intensity=img.reshape(DOMAIN.grid_shape))
    res.finalize_representations()
    return res


def scene(*targets):
    return MWIDataset(ground_truth={"targets": [{"x": x, "y": y} for x, y in targets]})


def test_a_missed_target_is_reported():
    m = evaluate_reconstruction(picture((0.02, 0.0, 1.0)), DOMAIN, scene((0.02, 0.0), (-0.02, 0.01)))
    assert m["localization_error_m"] == pytest.approx(0.0, abs=1e-9)  # the old number alone looked perfect
    assert (m["found"], m["missed"], m["false_spots"]) == (1, 1, 0)
    assert m["target_errors_m"] == [pytest.approx(0.0, abs=1e-9), None]


def test_every_spot_of_an_empty_scene_is_false():
    m = evaluate_reconstruction(picture((0.02, 0.0, 1.0), (-0.02, 0.0, 0.8)), DOMAIN, scene())
    assert (m["found"], m["missed"], m["false_spots"]) == (0, 0, 2)
    assert "localization_error_m" not in m


def test_unknown_truth_claims_nothing():
    m = evaluate_reconstruction(picture((0.02, 0.0, 1.0)), DOMAIN, MWIDataset())
    assert "missed" not in m and "false_spots" not in m


def test_spots_and_targets_pair_one_to_one():
    spots = [{"x_m": 0.0, "y_m": 0.0}, {"x_m": 0.004, "y_m": 0.0}, {"x_m": 0.05, "y_m": 0.0}]
    m = match_targets(spots, [{"x": 0.003, "y": 0.0}, {"x": 0.009, "y": 0.0}])
    assert (m["found"], m["missed"], m["false_spots"]) == (2, 0, 1)
    assert sorted(m["target_errors_m"]) == pytest.approx([0.003, 0.005])
    near = match_targets(spots[:1], [{"x": 0.0, "y": 0.0, "z": 0.02}])
    assert near["missed"] == 1  # the right place at the wrong height is not a hit


def test_peak_over_background():
    m = evaluate_reconstruction(picture((0.02, 0.0, 1.0), floor=0.01), DOMAIN)
    assert m["peak_over_background_dB"] == pytest.approx(20.0, abs=0.2)
    assert "Not proof" in m["peak_over_background_note"]
    assert "SCR_dB" in m  # kept for one version
    flat = picture((0.02, 0.0, 1.0))
    flat.intensity = np.where(flat.intensity > 0.5, flat.intensity, 0.0)
    assert evaluate_reconstruction(flat, DOMAIN)["peak_over_background_dB"] is None  # no background to compare with
