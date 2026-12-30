"""Phase 1.6 tests: nearfield JSON reader and 3 December empty-beaker repeat safety check."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import skrf as rf

from mwi_lab.core.dataset import MWIDataset
from mwi_lab.geometry.grid import suggest_domain
from mwi_lab.io.nearfield_json import load_nearfield_json
from mwi_lab.metrics.evidence import assess_evidence


def test_load_nearfield_json_with_reference_and_ground_truth(tmp_path: Path):
    pos_file = tmp_path / "antenna_positions.txt"
    pos_file.write_text("80 0\n0 80\n-80 0\n0 -80\n", encoding="utf-8")

    freqs = [3.0, 3.5, 4.0]  # GHz
    ref_file = tmp_path / "empty.json"
    ref_file.write_text(
        json.dumps(
            {
                "meta": {},
                "freq": freqs,
                "data": {
                    "t1r2": {"re": [1.0, 1.0, 1.0], "im": [0.0, 0.0, 0.0]},
                    "t1r3": {"re": [0.5, 0.5, 0.5], "im": [0.1, 0.1, 0.1]},
                },
            }
        ),
        encoding="utf-8",
    )
    scan_file = tmp_path / "scan.json"
    scan_file.write_text(
        json.dumps(
            {
                "meta": {"target_x_mm": 15.0, "target_y_mm": -10.0, "radius_mm": 5.0},
                "freq": freqs,
                "data": {
                    "t1r2": {"re": [1.1, 1.2, 1.1], "im": [0.05, -0.02, 0.01]},
                    "t1r3": {"re": [0.6, 0.55, 0.45], "im": [0.12, 0.08, 0.11]},
                },
            }
        ),
        encoding="utf-8",
    )

    ds = load_nearfield_json(scan_file, reference_path=ref_file, antenna_positions_path=pos_file)
    assert ds.S is not None and ds.S.shape == (4, 4, 3)
    assert ds.reference_S is not None and ds.reference_S.shape == (4, 4, 3)
    assert ds.antenna_positions is not None and np.isclose(ds.antenna_positions[0, 0], 0.08)
    assert np.allclose(ds.frequencies, [3.0e9, 3.5e9, 4.0e9])
    assert ds.ground_truth is not None
    t0 = ds.ground_truth["targets"][0]
    assert np.isclose(t0["x"], 0.015) and np.isclose(t0["y"], -0.010)


def test_dec3_empty_beaker_repeat_never_supported():
    """The 3 December empty-beaker repeat must never be graded 'supported'."""
    base = Path(__file__).resolve().parents[1] / "Test_data" / "VNA_measurement 3 Dec"
    f1 = base / "EmptyBeakerA_T1_R3.s2p"
    f2 = base / "EmptyBeakerA_T1_R3_v2.s2p"
    if not (f1.exists() and f2.exists()):
        pytest.skip("3 December measured files not present in Test_data/")

    n1 = rf.Network(str(f1))
    n2 = rf.Network(str(f2))
    freqs = n1.f
    # Minimal 2-antenna geometry (100 mm ring, antennas 1 and 3 on 8-antenna ring)
    angles = np.array([0.0, np.pi / 2.0])
    pos = np.column_stack([0.10 * np.cos(angles), 0.10 * np.sin(angles), np.zeros(2)])

    S = np.zeros((2, 2, freqs.size), dtype=np.complex128)
    ref_S = np.zeros_like(S)
    S[0, 1, :] = n2.s[:, 1, 0]
    ref_S[0, 1, :] = n1.s[:, 1, 0]

    ds = MWIDataset(
        name="dec3_empty_repeat",
        S=S,
        reference_S=ref_S,
        frequencies=freqs,
        antenna_positions=pos,
        tx_rx_pairs=np.array([[0, 1]], dtype=np.int64),
        measurement_mode="bistatic",
        provenance="measured",
    )
    domain = suggest_domain(ds.antenna_positions, ds.propagation_velocity, float(np.max(ds.frequencies)))
    ev = assess_evidence(ds, domain, eps_values=[1.0], scrambles=200)
    assert ev.grade != "supported", f"Empty repeat falsely graded {ev.grade!r}: {ev.sentence}"
