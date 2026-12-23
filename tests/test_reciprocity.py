"""Reciprocity numbers compare only antenna directions that were measured."""

from __future__ import annotations

import numpy as np
import pytest
import skrf as rf

from mwi_lab.algorithms.quality.sparam_audit import analyze
from mwi_lab.core.reciprocity import matrix_errors, pair_error
from mwi_lab.core.validation import validate_dataset
from mwi_lab.io.multi_s2p import assemble_multi_s2p

F = np.linspace(0.5e9, 6e9, 51)


def _scan(folder, pairs, s12_gain=1.0):
    for tx, rx in pairs:
        s = np.zeros((F.size, 2, 2), complex)
        s[:, 0, 0] = s[:, 1, 1] = 0.3
        s[:, 1, 0] = 0.05 * np.exp(-2j * np.pi * F * (tx + rx) * 1e-9)
        s[:, 0, 1] = s12_gain * s[:, 1, 0]
        rf.Network(f=F, f_unit="hz", s=s, z0=50).write_touchstone(f"T{tx}_R{rx}", dir=str(folder))
    return assemble_multi_s2p(folder)


def _check(ds):
    return next(c for c in validate_dataset(ds).checks if c.name.startswith("Reciprocity"))


def test_one_way_scan_is_not_reported_as_141_percent(tmp_path):
    ds, rep = _scan(tmp_path, [(1, 2), (1, 3), (2, 3)])
    assert rep.reciprocity_max_rel_error == pytest.approx(0.0, abs=1e-6)
    assert _check(ds).severity == "Valid"
    assert _check(ds).details["relative_reciprocity_error"] == pytest.approx(0.0, abs=1e-6)
    out = analyze(ds)
    assert "reciprocity_ok" not in out and any("reciprocity skipped" in w for w in out["warnings"])


def test_unmeasured_s12_reports_no_number(tmp_path):
    ds, rep = _scan(tmp_path, [(1, 2)], s12_gain=0.0)
    assert rep.reciprocity_max_rel_error is None
    assert _check(ds).message.startswith("Not checked")


def test_real_asymmetry_is_still_flagged(tmp_path):
    ds, _ = _scan(tmp_path, [(1, 2), (2, 1), (1, 3), (3, 1)])
    ds.S[0, 2] *= 1.2
    assert matrix_errors(ds.S)[(0, 1)] == pytest.approx(0.0, abs=1e-6)
    expected = 0.2 / np.sqrt((1 + 1.2**2) / 2)
    assert _check(ds).severity == "Warning"
    assert _check(ds).details["relative_reciprocity_error"] == pytest.approx(expected, rel=1e-3)
    out = analyze(ds)
    assert out["reciprocity_ok"] is False


def test_pair_error_is_symmetric():
    a, b = np.array([1.0, 2.0]), np.array([1.5, 1.0])
    assert pair_error(a, b) == pair_error(b, a)
    assert pair_error(a, np.zeros(2)) is None
