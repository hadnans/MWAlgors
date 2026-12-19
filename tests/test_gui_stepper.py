"""Pure-Python tests for `compute_steps` (GUI Redesign Phase 6); no widgets created."""

from __future__ import annotations

from types import SimpleNamespace

from mwi_lab.gui.shell.stepper import STEP_DEFS, compute_steps


def _state(dataset=None, result=None, undo=()):
    return SimpleNamespace(dataset=dataset, last_result=result, undo_stack=list(undo))


def _ds(time=False, name="demo"):
    return SimpleNamespace(name=name, time_signals=object() if time else None)


def _by_id(steps):
    return {s.id: s for s in steps}


def test_always_seven_steps_in_order():
    steps = compute_steps(_state(), False, 0, "")
    assert [s.id for s in steps] == [d[0] for d in STEP_DEFS]
    assert len(steps) == 7


def test_no_dataset():
    s = _by_id(compute_steps(_state(), False, 0, ""))
    assert s["load"].state == "current"
    for sid in ("validate", "preprocess", "geometry", "reconstruct", "compare", "export"):
        assert s[sid].state == "blocked", sid
    assert "Load a dataset" in s["reconstruct"].tooltip


def test_dataset_only_without_array():
    s = _by_id(compute_steps(_state(_ds()), False, 0, "Valid"))
    assert s["load"].state == "done"
    assert s["validate"].state == "done"
    assert s["preprocess"].state == "optional"
    assert "Frequency-to-Time" in s["preprocess"].tooltip
    assert s["geometry"].state == "current"
    assert "antenna_positions" in s["geometry"].tooltip
    assert s["reconstruct"].state == "todo"
    assert s["compare"].state == "blocked"
    assert s["export"].state == "blocked"


def test_dataset_with_time_and_array():
    s = _by_id(compute_steps(_state(_ds(time=True)), True, 0, "Warning"))
    assert s["validate"].state == "done" and "warnings" in s["validate"].tooltip
    assert s["preprocess"].state == "optional"
    assert "Frequency-to-Time" not in s["preprocess"].tooltip
    assert s["geometry"].state == "done"
    assert s["reconstruct"].state == "current"


def test_critical_validation_blocks():
    s = _by_id(compute_steps(_state(_ds()), True, 0, "Critical"))
    assert s["validate"].state == "blocked"
    assert s["reconstruct"].state == "blocked"


def test_preprocessed_marks_done():
    s = _by_id(compute_steps(_state(_ds(), undo=[1]), True, 0, "Valid"))
    assert s["preprocess"].state == "done"


def test_with_result_one_run():
    s = _by_id(compute_steps(_state(_ds(time=True), result=object()), True, 1, "Valid"))
    assert s["reconstruct"].state == "done"
    assert s["compare"].state == "optional"
    assert "second algorithm" in s["compare"].tooltip
    assert s["export"].state == "current"


def test_with_two_runs():
    s = _by_id(compute_steps(_state(_ds(time=True), result=object()), True, 2, "Valid"))
    assert s["compare"].state == "optional"
    assert "2 runs" in s["compare"].tooltip
    assert s["export"].state == "current"
    assert sum(1 for x in s.values() if x.state == "current") == 1
