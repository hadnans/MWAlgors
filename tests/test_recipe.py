"""The processing recipe: same numbers as the single steps, partial reruns, fixed steps, sessions, old pages."""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

from mwi_lab.algorithms.registry import build_algorithm_registry
from mwi_lab.core.setup_ops import subset_antennas
from mwi_lab.experiments.batch import run_batch, with_layout
from mwi_lab.gui.state import AppState
from mwi_lab.pipelines.recipe import (
    FIXED,
    OPS,
    RecipeRunner,
    RecipeStepError,
    Step,
    first_unlocked,
    get_recipe,
    insert_position,
    order_notes,
    set_recipe,
)
from mwi_lab.preprocessing.frequency import apply_frequency_window, crop_frequency_band, normalize_channel_amplitudes
from mwi_lab.preprocessing.propagation import set_propagation_medium, set_propagation_medium_from_tissue
from mwi_lab.preprocessing.reference import attach_reference, subtract_background
from mwi_lab.preprocessing.time_conversion import auto_time, iczt_to_time
from mwi_lab.preprocessing.time_domain import apply_time_gate
from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers


def _scan(x=0.02, n=8, amplitude=1.0):
    return simulate_point_scatterers([PointScatterer(x, -0.01, reflectivity=amplitude)], n_antennas=n, n_freq=64)


def _scan_of_all_pairs():
    """A scan between all antenna pairs whose empty scan holds the direct signals, which a calibration needs."""
    scan = simulate_point_scatterers([PointScatterer(0.02, -0.01)], n_antennas=6, n_freq=64, measurement_mode="multistatic")
    pos = scan.antenna_positions
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    away = d > 0
    empty = scan.copy()
    empty.S = np.zeros_like(scan.S)
    empty.S[away] = np.exp(-2j * np.pi * scan.frequencies * d[away][:, None] / 299_792_458.0) / d[away][:, None]
    scan.S = scan.S + empty.S
    return attach_reference(scan, empty)


@pytest.fixture(scope="module")
def registry():
    return build_algorithm_registry()


@pytest.fixture()
def runner(registry):
    return RecipeRunner(registry)


def _same(a, b):
    for name in ("S", "time_signals", "time", "frequencies", "antenna_positions", "reference_S"):
        x, y = getattr(a, name), getattr(b, name)
        assert (x is None) == (y is None), name
        if x is not None:
            np.testing.assert_array_equal(x, y, err_msg=name)
    assert a.propagation_velocity == b.propagation_velocity
    assert a.processing_history == b.processing_history


def test_recipe_gives_exactly_what_the_single_steps_give(runner):
    raw, empty = _scan(), _scan(amplitude=0.1)
    attach = Step("attach_empty")
    steps = [
        Step("subset", {"indices": [0, 1, 2, 4, 5, 6]}), attach, Step("subtract", {"mode": "empty_reference"}),
        Step("medium", {"er": 4.0}), Step("crop", {"f_min_ghz": 2.0, "f_max_ghz": 7.0}), Step("normalize"),
        Step("window", {"window": "hamming"}), Step("to_time"), Step("gate", {"t_start_ns": 0.4, "t_stop_ns": 4.0}),
    ]
    want = subset_antennas(raw, [0, 1, 2, 4, 5, 6])
    want = subtract_background(attach_reference(want, empty), "empty_reference", 1)
    want = crop_frequency_band(set_propagation_medium(want, 4.0), 2e9, 7e9)
    want = auto_time(apply_frequency_window(normalize_channel_amplitudes(want), window="hamming"))
    want = apply_time_gate(want, 0.4e-9, 4e-9)
    _same(runner.run(raw, steps, {attach.uid: empty}), want)

    tissue = runner.run(raw, [Step("medium_tissue", {"tissue": "muscle"}), Step("zoom_time", {"window": "hann"})])
    _same(tissue, iczt_to_time(set_propagation_medium_from_tissue(raw, "muscle"), 0.0, 5e-9, n_time=512, window="hann"))


def test_every_step_that_can_be_added_runs_with_its_defaults(runner):
    raw = attach_reference(_scan(), _scan(amplitude=0.1))
    timed = auto_time(raw)
    media = set_propagation_medium_from_tissue(raw, "muscle")
    pairs = _scan_of_all_pairs()
    failed = {}
    for op, spec in runner.ops.items():
        if not spec.addable:
            continue
        base = {"dispersion": media, "system_cal": pairs}.get(op, timed if spec.rank == 6 else raw)
        try:
            runner.apply(base, Step(op))
        except Exception as exc:  # noqa: BLE001
            failed[op] = repr(exc)
    assert not failed


def test_only_the_changed_step_and_later_ones_run_again(runner):
    raw = _scan()
    steps = [Step("medium", {"er": 2.0}), Step("normalize"), Step("to_time"), Step("gate", {"t_start_ns": 0.2, "t_stop_ns": 3.0})]
    runner.run(raw, steps)
    assert runner.last_run == [0, 1, 2, 3]
    steps[3] = Step("gate", {"t_start_ns": 0.5, "t_stop_ns": 3.0}, uid=steps[3].uid)
    edited = runner.run(raw, steps)
    assert runner.last_run == [3]
    _same(edited, RecipeRunner({}).run(raw, steps))
    steps[1] = Step("normalize", enabled=False, uid=steps[1].uid)
    off = runner.run(raw, steps)
    assert runner.last_run == [2, 3]
    assert not any("normalize" in h for h in off.processing_history)
    other = _scan(x=-0.03)
    runner.run(other, steps)  # another scan never reads the stored steps of the first
    assert runner.last_run == [0, 2, 3]


def test_running_changes_neither_the_scan_nor_stored_steps(runner):
    raw = _scan()
    before = raw.S.copy()
    steps = [Step("medium", {"er": 2.0}), Step("to_time")]
    out = runner.run(raw, steps)
    out.time_signals[:] = 0
    out.metadata["junk"] = 1
    np.testing.assert_array_equal(raw.S, before)
    again = runner.run(raw, steps)
    assert runner.last_run == [] and np.any(again.time_signals) and "junk" not in again.metadata


def test_a_step_that_cannot_run_is_named(runner):
    with pytest.raises(RecipeStepError, match="Step 2, Time gate") as err:
        runner.run(_scan(), [Step("medium", {"er": 2.0}), Step("gate")])
    assert err.value.index == 1
    with pytest.raises(RecipeStepError, match="invalid|must be|below|range|>="):
        runner.run(_scan(), [Step("medium", {"er": -3.0})])


def test_new_steps_go_where_they_belong_and_wrong_places_are_noted():
    steps = [Step("medium"), Step("to_time"), Step("gate")]
    assert insert_position(steps, "subtract", OPS) == 0
    assert insert_position(steps, "crop", OPS) == 1
    assert insert_position(steps, "svd", OPS) == 3
    fixed = [Step(FIXED), *steps]
    assert insert_position(fixed, "subtract", OPS) == 1 and first_unlocked(fixed) == 0
    assert first_unlocked([Step("medium"), Step(FIXED), Step("gate")]) == 1
    assert list(order_notes([Step("to_time"), Step("crop")], OPS)) == [1]
    assert not order_notes([Step("crop"), Step("to_time")], OPS)


def test_state_records_every_change_and_undo_restores_the_recipe(runner):
    state = AppState()
    raw = _scan()
    state.set_dataset(raw)
    assert state.recipe() == []
    step = Step("medium", {"er": 3.0})
    state.push_step(runner.apply(state.dataset, step), [step])
    unknown = state.dataset.copy()
    unknown.S = unknown.S * 2.0
    unknown.processing_history.append("my_own_calibration(x)")
    state.push_step(unknown)  # a page that does not describe its change
    recipe = state.recipe()
    assert [s.op for s in recipe] == ["medium", FIXED]
    replay = runner.run(state.raw_dataset, recipe, state.step_data)
    np.testing.assert_array_equal(replay.S, state.dataset.S)
    state.undo()
    assert [s.op for s in state.recipe()] == ["medium"]
    state.redo()
    assert [s.op for s in state.recipe()] == ["medium", FIXED]
    state.reset_to_raw()
    assert state.recipe() == []


def test_a_file_that_carries_a_recipe_starts_clean():
    state = AppState()
    raw = _scan()
    set_recipe(raw, [Step("medium", {"er": 3.0})])
    state.set_dataset(raw)
    assert state.recipe() == []


def test_session_keeps_the_recipe_and_its_empty_scan(runner, tmp_path):
    from mwi_lab.gui.session import load_session, save_session

    state = AppState()
    state.set_dataset(_scan())
    attach, sub = Step("attach_empty"), Step("subtract", {"mode": "empty_reference"})
    data = {attach.uid: _scan(amplitude=0.1)}
    ds = runner.apply(runner.apply(state.dataset, attach, data), sub)
    state.push_step(ds, [attach, sub], data)
    path = tmp_path / "a.mwisession"
    save_session(path, state, {})
    fresh = AppState()
    load_session(path, fresh, {})
    assert fresh.recipe() == state.recipe()
    replay = RecipeRunner({}).run(fresh.raw_dataset, fresh.recipe(), fresh.step_data)
    np.testing.assert_array_equal(replay.S, state.dataset.S)


def test_batch_never_invents_a_layout(tmp_path):
    good, bare, other = _scan(), _scan(), _scan(n=6)
    layout = good.antenna_positions
    bare.antenna_positions = other.antenna_positions = None
    assert with_layout(good, None)[1] == "file"
    assert with_layout(bare, layout)[1] == "loaded scan"
    with pytest.raises(ValueError, match="8 antennas, not 6"):
        with_layout(other, layout)

    files = {tmp_path / "good": good, tmp_path / "bare": bare, tmp_path / "other": other}

    class _Result:
        algorithm_id, runtime_s = "das", 0.1

    def _load(p):
        if p.name == "broken":
            raise OSError("cannot read")
        return files[p]

    rows = run_batch([*files, tmp_path / "broken"], _load, lambda ds: (_Result, {"smr": 1.0}), layout)
    assert [r["status"].split(":")[0] for r in rows] == ["ok", "ok", "skipped", "skipped"]
    assert [r["antenna_layout"] for r in rows[:2]] == ["file", "loaded scan"]
    assert "cannot read" in rows[3]["status"]


# ---------------------------------------------------------------------- in the app
@pytest.fixture(scope="module")
def win():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from mwi_lab.gui.app import MWILabMainWindow

    w = MWILabMainWindow(initial_theme="dark")
    w.geometry_panel.sp_nx.setValue(21)
    w.geometry_panel.sp_ny.setValue(21)
    w._test_app = app
    yield w
    w.setWindowModified(False)
    w.close()


def _wait(w):
    for _ in range(20):
        w.tasks.wait_all(timeout_s=60.0)
        w._test_app.processEvents()
        if not w.tasks.active_count():
            break
    w._test_app.processEvents()


def test_steps_from_the_old_pages_are_editable_recipe_steps(win):
    win._set_dataset(_scan())
    win.preprocessing_panel.sp_er_bg.setValue(2.5)
    win._on_set_medium()
    win._on_apply_window()
    win._on_auto_prepare_time_domain()
    recipe = win.state.recipe()
    assert [s.op for s in recipe] == ["medium", "window", "to_time"]
    _same(win.recipe_runner.run(win.state.raw_dataset, recipe, win.state.step_data), win.dataset)


def test_an_old_image_is_marked_until_it_is_made_again(win):
    win._set_dataset(_scan())
    win._on_auto_prepare_time_domain()
    win._on_run_algorithm()
    _wait(win)
    assert win.last_result is not None
    assert not win.state.result_is_stale() and win.algorithms_panel.lbl_stale.isHidden()
    win.preprocessing_panel.sp_er_bg.setValue(9.0)
    win._on_set_medium()
    assert win.state.result_is_stale() and not win.algorithms_panel.lbl_stale.isHidden()
    win.state.undo()  # back to the data the image was made from
    assert not win.state.result_is_stale() and win.algorithms_panel.lbl_stale.isHidden()
    win.state.redo()
    win._on_run_algorithm()
    _wait(win)
    assert not win.state.result_is_stale() and get_recipe(win.dataset)
