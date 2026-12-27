"""Workbench page: edits of the processing recipe, signal previews and the shared algorithm choice.

Mixin for ``MWILabMainWindow``. The page has no data of its own: the recipe comes from ``self.state`` and the
algorithm, its settings and the display options are those of the Algorithms page.
"""

from __future__ import annotations

import json
from typing import Any

from mwi_lab.pipelines.recipe import RecipeStepError, Step, insert_position, step_title

LIVE_LIMIT_S = 10.0  # slower algorithms are not started by themselves
_SHOWN_METRICS = (
    ("SMR_dB", "Target/background", 1.0, "dB"), ("peak_over_background_dB", "Peak over background", 1.0, "dB"),
    ("localization_error_m", "Position error", 1e3, "mm"),
)


class WorkbenchController:
    """Recipe editing and the Workbench page."""

    _settings_dirty = False  # the algorithm or its settings changed after the image was made
    _live_waiting = False
    _preview_no = 0
    _recipe_task_id: Any = None
    _bars_put_away: Any = None

    def _on_workbench(self) -> bool:
        return self.shell.current_workspace == "workbench"

    # ---- keeping the page current ----
    def _refresh_workbench(self) -> None:
        self.workbench_panel.refresh(self.dataset, self.raw_dataset, self.state.recipe())

    def _refresh_workbench_algorithm(self) -> None:
        """Copy the algorithm choice, its settings and the run state from the Algorithms page."""
        src, wb = self.algorithms_panel, self.workbench_panel
        aid = src.current_id()
        entry = self.registry.get(aid)
        if entry is None:
            return
        try:
            params = json.loads(src.txt_params.toPlainText() or "{}")
        except ValueError:
            params = dict(entry.default_params)
        wb.set_algorithm(aid, entry.manifest.name, params, entry.params)
        if entry.kind == "image":
            wb.set_run_state(
                src.lbl_run_state.text(), src.btn_run_main.isEnabled(), self._algorithm_running(),
                src._run_fix_action, src.btn_run_fix.text(),
            )
        else:
            wb.set_run_state("Choose an imaging algorithm under Image.", False, False, "", "")
        notes = []
        band = src.bandwidth.band()
        if band is not None:
            notes.append(f"Only {band[0] / 1e9:.2f} to {band[1] / 1e9:.2f} GHz is used (bandwidth bar on the Algorithms page).")
        if src.bandwidth.dispersion_on():
            notes.append("Dispersion is corrected automatically (switch on the Algorithms page).")
        wb.set_note(" ".join(notes))

    def _on_image_drawn(self) -> None:
        """The Algorithms page drew an image: show the same one here."""
        src, wb = self.algorithms_panel, self.workbench_panel
        res = self.last_result
        wb.sp_floor.blockSignals(True)
        wb.sp_floor.setValue(src.sp_db_floor.value())
        wb.sp_floor.blockSignals(False)
        wb.set_slices(not src.slice_bar.isHidden(), src.sl_slice.value(), src.sl_slice.maximum(), src.lbl_slice_pos.text())
        wb.show_image(*src.drawn_image, self._metrics_text(res))

    def _metrics_text(self, res: Any) -> str:
        """Name, quality and run time of the image."""
        if res is None:
            return ""
        flat: dict[str, Any] = {}
        for k, v in (self.last_metrics or {}).items():
            flat.update(v if isinstance(v, dict) else {k: v})
        parts = [res.algorithm_name]
        for key, label, scale, unit in _SHOWN_METRICS:
            v = flat.get(key)
            if isinstance(v, (int, float)) and v == v:
                parts.append(f"{label} {v * scale:.1f} {unit}")
        parts.append(f"{res.runtime_s:.2f} s")
        return "   ".join(parts)

    # ---- changing the recipe ----
    def _on_recipe_edit(self, steps: list[Step], select_uid: str, data: Any = None) -> None:
        """Make the data again with `steps`. It is kept only when every step works."""
        raw = self.raw_dataset
        if raw is None or self.dataset is None:
            return
        wb = self.workbench_panel
        wb.stop_scheduled_run()
        extra = {**self.state.step_data, **(data or {})}

        def _task(task_context: Any = None) -> Any:
            try:
                return self.recipe_runner.run(raw, steps, extra, task_context)
            except RecipeStepError as exc:  # an answer for the page, not a crash
                return exc

        def _done(out: Any) -> None:
            wb.set_busy(False)
            if isinstance(out, RecipeStepError):
                name = step_title(out.step, self.recipe_runner.ops)
                wb.revert_ticks()
                wb.set_error(f"Not changed. {name}: {out.reason}")
                self.state.status_message.emit(f"Not changed. {name} cannot run there.")
                return
            if self.dataset is None or self.dataset.antenna_positions is None:
                self.geometry_panel.auto_fit(out)
            self.state.replace_recipe(out, steps, data)
            wb.select_step(select_uid)
            self.state.status_message.emit("Steps updated (press Ctrl+Z to undo).")

        wb.set_busy(True)
        self._recipe_task_id = self._run_async(_task, _done, "Updating the steps...", guard_dataset=True)

    def _insert_recipe_step(self, step: Step, data: Any = None) -> None:
        """Put a step where it belongs, instead of at the end."""
        steps = self.state.recipe()
        at = insert_position(steps, step.op, self.recipe_runner.ops)
        self._on_recipe_edit([*steps[:at], step, *steps[at:]], step.uid, data)

    def _release_workbench(self) -> None:
        """A finished, failed or cancelled task must not leave the page locked."""
        rec = self.tasks.records.get(self._recipe_task_id)
        if rec is None or rec.status != "running":
            self.workbench_panel.set_busy(False)
        if self._live_waiting and not self._algorithm_running():
            self._live_waiting = False
            self._run_if_live()

    # ---- image ----
    def _run_if_live(self) -> None:
        """Make the image again shortly after a change, when that is switched on."""
        wb = self.workbench_panel
        entry = self.registry.get(self._selected_algo_id())
        if not self._on_workbench() or not wb.chk_live.isChecked() or self.last_result is None or self.dataset is None:
            return
        if entry is None or entry.kind != "image" or self.last_result.runtime_s > LIVE_LIMIT_S:
            return
        if self._algorithm_running():  # its result belongs to the older settings
            self._live_waiting = True
            self._on_cancel_algorithm()
            return
        if self._run_compatibility(entry).can_run:
            wb.schedule_run(typing=self._settings_dirty)

    def _on_live_run(self) -> None:
        if self._on_workbench() and not self._algorithm_running() and (self._settings_dirty or self.state.result_is_stale()):
            self._on_run_algorithm()

    def _on_workbench_algorithm(self, aid: str) -> None:
        cb = self.algorithms_panel.cb_algo
        cb.setCurrentIndex(cb.findData(aid))
        self._refresh_workbench_algorithm()
        self._settings_changed()

    def _on_workbench_params(self, params: dict[str, Any]) -> None:
        self.algorithms_panel.set_params_dict(params)
        self._settings_changed()

    def _settings_changed(self) -> None:
        if self.last_result is not None:
            self._settings_dirty = True
            self.workbench_panel.set_stale(True)
        self._run_if_live()

    # ---- signals ----
    def _on_workbench_preview(self, index: int) -> None:
        """Data before and after step `index`; -1 is the scan, one past the end is the final data."""
        raw, wb = self.raw_dataset, self.workbench_panel
        steps = self.state.recipe()
        if raw is None or self.dataset is None:
            return
        self._preview_no += 1
        number = self._preview_no
        if index < 0:
            wb.show_signals(None, raw, "The scan as it was loaded.")
            return
        if index >= len(steps):
            wb.show_signals(None, self.dataset, "After all steps: this is what the algorithm reads.")
            return
        step, data = steps[index], dict(self.state.step_data)
        name = step_title(step, self.recipe_runner.ops)

        def _task() -> Any:
            return self.recipe_runner.run(raw, steps[:index], data), self.recipe_runner.run(raw, steps[: index + 1], data)

        def _done(out: Any) -> None:
            if number != self._preview_no:  # another row was selected meanwhile
                return
            before, after = out
            text = f"Before and after: {name}." if step.enabled else f"{name} is switched off."
            if (before.time_signals is None) != (after.time_signals is None):
                before, text = None, f"After: {name}."
            wb.show_signals(before, after, text)

        self._run_async(_task, _done, "Reading the signals...", guard_dataset=True)

    # ---- page layout ----
    def _sync_page_bars(self, workspace_id: str) -> None:
        """Picture pages need the room, so guide bars and side panel go; pages without settings lose the panel."""
        tabs = self.shell.tab_widgets.get(workspace_id)
        page = tabs.currentWidget() if tabs is not None else None
        away = workspace_id == "workbench" or (
            page is not None and (any(page is p or page.isAncestorOf(p) for p in (self.algorithms_panel, self.comparison_panel))))
        if away:
            wanted = [self.stepper_toolbar, self.next_step_toolbar, self.dock_properties]
        else:
            quiet = workspace_id in ("home", "report") and hasattr(self, "dock_properties")
            wanted = [self.dock_properties] if quiet else []
        ours = self._bars_put_away or []
        for w in ours:
            if w not in wanted:
                w.show()
        kept = [w for w in wanted if w in ours or not w.isHidden()]
        for w in kept:
            w.hide()
        self._bars_put_away = kept or None
