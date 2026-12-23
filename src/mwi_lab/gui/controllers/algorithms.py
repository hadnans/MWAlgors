"""Algorithm selection and execution for every KIND, the PSF jump, and hybrid pipelines.

Mixin for ``MWILabMainWindow``: ``self`` is the main window, so handlers use its panels,
``self.state`` / ``self.dataset`` and ``self._run_async`` directly. Signal wiring stays in app.py.
"""

from __future__ import annotations

from typing import Any
import json

from PySide6.QtWidgets import QFileDialog, QMessageBox

from mwi_lab.core.compatibility import check_algorithm_compatibility
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.pipelines.builder import execute_pipeline, save_pipeline, validate_pipeline

from mwi_lab.gui.controllers._common import os_headless


class AlgorithmsController:
    """Algorithm selection and execution for every KIND, the PSF jump, and hybrid pipelines."""

    # ---- Algorithms Actions ----
    def _selected_algo_id(self) -> str:
        data = self.algorithms_panel.cb_algo.currentData()
        return str(data) if data else "das"

    def _on_algo_changed(self) -> None:
        aid = self._selected_algo_id()
        if aid not in self.registry:
            return
        # Header strip, typed parameter form, principle / requirements / PSF tabs come from the algorithm file.
        self.algorithms_panel.show_algorithm(aid)
        self._refresh_compatibility_badge()

    def _on_find_algorithm(self) -> None:
        idx = self.stack.indexOf(self.algorithms_panel)
        if idx >= 0:
            self.tabs.setCurrentIndex(idx)
        self.algorithms_panel.ed_search.setFocus()
        self.algorithms_panel.ed_search.selectAll()

    def _on_open_psf(self, aid: str) -> None:
        self.psf_panel.select(aid)
        idx = self.stack.indexOf(self.psf_panel)
        if idx >= 0:
            self.tabs.setCurrentIndex(idx)

    def _refresh_compatibility_badge(self) -> None:
        aid = self._selected_algo_id()
        lbl = self.algorithms_panel.lbl_compat
        if self.dataset is None or aid not in self.registry:
            lbl.setText("Compatibility: Load a dataset first")
            lbl.setToolTip("Load or generate a dataset to inspect compatibility rules.")
            return
        comp = check_algorithm_compatibility(self.registry[aid].manifest, self.dataset, context=self.context_flags)
        txt = f"Compatibility: {comp.status}"
        if comp.reasons:
            txt += f" ({'; '.join(comp.reasons)})"
            lbl.setProperty("severity", "Critical")
        elif comp.warnings:
            txt += f" (Warnings: {'; '.join(comp.warnings)})"
            lbl.setProperty("severity", "Warning")
        else:
            lbl.setProperty("severity", "Valid")
        lbl.style().unpolish(lbl)
        lbl.style().polish(lbl)
        lbl.setText(txt)
        lbl.setToolTip("\n".join(comp.reasons or comp.warnings or ["Compatible"]))

    def _current_domain(self) -> ImagingDomain:
        return self.geometry_panel.current_domain()

    def _on_auto_prepare_time_domain(self) -> None:
        """Compute time-domain s(t) from S(f)/Δf via bandpass IFFT and commit to the active dataset."""
        if self.dataset is None or self.dataset.S is None or self.dataset.frequencies is None:
            return
        from mwi_lab.preprocessing.time_conversion import sparam_to_time
        ds_t = sparam_to_time(self.dataset, mode="bandpass", pad_factor=4, window="hann", keep_complex=True)
        self._push_dataset_step(ds_t)
        self.state.status_message.emit("Auto-computed time-domain s(t) from S(f)/Δf (press Ctrl+Z to undo).")

    def _ensure_time_domain_if_needed(self, entry: Any) -> MWIDataset:
        assert self.dataset is not None
        ds = self.dataset
        if (
            entry is not None
            and entry.manifest.requires_domain == "time"
            and ds.time_signals is None
            and ds.S is not None
            and ds.frequencies is not None
        ):
            from mwi_lab.preprocessing.time_conversion import sparam_to_time
            ds = sparam_to_time(ds, mode="bandpass", pad_factor=4, window="hann", keep_complex=True)
            self._push_dataset_step(ds)
            self.state.status_message.emit(f"Auto-computed s(t) from S(f)/Δf for {entry.manifest.name}.")
        return ds

    def _on_run_algorithm(self) -> None:
        if self.dataset is None:
            if not os_headless():
                QMessageBox.information(self, "No Dataset", "Load or generate a dataset first.")
            return
        aid = self._selected_algo_id()
        try:
            params = json.loads(self.algorithms_panel.txt_params.toPlainText() or "{}")
        except Exception as exc:  # noqa: BLE001
            if not os_headless():
                QMessageBox.warning(self, "Invalid Parameters JSON", str(exc))
            return

        entry = self.registry.get(aid)
        ds = self._ensure_time_domain_if_needed(entry)
        if entry is not None and entry.kind != "image":
            self._run_non_image_algorithm(aid, params)
            return
        domain = self._current_domain()
        ctx = dict(self.context_flags)
        cache_key = (
            self.state.dataset_hash(),
            aid,
            json.dumps(params, sort_keys=True, default=str),
            f"{domain.x_range}:{domain.y_range}:{domain.nx}:{domain.ny}:{domain.phantom_radius_m}",
        )
        if cache_key in self._algo_cache:
            rec = self._algo_cache[cache_key]
            self._apply_algo_record(rec, ds)
            self.state.status_message.emit(f"Loaded cached result for {aid}")
            return

        self.algorithms_panel.btn_cancel.setEnabled(True)

        def _task() -> Any:
            return self.experiment_mgr.run_and_record(ds, domain, aid, params=params, context=ctx)

        def _done(rec: Any) -> None:
            self.algorithms_panel.btn_cancel.setEnabled(False)
            self._algo_cache[cache_key] = rec
            self._apply_algo_record(rec, ds)

        self._active_algo_task_id = self._run_async(
            _task,
            _done,
            f"Running {aid}...",
            trigger_widgets=[self.algorithms_panel.btn_run],
            guard_dataset=True,
        )

    def _run_non_image_algorithm(self, aid: str, params: dict[str, Any]) -> None:
        """transform -> new dataset step, analysis -> curves, postprocess -> applied to the last image."""
        from mwi_lab.algorithms.registry import run_entry

        entry = self.registry[aid]
        if aid in ("solt", "trl", "two_x_thru", "afr", "ref_plane_ext") and self.dataset is not None:
            from mwi_lab.gui.dialogs import CalibrationDialog
            CalibrationDialog(self.dataset, self._push_dataset_step, self, initial_tab=aid).exec()
            return
        if entry.kind == "unavailable":
            msg = f"{entry.manifest.name}: {entry.manifest.implementation_status}"
            self.state.status_message.emit(msg)
            self._show_error("Not runnable here", msg + "\n\n" + self.algorithms_panel.txt_req.toPlainText())
            return
        ds = self.dataset
        assert ds is not None
        comp = check_algorithm_compatibility(entry.manifest, ds, context=self.context_flags)
        if not comp.can_run:
            self._show_error("Incompatible", f"{comp.status}: " + "; ".join(comp.reasons))
            return
        if entry.kind == "postprocess" and self.last_result is None:
            self._show_error("No image yet", f"'{aid}' post-processes an image: run an imaging algorithm first.")
            return
        domain = self._current_domain()
        last = self.last_result

        def _task() -> Any:
            return run_entry(self.registry, aid, ds, domain, params, last_result=last)

        def _done(out: Any) -> None:
            self.algorithms_panel.btn_cancel.setEnabled(False)
            if entry.kind == "transform" and isinstance(out, MWIDataset):
                self._push_dataset_step(out)
                self.state.status_message.emit(f"Applied {aid}: dataset updated ({len(out.processing_history)} steps)")
            elif entry.kind == "analysis" and isinstance(out, dict):
                self.algorithms_panel.show_analysis(out)
                self.state.status_message.emit(f"{aid}: analysis ready")
            elif isinstance(out, ReconstructionResult):
                self.last_result = out
                self._update_result_buttons(True)
                self._redraw_image()
                self.algorithms_panel.show_metrics({"algorithm_id": out.algorithm_id, "runtime_s": out.runtime_s})
                self.state.status_message.emit(f"{aid}: applied to the last image")

        self.algorithms_panel.btn_cancel.setEnabled(True)
        self._active_algo_task_id = self._run_async(
            _task, _done, f"Running {aid}...", trigger_widgets=[self.algorithms_panel.btn_run], guard_dataset=True
        )

    def _apply_algo_record(self, rec: Any, ds: MWIDataset) -> None:
        self.state.set_result(rec.result, rec.metrics)
        self._update_result_buttons(True)
        gt_xy: list[tuple[float, float]] = []
        if ds.ground_truth and isinstance(ds.ground_truth.get("targets"), list):
            gt_xy = [(float(t["x"]), float(t["y"])) for t in ds.ground_truth["targets"] if "x" in t and "y" in t]
        self.algorithms_panel.redraw_image(self.last_result, ground_truth_xy=gt_xy)
        self.algorithms_panel.show_metrics(rec.metrics)
        self.comparison_panel.refresh_history(self.experiment_mgr.records)
        if getattr(self.algorithms_panel, "chk_multi_window", None) is not None and self.algorithms_panel.chk_multi_window.isChecked():
            self._on_popout_result_window(result=rec.result, metrics=rec.metrics)

    def _on_cancel_algorithm(self) -> None:
        if self._active_algo_task_id is not None:
            self.tasks.cancel(self._active_algo_task_id)
            self.algorithms_panel.btn_cancel.setEnabled(False)

    def _redraw_image(self) -> None:
        gt_xy: list[tuple[float, float]] = []
        if self.dataset and self.dataset.ground_truth and isinstance(self.dataset.ground_truth.get("targets"), list):
            gt_xy = [(float(t["x"]), float(t["y"])) for t in self.dataset.ground_truth["targets"] if "x" in t and "y" in t]
        self.algorithms_panel.redraw_image(self.last_result, ground_truth_xy=gt_xy)

    def _on_popout_result_window(
        self,
        result: ReconstructionResult | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> Any:
        res = result if result is not None else self.last_result
        if res is None:
            return None
        from mwi_lab.gui.result_window import AlgorithmResultWindow
        gt_xy: list[tuple[float, float]] = []
        if self.dataset and self.dataset.ground_truth and isinstance(self.dataset.ground_truth.get("targets"), list):
            gt_xy = [(float(t["x"]), float(t["y"])) for t in self.dataset.ground_truth["targets"] if "x" in t and "y" in t]
        met = metrics if metrics is not None else getattr(self.state, "last_metrics", {})

        def _provider() -> tuple[ReconstructionResult | None, list[tuple[float, float]]]:
            cur_gt: list[tuple[float, float]] = []
            if self.dataset and self.dataset.ground_truth and isinstance(self.dataset.ground_truth.get("targets"), list):
                cur_gt = [(float(t["x"]), float(t["y"])) for t in self.dataset.ground_truth["targets"] if "x" in t and "y" in t]
            return self.last_result, cur_gt

        win = AlgorithmResultWindow(
            res,
            metrics=met,
            ground_truth_xy=gt_xy,
            scale_text=self.algorithms_panel.cb_scale.currentText(),
            db_floor=self.algorithms_panel.sp_db_floor.value(),
            cmap_name=self.algorithms_panel.cb_cmap.currentText(),
            on_refresh_provider=_provider,
            parent=None,
        )
        if not hasattr(self, "_result_windows"):
            self._result_windows: list[Any] = []
        self._result_windows.append(win)
        offset = 28 * ((len(self._result_windows) - 1) % 6)
        win.move(self.x() + 80 + offset, self.y() + 60 + offset)
        win.show()
        win.raise_()
        return win


    # ---- Hybrid Pipeline Actions ----
    def _on_validate_pipeline(self) -> None:
        if self.dataset is None:
            return
        p = self.pipelines_panel.current_pipeline()
        rep = validate_pipeline(p, self.dataset, self.registry, context=self.context_flags)
        self.pipelines_panel.txt_pipeline_log.setPlainText(
            f"Valid: {rep.is_valid}\nTrace: {rep.stage_trace}\nErrors: {rep.errors}\nWarnings: {rep.warnings}"
        )

    def _on_run_pipeline(self) -> None:
        if self.dataset is None:
            return
        p = self.pipelines_panel.current_pipeline()
        ds = self.dataset
        domain = self._current_domain()
        ctx = dict(self.context_flags)

        def _task() -> Any:
            return execute_pipeline(p, ds, domain, self.registry, context=ctx)

        def _done(out: Any) -> None:
            fused, branches, rep = out
            self.last_result = fused
            self._update_result_buttons(True)
            self._redraw_image()
            self.pipelines_panel.txt_pipeline_log.setPlainText(
                f"Executed {p.name} (branches={[b.algorithm_id for b in branches]})\n"
                f"Runtime: {fused.runtime_s:.4f}s\n"
                f"Trace: {rep.stage_trace}\nWarnings: {rep.warnings}"
            )
            self.tabs.setCurrentIndex(self.stack.indexOf(self.algorithms_panel))

        self._run_async(
            _task,
            _done,
            f"Running pipeline {p.name}...",
            trigger_widgets=[self.pipelines_panel.btn_run_p],
            guard_dataset=True,
        )

    def _on_save_pipeline(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save Pipeline", "pipeline.yaml", "YAML/JSON (*.yaml *.yml *.json)")
        if not path:
            return
        p = self.pipelines_panel.current_pipeline()
        save_pipeline(p, path)
        self.state.add_saved_pipeline(path)
        QMessageBox.information(self, "Saved", f"Pipeline saved to {path}")
