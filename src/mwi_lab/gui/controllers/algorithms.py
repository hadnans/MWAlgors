"""Algorithm selection and execution for every KIND, the PSF jump, and hybrid pipelines.

Mixin for ``MWILabMainWindow``: ``self`` is the main window, so handlers use its panels,
``self.state`` / ``self.dataset`` and ``self._run_async`` directly. Signal wiring stays in app.py.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any
import json

import numpy as np
from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox

from mwi_lab.geometry.grid import finer_domain
from mwi_lab.metrics.evidence import assess_evidence
from mwi_lab.gui.error_box import show_problem
from mwi_lab.gui.paths import remember_dir, start_path
from mwi_lab.algorithms.registry import check_input
from mwi_lab.core.compatibility import CompatibilityResult, check_algorithm_compatibility
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.core.fingerprint import stamp_result
from mwi_lab.core.setup_ops import n_antennas_of
from mwi_lab.gui.import_dialog import ImportScanDialog
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.pipelines.builder import execute_pipeline, save_pipeline, validate_pipeline
from mwi_lab.pipelines.chain import ChainSession
from mwi_lab.pipelines.quick import quick_image
from mwi_lab.pipelines.recipe import ALGO_PREFIX, Step
from mwi_lab.preprocessing.frequency import crop_frequency_band
from mwi_lab.preprocessing.propagation import MODELS_DISPERSION, background_model_of, check_dispersion, dispersion_input, is_dispersion_corrected
from mwi_lab.preprocessing.time_conversion import AUTO_TIME_SETTINGS, auto_time, check_sweep, remake_time_signals

from mwi_lab.gui.controllers._common import os_headless
from mwi_lab.gui.errors import action_text, explain_error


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

    def _algorithm_running(self) -> bool:
        return any(r.status == "running" and r.task_id == self._active_algo_task_id for r in self.tasks.records.values())

    def _refresh_run_bar(self) -> None:
        self._show_run_state()
        self._refresh_workbench_algorithm()

    def _show_run_state(self) -> None:
        """Say on the page whether the selected algorithm can run now, and if not, why."""
        panel = self.algorithms_panel
        entry = self.registry.get(self._selected_algo_id())
        running = self._algorithm_running()
        panel.set_running(running)
        if entry is None:
            panel.set_run_state("", "Pick an algorithm in the list.", False, "")
            return
        name = entry.manifest.name
        if running:
            panel.set_run_state(name, "Running… the result appears below when it is done.", False, "")
        elif self.dataset is None:
            panel.set_run_state(name, "Load a dataset first.", False, "Warning", "data.import", "Load data")
        elif entry.kind == "unavailable":
            why = "Needs a trained model, which is not included." if entry.manifest.requires_training_data else "Not available here."
            panel.set_run_state(name, f"Cannot run: {why} Pick another algorithm.", False, "Critical")
        elif entry.manifest.requires_calibration_standards:
            panel.set_run_state(name, "Ready. Run asks for your measured calibration standards.", True, "Valid")
        elif entry.kind == "postprocess" and self.last_result is None:
            panel.set_run_state(
                name, "Cannot run yet: it improves an existing image. Run an imaging algorithm such as DAS first.",
                False, "Warning",
            )
        else:
            comp = self._run_compatibility(entry)
            if not comp.can_run:
                texts: list[str] = []
                action = ""
                for reason in comp.reasons:
                    title, plain, fix = explain_error(reason)
                    text = reason if title == "Something went wrong" else plain
                    if text not in texts:
                        texts.append(text)
                    action = action or fix or ""
                panel.set_run_state(
                    name, "Cannot run: " + " ".join(texts), False, "Critical", action, action_text(action) if action else ""
                )
            elif comp.warnings:
                panel.set_run_state(name, "Ready. Note: " + " ".join(comp.warnings), True, "Warning")
            else:
                panel.set_run_state(name, "Ready to run (F5).", True, "Valid")

    def _run_compatibility(self, entry: Any) -> Any:
        """Compatibility as Run sees it: S(f) is converted to s(t) automatically when needed."""
        ds = self.dataset
        assert ds is not None
        try:  # what Run would stop on, said before the user presses it
            check_input(entry, ds)
            if entry.manifest.requires_domain == "time" and ds.time_signals is None and ds.frequencies is not None:
                check_sweep(ds.frequencies)
        except ValueError as exc:
            return CompatibilityResult(entry.manifest.algorithm_id, "Not Applicable", reasons=[str(exc)])
        if entry.manifest.requires_domain == "time" and ds.time_signals is None and ds.S is not None and ds.frequencies is not None:
            # Check against a cheap stand-in; the real conversion happens on Run.
            ds = replace(ds, time_signals=np.zeros((ds.n_channels, 2), dtype=complex), time=np.arange(2.0),
                         time_signal_kind="complex_analytic")
        return check_algorithm_compatibility(entry.manifest, ds, context=self.context_flags)

    def _refresh_compatibility_badge(self) -> None:
        self._refresh_run_bar()
        aid = self._selected_algo_id()
        lbl = self.algorithms_panel.lbl_compat
        self.algorithms_panel.show_requirements(self.dataset, self.context_flags)
        if self.dataset is None or aid not in self.registry:
            lbl.setText("Load a dataset first.")
            lbl.setToolTip("")
            return
        comp = self._run_compatibility(self.registry[aid])
        if self.registry[aid].manifest.requires_calibration_standards:
            lbl.setText("Run opens the calibration dialog.")
            lbl.setToolTip("The measured standards are chosen there.")
            lbl.setProperty("severity", "Valid")
            lbl.style().unpolish(lbl)
            lbl.style().polish(lbl)
            return
        if comp.reasons:
            txt = f"Does not fit this scan. {' '.join(comp.reasons)}"
            lbl.setProperty("severity", "Critical")
        elif comp.warnings:
            txt = f"Can run on this scan. Note: {' '.join(comp.warnings)}"
            lbl.setProperty("severity", "Warning")
        else:
            txt = "Can run on this scan."
            lbl.setProperty("severity", "Valid")
        lbl.style().unpolish(lbl)
        lbl.style().polish(lbl)
        lbl.setText(txt)
        lbl.setToolTip("The tab Needs lists every requirement.")

    def _current_domain(self) -> ImagingDomain:
        return self.geometry_panel.current_domain()

    def _on_auto_prepare_time_domain(self) -> None:
        """Compute time-domain s(t) from S(f)/Δf via bandpass IFFT and commit to the active dataset."""
        if self.dataset is None or self.dataset.S is None or self.dataset.frequencies is None:
            return
        self._apply_steps(Step("to_time", dict(AUTO_TIME_SETTINGS)))
        self.state.status_message.emit("Auto-computed time-domain s(t) from S(f)/Δf (press Ctrl+Z to undo).")

    def _in_chosen_band(self, ds: MWIDataset, entry: Any) -> MWIDataset:
        """`ds` limited to the bandwidth bar, with its time signals made again from that band."""
        band = self.algorithms_panel.bandwidth.band()
        if band is None or ds.S is None or ds.frequencies is None:
            return ds
        if ds.time_signals is not None:
            return remake_time_signals(crop_frequency_band(ds, *band), ds)
        return self._time_domain_version(entry, crop_frequency_band(ds, *band))

    def _refresh_dispersion(self) -> None:
        """Tell the run manager whether every imaging algorithm reads dispersion-corrected data."""
        bar, ds = self.algorithms_panel.bandwidth, self.dataset
        medium, problem = "", "Load a dataset first."
        if ds is not None:
            model = background_model_of(ds)
            medium = str(getattr(model, "name", "") or "")
            if ds.S is None:
                problem = "Dispersion correction needs frequency-domain S-parameters."
            elif is_dispersion_corrected(ds):
                problem = "The loaded data is already corrected (Tissue & Physics)."
            else:
                problem = "" if model is not None else "Set the medium first: Tissue & Physics, My Setup, Apply to data."
        bar.set_dispersion(medium, problem)
        gain = float(self.tissue_panel.sp_maxgain.value())
        self.experiment_mgr.prepare = (
            (lambda data, aid: dispersion_input(data, aid, gain)) if bar.dispersion_on() else None
        )

    def _on_band_changed(self) -> None:
        """Make the image again when the bar or the dispersion switch changes, once there is an image to update."""
        self._refresh_dispersion()
        entry = self.registry.get(self._selected_algo_id())
        if (
            self.algorithms_panel.bandwidth.chk_live.isChecked()
            and self.last_result is not None
            and entry is not None
            and entry.kind == "image"
        ):
            self._on_run_algorithm()

    def _time_domain_version(self, entry: Any, ds: MWIDataset | None = None) -> MWIDataset:
        """The active dataset, converted to time signals when `entry` needs them. Nothing is committed."""
        ds = ds if ds is not None else self.dataset
        assert ds is not None
        if (
            entry is not None
            and entry.manifest.requires_domain == "time"
            and ds.time_signals is None
            and ds.S is not None
            and ds.frequencies is not None
        ):
            return auto_time(ds)
        return ds

    def _ensure_time_domain_if_needed(self, entry: Any) -> MWIDataset:
        ds = self._time_domain_version(entry)
        if ds is not self.dataset:
            self._push_dataset_step(ds, [Step("to_time", dict(AUTO_TIME_SETTINGS))])
            self.state.status_message.emit(f"Auto-computed s(t) from S(f)/Δf for {entry.manifest.name}.")
        return ds

    def _on_run_algorithm(self) -> None:
        if self.dataset is None:
            if not os_headless():
                QMessageBox.information(self, "No Dataset", "Load or generate a dataset first.")
            return
        if self._algorithm_running():
            self.state.status_message.emit("An algorithm is still running. Wait for it or press Cancel.")
            return
        aid = self._selected_algo_id()
        try:
            params = json.loads(self.algorithms_panel.txt_params.toPlainText() or "{}")
        except Exception as exc:  # noqa: BLE001
            if not os_headless():
                show_problem(self, "Invalid Parameters JSON", str(exc))
            return

        entry = self.registry.get(aid)
        if entry is not None and entry.kind != "unavailable" and not entry.manifest.requires_calibration_standards:
            # Check the data as it would be after the automatic conversion, before changing anything.
            try:
                candidate = self._time_domain_version(entry)
            except ValueError as exc:
                self._show_error("Cannot run this algorithm", str(exc))
                return
            comp = check_algorithm_compatibility(entry.manifest, candidate, context=self.context_flags)
            if not comp.can_run:
                self._show_error("Cannot run this algorithm", f"{entry.manifest.name}: " + "; ".join(comp.reasons))
                return
        ds = self._ensure_time_domain_if_needed(entry)
        if entry is not None and entry.kind != "image":
            self._run_non_image_algorithm(aid, params)
            return
        try:
            ds = self._in_chosen_band(ds, entry)
        except ValueError as exc:
            self._show_error("Bandwidth", str(exc))
            return
        gain = self.tissue_panel.sp_maxgain.value() if self.algorithms_panel.bandwidth.dispersion_on() else None
        if gain is not None and aid not in MODELS_DISPERSION:
            try:
                check_dispersion(ds)
            except ValueError as exc:
                self._show_error("Correct dispersion", str(exc))
                return
        band = self.algorithms_panel.bandwidth.band()
        full_hash = self.state.dataset_hash()
        domain = self._current_domain()
        ctx = dict(self.context_flags)
        cache_key = (
            full_hash,
            band,
            gain,
            aid,
            json.dumps(params, sort_keys=True, default=str),
            f"{domain.x_range}:{domain.y_range}:{domain.z_range}:{domain.nx}:{domain.ny}:{domain.nz}:{domain.phantom_radius_m}",
        )
        if cache_key in self._algo_cache:
            rec = self._algo_cache[cache_key]
            self._apply_algo_record(rec, ds)
            self.state.status_message.emit(f"Loaded cached result for {aid}")
            self._show_algorithms_page()
            return

        self.algorithms_panel.btn_cancel.setEnabled(True)

        def _task(task_context: Any = None) -> Any:
            rec = self.experiment_mgr.run_and_record(ds, domain, aid, params=params, context=ctx, task_context=task_context)
            fine = finer_domain(domain, rec.result.runtime_s)
            if fine is not None:
                self.experiment_mgr.records.remove(rec)
                rec = self.experiment_mgr.run_and_record(ds, fine, aid, params=params, context=ctx, task_context=task_context)
            return rec

        def _done(rec: Any) -> None:
            self.algorithms_panel.btn_cancel.setEnabled(False)
            if band is not None:  # made from the active data, so it is not stale
                rec.result.metadata.update(dataset_hash=full_hash, band_hz=list(band))
                rec.result.warnings.append(f"Bandwidth used: {band[0]/1e9:.2f} to {band[1]/1e9:.2f} GHz.")
            self._algo_cache[cache_key] = rec
            self._apply_algo_record(rec, ds)
            self._show_algorithms_page()

        self._active_algo_task_id = self._run_async(
            _task,
            _done,
            f"Running {aid}...",
            guard_dataset=True,
        )
        self._refresh_run_bar()

    def _on_quick_image(self) -> None:
        """One click from data to picture, as a single undo step."""
        if self.dataset is None:
            self._picture_after_import = True
            self._on_load_single_file()
            if self.dataset is None:  # cancelled, or a set is still being assembled: _report_assembly goes on then
                self._picture_after_import = self._assembling
                return
            self._picture_after_import = False
        original = ds = self.dataset
        steps: list[Step] = []
        if self.algorithms_panel.bandwidth.band() is not None and ds.frequencies is not None:
            bar = self.algorithms_panel.bandwidth
            bar.set_band(float(ds.frequencies.min()), float(ds.frequencies.max()))  # Quick Image uses all of it
        if ds.antenna_positions is None:
            if os_headless():
                self._show_error("Quick Image", "Quick Image needs antenna positions, and none are loaded.")
                return
            last = (self.state.last_layout or {}).get("positions")
            dlg = ImportScanDialog(parent=self, layout_only=True, n_antennas=n_antennas_of(ds), last_positions=last)
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return
            steps.append(Step("positions", {"positions": np.asarray(dlg.values()["positions"], dtype=float).tolist()}))
            try:
                ds = self.recipe_runner.apply(ds, steps[0])
            except ValueError as exc:
                self._show_error("Quick Image", str(exc))
                return
            self.geometry_panel.auto_fit(ds)
        domain = self._current_domain()
        ctx = dict(self.context_flags)

        def _task(task_context: Any = None) -> Any:
            from mwi_lab.pipelines.auto_image import auto_image

            auto = auto_image(ds, self.registry, self.experiment_mgr, domain, ctx, task_context=task_context)
            notes = list(auto.reasons) + list(auto.advice)
            return auto.dataset, auto.record, notes

        def _done(out: Any) -> None:
            self.algorithms_panel.btn_cancel.setEnabled(False)
            prepared, rec, notes = out
            if prepared is not original:
                added = prepared.processing_history[len(ds.processing_history):]
                if any("subtract" in h for h in added):
                    steps.append(Step("subtract", {"mode": "empty_reference"}))
                if any("to_time(" in h for h in added):
                    steps.append(Step("to_time", dict(AUTO_TIME_SETTINGS)))
                self.state.know_hash(prepared, rec.result.metadata["dataset_hash"])
                self._push_dataset_step(prepared, steps)
            self._apply_algo_record(rec, prepared)
            self.algorithms_panel.set_run_notes(notes)
            self._goto_page("workbench.recipe")  # the largest picture
            self.state.status_message.emit("Quick Image is ready.")

        self.algorithms_panel.btn_cancel.setEnabled(True)
        self._active_algo_task_id = self._run_async(
            _task, _done, "Making the image...", guard_dataset=True
        )
        self._refresh_run_bar()

    def _show_algorithms_page(self) -> None:
        if self._on_workbench():  # the image is on that page too
            self.workbench_panel.tabs.setCurrentIndex(0)
            return
        idx = self.stack.indexOf(self.algorithms_panel)
        if idx >= 0:
            self.tabs.setCurrentIndex(idx)

    def _run_non_image_algorithm(self, aid: str, params: dict[str, Any]) -> None:
        """transform -> new dataset step, analysis -> curves, postprocess -> applied to the last image."""
        from mwi_lab.algorithms.registry import run_entry

        entry = self.registry[aid]
        if entry.manifest.requires_calibration_standards and self.dataset is not None:
            from mwi_lab.gui.dialogs import CalibrationDialog
            CalibrationDialog(self.dataset, self._push_dataset_step, self, initial_tab=aid).exec()
            return
        if entry.kind == "unavailable":
            msg = f"{entry.manifest.name}: {entry.manifest.implementation_status}"
            self.state.status_message.emit(msg)
            self._show_error("Not runnable here", msg + "\n\n" + self.algorithms_panel.req_list.text())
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
                self._push_dataset_step(out, [Step(ALGO_PREFIX + aid, dict(params))])
                self.state.status_message.emit(f"Applied {aid}: dataset updated ({len(out.processing_history)} steps)")
            elif entry.kind == "analysis" and isinstance(out, dict):
                self.algorithms_panel.show_analysis(out)
                self.state.status_message.emit(f"{aid}: analysis ready")
            elif isinstance(out, ReconstructionResult):
                made_from = (last.metadata or {}).get("dataset_hash") if last is not None else None
                stamp_result(out, ds, domain)
                if made_from is not None:  # improving an old image does not make it up to date
                    out.metadata["dataset_hash"] = made_from
                self.last_result = out
                self._update_result_buttons(True)
                self._redraw_image()
                self.algorithms_panel.show_metrics({"algorithm_id": out.algorithm_id, "runtime_s": out.runtime_s})
                self.state.status_message.emit(f"{aid}: applied to the last image")

        self.algorithms_panel.btn_cancel.setEnabled(True)
        self._active_algo_task_id = self._run_async(
            _task, _done, f"Running {aid}...", guard_dataset=True
        )
        self._refresh_run_bar()

    def _grade_picture(self, result: Any, ds: MWIDataset, domain: Any = None) -> None:
        """Every 2-D picture says whether the paths agree on its spot (`metrics/evidence.py`)."""
        if "evidence" in result.metadata or result.grid_z is not None and len(result.grid_z) > 1:
            return
        try:
            found = assess_evidence(ds, domain or self._current_domain(), eps_confirmed=bool(ds.metadata.get("eps_confirmed")), scrambles=200)
        except Exception:  # noqa: BLE001 - no frequency data or no positions: the picture stays ungraded
            return
        result.metadata["evidence"] = found.as_dict()

    def _apply_algo_record(self, rec: Any, ds: MWIDataset) -> None:
        ds_now = self.dataset
        if ds_now is not None and ds_now.frequencies is not None and ds_now.frequencies.size > 1:
            span = float(np.ptp(ds_now.frequencies))
            self.algorithms_panel.best_width_m = ds_now.propagation_velocity / (2 * span) if span > 0 else 0.0
        self._grade_picture(rec.result, ds)
        notes = list(rec.result.warnings)
        img = rec.result.normalized_image
        if img is not None and not np.any(img):
            notes.append("The image is empty: nothing was found with these settings.")
        self.algorithms_panel.set_run_notes(notes)
        self._settings_dirty = False
        self.state.set_result(rec.result, rec.metrics)
        self._update_result_buttons(True)
        gt_xy: list[tuple[float, float]] = []
        if ds.ground_truth and isinstance(ds.ground_truth.get("targets"), list):
            gt_xy = [(float(t["x"]), float(t["y"])) for t in ds.ground_truth["targets"] if "x" in t and "y" in t]
        self.algorithms_panel.redraw_image(self.last_result, ground_truth_xy=gt_xy)
        self.algorithms_panel.show_metrics(rec.metrics)
        self.comparison_panel.refresh_history(self.experiment_mgr.records)
        self.algorithms_panel.strip.set_records(self.experiment_mgr.records)
        self._refresh_stepper()
        if getattr(self.algorithms_panel, "chk_multi_window", None) is not None and self.algorithms_panel.chk_multi_window.isChecked():
            self._on_popout_result_window(result=rec.result, metrics=rec.metrics)

    def _on_open_run_window(self, run_id: str) -> None:
        """Double-click in the comparison history: open that exact run (the table is sortable)."""
        rec = next((r for r in self.experiment_mgr.records if r.run_id == run_id), None)
        if rec is not None:
            self._on_popout_result_window(result=rec.result, metrics=rec.metrics)

    def _close_result_windows(self) -> None:
        for win in list(getattr(self, "_result_windows", [])):
            try:
                win.close()
            except RuntimeError:  # already deleted by Qt
                pass
        self._result_windows = []

    def _on_cancel_algorithm(self) -> None:
        if self._active_algo_task_id is None:
            self.tasks.cancel_all()  # Esc also stops the other background computations
        else:
            self.tasks.cancel(self._active_algo_task_id)
            self.algorithms_panel.btn_cancel.setEnabled(False)
            self.algorithms_panel.btn_cancel_main.setEnabled(False)
            self.algorithms_panel.lbl_run_state.setText("Stopping… the current calculation ends first, then its result is discarded.")

    def _redraw_image(self) -> None:
        gt_xy: list[tuple[float, float]] = []
        if self.dataset and self.dataset.ground_truth and isinstance(self.dataset.ground_truth.get("targets"), list):
            gt_xy = [(float(t["x"]), float(t["y"])) for t in self.dataset.ground_truth["targets"] if "x" in t and "y" in t]
        self.algorithms_panel.redraw_image(self.last_result, ground_truth_xy=gt_xy)
        self._refresh_stepper()  # also shows or hides the out-of-date note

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

        def _provider() -> dict[str, Any]:
            cur_gt: list[tuple[float, float]] = []
            if self.dataset and self.dataset.ground_truth and isinstance(self.dataset.ground_truth.get("targets"), list):
                cur_gt = [(float(t["x"]), float(t["y"])) for t in self.dataset.ground_truth["targets"] if "x" in t and "y" in t]
            return {
                "ground_truth_xy": cur_gt,
                "scale_text": self.algorithms_panel.cb_scale.currentText(),
                "db_floor": self.algorithms_panel.sp_db_floor.value(),
                "cmap_name": self.algorithms_panel.cb_cmap.currentText(),
                "dataset_hash": self.state.dataset_hash(),
            }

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

        def _forget(*_: Any, w: Any = win) -> None:
            if w in self._result_windows:
                self._result_windows.remove(w)

        win.destroyed.connect(_forget)
        win.set_current_hash(self.state.dataset_hash())
        offset = 28 * ((len(self._result_windows) - 1) % 6)
        win.move(self.x() + 80 + offset, self.y() + 60 + offset)
        win.show()
        win.raise_()
        return win


    # ---- Guided chain ----
    def _chain_session(self, reset: bool = False) -> Any:
        """The chain on the active dataset; a new one when the data or grid changed."""
        if self.dataset is None:
            return None
        key = (self.state.dataset_hash(), repr(self._current_domain()))
        if reset or getattr(self, "_chain", None) is None or self._chain[0] != key:
            session = ChainSession(
                self.registry, self.dataset, self._current_domain(), self.context_flags, manager=self.experiment_mgr
            )
            self._chain = (key, session)
        return self._chain[1]

    def _refresh_chain(self) -> None:
        session = self._chain_session()
        if session is None:
            self.pipelines_panel.show_chain([], [])
            return
        self.pipelines_panel.show_chain(session.options(), [f"{s.stage_type}: {s.op_name}" for s in session.stages])

    def _on_chain_run(self, aid: str, session: Any = None) -> None:
        session = session or self._chain_session()
        if session is None:
            return

        def _task() -> Any:
            return session.run_step(aid)

        def _done(out: Any) -> None:
            if isinstance(out, ReconstructionResult):
                self.last_result = out
                self._update_result_buttons(True)
                self._redraw_image()
                self.comparison_panel.refresh_history(self.experiment_mgr.records)
            elif isinstance(out, dict):
                self.algorithms_panel.show_analysis(out)
            self._refresh_chain()
            self.state.status_message.emit(f"Chain step done: {aid}")

        self._run_async(
            _task,
            _done,
            f"Running {aid}...",
            trigger_widgets=[self.pipelines_panel.btn_chain_run],
            guard_dataset=True,
        )

    def _on_chain_undo(self) -> None:
        session = self._chain_session()
        if session is not None and session.undo():
            self.last_result = session.result
            self._update_result_buttons(session.result is not None)
            self._redraw_image()
            self._refresh_chain()

    def _on_chain_reset(self) -> None:
        self._chain_session(reset=True)
        self._refresh_chain()

    def _on_chain_to_editor(self) -> None:
        session = self._chain_session()
        if session is not None and session.stages:
            self.pipelines_panel.set_pipeline(session.to_pipeline())

    def _next_step_session(self) -> Any:
        """Session for the menu beside the result title: it continues from the shown image."""
        if self.dataset is None:
            return None
        return ChainSession(
            self.registry,
            self.dataset,
            self._current_domain(),
            self.context_flags,
            manager=self.experiment_mgr,
            result=self.last_result,
        )

    def _next_step_options(self) -> list[Any]:
        session = self._next_step_session()
        return [] if session is None else session.options()

    def _on_run_next_algorithm(self, aid: str) -> None:
        session = self._next_step_session()
        if session is None:
            return
        entry = self.registry.get(aid)
        if entry is not None and entry.kind == "transform":
            try:
                session.run_step(aid)
            except Exception as exc:  # noqa: BLE001
                self._show_error("Next step", str(exc))
                return
            self._push_dataset_step(session.dataset, [
                Step("to_time" if s.op_name == "sparam_to_time" else ALGO_PREFIX + s.op_name, dict(s.params))
                for s in session.stages
            ])
            return
        self._on_chain_run(aid, session)

    def _check_pipeline(self, pipeline: Any) -> Any:
        if getattr(self, "state", None) is None or self.dataset is None:
            return None
        return validate_pipeline(pipeline, self.dataset, self.registry, context=self.context_flags)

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
        active_hash = self.state.dataset_hash()
        if self.experiment_mgr.prepare is not None:
            try:
                ds = self.experiment_mgr.prepare(ds, "pipeline")
            except ValueError as exc:
                self._show_error("Correct dispersion", str(exc))
                return

        def _task() -> Any:
            return execute_pipeline(p, ds, domain, self.registry, context=ctx)

        def _done(out: Any) -> None:
            fused, branches, rep = out
            self._pipeline_done = True
            fused.metadata["dataset_hash"] = active_hash  # made from the active data, so it is not stale
            self.last_result = fused
            self._update_result_buttons(True)
            self._redraw_image()
            self.pipelines_panel.txt_pipeline_log.setPlainText(
                f"Executed {p.name} (branches={[b.algorithm_id for b in branches]})\n"
                f"Runtime: {fused.runtime_s:.4f}s\n"
                f"Trace: {rep.stage_trace}\nWarnings: {rep.warnings}"
                + (f"\nMetrics (before display-only enhancement): {fused.metadata['metrics']}" if "metrics" in fused.metadata else "")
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
        path, _ = QFileDialog.getSaveFileName(self, "Save Pipeline", start_path("save", "pipeline.yaml"), "YAML/JSON (*.yaml *.yml *.json)")
        remember_dir("save", path)
        if not path:
            return
        p = self.pipelines_panel.current_pipeline()
        save_pipeline(p, path)
        self.state.add_saved_pipeline(path)
        QMessageBox.information(self, "Saved", f"Pipeline saved to {path}")
