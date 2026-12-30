"""Dataset transforms from the Preprocessing, DSP, Geometry and Tissue pages; undo / redo / reset.

Mixin for ``MWILabMainWindow``: ``self`` is the main window, so handlers use its panels,
``self.state`` / ``self.dataset`` and ``self._run_async`` directly. Signal wiring stays in app.py.
"""

from __future__ import annotations

import numpy as np
from typing import Any

from PySide6.QtWidgets import QFileDialog, QMessageBox

from mwi_lab.gui.error_box import show_problem
from mwi_lab.gui.paths import remember_dir, start_dir
from mwi_lab.gui.dialogs import CalibrationDialog, MultiFilePairDialog
from mwi_lab.gui.state import BackgroundMedium
from mwi_lab.pipelines.recipe import CONVERT, Step, insert_position
from mwi_lab.preprocessing.propagation import background_model_of, is_dispersion_corrected, set_propagation_medium_from_tissue
from mwi_lab.preprocessing.time_conversion import check_harmonic_grid

from mwi_lab.gui.controllers._common import os_headless, _log


class PreprocessingController:
    """Dataset transforms from the Preprocessing, DSP, Geometry and Tissue pages; undo / redo / reset."""

    # ---- Preprocessing & Geometry Actions ----
    def _on_apply_array(self, pos: Any) -> None:
        if self.dataset is None:
            return
        try:
            self._apply_steps(Step("positions", {"positions": np.asarray(pos, dtype=float).tolist()}))
        except ValueError as exc:
            self._show_error("Array Size Mismatch", str(exc))

    def _on_apply_antenna_subset(self, indices: list[int]) -> None:
        """Filter the active dataset to a user-chosen subset of antennas (undoable via Ctrl+Z)."""
        if self.dataset is None or not indices:
            return
        try:
            out = self._apply_steps(Step("subset", {"indices": [int(i) for i in indices]}))
        except ValueError as exc:
            self._show_error("Antenna Selection", str(exc))
            return
        self.state.status_message.emit(
            f"Active antennas filtered to {out.metadata['antenna_labels']} (press Ctrl+Z to undo)."
        )

    def _on_remap_file_pairs(self, updated_records: list[dict[str, Any]]) -> None:
        """Re-map S-matrix entries according to user-edited (Tx, Rx) indices for loaded .sXp files."""
        if self.dataset is None or self.dataset.S is None:
            return
        try:
            self._apply_steps(Step("remap", {"records": [dict(r) for r in updated_records]}))
        except ValueError as exc:
            self._show_error("Tx/Rx Mapping", str(exc))
            return
        self.state.status_message.emit("Updated file Tx/Rx mapping (press Ctrl+Z to undo).")

    def _on_apply_setup_preset(self, out: Any, notes: list[str]) -> None:
        """One undo step for a whole setup preset (mapping, positions, subset)."""
        if self.dataset is None:
            return
        if out is not self.dataset:
            self._push_dataset_step(out)
        self.state.status_message.emit(" ".join(["Setup preset applied.", *notes]))

    def _on_set_medium(self) -> None:
        if self.dataset is None:
            return
        if is_dispersion_corrected(self.dataset):
            self._show_error("Background medium", "This data is already corrected for dispersion with the earlier medium. Undo that step first.")
            return
        self._apply_steps(Step("medium", {"er": self.preprocessing_panel.sp_er_bg.value()}))

    def _on_apply_measurement_setup(self, medium: str, layers: list[Any]) -> None:
        """Medium first (it sets the velocity), then the delay of the layers in front of it."""
        from mwi_lab.physics.measurement_setup import correct_cover_layers

        ds = self.dataset
        if ds is None:
            self.tissue_panel.setup.lbl.setText("Load a dataset first.")
            return
        if is_dispersion_corrected(ds):
            self.tissue_panel.setup.lbl.setText(
                "Not applied. This data is already corrected for dispersion with the earlier medium; undo that step first.")
            return
        try:  # both steps must work before either is kept
            f = ds.frequencies
            f_ref = float(0.5 * (f[0] + f[-1])) if f is not None and f.size else 3e9
            corrected = correct_cover_layers(set_propagation_medium_from_tissue(ds, medium, f_ref), layers)
        except ValueError as exc:
            self.tissue_panel.setup.lbl.setText(f"Not applied. {exc}")
            return
        self._on_use_background_medium(medium, f_ref)
        if any(la.thickness_m > 0 for la in layers):
            named = all(isinstance(la.medium, str) for la in layers)
            step = Step("cover_layers", {"layers": [[la.medium, la.thickness_m] for la in layers]})
            self._push_dataset_step(corrected, [step] if named else None)
        self.tissue_panel.setup.lbl.setText("Applied: " + "; ".join(corrected.processing_history[len(ds.processing_history):]))

    def _on_measure_medium(self) -> str:
        """Plain-words comparison of the chosen medium with the direct signals in the data."""
        from mwi_lab.physics.measurement_setup import estimate_medium
        from mwi_lab.physics.phantom_match import match_text, match_tissues
        from mwi_lab.physics.tissue import tissue_properties

        ds = self.dataset
        if ds is None:
            return "Load a dataset first."
        try:
            est = estimate_medium(ds)
        except ValueError as exc:
            return str(exc)
        if not est["reliable"]:
            return (f"No clear answer: arrival time does not follow antenna distance (fit R² {est['r2']:.2f}). "
                    "Check the antenna positions and the Tx/Rx file mapping, or use an empty-phantom scan.")
        assert ds.frequencies is not None
        f = float(0.5 * (ds.frequencies[0] + ds.frequencies[-1]))
        name = self.tissue_panel.setup.medium.material()
        expected = float((299792458.0 / tissue_properties(name, f).phase_velocity_m_s[0]) ** 2)
        off = abs(est["eps_eff"] / expected - 1.0)
        verdict = "They agree." if off < 0.15 else "They differ: check the medium, the antenna positions and the file mapping."
        text = (f"Your data gives ε′ ≈ {est['eps_eff']:.1f} (fit R² {est['r2']:.2f}, {est['n_pairs']} antenna pairs); "
                f"{name} is {expected:.1f}. {verdict}")
        try:
            return f"{text}\n{match_text(match_tissues(ds))}"
        except ValueError:
            return text

    def _on_use_background_medium(self, tissue: str, f_ref_hz: float) -> None:
        from mwi_lab.physics.tissue import get_tissue, tissue_properties

        ds = self.dataset
        if ds is not None and is_dispersion_corrected(ds):
            self._show_error("Background medium", "This data is already corrected for dispersion with the earlier medium. Undo that step first.")
            return
        if ds is not None and ds.frequencies is not None and ds.frequencies.size:
            f_ref_hz = float(0.5 * (ds.frequencies[0] + ds.frequencies[-1]))
        p = tissue_properties(tissue, f_ref_hz)
        if not np.isfinite(p.eps_real[0]):
            self._show_error("Background medium", f"{tissue} has no measured value at {f_ref_hz/1e9:.3g} GHz.")
            return
        medium = BackgroundMedium(
            name=tissue,
            eps_r=float(p.eps_real[0]),
            sigma_s_m=float(p.sigma_s_m[0]),
            f_ref_hz=f_ref_hz,
            velocity_m_s=float(p.phase_velocity_m_s[0]),
            details={"citation": getattr(get_tissue(tissue), "citation", ""), "warnings": p.warnings},
        )
        self.state.set_background_medium(medium)
        self.preprocessing_panel.sp_er_bg.setValue(medium.eps_r)
        if ds is not None:
            self._apply_steps(Step("medium_tissue", {"tissue": tissue, "f_ref_hz": f_ref_hz}))
        self.state.status_message.emit(
            f"Background medium: {tissue} (eps' {medium.eps_r:.2f}, v {medium.velocity_m_s/1e8:.3f}e8 m/s)"
        )
        _log.info("Background medium set to %s at %.3f GHz", tissue, f_ref_hz / 1e9)

    def _on_compensate_dispersion(self, max_gain_db: float = 40.0) -> None:
        if self.dataset is None:
            return
        try:
            ds = self.dataset
            if is_dispersion_corrected(ds):
                raise ValueError("This data is already corrected for dispersion. Undo that step to correct it again.")
            steps = [Step("dispersion", {"max_gain_db": max_gain_db})]
            if background_model_of(ds) is None and self.state.background_medium is not None:
                steps.insert(0, Step("medium_tissue", {"tissue": self.state.background_medium.name}))
            self._apply_steps(*steps)
            self.state.status_message.emit("Dispersion corrected for every distance (press Ctrl+Z to undo).")
        except Exception as exc:  # noqa: BLE001
            _log.warning("Dispersion compensation refused: %s", exc)
            if not os_headless():
                show_problem(self, "Dispersion Compensation", str(exc))

    def _on_apply_window(self) -> None:
        if self.dataset is None:
            return
        try:
            win_name = self.preprocessing_panel.cb_win.currentText()
            self._apply_steps(Step("window", {"window": win_name}))
        except Exception as exc:  # noqa: BLE001
            if not os_headless():
                show_problem(self, "This step cannot be applied", str(exc))

    def _on_load_empty_reference_s2p(self, paths: list[str] | str | None = None) -> None:
        """Load an empty-phantom scan (files, folder or .zip) and attach it as reference_S."""
        if self.dataset is None:
            return
        if paths is None:
            paths, _ = QFileDialog.getOpenFileNames(
                self, "Select Empty / Background Reference .s2p Files", start_dir("empty"), "Touchstone (*.s1p *.s2p *.s*p);;All (*)"
            )
            remember_dir("empty", paths[0] if paths else "")
        if not paths:
            return
        try:
            ref_ds = self._assemble_reference(paths)
            if ref_ds is None:
                return
            step = Step("attach_empty")
            if self._on_workbench():
                self._insert_recipe_step(step, {step.uid: ref_ds})
                return
            out = self._apply_steps(step, data={step.uid: ref_ds})
        except Exception as exc:  # noqa: BLE001
            self._show_error("Empty Reference Load Error", str(exc))
            return
        self.preprocessing_panel.set_bg_mode("empty_reference")
        info = out.metadata["reference_info"]
        msg = f"Loaded empty reference scan ({info['files']} files). Click Subtract Empty."
        if info["warnings"]:
            msg += " Warning: " + " ".join(info["warnings"])
        self.state.status_message.emit(msg)

    def _assemble_reference(self, paths: list[str] | str) -> Any:
        """Assemble the empty scan; ask for the Tx/Rx pairs when the filenames do not say."""
        from pathlib import Path

        from mwi_lab.io.loader import is_touchstone_path
        from mwi_lab.io.multi_s2p import assemble_multi_s2p

        if isinstance(paths, list) and len(paths) == 1 and Path(paths[0]).is_dir():
            paths = paths[0]
        try:
            return assemble_multi_s2p(paths, allow_frequency_interpolation=True, name="empty_reference")[0]
        except ValueError as exc:
            if "pair_overrides" not in str(exc) or os_headless():
                raise
        if isinstance(paths, str):
            paths = sorted(str(p) for p in Path(paths).rglob("*") if p.is_file() and is_touchstone_path(p))
        dlg = MultiFilePairDialog(list(paths), self)
        if not dlg.exec():
            return None
        return assemble_multi_s2p(
            paths, pair_overrides=dlg.pair_overrides(), allow_frequency_interpolation=True, name="empty_reference"
        )[0]

    def _on_subtract_empty(self) -> None:
        self.preprocessing_panel.set_bg_mode("empty_reference")
        self._on_bg_sub()

    def _on_bg_sub(self) -> None:
        if self.dataset is None:
            return
        mode = self.preprocessing_panel.bg_mode()
        shift = int(self.preprocessing_panel.sp_rot_shift.value())
        try:
            ds = self._apply_steps(Step("subtract", {"mode": mode, "step_shift": shift}))
        except Exception as exc:  # noqa: BLE001
            self._show_error("Background Subtraction", str(exc))
            return
        report = ds.metadata.get("subtraction_report", {})
        parts = [f"Subtracted background ({mode})."]
        if report.get("dropped"):
            parts.append(f"{report['dropped']} channel(s) had no partner and were dropped.")
        parts.extend(report.get("warnings", []))
        if report.get("note"):
            parts.append(report["note"])
        self.state.status_message.emit(" ".join(parts))

    def _on_expand_channels(self) -> None:
        if self.dataset is None:
            return
        try:
            out = self._apply_steps(Step("expand"))
        except ValueError as exc:
            self._show_error("Extra Channels", str(exc))
            return
        self.state.status_message.emit(f"{out.processing_history[-1]} (press Ctrl+Z to undo).")

    def _on_freq_to_time(self) -> None:
        if self.dataset is None:
            return
        try:
            p = self.preprocessing_panel
            tmode = p.cb_tmode.currentText()
            if tmode == "iczt":
                step = Step("zoom_time", {"t_start_ns": 0.0, "t_stop_ns": 5.0, "window": p.cb_win.currentText()})
            else:
                step = Step("to_time", {
                    "mode": tmode, "pad_factor": p.sp_pad.value(), "window": p.cb_win.currentText(),
                    "keep_complex": p.chk_complex.isChecked(),
                })
            self._apply_steps(step)
        except Exception as exc:  # noqa: BLE001
            if not os_headless():
                show_problem(self, "The conversion to time did not work", str(exc))

    def _on_time_gate(self) -> None:
        if self.dataset is None:
            return
        try:
            p = self.preprocessing_panel
            self._apply_steps(Step("gate", {"t_start_ns": p.sp_gate0.value(), "t_stop_ns": p.sp_gate1.value()}))
        except Exception as exc:  # noqa: BLE001
            if not os_headless():
                show_problem(self, "The time gate cannot be applied", str(exc))

    def _on_extra_preproc_op(self, op_name: str) -> None:
        if self.dataset is None:
            return
        try:
            op = {
                "remove_frequency_outliers": "outliers",
                "resample_uniform_frequency": "resample",
                "detrend_linear_phase": "detrend",
                "normalize_channel_amplitudes": "normalize",
                "compute_hilbert_envelope": "envelope",
                "pulse_compression_matched_filter": "pulse",
                "wavelet_denoise_dataset": "wavelet",
            }.get(op_name)
            if op is not None:
                self._apply_steps(Step(op))
        except Exception as exc:  # noqa: BLE001
            if not os_headless():
                show_problem(self, "This step cannot be applied", str(exc))

    def _on_conditioning_update(self, ds: Any, known: Any = None) -> None:
        """Suggestions for `ds` (unless the page has them) and the data after the ticked ones, in the background."""
        from mwi_lab.gui.panels.conditioning_view import ConditioningResult
        from mwi_lab.preprocessing.conditioning import suggest_steps

        view = self.preprocessing_panel.conditioning
        self._conditioning_no = number = getattr(self, "_conditioning_no", 0) + 1

        def _task() -> Any:
            try:
                steps = suggest_steps(ds) if known is None else known
            except ValueError as exc:
                return str(exc)
            out, errors = ds, []
            for s in steps:
                if not (s.on and s.possible):
                    continue
                try:
                    out = self.recipe_runner.apply(out, Step(s.op, s.params))
                except ValueError as exc:
                    errors.append(f"{s.title}: {exc}")
            return ConditioningResult(steps, ds, out, errors)

        def _done(res: Any) -> None:
            if number != self._conditioning_no or view.dataset is not ds:
                return  # another scan or other ticks meanwhile
            if isinstance(res, str):
                view.show_error(res)
            else:
                view.show_result(res)

        self._run_async(_task, _done, "Checking the S-parameters...", guard_dataset=False)

    def _on_conditioning_apply(self, chosen: list[Any]) -> None:
        """Add the steps where they belong: before a time conversion that is already there, else at the end."""
        if self.dataset is None:
            return
        steps = [Step(s.op, dict(s.params)) for s in chosen]
        recipe = self.state.recipe()
        ops = self.recipe_runner.ops
        if any(s.op in ops and ops[s.op].rank >= CONVERT for s in recipe):
            for step in steps:
                at = insert_position(recipe, step.op, ops)
                recipe = [*recipe[:at], step, *recipe[at:]]
            self._on_recipe_edit(recipe, steps[-1].uid)
            return
        try:
            self._apply_steps(*steps)
        except ValueError as exc:
            self._show_error("Clean and Calibrate", str(exc))
            return
        self.state.status_message.emit(f"{len(steps)} step(s) applied to the S-parameters (press Ctrl+Z to undo).")

    def _on_open_calibration_dialog(self) -> None:
        if self.dataset is None:
            return
        CalibrationDialog(self.dataset, self._push_dataset_step, self).exec()

    def _on_undo_step(self) -> None:
        self.state.undo()

    def _on_redo_step(self) -> None:
        self.state.redo()

    def _on_reset_raw(self) -> None:
        self.state.reset_to_raw()

    def _on_commit_dsp(self, params: dict[str, Any]) -> None:
        """Apply the configured DSP Toolbox conditioning/window/IFFT/gate/filter chain to the active dataset."""
        if self.dataset is None:
            return
        try:
            steps: list[Step] = []
            lo, hi = params.get("fmin_hz"), params.get("fmax_hz")
            if lo is not None or hi is not None:
                steps.append(Step("crop", {
                    "f_min_ghz": None if lo is None else round(lo / 1e9, 9), "f_max_ghz": None if hi is None else round(hi / 1e9, 9),
                }))
            if params.get("remove_rfi"):
                steps.append(Step("outliers"))
            if params.get("detrend_phase"):
                steps.append(Step("detrend"))
            delay_ps = float(params.get("delay_ps", 0.0) or 0.0)
            if abs(delay_ps) > 1e-6:
                steps.append(Step("ref_plane", {"delay_ps": delay_ps}))

            mode = params.get("mode", "bandpass")
            if mode == "iczt":
                t0 = params["gate_start_s"]
                t1 = max(t0 + 0.5e-9, params["gate_stop_s"])
                steps.append(Step("zoom_time", {
                    "t_start_ns": t0 * 1e9, "t_stop_ns": t1 * 1e9, "window": params["window"], "beta": params["beta"],
                }))
            elif mode != "time_only":
                if mode in ("tdr_impulse", "tdr_step"):
                    f = self.dataset.frequencies
                    is_harm = check_harmonic_grid(f)[0] if f is not None else False
                    mode = "lowpass_step" if mode == "tdr_step" else ("lowpass_impulse" if is_harm else "bandpass")
                steps.append(Step("to_time", {
                    "mode": mode, "pad_factor": params["pad_factor"], "window": params["window"], "beta": params["beta"],
                }))

            if params.get("apply_gate"):
                steps.append(Step("gate", {
                    "t_start_ns": params["gate_start_s"] * 1e9, "t_stop_ns": params["gate_stop_s"] * 1e9,
                    "gate_type": params["gate_type"], "shape": params.get("gate_shape", "tukey"),
                }))
            post = {
                "DWT Wavelet Denoise (#27)": "wavelet",
                "Pulse Compression Matched Filter (#19)": "pulse",
                "SVD Clutter Removal (Rank-1)": "svd",
            }.get(str(params.get("post_dsp", "none")))
            if post is not None:
                steps.append(Step(post))
            if steps:
                self._apply_steps(*steps)
        except Exception as exc:  # noqa: BLE001
            if not os_headless():
                show_problem(self, "The signal cannot be applied", str(exc))
