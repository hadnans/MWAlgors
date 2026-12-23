"""Dataset transforms from the Preprocessing, DSP, Geometry and Tissue pages; undo / redo / reset.

Mixin for ``MWILabMainWindow``: ``self`` is the main window, so handlers use its panels,
``self.state`` / ``self.dataset`` and ``self._run_async`` directly. Signal wiring stays in app.py.
"""

from __future__ import annotations

import numpy as np
from typing import Any

from PySide6.QtWidgets import QFileDialog, QMessageBox

from mwi_lab.gui.paths import remember_dir, start_dir
from mwi_lab.core.setup_ops import remap_pairs, set_positions, subset_antennas
from mwi_lab.core.channels import expand_channels
from mwi_lab.gui.dialogs import CalibrationDialog, MultiFilePairDialog
from mwi_lab.preprocessing.reference import attach_reference, subtract_background
from mwi_lab.gui.state import BackgroundMedium
from mwi_lab.preprocessing.calibration import apply_reference_plane_extension
from mwi_lab.preprocessing.frequency import (
    apply_frequency_window,
    crop_frequency_band,
    detrend_linear_phase,
    normalize_channel_amplitudes,
    remove_frequency_outliers,
    resample_uniform_frequency,
)
from mwi_lab.preprocessing.propagation import (
    compensate_dispersion,
    set_propagation_medium,
    set_propagation_medium_from_tissue,
)
from mwi_lab.preprocessing.time_conversion import (
    check_harmonic_grid,
    compute_hilbert_envelope,
    iczt_to_time,
    sparam_to_time,
)
from mwi_lab.preprocessing.time_domain import (
    apply_time_gate,
    pulse_compression_matched_filter,
)

from mwi_lab.gui.controllers._common import os_headless, _log


class PreprocessingController:
    """Dataset transforms from the Preprocessing, DSP, Geometry and Tissue pages; undo / redo / reset."""

    # ---- Preprocessing & Geometry Actions ----
    def _on_apply_array(self, pos: Any) -> None:
        if self.dataset is None:
            return
        try:
            out = set_positions(self.dataset, pos)
        except ValueError as exc:
            self._show_error("Array Size Mismatch", str(exc))
            return
        self._push_dataset_step(out)

    def _on_apply_antenna_subset(self, indices: list[int]) -> None:
        """Filter the active dataset to a user-chosen subset of antennas (undoable via Ctrl+Z)."""
        if self.dataset is None or not indices:
            return
        try:
            out = subset_antennas(self.dataset, indices)
        except ValueError as exc:
            self._show_error("Antenna Selection", str(exc))
            return
        self._push_dataset_step(out)
        self.state.status_message.emit(
            f"Active antennas filtered to {out.metadata['antenna_labels']} (press Ctrl+Z to undo)."
        )

    def _on_remap_file_pairs(self, updated_records: list[dict[str, Any]]) -> None:
        """Re-map S-matrix entries according to user-edited (Tx, Rx) indices for loaded .sXp files."""
        if self.dataset is None or self.dataset.S is None:
            return
        try:
            out = remap_pairs(self.dataset, updated_records)
        except ValueError as exc:
            self._show_error("Tx/Rx Mapping", str(exc))
            return
        self._push_dataset_step(out)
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
        self._push_dataset_step(set_propagation_medium(self.dataset, self.preprocessing_panel.sp_er_bg.value()))

    def _on_use_background_medium(self, tissue: str, f_ref_hz: float) -> None:
        from mwi_lab.physics.tissue import get_tissue, tissue_properties

        ds = self.dataset
        if ds is not None and ds.frequencies is not None and ds.frequencies.size:
            f_ref_hz = float(0.5 * (ds.frequencies[0] + ds.frequencies[-1]))
        p = tissue_properties(tissue, f_ref_hz)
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
            self._push_dataset_step(set_propagation_medium_from_tissue(ds, tissue, f_ref_hz))
        self.state.status_message.emit(
            f"Background medium: {tissue} (eps' {medium.eps_r:.2f}, v {medium.velocity_m_s/1e8:.3f}e8 m/s)"
        )
        _log.info("Background medium set to %s at %.3f GHz", tissue, f_ref_hz / 1e9)

    def _on_compensate_dispersion(self, max_gain_db: float = 40.0) -> None:
        if self.dataset is None:
            return
        medium = self.state.background_medium.name if self.state.background_medium else None
        try:
            self._push_dataset_step(compensate_dispersion(self.dataset, medium=medium, max_gain_db=max_gain_db))
        except Exception as exc:  # noqa: BLE001
            _log.warning("Dispersion compensation refused: %s", exc)
            if not os_headless():
                QMessageBox.warning(self, "Dispersion Compensation", str(exc))

    def _on_apply_window(self) -> None:
        if self.dataset is None:
            return
        try:
            win_name = self.preprocessing_panel.cb_win.currentText()
            self._push_dataset_step(apply_frequency_window(self.dataset, window=win_name))  # type: ignore[arg-type]
        except Exception as exc:  # noqa: BLE001
            if not os_headless():
                QMessageBox.warning(self, "Preprocessing Guard", str(exc))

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
            out = attach_reference(self.dataset, ref_ds)
        except Exception as exc:  # noqa: BLE001
            self._show_error("Empty Reference Load Error", str(exc))
            return
        self._push_dataset_step(out)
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
            ds = subtract_background(self.dataset, mode, shift)
        except Exception as exc:  # noqa: BLE001
            self._show_error("Background Subtraction", str(exc))
            return
        self._push_dataset_step(ds)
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
            out = expand_channels(self.dataset)
        except ValueError as exc:
            self._show_error("Extra Channels", str(exc))
            return
        self._push_dataset_step(out)
        self.state.status_message.emit(f"{out.processing_history[-1]} (press Ctrl+Z to undo).")

    def _on_freq_to_time(self) -> None:
        if self.dataset is None:
            return
        try:
            p = self.preprocessing_panel
            tmode = p.cb_tmode.currentText()
            if tmode == "iczt":
                ds = iczt_to_time(self.dataset, 0.0, 5e-9, n_time=512, window=p.cb_win.currentText())  # type: ignore[arg-type]
            else:
                ds = sparam_to_time(
                    self.dataset,
                    mode=tmode,  # type: ignore[arg-type]
                    pad_factor=p.sp_pad.value(),
                    window=p.cb_win.currentText(),  # type: ignore[arg-type]
                    keep_complex=p.chk_complex.isChecked(),
                )
            self._push_dataset_step(ds)
        except Exception as exc:  # noqa: BLE001
            if not os_headless():
                QMessageBox.warning(self, "Frequency-to-Time Error", str(exc))

    def _on_time_gate(self) -> None:
        if self.dataset is None:
            return
        try:
            p = self.preprocessing_panel
            ds = apply_time_gate(self.dataset, p.sp_gate0.value() * 1e-9, p.sp_gate1.value() * 1e-9)
            self._push_dataset_step(ds)
        except Exception as exc:  # noqa: BLE001
            if not os_headless():
                QMessageBox.warning(self, "Time Gate Error", str(exc))

    def _on_extra_preproc_op(self, op_name: str) -> None:
        if self.dataset is None:
            return
        try:
            ds = self.dataset
            if op_name == "remove_frequency_outliers":
                out = remove_frequency_outliers(ds)
            elif op_name == "resample_uniform_frequency":
                out, _ = resample_uniform_frequency(ds)
            elif op_name == "detrend_linear_phase":
                out = detrend_linear_phase(ds)
            elif op_name == "normalize_channel_amplitudes":
                out = normalize_channel_amplitudes(ds)
            elif op_name == "compute_hilbert_envelope":
                out = compute_hilbert_envelope(ds)
            elif op_name == "pulse_compression_matched_filter":
                out = pulse_compression_matched_filter(ds)
            elif op_name == "wavelet_denoise_dataset":
                from mwi_lab.algorithms.signal.features import wavelet_denoise_dataset

                out = wavelet_denoise_dataset(ds)
            else:
                return
            self._push_dataset_step(out)
        except Exception as exc:  # noqa: BLE001
            if not os_headless():
                QMessageBox.warning(self, "Conditioning Operator Guard", str(exc))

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
            ds = self.dataset.copy()
            if params.get("fmin_hz") is not None or params.get("fmax_hz") is not None:
                ds = crop_frequency_band(ds, f_min_hz=params.get("fmin_hz"), f_max_hz=params.get("fmax_hz"))
            if params.get("remove_rfi"):
                ds = remove_frequency_outliers(ds)
            if params.get("detrend_phase"):
                ds = detrend_linear_phase(ds)
            delay_ps = float(params.get("delay_ps", 0.0) or 0.0)
            if abs(delay_ps) > 1e-6:
                ds = apply_reference_plane_extension(ds, delay_ps * 1e-12)

            mode = params.get("mode", "bandpass")
            if mode == "iczt":
                t0 = params["gate_start_s"]
                t1 = max(t0 + 0.5e-9, params["gate_stop_s"])
                ds = iczt_to_time(ds, t0, t1, n_time=512, window=params["window"], beta=params["beta"])
            elif mode in ("tdr_impulse", "tdr_step"):
                is_harm, _ = check_harmonic_grid(ds.frequencies) if ds.frequencies is not None else (False, 0.0)
                tmode = "lowpass_step" if mode == "tdr_step" else ("lowpass_impulse" if is_harm else "bandpass")
                ds = sparam_to_time(
                    ds,
                    mode=tmode,  # type: ignore[arg-type]
                    pad_factor=params["pad_factor"],
                    window=params["window"],
                    beta=params["beta"],
                    keep_complex=True,
                )
            elif mode != "time_only":
                ds = sparam_to_time(
                    ds,
                    mode=mode,
                    pad_factor=params["pad_factor"],
                    window=params["window"],
                    beta=params["beta"],
                    keep_complex=True,
                )

            if params.get("apply_gate"):
                ds = apply_time_gate(
                    ds,
                    t_start_s=params["gate_start_s"],
                    t_stop_s=params["gate_stop_s"],
                    gate_type=params["gate_type"],
                    shape=params.get("gate_shape", "tukey"),
                )

            post_op = str(params.get("post_dsp", "none"))
            if post_op == "DWT Wavelet Denoise (#27)":
                from mwi_lab.algorithms.signal.features import wavelet_denoise_dataset

                ds = wavelet_denoise_dataset(ds)
            elif post_op == "Pulse Compression Matched Filter (#19)":
                ds = pulse_compression_matched_filter(ds)
            elif post_op == "SVD Clutter Removal (Rank-1)":
                from mwi_lab.algorithms.preprocessing.svd_clutter import svd_clutter_projection

                ds = svd_clutter_projection(ds, n_clutter_components=1)

            self._push_dataset_step(ds)
        except Exception as exc:  # noqa: BLE001
            if not os_headless():
                QMessageBox.warning(self, "DSP Apply Error", str(exc))
