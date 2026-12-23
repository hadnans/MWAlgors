"""Dataset transforms from the Preprocessing, DSP, Geometry and Tissue pages; undo / redo / reset.

Mixin for ``MWILabMainWindow``: ``self`` is the main window, so handlers use its panels,
``self.state`` / ``self.dataset`` and ``self._run_async`` directly. Signal wiring stays in app.py.
"""

from __future__ import annotations

import numpy as np
from typing import Any

from PySide6.QtWidgets import QFileDialog, QMessageBox

from mwi_lab.gui.dialogs import CalibrationDialog
from mwi_lab.gui.state import BackgroundMedium
from mwi_lab.preprocessing.calibration import apply_reference_plane_extension
from mwi_lab.preprocessing.frequency import (
    apply_frequency_window,
    crop_frequency_band,
    detrend_linear_phase,
    normalize_channel_amplitudes,
    remove_frequency_outliers,
    resample_uniform_frequency,
    subtract_frequency_reference,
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
    subtract_time_background,
)

from mwi_lab.gui.controllers._common import os_headless, _log


class PreprocessingController:
    """Dataset transforms from the Preprocessing, DSP, Geometry and Tissue pages; undo / redo / reset."""

    # ---- Preprocessing & Geometry Actions ----
    def _on_apply_array(self, pos: Any) -> None:
        if self.dataset is None:
            return
        out = self.dataset.copy()
        out.antenna_positions = pos
        if out.tx_rx_pairs is not None and pos.shape[0] <= int(out.tx_rx_pairs.max()):
            QMessageBox.warning(
                self,
                "Array Size Mismatch",
                f"Built array has {pos.shape[0]} antennas, but dataset tx_rx_pairs references index {int(out.tx_rx_pairs.max())}.",
            )
            return
        out.processing_history.append(f"attach_antenna_array(n={pos.shape[0]})")
        self._push_dataset_step(out)

    def _on_apply_antenna_subset(self, indices: list[int]) -> None:
        """Filter the active dataset to a user-chosen subset of antennas (undoable via Ctrl+Z)."""
        if self.dataset is None or not indices:
            return
        idx = sorted(set(int(i) for i in indices))
        out = self.dataset.copy()
        idx_arr = np.asarray(idx, dtype=np.int64)
        idx_map = {old_i: new_i for new_i, old_i in enumerate(idx)}

        if out.antenna_positions is not None:
            out.antenna_positions = out.antenna_positions[idx_arr].copy()
        if out.S is not None:
            if out.S.ndim == 3:
                out.S = out.S[np.ix_(idx_arr, idx_arr, np.arange(out.S.shape[2]))].copy()
            elif out.S.ndim == 2:
                out.S = out.S[idx_arr, :].copy()
        if out.reference_S is not None:
            if out.reference_S.ndim == 3:
                out.reference_S = out.reference_S[np.ix_(idx_arr, idx_arr, np.arange(out.reference_S.shape[2]))].copy()
            elif out.reference_S.ndim == 2:
                out.reference_S = out.reference_S[idx_arr, :].copy()
        if out.time_signals is not None:
            if out.time_signals.ndim == 3:
                out.time_signals = out.time_signals[np.ix_(idx_arr, idx_arr, np.arange(out.time_signals.shape[2]))].copy()
            elif out.time_signals.ndim == 2:
                out.time_signals = out.time_signals[idx_arr, :].copy()
        if out.tx_rx_pairs is not None:
            kept_pairs = [
                (idx_map[int(tx)], idx_map[int(rx)])
                for tx, rx in out.tx_rx_pairs
                if int(tx) in idx_map and int(rx) in idx_map
            ]
            out.tx_rx_pairs = np.asarray(kept_pairs, dtype=np.int64).reshape(-1, 2) if kept_pairs else np.zeros((0, 2), dtype=np.int64)
        if out.metadata and "file_records" in out.metadata:
            new_recs = []
            for r in out.metadata["file_records"]:
                tx, rx = int(r["tx_idx"]), int(r["rx_idx"])
                if tx in idx_map and rx in idx_map:
                    rc = dict(r)
                    rc["tx_idx"] = idx_map[tx]
                    rc["rx_idx"] = idx_map[rx]
                    new_recs.append(rc)
            out.metadata["file_records"] = new_recs
        out.processing_history.append(f"select_antennas({[i + 1 for i in idx]})")
        self._push_dataset_step(out)
        self.state.status_message.emit(f"Active antennas filtered to {[i + 1 for i in idx]} (press Ctrl+Z to undo).")

    def _on_remap_file_pairs(self, updated_records: list[dict[str, Any]]) -> None:
        """Re-map S-matrix entries according to user-edited (Tx, Rx) indices for loaded .sXp files."""
        if self.dataset is None or self.dataset.S is None or self.dataset.S.ndim != 3:
            return
        out = self.dataset.copy()
        n_f = out.S.shape[2]
        n_ant_new = max(
            out.S.shape[0],
            max(max(int(r["tx_idx"]), int(r["rx_idx"])) for r in updated_records) + 1,
        )
        S_new = np.zeros((n_ant_new, n_ant_new, n_f), dtype=np.complex128)
        new_pairs: list[tuple[int, int]] = []
        for r in updated_records:
            otx, orx = int(r["old_tx_idx"]), int(r["old_rx_idx"])
            ntx, nrx = int(r["tx_idx"]), int(r["rx_idx"])
            if otx < out.S.shape[0] and orx < out.S.shape[1]:
                S_new[ntx, nrx, :] = out.S[otx, orx, :]
            if (ntx, nrx) not in new_pairs:
                new_pairs.append((ntx, nrx))
        out.S = S_new
        out.tx_rx_pairs = np.asarray(new_pairs, dtype=np.int64)
        out.time_signals = None  # invalidate stale time signals so auto-IFFT recomputes cleanly
        out.metadata["file_records"] = [
            {k: v for k, v in r.items() if k not in ("old_tx_idx", "old_rx_idx")}
            for r in updated_records
        ]
        out.processing_history.append(f"remap_file_pairs(n_files={len(updated_records)})")
        self._push_dataset_step(out)
        self.state.status_message.emit("Updated file Tx/Rx mapping (press Ctrl+Z to undo).")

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

    def _on_load_empty_reference_s2p(self, paths: list[str] | None = None) -> None:
        """Load an empty-phantom .s2p scan as reference_S for differential subtraction."""
        if self.dataset is None:
            return
        if paths is None:
            paths, _ = QFileDialog.getOpenFileNames(
                self, "Select Empty / Background Reference .s2p Files", "", "Touchstone (*.s1p *.s2p *.s*p);;All (*)"
            )
        if not paths:
            return
        try:
            from mwi_lab.io.multi_s2p import assemble_multi_s2p
            ref_ds, _rep = assemble_multi_s2p(paths, allow_frequency_interpolation=True, name="empty_reference")
            out = self.dataset.copy()
            if ref_ds.S is not None and out.S is not None:
                if ref_ds.S.shape == out.S.shape:
                    out.reference_S = ref_ds.S.copy()
                else:
                    S_ref = np.zeros_like(out.S)
                    n0 = min(out.S.shape[0], ref_ds.S.shape[0])
                    if out.S.ndim == 3 and ref_ds.S.ndim == 3:
                        n1 = min(out.S.shape[1], ref_ds.S.shape[1])
                        for i in range(n0):
                            for j in range(n1):
                                S_ref[i, j, :] = np.interp(out.frequencies, ref_ds.frequencies, np.real(ref_ds.S[i, j, :])) + 1j * np.interp(out.frequencies, ref_ds.frequencies, np.imag(ref_ds.S[i, j, :]))
                    elif out.S.ndim == 2 and ref_ds.S.ndim == 2:
                        for i in range(n0):
                            S_ref[i, :] = np.interp(out.frequencies, ref_ds.frequencies, np.real(ref_ds.S[i, :])) + 1j * np.interp(out.frequencies, ref_ds.frequencies, np.imag(ref_ds.S[i, :]))
                    out.reference_S = S_ref
            out.processing_history.append(f"load_empty_reference(files={len(paths)})")
            self._push_dataset_step(out)
            self.preprocessing_panel.cb_bg_mode.setCurrentText("empty_reference")
            self.state.status_message.emit(f"Loaded empty reference scan ({len(paths)} files). Click Apply to subtract.")
        except Exception as exc:  # noqa: BLE001
            self._show_error("Empty Reference Load Error", str(exc))

    def _on_bg_sub(self) -> None:
        if self.dataset is None:
            return
        try:
            mode = self.preprocessing_panel.cb_bg_mode.currentText()
            rot_shift = int(self.preprocessing_panel.sp_rot_shift.value()) if hasattr(self.preprocessing_panel, "sp_rot_shift") else 1
            if mode == "rotational_differential" and rot_shift > 1:
                ds = self.dataset.copy()
                if ds.time_signals is not None:
                    if ds.time_signals.ndim == 3:
                        ds.time_signals = ds.time_signals - np.roll(np.roll(ds.time_signals, -rot_shift, axis=0), -rot_shift, axis=1)
                    else:
                        ds.time_signals = ds.time_signals - np.roll(ds.time_signals, -rot_shift, axis=0)
                elif ds.S is not None:
                    if ds.S.ndim == 3:
                        ds.S = ds.S - np.roll(np.roll(ds.S, -rot_shift, axis=0), -rot_shift, axis=1)
                    else:
                        ds.S = ds.S - np.roll(ds.S, -rot_shift, axis=0)
                ds.processing_history.append(f"rotational_differential(shift={rot_shift})")
            elif self.dataset.time_signals is not None:
                ds = subtract_time_background(self.dataset, mode=mode)  # type: ignore[arg-type]
            else:
                ds = subtract_frequency_reference(self.dataset, mode=mode)  # type: ignore[arg-type]
            self._push_dataset_step(ds)
        except Exception as exc:  # noqa: BLE001
            if not os_headless():
                QMessageBox.warning(self, "Background Subtraction", str(exc))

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
