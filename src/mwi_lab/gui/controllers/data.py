"""Loading and generating datasets: files, Touchstone sets, drag and drop, synthetic phantoms.

Mixin for ``MWILabMainWindow``: ``self`` is the main window, so handlers use its panels,
``self.state`` / ``self.dataset`` and ``self._run_async`` directly. Signal wiring stays in app.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from mwi_lab.core.dataset import MWIDataset
from mwi_lab.gui.dialogs import MultiFilePairDialog
from mwi_lab.gui.errors import report_exception
from mwi_lab.gui.session import load_session
from mwi_lab.io.loader import CSVColumnMapping, is_touchstone_path, load_dataset
from mwi_lab.io.multi_s2p import assemble_multi_s2p, suggest_pair_from_filename
from mwi_lab.synthetic.forward_2d import simulate_2d_dielectric_phantom, simulate_tissue_phantom
from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers

from mwi_lab.gui.controllers._common import os_headless, _log


class AntennaCoordinatesDialog(QDialog):
    """Interactive dialog to define or edit (X, Y, Z) antenna coordinates when no CSV is provided."""

    def __init__(self, n_antennas: int, parent: Any = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Enter Antenna Coordinates ({n_antennas} antennas)")
        self.resize(560, 440)
        self._n_ant = max(1, int(n_antennas))

        lay = QVBoxLayout(self)
        lbl = QLabel(
            f"Detected {self._n_ant} antenna index(es) (T1/R1 … T{self._n_ant}/R{self._n_ant}).\n"
            "Generate a preset ring/line around your phantom or edit X, Y, Z (in meters) directly."
        )
        lbl.setWordWrap(True)
        lay.addWidget(lbl)

        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("Preset:"))
        self.cb_preset = QComboBox()
        self.cb_preset.addItems(["Circular Ring (XY)", "Linear Array (X)"])
        preset_row.addWidget(self.cb_preset)
        preset_row.addWidget(QLabel("Radius / Span (mm):"))
        self.sp_radius = QDoubleSpinBox()
        self.sp_radius.setRange(5.0, 2000.0)
        self.sp_radius.setDecimals(1)
        self.sp_radius.setValue(80.0)
        preset_row.addWidget(self.sp_radius)
        preset_row.addWidget(QLabel("Z (mm):"))
        self.sp_z = QDoubleSpinBox()
        self.sp_z.setRange(-1000.0, 1000.0)
        self.sp_z.setDecimals(1)
        self.sp_z.setValue(0.0)
        preset_row.addWidget(self.sp_z)
        btn_gen = QPushButton("Fill Preset")
        btn_gen.clicked.connect(self._fill_preset)
        preset_row.addWidget(btn_gen)
        lay.addLayout(preset_row)

        self.tbl = QTableWidget(self._n_ant, 4)
        self.tbl.setHorizontalHeaderLabels(["Antenna", "X (m)", "Y (m)", "Z (m)"])
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        for c in (1, 2, 3):
            self.tbl.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeMode.Stretch)
        lay.addWidget(self.tbl, 1)

        csv_row = QHBoxLayout()
        btn_imp = QPushButton("Import CSV...")
        btn_imp.clicked.connect(self._on_import_csv)
        btn_exp = QPushButton("Save CSV...")
        btn_exp.clicked.connect(self._on_export_csv)
        csv_row.addWidget(btn_imp)
        csv_row.addWidget(btn_exp)
        csv_row.addStretch(1)
        lay.addLayout(csv_row)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.button(QDialogButtonBox.StandardButton.Ok).setText("Apply Coordinates")
        btns.button(QDialogButtonBox.StandardButton.Cancel).setText("Skip Coordinates")
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)

        self._fill_preset()

    def _set_positions(self, pos: np.ndarray) -> None:
        arr = np.asarray(pos, dtype=np.float64)
        self.tbl.setRowCount(arr.shape[0])
        for i in range(arr.shape[0]):
            it_lbl = QTableWidgetItem(f"Ant {i + 1} (T{i + 1}/R{i + 1})")
            it_lbl.setFlags(it_lbl.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.tbl.setItem(i, 0, it_lbl)
            for j in range(3):
                val = float(arr[i, j]) if j < arr.shape[1] else 0.0
                self.tbl.setItem(i, j + 1, QTableWidgetItem(f"{val:.6f}"))

    def _fill_preset(self) -> None:
        r_m = self.sp_radius.value() * 1e-3
        z_m = self.sp_z.value() * 1e-3
        if self.cb_preset.currentIndex() == 0:
            ang = np.linspace(0.0, 2.0 * np.pi, self._n_ant, endpoint=False)
            pos = np.column_stack([r_m * np.cos(ang), r_m * np.sin(ang), np.full(self._n_ant, z_m)])
        else:
            xs = np.linspace(-r_m, r_m, self._n_ant) if self._n_ant > 1 else np.array([0.0])
            pos = np.column_stack([xs, np.zeros(self._n_ant), np.full(self._n_ant, z_m)])
        self._set_positions(pos)

    def _on_import_csv(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import Antenna Coordinates", "", "Coords (*.csv *.json *.npy)")
        if not path:
            return
        try:
            from mwi_lab.io.loader import load_coordinates
            pos = load_coordinates(path)
            self._set_positions(pos)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Import Failed", str(exc))

    def _on_export_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save Antenna Coordinates CSV", "antenna_coords.csv", "CSV (*.csv)")
        if not path:
            return
        pos = self.coordinates()
        np.savetxt(path, pos, delimiter=",", header="x,y,z", comments="")

    def coordinates(self) -> np.ndarray:
        rows: list[list[float]] = []
        for i in range(self.tbl.rowCount()):
            vals = []
            for j in range(3):
                it = self.tbl.item(i, j + 1)
                try:
                    vals.append(float(it.text().strip()) if it is not None else 0.0)
                except ValueError:
                    vals.append(0.0)
            rows.append(vals)
        return np.asarray(rows, dtype=np.float64)


class DataController:
    """Loading and generating datasets: files, Touchstone sets, drag and drop, synthetic phantoms."""

    # ---- Drag & Drop ----
    def dragEnterEvent(self, ev: QDragEnterEvent) -> None:  # noqa: N802
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dropEvent(self, ev: QDropEvent) -> None:  # noqa: N802
        urls = ev.mimeData().urls()
        if not urls:
            return
        local_paths = [u.toLocalFile() for u in urls if u.toLocalFile()]
        if len(local_paths) > 1:
            self._load_multiple_touchstone_files(local_paths)
        elif local_paths:
            self._open_path(local_paths[0])

    def _open_path(self, path_str: str) -> None:
        p = Path(path_str)
        if not p.exists():
            QMessageBox.warning(self, "File Not Found", f"Path does not exist:\n{path_str}")
            return
        try:
            if p.suffix.lower() == ".mwisession":
                load_session(p, self.state, self._all_marker_plots())
                self.data_panel.set_recent_files(self.state.recent_files)
                self.state.status_message.emit(f"Restored session {p.name}")
                return
            if p.is_dir() or p.suffix.lower() == ".zip":
                ds, rep = assemble_multi_s2p(p, allow_frequency_interpolation=True)
                self._set_dataset(ds, is_new_raw=True)
                self.state.add_recent_file(str(p))
                self.data_panel.set_recent_files(self.state.recent_files)
                self.data_panel.txt_data_info.setPlainText(
                    f"Assembled {len(rep.records)} Touchstone files from {p}\nAntennas: {rep.n_antennas}\nWarnings: {rep.warnings}"
                )
                return
            mapping = None
            if p.suffix.lower() in (".csv", ".txt"):
                mapping = self._prompt_csv_mapping(str(p))
                if mapping is None:
                    return
            ds = load_dataset(p, csv_mapping=mapping)
            self._set_dataset(ds, is_new_raw=True)
            self.state.add_recent_file(str(p))
            self.data_panel.set_recent_files(self.state.recent_files)
            self.data_panel.txt_data_info.setPlainText(
                f"Loaded {p}\nMode: {ds.measurement_mode} | Channels: {ds.n_channels} | Freqs: {ds.n_freq}"
            )
        except Exception as exc:  # noqa: BLE001
            report_exception("Open File Error", exc)


    # ---- Data Actions ----
    def _on_generate_point_scatterer(self) -> None:
        tx = self.data_panel.sp_tx.value()
        ty = self.data_panel.sp_ty.value()
        nant = self.data_panel.sp_nant.value()
        mode = self.data_panel.cb_synth_mode.currentText()
        snr = self.data_panel.sp_snr.value()

        def _task() -> MWIDataset:
            return simulate_point_scatterers(
                [PointScatterer(x=tx, y=ty)],
                n_antennas=nant,
                measurement_mode=mode,  # type: ignore[arg-type]
                snr_db=snr,
            )

        def _done(ds: MWIDataset) -> None:
            self._set_dataset(ds, forward_available=False, is_new_raw=True)
            self.data_panel.txt_data_info.setPlainText(
                f"Generated synthetic point-scatterer dataset:\n"
                f"  Target: ({tx:.3f}, {ty:.3f}) m | Antennas: {nant} | Mode: {mode} | SNR: {snr:.1f} dB\n"
                f"  S shape: {ds.S.shape if ds.S is not None else None}\n"
                f"  Assumptions: {ds.metadata.get('physical_assumptions')}"
            )

        self._run_async(
            _task,
            _done,
            "Simulating point scatterers...",
            trigger_widgets=[self.data_panel.btn_gen_pt],
            guard_dataset=False,
        )

    def _on_generate_2d_phantom(self) -> None:
        def _task() -> MWIDataset:
            ds, _, _ = simulate_2d_dielectric_phantom()
            return ds

        def _done(ds: MWIDataset) -> None:
            self._set_dataset(ds, forward_available=True, is_new_raw=True)
            self.data_panel.txt_data_info.setPlainText(
                f"Generated 2D TM MoM dielectric phantom:\n"
                f"  S shape: {ds.S.shape if ds.S is not None else None}\n"
                f"  Forward Model: Configured (CSI / MR-GNI / Born / TSVD unlocked)\n"
                f"  Assumptions: {ds.metadata.get('physical_assumptions')}"
            )

        self._run_async(
            _task,
            _done,
            "Solving 2D TM forward MoM phantom...",
            trigger_widgets=[self.data_panel.btn_gen_2d],
            guard_dataset=False,
        )

    def _on_generate_tissue_phantom(self) -> None:
        def _task() -> MWIDataset:
            ds, _, _ = simulate_tissue_phantom()
            return ds

        def _done(ds: MWIDataset) -> None:
            self._set_dataset(ds, forward_available=True, is_new_raw=True)
            self.data_panel.txt_data_info.setPlainText(
                f"Generated Dispersive 2D Cole-Cole Tissue Phantom:\n"
                f"  S shape: {ds.S.shape if ds.S is not None else None}\n"
                f"  Background eps_r={ds.permittivity_bg:.2f}, Forward Model: Configured"
            )

        self._run_async(
            _task,
            _done,
            "Simulating dispersive tissue phantom...",
            trigger_widgets=[self.data_panel.btn_gen_tissue],
            guard_dataset=False,
        )

    def _prompt_csv_mapping(self, path: str) -> Optional[CSVColumnMapping]:
        """Interactive CSV/TXT column mapping dialog for tabular simulation/VNA files."""
        import pandas as pd

        df_head = pd.read_csv(path, sep=None, engine="python", comment="#", nrows=5)
        cols = list(df_head.columns)
        if len(cols) < 3:
            raise ValueError(f"CSV file must have at least 3 columns (freq, a, b), found: {cols}")

        dlg = QDialog(self)
        dlg.setWindowTitle("Configure CSV / TXT Columns")
        form = QFormLayout(dlg)
        cb_freq = QComboBox(); cb_freq.addItems(cols)
        cb_funit = QComboBox(); cb_funit.addItems(["hz", "khz", "mhz", "ghz"])
        cb_rep = QComboBox(); cb_rep.addItems(["re_im", "mag_phase"])
        cb_a = QComboBox(); cb_a.addItems(cols); cb_a.setCurrentIndex(min(1, len(cols) - 1))
        cb_b = QComboBox(); cb_b.addItems(cols); cb_b.setCurrentIndex(min(2, len(cols) - 1))
        cb_mag = QComboBox(); cb_mag.addItems(["linear", "db"])
        cb_ph = QComboBox(); cb_ph.addItems(["rad", "deg"])
        cb_tx = QComboBox(); cb_tx.addItems(["(none)"] + cols)
        cb_rx = QComboBox(); cb_rx.addItems(["(none)"] + cols)
        cb_ch = QComboBox(); cb_ch.addItems(["(none)"] + cols)

        for idx, c in enumerate(cols):
            cl = c.lower()
            if "freq" in cl:
                cb_freq.setCurrentIndex(idx)
                if "ghz" in cl:
                    cb_funit.setCurrentText("ghz")
                elif "mhz" in cl:
                    cb_funit.setCurrentText("mhz")
            elif cl in ("tx", "tx_idx"):
                cb_tx.setCurrentIndex(idx + 1)
            elif cl in ("rx", "rx_idx"):
                cb_rx.setCurrentIndex(idx + 1)
            elif cl in ("ch", "channel"):
                cb_ch.setCurrentIndex(idx + 1)
            elif cl in ("re", "real", "s_real"):
                cb_a.setCurrentIndex(idx)
            elif cl in ("im", "imag", "s_imag"):
                cb_b.setCurrentIndex(idx)
            elif "mag" in cl:
                cb_rep.setCurrentText("mag_phase")
                cb_a.setCurrentIndex(idx)
                if "db" in cl:
                    cb_mag.setCurrentText("db")
            elif "phase" in cl or "ang" in cl:
                cb_rep.setCurrentText("mag_phase")
                cb_b.setCurrentIndex(idx)
                if "deg" in cl:
                    cb_ph.setCurrentText("deg")

        form.addRow("Frequency Column:", cb_freq)
        form.addRow("Frequency Unit:", cb_funit)
        form.addRow("Representation:", cb_rep)
        form.addRow("Real / Mag Column:", cb_a)
        form.addRow("Imag / Phase Column:", cb_b)
        form.addRow("Mag Unit (if mag_phase):", cb_mag)
        form.addRow("Phase Unit (if mag_phase):", cb_ph)
        form.addRow("Tx Index Column (opt):", cb_tx)
        form.addRow("Rx Index Column (opt):", cb_rx)
        form.addRow("Channel Column (opt):", cb_ch)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        form.addRow(btns)

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return None
        return CSVColumnMapping(
            freq_col=cb_freq.currentText(),
            freq_unit=cb_funit.currentText(),  # type: ignore[arg-type]
            representation=cb_rep.currentText(),  # type: ignore[arg-type]
            col_a=cb_a.currentText(),
            col_b=cb_b.currentText(),
            mag_unit=cb_mag.currentText(),  # type: ignore[arg-type]
            phase_unit=cb_ph.currentText(),  # type: ignore[arg-type]
            tx_col=None if cb_tx.currentText() == "(none)" else cb_tx.currentText(),
            rx_col=None if cb_rx.currentText() == "(none)" else cb_rx.currentText(),
            channel_col=None if cb_ch.currentText() == "(none)" else cb_ch.currentText(),
        )

    def _on_load_single_file(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Open Simulation or Measurement File(s)",
            "",
            "Touchstone Simulation & VNA (*.s*p *.sxp *.s1p *.s2p *.s3p *.s4p *.s6p *.s8p *.s12p *.s16p *.s24p *.s36p);;"
            "CSV / Text (*.csv *.txt);;Scientific Arrays (*.npz *.npy *.mat *.h5 *.hdf5);;All Files (*)",
        )
        if not paths:
            return
        if len(paths) > 1:
            self._load_multiple_touchstone_files(paths)
            return
        path = paths[0]
        try:
            p = Path(path)
            mapping = None
            if p.suffix.lower() in (".csv", ".txt"):
                mapping = self._prompt_csv_mapping(path)
                if mapping is None:
                    return
            coord, _ = QFileDialog.getOpenFileName(
                self, "Optional Antenna Coordinates (Cancel to Skip)", "", "Coords (*.csv *.json *.npy)"
            )
            ds = load_dataset(path, csv_mapping=mapping, coord_path=coord or None)
            self._set_dataset(ds, is_new_raw=True)
            self.state.add_recent_file(path)
            self.data_panel.set_recent_files(self.state.recent_files)
            self.data_panel.txt_data_info.setPlainText(
                f"Loaded {path}\nMode: {ds.measurement_mode} | Channels: {ds.n_channels} | Freqs: {ds.n_freq}\n"
                f"Antenna Positions: {'Attached' if ds.antenna_positions is not None else 'None'}\n"
                f"History: {ds.processing_history}"
            )
        except Exception as exc:  # noqa: BLE001
            _log.warning("Load failed for %s: %s", path, exc)
            if not os_headless():
                QMessageBox.critical(self, "Load Error", str(exc))

    def _on_select_multi_touchstone(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Multiple Touchstone Files (.s1p / .s2p / .sNp / .sxp)",
            "",
            "Touchstone (*.s1p *.s2p *.s*p *.sxp);;All Files (*)",
        )
        if not paths:
            return
        if len(paths) == 1:
            try:
                coord, _ = QFileDialog.getOpenFileName(
                    self, "Optional Antenna Coordinates (Cancel to Skip)", "", "Coords (*.csv *.json *.npy)"
                )
                ds = load_dataset(paths[0], coord_path=coord or None)
                self._set_dataset(ds, is_new_raw=True)
                self.state.add_recent_file(paths[0])
                self.data_panel.set_recent_files(self.state.recent_files)
                self.data_panel.txt_data_info.setPlainText(
                    f"Loaded {paths[0]}\nMode: {ds.measurement_mode} | Channels: {ds.n_channels} | Freqs: {ds.n_freq}"
                )
            except Exception as exc:  # noqa: BLE001
                _log.warning("Load failed for %s: %s", paths[0], exc)
                if not os_headless():
                    QMessageBox.critical(self, "Load Error", str(exc))
            return
        self._load_multiple_touchstone_files(paths)

    def _load_multiple_touchstone_files(
        self,
        paths: list[str],
        coord_path: Optional[str] = None,
        pair_overrides: Optional[dict[str, tuple[int, int]]] = None,
    ) -> None:
        touch_paths = [p for p in paths if is_touchstone_path(p)]
        if not touch_paths:
            if not os_headless():
                QMessageBox.warning(
                    self,
                    "Unsupported Multi-File Selection",
                    "Multi-file selection expects Touchstone (.s1p / .s2p / .sNp / .sxp) files.",
                )
            return

        overrides = pair_overrides
        if overrides is None:
            needs_mapping = any(
                tx is None or rx is None
                for p in touch_paths
                for tx, rx, _ in [suggest_pair_from_filename(Path(p).name)]
            )
            if needs_mapping:
                dlg = MultiFilePairDialog(touch_paths, self)
                if dlg.exec() != QDialog.DialogCode.Accepted:
                    return
                overrides = dlg.pair_overrides()

        antenna_positions_arr = None
        if coord_path is None and not os_headless():
            idx_vals: list[int] = []
            for p in touch_paths:
                bn = Path(p).name
                if overrides and (p in overrides or bn in overrides):
                    tx, rx = overrides.get(p, overrides.get(bn, (0, 0)))
                    idx_vals.extend([int(tx) + 1, int(rx) + 1])
                else:
                    tx, rx, _ = suggest_pair_from_filename(bn)
                    if tx is not None and rx is not None:
                        idx_vals.extend([int(tx), int(rx)])
            n_est = max(idx_vals) if idx_vals else len(touch_paths)
            dlg_c = AntennaCoordinatesDialog(n_est, self)
            if dlg_c.exec() == QDialog.DialogCode.Accepted:
                antenna_positions_arr = dlg_c.coordinates()

        def _task() -> Any:
            return assemble_multi_s2p(
                touch_paths,
                pair_overrides=overrides,
                coord_path=coord_path,
                antenna_positions=antenna_positions_arr,
                allow_frequency_interpolation=True,
                name=f"multi_select_{len(touch_paths)}_files",
            )

        def _done(res: Any) -> None:
            ds, rep = res
            self._set_dataset(ds, is_new_raw=True)
            self.state.add_recent_file(touch_paths[0])
            self.data_panel.set_recent_files(self.state.recent_files)
            self.data_panel.txt_data_info.setPlainText(
                f"Assembled {len(rep.records)} multi-selected Touchstone files\n"
                f"Antennas: {rep.n_antennas}\n"
                f"Missing pairs: {rep.missing_pairs}\n"
                f"Duplicate pairs: {rep.duplicate_pairs}\n"
                f"Max reciprocity error: {rep.reciprocity_max_rel_error*100:.2f}%\n"
                f"Warnings: {rep.warnings}"
            )

        self._run_async(
            _task,
            _done,
            f"Assembling {len(touch_paths)} selected Touchstone files...",
            trigger_widgets=[self.data_panel.btn_load_file, self.data_panel.btn_load_multi_s2p],
            guard_dataset=False,
        )

    def _on_assemble_s2p_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Multi-S2P Folder")
        if not folder:
            return
        folder_files = sorted(str(p) for p in Path(folder).rglob("*") if p.is_file() and is_touchstone_path(p))
        overrides = None
        if folder_files and not os_headless():
            needs_map = any(
                tx is None or rx is None
                for fp in folder_files
                for tx, rx, _ in [suggest_pair_from_filename(Path(fp).name)]
            )
            if needs_map:
                dlg_m = MultiFilePairDialog(folder_files, self)
                if dlg_m.exec() != QDialog.DialogCode.Accepted:
                    return
                overrides = dlg_m.pair_overrides()
        antenna_positions_arr = None
        if folder_files and not os_headless():
            idx_vals: list[int] = []
            for fp in folder_files:
                bn = Path(fp).name
                if overrides and (fp in overrides or bn in overrides):
                    tx, rx = overrides.get(fp, overrides.get(bn, (0, 0)))
                    idx_vals.extend([int(tx) + 1, int(rx) + 1])
                else:
                    tx, rx, _ = suggest_pair_from_filename(bn)
                    if tx is not None and rx is not None:
                        idx_vals.extend([int(tx), int(rx)])
            n_est = max(idx_vals) if idx_vals else len(folder_files)
            dlg_c = AntennaCoordinatesDialog(n_est, self)
            if dlg_c.exec() == QDialog.DialogCode.Accepted:
                antenna_positions_arr = dlg_c.coordinates()

        def _task() -> Any:
            return assemble_multi_s2p(
                folder,
                pair_overrides=overrides,
                antenna_positions=antenna_positions_arr,
                allow_frequency_interpolation=True,
            )

        def _done(res: Any) -> None:
            ds, rep = res
            self._set_dataset(ds, is_new_raw=True)
            self.state.add_recent_file(folder)
            self.data_panel.set_recent_files(self.state.recent_files)
            self.data_panel.txt_data_info.setPlainText(
                f"Assembled {len(rep.records)} Touchstone files from {folder}\n"
                f"Antennas: {rep.n_antennas}\n"
                f"Missing pairs: {rep.missing_pairs}\n"
                f"Duplicate pairs: {rep.duplicate_pairs}\n"
                f"Max reciprocity error: {rep.reciprocity_max_rel_error*100:.2f}%\n"
                f"Warnings: {rep.warnings}"
            )

        self._run_async(
            _task,
            _done,
            "Assembling Multi-S2P session...",
            trigger_widgets=[self.data_panel.btn_load_s2p_dir],
            guard_dataset=False,
        )

    def _on_assemble_s2p_zip(self) -> None:
        zpath, _ = QFileDialog.getOpenFileName(self, "Select Multi-S2P ZIP", "", "ZIP (*.zip)")
        if not zpath:
            return

        def _task() -> Any:
            return assemble_multi_s2p(zpath, allow_frequency_interpolation=True)

        def _done(res: Any) -> None:
            ds, rep = res
            self._set_dataset(ds, is_new_raw=True)
            self.state.add_recent_file(zpath)
            self.data_panel.set_recent_files(self.state.recent_files)
            self.data_panel.txt_data_info.setPlainText(
                f"Assembled {len(rep.records)} Touchstone files from {zpath}\n"
                f"Missing pairs: {rep.missing_pairs}"
            )

        self._run_async(
            _task,
            _done,
            "Assembling Multi-S2P ZIP...",
            trigger_widgets=[self.data_panel.btn_load_s2p_zip],
            guard_dataset=False,
        )
