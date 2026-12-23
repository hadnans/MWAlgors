"""Loading and generating datasets: files, Touchstone sets, drag and drop, synthetic phantoms.

Mixin for ``MWILabMainWindow``: ``self`` is the main window, so handlers use its panels,
``self.state`` / ``self.dataset`` and ``self._run_async`` directly. Signal wiring stays in app.py.
"""

from __future__ import annotations

import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QDragEnterEvent, QDropEvent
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
from mwi_lab.geometry.lengths import array_positions, parse_length_mm
from mwi_lab.gui.dialogs import MultiFilePairDialog
from mwi_lab.gui.import_dialog import ImportScanDialog
from mwi_lab.gui.session import load_session
from mwi_lab.io.loader import CSVColumnMapping, is_touchstone_path, load_coordinates, load_dataset
from mwi_lab.core.reciprocity import format_error
from mwi_lab.io.multi_s2p import assemble_multi_s2p
from mwi_lab.io.scan_folder import (
    find_coords_file,
    needs_pairs,
    split_files,
    suggested_antennas,
    touchstone_files,
)
from mwi_lab.preprocessing.reference import attach_reference
from mwi_lab.synthetic.demo_vna import write_demo_scan
from mwi_lab.synthetic.forward_2d import simulate_2d_dielectric_phantom, simulate_tissue_phantom
from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers

from mwi_lab.gui.controllers._common import _log, os_headless, remember_dir, start_dir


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
            "Fill a ring or line preset, or type X, Y, Z in millimetres."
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
        self.tbl.setHorizontalHeaderLabels(["Antenna", "X (mm)", "Y (mm)", "Z (mm)"])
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
        self._btn_apply = btns.button(QDialogButtonBox.StandardButton.Ok)

        self.tbl.itemChanged.connect(lambda *_: self._check_cells())
        self._fill_preset()

    def _set_positions(self, pos: np.ndarray) -> None:
        arr = np.asarray(pos, dtype=np.float64)
        self.tbl.setRowCount(arr.shape[0])
        for i in range(arr.shape[0]):
            it_lbl = QTableWidgetItem(f"Ant {i + 1} (T{i + 1}/R{i + 1})")  # full array at import time
            it_lbl.setFlags(it_lbl.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.tbl.setItem(i, 0, it_lbl)
            for j in range(3):
                val = float(arr[i, j]) * 1e3 if j < arr.shape[1] else 0.0
                self.tbl.setItem(i, j + 1, QTableWidgetItem(f"{val:.3f}"))
        self._check_cells()

    def _check_cells(self) -> None:
        """Mark unreadable cells red and only allow Apply when every cell is a number."""
        all_ok = True
        self.tbl.blockSignals(True)
        for i in range(self.tbl.rowCount()):
            for j in range(1, 4):
                it = self.tbl.item(i, j)
                if it is None:
                    continue
                try:
                    parse_length_mm(it.text())
                    it.setBackground(QBrush())
                    it.setToolTip("")
                except ValueError:
                    all_ok = False
                    it.setBackground(QColor(217, 83, 79, 110))
                    it.setToolTip("Type a number in millimetres, for example 80 or 80,5.")
        self.tbl.blockSignals(False)
        self._btn_apply.setEnabled(all_ok)

    def _fill_preset(self) -> None:
        r_m = self.sp_radius.value() * 1e-3
        z_m = self.sp_z.value() * 1e-3
        ring = self.cb_preset.currentIndex() == 0
        pos = array_positions("ring" if ring else "line", self._n_ant, r_m if ring else 2 * r_m, z_m=z_m)
        self._set_positions(pos)

    def _on_import_csv(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import Antenna Coordinates", start_dir("coordinates"), "Coords (*.csv *.json *.npy)")
        if not path:
            return
        try:
            pos = load_coordinates(path)
            remember_dir("coordinates", path)
            self._set_positions(pos)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Import Failed", str(exc))

    def _on_export_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save Antenna Coordinates CSV", os.path.join(start_dir("coordinates"), "antenna_coords.csv"), "CSV (*.csv)")
        if not path:
            return
        pos = self.coordinates()
        np.savetxt(path, pos, delimiter=",", header="x,y,z", comments="")

    def coordinates(self) -> np.ndarray:
        """Positions in metres. Raises ValueError if a cell is not a number."""
        rows: list[list[float]] = []
        for i in range(self.tbl.rowCount()):
            items = [self.tbl.item(i, j) for j in (1, 2, 3)]
            rows.append([parse_length_mm(it.text()) * 1e-3 if it is not None else 0.0 for it in items])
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
        if local_paths:
            self._import_paths(local_paths)

    def _open_path(self, path_str: str) -> None:
        """Open a recent entry or a path. A stored scan reopens with the same answers as before."""
        entry = self.state.recent_sets.get(path_str)
        if entry is not None:
            gone = [p for p in entry["paths"] if not Path(p).exists()]
            if not gone:
                self._import_paths(entry["paths"], dict(entry["preset"]))
                return
            path_str = gone[0]
        if not Path(path_str).exists():
            _log.warning("Recent path no longer exists: %s", path_str)
            if not os_headless():
                QMessageBox.warning(
                    self, "File Not Found", f"This file or folder is gone:\n{path_str}\nOpen it from its new place."
                )
            return
        self._import_paths([path_str])

    # ---- One import path ----
    def _import_paths(
        self,
        paths: list[str],
        preset: Optional[dict] = None,
        *,
        coord_path: Optional[str] = None,
        pair_overrides: Optional[dict[str, tuple[int, int]]] = None,
    ) -> None:
        """Every import route ends here: one file is loaded as it is, a Touchstone set is assembled."""
        paths = [str(p) for p in paths if str(p)]
        if not paths:
            return
        remember_dir("open", paths[0])
        try:
            if len(paths) == 1 and not Path(paths[0]).is_dir() and Path(paths[0]).suffix.lower() != ".zip":
                self._import_single(paths[0], preset, coord_path)
            else:
                self._import_set(paths, preset, coord_path, pair_overrides)
        except Exception as exc:  # noqa: BLE001
            _log.warning("Load failed for %s: %s", paths[0], exc)
            self._show_error("Load Error", str(exc))

    def _import_single(self, path: str, preset: Optional[dict], coord_path: Optional[str]) -> None:
        p = Path(path)
        if p.suffix.lower() == ".mwisession":
            self._open_session_file(p)
            return
        mapping = None
        if p.suffix.lower() in (".csv", ".txt"):
            mapping = self._prompt_csv_mapping(path)
            if mapping is None:
                return
        ds = load_dataset(path, csv_mapping=mapping, coord_path=coord_path)
        if preset and preset.get("positions") is not None and ds.antenna_positions is None:
            ds.antenna_positions = np.asarray(preset["positions"], dtype=np.float64)
        self._set_dataset(ds, is_new_raw=True)
        self.state.add_recent_file(path)
        self.data_panel.set_recent_files(self.state.recent_files)
        self.data_panel.txt_data_info.setPlainText(
            f"Loaded {path}\nMode: {ds.measurement_mode} | Channels: {ds.n_channels} | Freqs: {ds.n_freq}\n"
            f"Antenna Positions: {'Attached' if ds.antenna_positions is not None else 'None'}\n"
            f"History: {ds.processing_history}"
        )

    def _open_session_file(self, p: Path) -> None:
        meta = load_session(p, self.state, self._all_marker_plots())
        self._apply_session_extra(meta.get("extra") or {})
        if self.state.last_result is not None:
            self._update_result_buttons(True)
            self._redraw_image()
            self.algorithms_panel.show_metrics(self.state.last_metrics)
        self.setWindowModified(False)
        self.data_panel.set_recent_files(self.state.recent_files)
        self.state.status_message.emit(f"Restored session {p.name}")

    def _import_set(
        self,
        paths: list[str],
        preset: Optional[dict],
        coord_path: Optional[str],
        pair_overrides: Optional[dict[str, tuple[int, int]]],
    ) -> None:
        tmp = None
        explicit_files = False
        first = Path(paths[0])
        if len(paths) == 1 and first.suffix.lower() == ".zip" and first.is_file():
            tmp = tempfile.TemporaryDirectory()
            with zipfile.ZipFile(first, "r") as zf:
                zf.extractall(tmp.name)
            root, label = Path(tmp.name), str(first)
            files = touchstone_files(root)
            outside = first.parent
        elif len(paths) == 1:
            root, label = first, str(first)
            files = touchstone_files(root)
            outside = root.parent
        else:
            explicit_files = True
            files = []
            for p in paths:
                if Path(p).is_dir():
                    files.extend(touchstone_files(p))
                elif is_touchstone_path(p):
                    files.append(p)
            if not files:
                if not os_headless():
                    QMessageBox.warning(
                        self,
                        "Unsupported Multi-File Selection",
                        "Multi-file selection expects Touchstone (.s1p / .s2p / .sNp / .sxp) files.",
                    )
                return
            try:
                root = Path(os.path.commonpath([str(Path(f).parent) for f in files]))
            except ValueError:  # different drives
                root = Path(files[0]).parent
            label, outside = str(root), root.parent
        if not files:
            raise ValueError(f"No Touchstone (.sNp) files found in {label}. Choose the folder that holds them.")

        split = split_files(files, root)
        coords = coord_path or find_coords_file(root, *([] if tmp is None else [Path(files[0]).parent.parent]), outside)
        several = "This folder holds several scans ({}). Open one of them.".format(", ".join(split["groups"]))

        if preset is None:
            if not os_headless():
                last = self.state.last_layout or {}
                current = self.dataset.antenna_positions if self.dataset is not None else None
                dlg = ImportScanDialog(
                    split["groups"],
                    self,
                    group=split["group"],
                    target=split["target"],
                    empty_group=split["empty_group"],
                    coords_path=coords,
                    last_positions=current if current is not None else last.get("positions"),
                    eps_r=last.get("eps_r") or 1.0,
                )
                if dlg.exec() != QDialog.DialogCode.Accepted:
                    return
                preset = dlg.values()
            else:
                preset = {}
                target = split["target"]
                if pair_overrides is None and explicit_files and needs_pairs(target) and not suggested_antennas(target)[1]:
                    dlg_m = MultiFilePairDialog(target, self)
                    if dlg_m.exec() != QDialog.DialogCode.Accepted:
                        return
                    pair_overrides = dlg_m.pair_overrides()

        group = preset.get("group")
        target = split["groups"].get(group, split["target"]) if group else split["target"]
        if not target:
            raise ValueError(several)
        empty = preset.get("empty")
        if empty is None and not preset.get("no_empty"):
            name = preset.get("empty_group") or split["empty_group"]
            empty = split["groups"].get(name) if name else None
        overrides = pair_overrides
        if overrides is None and preset.get("pairs"):
            overrides = {k: (int(v[0]), int(v[1])) for k, v in preset["pairs"].items()}

        positions = None
        if preset.get("positions") is not None:
            positions = np.asarray(preset["positions"], dtype=np.float64)
        elif "layout" not in preset and coords:
            found = load_coordinates(coords)
            if overrides:
                count = max(max(v) for v in overrides.values()) + 1
            else:
                count = max(max(v) for v in suggested_antennas(target)[0])
            if len(found) == count or coord_path:
                positions = found
        eps_r = preset.get("eps_r")
        stored = dict(preset)
        stored["positions"] = None if positions is None else positions.tolist()
        stored.setdefault("layout", "none" if positions is None else "csv")
        if overrides:
            stored["pairs"] = {k: list(v) for k, v in overrides.items()}
        key = f"{label} ({len(target)} files)"

        def _task() -> Any:
            keep_extracted = tmp  # the unzipped files must live until assembly ends
            ds, rep = assemble_multi_s2p(
                target, pair_overrides=overrides, antenna_positions=positions, allow_frequency_interpolation=True
            )
            if eps_r:
                ds.permittivity_bg = float(eps_r)
            notes: list[str] = []
            if empty:
                try:
                    ref, _ = assemble_multi_s2p(
                        empty,
                        pair_overrides=overrides,
                        antenna_positions=positions,
                        allow_frequency_interpolation=True,
                        name="empty_reference",
                    )
                    ds = attach_reference(ds, ref)
                    notes.append(f"Empty scan attached ({len(empty)} files). Subtract it before imaging.")
                except Exception as exc:  # noqa: BLE001
                    notes.append(f"The empty scan was not attached: {exc} Load another one in Preprocessing.")
            del keep_extracted
            return ds, rep, notes

        def _done(res: Any) -> None:
            ds, rep, notes = res
            self.state.recent_sets[key] = {"paths": paths, "preset": stored}
            self.state.last_layout = stored
            self._report_assembly(ds, rep, label, recent_key=key, notes=notes)

        self._run_async(
            _task,
            _done,
            f"Assembling {len(target)} Touchstone files...",
            trigger_widgets=[
                self.data_panel.btn_load_file,
                self.data_panel.btn_load_multi_s2p,
                self.data_panel.btn_load_s2p_dir,
                self.data_panel.btn_load_s2p_zip,
            ],
            guard_dataset=False,
        )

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
            start_dir("open"),
            "Touchstone Simulation & VNA (*.s*p *.sxp *.s1p *.s2p *.s3p *.s4p *.s6p *.s8p *.s12p *.s16p *.s24p *.s36p);;"
            "CSV / Text (*.csv *.txt);;Scientific Arrays (*.npz *.npy *.mat *.h5 *.hdf5);;All Files (*)",
        )
        self._import_paths(paths)

    def _on_select_multi_touchstone(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Multiple Touchstone Files (.s1p / .s2p / .sNp / .sxp)",
            start_dir("open"),
            "Touchstone (*.s1p *.s2p *.s*p *.sxp);;All Files (*)",
        )
        self._import_paths(paths)

    def _load_multiple_touchstone_files(
        self,
        paths: list[str],
        coord_path: Optional[str] = None,
        pair_overrides: Optional[dict[str, tuple[int, int]]] = None,
    ) -> None:
        self._import_paths(paths, coord_path=coord_path, pair_overrides=pair_overrides)

    def _report_assembly(
        self, ds: MWIDataset, rep: Any, source: str, recent_key: Optional[str] = None, notes: Optional[list[str]] = None
    ) -> None:
        """Adopt an assembled scan and put the files that need attention at the top of the summary."""
        self._set_dataset(ds, is_new_raw=True)
        self.state.add_recent_file(recent_key or source)
        self.data_panel.set_recent_files(self.state.recent_files)
        bad = [r for r in rep.records if r.cable_status != "OK"]
        lines = []
        if bad:
            lines.append(f"{len(bad)} of {len(rep.records)} files need attention:")
            lines.extend(f"  {r.filename}: {r.cable_status}" for r in bad)
        lines += [
            f"Assembled {len(rep.records)} Touchstone files from {source}",
            f"Antennas: {rep.n_antennas}",
            f"Antenna Positions: {'Attached' if ds.antenna_positions is not None else 'None'}",
            *(notes or []),
            f"Missing pairs (0-based): {rep.missing_pairs}",
            f"Duplicate pairs: {rep.duplicate_pairs}",
            f"Max reciprocity error: {format_error(rep.reciprocity_max_rel_error)}",
            f"Warnings: {rep.warnings}",
        ]
        self.data_panel.txt_data_info.setPlainText("\n".join(lines))

    def _on_load_demo_scan(self) -> None:
        """Write the demo VNA scan to a temporary folder and load it with its empty scan attached."""

        def _task() -> Any:
            folder = write_demo_scan(tempfile.mkdtemp(prefix="mwi_demo_scan_"))
            coords = folder / "coords.csv"
            ds, rep = assemble_multi_s2p(folder / "target", coord_path=coords)
            empty, _ = assemble_multi_s2p(folder / "empty", coord_path=coords)
            return attach_reference(ds, empty), rep, str(folder)

        def _done(res: Any) -> None:
            self._report_assembly(*res)

        self._run_async(_task, _done, "Creating the demo scan...", guard_dataset=False)

    def _on_assemble_s2p_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Multi-S2P Folder", start_dir("open"))
        if folder:
            self._import_paths([folder])

    def _on_assemble_s2p_zip(self) -> None:
        zpath, _ = QFileDialog.getOpenFileName(self, "Select Multi-S2P ZIP", start_dir("open"), "ZIP (*.zip)")
        if zpath:
            self._import_paths([zpath])
