"""S11 & S21 Per-File / Per-Pair Interactive Curve & Smith/Polar Inspector Panel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional
import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import QItemSelectionModel, Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.gui.paths import remember_dir, start_path
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.gui.panels.sparam_analysis_view import SParamAnalysisView
from mwi_lab.gui.plotting import CURVE_COLORS, MarkerPlotWidget, make_plot_detachable
from mwi_lab.gui.theme.active import color as role
from mwi_lab.gui.theme.active import readable
from mwi_lab.physics.sparam_analysis import input_impedance, vswr
from mwi_lab.gui.widgets import (
    EmptyStateWidget,
    constrain_input,
    make_card,
    make_page_header,
    make_secondary_button,
    make_split_toggle,
    right_aligned_row,
    safe_text,
)
from mwi_lab.preprocessing.time_conversion import compute_group_delay


@dataclass
class FileCurveEntry:
    label: str
    tx_idx: int
    rx_idx: int
    s11: np.ndarray | None
    s21: np.ndarray | None
    s12: np.ndarray | None
    s22: np.ndarray | None


class SParamCurvesPanel(QWidget):
    """Inspect S11, S21 (and S12, S22) frequency curves & Smith/Polar chart per file or Tx-Rx pair."""

    def __init__(
        self,
        on_go_to_data: Optional[Callable[[], None]] = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.dataset: MWIDataset | None = None
        self.entries: list[FileCurveEntry] = []
        self.dataset_buttons: list[QPushButton] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(8)
        root.addWidget(
            make_page_header(
                "S11 / S21 Curves",
                "Pick files on the left. Analysis finds resonances, bandwidth, impedance and signal quality for you.",
            )
        )

        self._body_stack = QStackedWidget()
        self._empty_state = EmptyStateWidget(
            "Load a dataset to inspect S-parameter curves",
            "Open a Touchstone (.sXp), CSV, or generate a synthetic dataset first.",
            "Go to Data & Import",
            on_go_to_data,
        )
        self._body_stack.addWidget(self._empty_state)

        main_page = QWidget()
        main_lay = QVBoxLayout(main_page)
        main_lay.setContentsMargins(0, 0, 0, 0)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left side: File / Pair table + Curve Display Controls
        left_w = QWidget()
        left = QVBoxLayout(left_w)
        left.setContentsMargins(0, 0, 8, 0)
        left.setSpacing(8)

        c_tbl, l_tbl = make_card("Loaded Files / Channel Pairs")
        self.tbl_files = QTableWidget(0, 3)
        self.tbl_files.setAlternatingRowColors(True)
        self.tbl_files.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tbl_files.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tbl_files.setHorizontalHeaderLabels(["File / Pair", "Tx -> Rx", "Pts"])
        hdr = self.tbl_files.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_files.itemSelectionChanged.connect(self._replot)
        l_tbl.addWidget(self.tbl_files, 1)

        self.btn_select_all = make_secondary_button("Select All", "Overlay up to 16 listed files.", self._on_select_all)
        self.btn_export_csv = make_secondary_button("Export CSV...", "Export currently selected curves to CSV.", self._on_export_curves_csv)
        self.btn_export_png = make_secondary_button("Export PNG...", "Save active plot snapshot to PNG.", self._on_export_png)
        self.dataset_buttons.extend([self.btn_select_all, self.btn_export_csv, self.btn_export_png])
        l_tbl.addLayout(right_aligned_row(self.btn_select_all, self.btn_export_csv, self.btn_export_png))
        left.addWidget(c_tbl, 1)

        c_opt, l_opt = make_card("Curve Display Options")
        f_opt = QFormLayout()
        f_opt.setSpacing(8)
        f_opt.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.cb_metric = QComboBox()
        self.cb_metric.addItems(
            [
                "Magnitude (dB)",
                "Magnitude (Linear)",
                "Phase (deg, unwrapped)",
                "Phase (deg, wrapped)",
                "Real & Imag",
                "Group Delay (ns)",
                "VSWR",
                "Impedance R & X (Ω)",
            ]
        )
        self.cb_metric.setToolTip("Y-axis representation for S11 and S21 curves.")
        constrain_input(self.cb_metric, 175, 230)
        self.cb_metric.currentIndexChanged.connect(self._replot)
        f_opt.addRow("Display:", self.cb_metric)

        self.chk_link_x = QCheckBox(safe_text("Link X-axis & markers"))
        self.chk_link_x.setChecked(True)
        self.chk_link_x.toggled.connect(self._toggle_link)
        f_opt.addRow("", self.chk_link_x)
        l_opt.addLayout(f_opt)

        chk_row = QHBoxLayout()
        self.chk_s11 = QCheckBox("S11")
        self.chk_s11.setChecked(True)
        self.chk_s11.setToolTip("Show reflection S11 (port 1 / diagonal).")
        self.chk_s21 = QCheckBox("S21")
        self.chk_s21.setChecked(True)
        self.chk_s21.setToolTip("Show forward transmission S21.")
        self.chk_s12 = QCheckBox("S12")
        self.chk_s12.setChecked(False)
        self.chk_s12.setToolTip("Show reverse transmission S12 (for reciprocity checks).")
        self.chk_s22 = QCheckBox("S22")
        self.chk_s22.setChecked(False)
        self.chk_s22.setToolTip("Show port 2 reflection S22.")
        for chk in (self.chk_s11, self.chk_s21, self.chk_s12, self.chk_s22):
            chk.stateChanged.connect(self._replot)
            chk_row.addWidget(chk)
        chk_row.addStretch(1)
        l_opt.addLayout(chk_row)
        left.addWidget(c_opt)

        # Right side: Tabs (Frequency Curves vs Smith / Polar Chart)
        self.plot_tabs = QTabWidget()

        curves_tab = QWidget()
        curves_lay = QVBoxLayout(curves_tab)
        curves_lay.setContentsMargins(4, 4, 4, 4)
        right_split = QSplitter(Qt.Orientation.Vertical)

        c_s11, l_s11 = make_card("S11 / S22 Reflection Curves")
        self.plot_s11 = MarkerPlotWidget(name="S11 Reflection", x_label="Frequency", x_unit="GHz", y_label="Magnitude", y_unit="dB")
        self.plot_s11.setMinimumHeight(180)
        l_s11.addWidget(self.plot_s11)

        c_s21, l_s21 = make_card("S21 / S12 Transmission Curves")
        self.plot_s21 = MarkerPlotWidget(name="S21 Transmission", x_label="Frequency", x_unit="GHz", y_label="Magnitude", y_unit="dB")
        self.plot_s21.setMinimumHeight(180)
        l_s21.addWidget(self.plot_s21)

        self.plot_s21.link_x_to(self.plot_s11, link_viewbox=True)
        self.plot_s11.link_x_to(self.plot_s21, link_viewbox=False)

        right_split.addWidget(c_s11)
        right_split.addWidget(c_s21)
        right_split.setSizes([340, 340])
        self.btn_mark_res = make_secondary_button("Mark resonances", "Find the main resonance of each shown curve and put a marker on it.", self.mark_resonances)
        self.btn_split = make_split_toggle(right_split, "Show S11 and S21 plots side by side.")
        curves_lay.addLayout(right_aligned_row(self.btn_mark_res, self.btn_split))
        curves_lay.addWidget(right_split)

        smith_tab = QWidget()
        smith_lay = QVBoxLayout(smith_tab)
        smith_lay.setContentsMargins(4, 4, 4, 4)
        self.plot_smith = pg.PlotWidget(title="Smith Chart (Impedance / Reflection Plane)")
        self.plot_smith.setAspectLocked(True)
        self.plot_smith.showGrid(x=False, y=False)
        self.plot_smith.setLabel("bottom", "Re(S)")
        self.plot_smith.setLabel("left", "Im(S)")
        self.plot_smith.addLegend()
        make_plot_detachable(self.plot_smith, "Smith Chart / Polar")
        smith_lay.addWidget(self.plot_smith)

        self.plot_tabs.addTab(curves_tab, safe_text("Frequency Curves"))
        self.plot_tabs.addTab(smith_tab, safe_text("Smith Chart / Polar"))
        self.analysis = SParamAnalysisView()
        self.analysis.mark_requested.connect(self.mark_resonances)
        self.plot_tabs.addTab(self.analysis, "Analysis")
        self._analysis_stale = True
        self.plot_tabs.currentChanged.connect(self._refresh_analysis)

        splitter.addWidget(left_w)
        splitter.addWidget(self.plot_tabs)
        splitter.setSizes([400, 680])
        main_lay.addWidget(splitter, 1)

        self._body_stack.addWidget(main_page)
        root.addWidget(self._body_stack, 1)

    def _toggle_link(self, on: bool) -> None:
        self.plot_s21.getPlotItem().vb.setXLink(self.plot_s11.getPlotItem().vb if on else None)

    def _build_entries(self, ds: MWIDataset) -> list[FileCurveEntry]:
        if ds.S is None or ds.frequencies is None:
            return []
        meta = ds.metadata or {}
        file_recs = meta.get("file_records")
        s11_mat = meta.get("S11_matrix")
        s21_mat = meta.get("S21_matrix")
        s12_mat = meta.get("S12_matrix")
        s22_mat = meta.get("S22_matrix")

        entries: list[FileCurveEntry] = []
        if isinstance(file_recs, list) and file_recs and s11_mat is not None:
            for rec in file_recs:
                tx = int(rec["tx_idx"])
                rx = int(rec["rx_idx"])
                if tx >= s11_mat.shape[0] or rx >= s11_mat.shape[1]:
                    continue
                entries.append(
                    FileCurveEntry(
                        label=str(rec["filename"]),
                        tx_idx=tx,
                        rx_idx=rx,
                        s11=s11_mat[tx, rx, :],
                        s21=s21_mat[tx, rx, :] if s21_mat is not None and (tx != rx or np.any(s21_mat[tx, rx, :] != 0)) else None,
                        s12=s12_mat[tx, rx, :] if s12_mat is not None and np.any(s12_mat[tx, rx, :] != 0) else None,
                        s22=s22_mat[tx, rx, :] if s22_mat is not None and np.any(s22_mat[tx, rx, :] != 0) else None,
                    )
                )
            return entries

        src_name = meta.get("source_files", [ds.name])
        base = src_name[0] if isinstance(src_name, list) and src_name else ds.name
        pairs = (
            ds.tx_rx_pairs
            if ds.tx_rx_pairs is not None
            else np.array([(i, j) for i in range(ds.n_tx) for j in range(ds.n_rx)], dtype=np.int64)
        )
        # Cap table population at 256 pairs for responsiveness on huge 36x36 multiport arrays
        for tx, rx in pairs[:256]:
            tx_i, rx_i = int(tx), int(rx)
            s11 = ds.S[tx_i, tx_i, :] if tx_i < ds.S.shape[1] else None
            s21 = ds.S[tx_i, rx_i, :] if tx_i != rx_i else None
            s12 = ds.S[rx_i, tx_i, :] if (tx_i != rx_i and rx_i < ds.S.shape[0] and tx_i < ds.S.shape[1]) else None
            s22 = ds.S[rx_i, rx_i, :] if (tx_i != rx_i and rx_i < ds.S.shape[0] and rx_i < ds.S.shape[1]) else None
            entries.append(
                FileCurveEntry(
                    label=f"{base} [P{tx_i+1}->P{rx_i+1}]",
                    tx_idx=tx_i,
                    rx_idx=rx_i,
                    s11=s11,
                    s21=s21,
                    s12=s12,
                    s22=s22,
                )
            )
        return entries

    def refresh(self, ds: MWIDataset | None) -> None:
        self.dataset = ds
        if ds is None or ds.S is None or ds.frequencies is None or ds.frequencies.size == 0:
            self.entries = []
            self.tbl_files.setRowCount(0)
            self.plot_s11.clear_curves()
            self.plot_s21.clear_curves()
            self.plot_smith.clear()
            self._body_stack.setCurrentIndex(0)
            return

        self._body_stack.setCurrentIndex(1)
        self.plot_s11.set_velocity(ds.propagation_velocity)
        self.plot_s21.set_velocity(ds.propagation_velocity)
        self.entries = self._build_entries(ds)
        self.tbl_files.blockSignals(True)
        self.tbl_files.setRowCount(len(self.entries))
        n_f = ds.n_freq
        for idx, ent in enumerate(self.entries):
            self.tbl_files.setItem(idx, 0, QTableWidgetItem(ent.label))
            self.tbl_files.setItem(idx, 1, QTableWidgetItem(f"{ent.tx_idx} -> {ent.rx_idx}"))
            self.tbl_files.setItem(idx, 2, QTableWidgetItem(str(n_f)))
        if self.entries:
            sel_model = self.tbl_files.selectionModel()
            sel_model.clearSelection()
            for r in range(min(4, len(self.entries))):
                idx_r = self.tbl_files.model().index(r, 0)
                sel_model.select(
                    idx_r,
                    QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
                )
        self.tbl_files.blockSignals(False)
        self._replot()

    def _selected_indices(self) -> list[int]:
        rows = sorted({idx.row() for idx in self.tbl_files.selectedIndexes()})
        if not rows and self.entries:
            return [0]
        return rows

    def _on_select_all(self) -> None:
        self.tbl_files.selectAll()

    def _transform_y(self, freqs: np.ndarray, s_vals: np.ndarray, metric: str) -> tuple[np.ndarray, np.ndarray | None, str, str]:
        if metric == "Magnitude (dB)":
            return 20.0 * np.log10(np.maximum(np.abs(s_vals), 1e-15)), None, "Magnitude", "dB"
        if metric == "Magnitude (Linear)":
            return np.abs(s_vals), None, "Magnitude", "Linear"
        if metric == "Phase (deg, unwrapped)":
            finite = np.isfinite(s_vals)
            out = np.full(s_vals.size, np.nan, dtype=np.float64)
            if np.any(finite):
                out[finite] = np.rad2deg(np.unwrap(np.angle(s_vals[finite])))
            return out, None, "Unwrapped Phase", "deg"
        if metric == "Phase (deg, wrapped)":
            return np.rad2deg(np.angle(s_vals)), None, "Wrapped Phase", "deg"
        if metric == "Real & Imag":
            return s_vals.real, s_vals.imag, "Amplitude", ""
        if metric == "VSWR":
            return np.minimum(vswr(s_vals), 50.0), None, "VSWR", ""
        if metric.startswith("Impedance"):
            z = input_impedance(s_vals)
            return np.clip(z.real, -1000, 1000), np.clip(z.imag, -1000, 1000), "Impedance", "Ω"
        # Group Delay (ns) — guard against single-frequency datasets (<2 pts)
        if freqs.size < 2:
            return np.zeros_like(freqs, dtype=np.float64), None, "Group Delay", "ns"
        return compute_group_delay(freqs, s_vals) * 1e9, None, "Group Delay", "ns"

    def _draw_smith_grid(self) -> None:
        self.plot_smith.clear()
        grid_pen = pg.mkPen(role("text_disabled"), width=0.8, style=Qt.PenStyle.DotLine)
        theta = np.linspace(0.0, 2.0 * np.pi, 181)
        # Constant resistance circles: center r/(r+1), radius 1/(r+1)
        for r in (0.0, 0.5, 1.0, 2.0):
            rad = 1.0 / (r + 1.0)
            cx = r / (r + 1.0)
            self.plot_smith.plot(cx + rad * np.cos(theta), rad * np.sin(theta), pen=grid_pen)
        # Constant reactance arcs clipped to unit circle
        for x_val in (0.5, 1.0, 2.0, -0.5, -1.0, -2.0):
            t = np.linspace(0.0, 2.0 * np.pi, 241)
            gx = 1.0 + (1.0 / abs(x_val)) * np.cos(t)
            gy = (1.0 / x_val) + (1.0 / abs(x_val)) * np.sin(t)
            mask = (gx ** 2 + gy ** 2) <= 1.001
            gx = np.where(mask, gx, np.nan)
            gy = np.where(mask, gy, np.nan)
            self.plot_smith.plot(gx, gy, pen=grid_pen)
        self.plot_smith.plot([-1.0, 1.0], [0.0, 0.0], pen=grid_pen)
        matched = pg.mkPen(readable("#22C55E"), width=1.2, style=Qt.PenStyle.DashLine)
        edge = 10.0 ** -0.5  # |S11| = -10 dB
        self.plot_smith.plot(edge * np.cos(theta), edge * np.sin(theta), pen=matched, name="matched: inside -10 dB")

    def _replot(self) -> None:
        self.plot_s11.clear_curves()
        self.plot_s21.clear_curves()
        self._draw_smith_grid()
        if self.dataset is None or self.dataset.frequencies is None or not self.entries:
            return

        freqs = self.dataset.frequencies
        f_ghz = freqs / 1e9
        metric = self.cb_metric.currentText()
        through = "Magnitude (dB)" if metric == "VSWR" or metric.startswith("Impedance") else metric  # those need a reflection
        sel = self._selected_indices()[:16]  # cap legend clutter at 16 overlays

        for k, row_i in enumerate(sel):
            ent = self.entries[row_i]
            col = CURVE_COLORS[k % len(CURVE_COLORS)]

            if self.chk_s11.isChecked() and ent.s11 is not None:
                y1, y2, lbl_y, unit = self._transform_y(freqs, ent.s11, metric)
                self.plot_s11.y_unit = unit
                self.plot_s11.plot_curve(f_ghz, y1, f"{ent.label} S11", color=col, width=2.0)
                if y2 is not None:
                    self.plot_s11.plot_curve(f_ghz, y2, f"{ent.label} S11 Im", color=col, width=1.5, style=Qt.PenStyle.DashLine)
                self.plot_s11.setLabel("left", lbl_y, units=unit or None)
                self.plot_s11.setLabel("bottom", "Frequency", units="GHz")

                ok = np.isfinite(ent.s11)
                if np.any(ok):
                    self.plot_smith.plot(ent.s11[ok].real, ent.s11[ok].imag, pen=pg.mkPen(readable(col), width=1.8), name=f"{ent.label} S11")

            if self.chk_s22.isChecked() and ent.s22 is not None:
                y1, _, _, _ = self._transform_y(freqs, ent.s22, metric)
                self.plot_s11.plot_curve(f_ghz, y1, f"{ent.label} S22", color=col, width=1.5, style=Qt.PenStyle.DotLine)

            if self.chk_s21.isChecked() and ent.s21 is not None:
                y1, y2, lbl_y, unit = self._transform_y(freqs, ent.s21, through)
                self.plot_s21.y_unit = unit
                self.plot_s21.plot_curve(f_ghz, y1, f"{ent.label} S21", color=col, width=2.0)
                if y2 is not None:
                    self.plot_s21.plot_curve(f_ghz, y2, f"{ent.label} S21 Im", color=col, width=1.5, style=Qt.PenStyle.DashLine)
                self.plot_s21.setLabel("left", lbl_y, units=unit or None)
                self.plot_s21.setLabel("bottom", "Frequency", units="GHz")

                ok = np.isfinite(ent.s21)
                if np.any(ok):
                    self.plot_smith.plot(ent.s21[ok].real, ent.s21[ok].imag, pen=pg.mkPen(readable(col), width=1.5, style=Qt.PenStyle.DashLine), name=f"{ent.label} S21")

            if self.chk_s12.isChecked() and ent.s12 is not None:
                y1, _, _, _ = self._transform_y(freqs, ent.s12, through)
                self.plot_s21.plot_curve(f_ghz, y1, f"{ent.label} S12", color=col, width=1.5, style=Qt.PenStyle.DashLine)

        self._analysis_stale = True
        self._refresh_analysis()

    # ---------------------------------------------------------------- analysis
    def _refresh_analysis(self, *_args: Any) -> None:
        """Analyse the selected curves, only while the tab is open."""
        if self.plot_tabs.currentWidget() is self.analysis:
            self._update_analysis()

    def _update_analysis(self) -> None:
        ds = self.dataset
        if not self._analysis_stale or ds is None or ds.frequencies is None:
            return
        self._analysis_stale = False
        chosen = [self.entries[i] for i in self._selected_indices()[:16]]
        self.analysis.set_curves(ds.frequencies, chosen, ds.propagation_velocity, self._processed_note(ds))

    @staticmethod
    def _processed_note(ds: MWIDataset) -> str:
        """Without the reflected wave itself, S11 no longer describes the antenna."""
        if (ds.metadata or {}).get("S11_matrix") is not None:
            return ""  # the curves are the files as measured
        words = ("subtract", "background", "clutter", "calib", "average_trace")
        if any(w in step.lower() for step in ds.processing_history for w in words):
            return "This scan was already processed (background or calibration removed), so S11 no longer shows the antenna itself. Use the raw scan for resonance and match."
        return ""

    def mark_resonances(self) -> None:
        """Put a marker on the main resonance of each shown S11 curve."""
        self._update_analysis()
        self.plot_tabs.setCurrentIndex(0)
        self.plot_s11.remove_markers()
        for label, f0 in self.analysis.main_resonances()[:10]:
            name = f"{label} S11"
            if name in self.plot_s11.curve_names():
                self.plot_s11.add_marker(f0 / 1e9, curve=name)

    def _on_export_curves_csv(self) -> None:
        if self.dataset is None or self.dataset.frequencies is None or not self.entries:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Selected S11/S21 Curves", start_path("save", "s11_s21_curves.csv"), "CSV (*.csv)")
        remember_dir("save", path)
        if not path:
            return
        freqs = self.dataset.frequencies
        rows: list[dict[str, Any]] = []
        for idx in self._selected_indices():
            ent = self.entries[idx]
            for fi, f in enumerate(freqs):
                row: dict[str, Any] = {"file_or_pair": ent.label, "tx": ent.tx_idx, "rx": ent.rx_idx, "freq_hz": float(f)}
                for pname, arr in (("S11", ent.s11), ("S21", ent.s21), ("S12", ent.s12), ("S22", ent.s22)):
                    if arr is not None:
                        v = arr[fi]
                        row[f"{pname}_re"] = float(v.real)
                        row[f"{pname}_im"] = float(v.imag)
                        row[f"{pname}_mag_db"] = float(20.0 * np.log10(max(abs(v), 1e-15)))
                        row[f"{pname}_phase_deg"] = float(np.rad2deg(np.angle(v)))
                rows.append(row)
        pd.DataFrame(rows).to_csv(path, index=False)
        QMessageBox.information(self, "Exported", f"Saved S11/S21 curves to:\n{path}")

    def _on_export_png(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Plot PNG", start_path("save", "sparam_curves.png"), "PNG (*.png)")
        remember_dir("save", path)
        if not path:
            return
        target = self.plot_s11 if self.plot_tabs.currentIndex() == 0 else self.plot_smith
        target.grab().save(path)
        QMessageBox.information(self, "Exported", f"Saved plot PNG to:\n{path}")
