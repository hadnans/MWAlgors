"""Validation & Diagnostics Panel with clickable issue jump-to-location."""

from __future__ import annotations

from typing import Any, Callable, Optional
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QLabel,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.gui.words import nice_text
from mwi_lab.gui.theme import color as theme_color
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.core.validation import ValidationCheck, validate_dataset
from mwi_lab.gui.plotting import MarkerPlotWidget
from mwi_lab.gui.widgets import EmptyStateWidget, make_card, make_page_header, safe_text


class ValidationPanel(QWidget):
    """Automated scientific validation report table + interactive signal preview with clickable diagnostics."""

    def __init__(
        self,
        on_go_to_data: Optional[Callable[[], None]] = None,
        on_jump_panel: Optional[Callable[[str], None]] = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._dataset: Optional[MWIDataset] = None
        self._checks: list[ValidationCheck] = []
        self._on_jump_panel = on_jump_panel

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(8)
        root.addWidget(
            make_page_header(
                "Validation & Diagnostics",
                "Checks the loaded scan. Click a row to see where the problem is.",
            )
        )

        self._body_stack = QStackedWidget()
        self._body_stack.addWidget(
            EmptyStateWidget(
                "Load a dataset to run validation",
                "Finiteness, frequency spacing, harmonic grid, passivity, and reciprocity checks run automatically.",
                "Go to Data & Import",
                on_go_to_data,
            )
        )

        main_page = QWidget()
        main_lay = QVBoxLayout(main_page)
        main_lay.setContentsMargins(0, 0, 0, 0)

        self.lbl_overall = QLabel("Overall: -")
        self.lbl_overall.setProperty("role", "status_pill")
        main_lay.addWidget(self.lbl_overall)

        splitter = QSplitter(Qt.Orientation.Vertical)

        card_tbl, l_tbl = make_card("Diagnostic Checks (Click row to jump to offending location)")
        self.tbl_validation = QTableWidget(0, 3)
        self.tbl_validation.setAlternatingRowColors(True)
        self.tbl_validation.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tbl_validation.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_validation.setHorizontalHeaderLabels(["Check", "Severity", "Details"])
        hdr = self.tbl_validation.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.tbl_validation.itemClicked.connect(self._on_row_clicked)
        self.tbl_validation.setMinimumHeight(290)  # the checks of a normal scan without scrolling
        l_tbl.addWidget(self.tbl_validation)

        card_plot, l_plot = make_card("Signal Inspection Preview")
        self.plot_diag = MarkerPlotWidget(title="Load a dataset to inspect signals")
        l_plot.addWidget(self.plot_diag)

        splitter.addWidget(card_tbl)
        splitter.addWidget(card_plot)
        splitter.setSizes([320, 360])
        main_lay.addWidget(splitter, 1)

        self._body_stack.addWidget(main_page)
        root.addWidget(self._body_stack, 1)

    def _plot_channel(
        self, ds: MWIDataset, ch: int = 0, pair: tuple[int, int] | None = None, spectrum: bool = False
    ) -> None:
        """Curve of one channel, by its row or by its antenna pair (from 0). `spectrum`: over frequency in any case."""
        pairs = ds.tx_rx_pairs
        if pair is None and pairs is not None and 0 <= ch < len(pairs):
            pair = (int(pairs[ch, 0]), int(pairs[ch, 1]))
        elif pair is not None and pairs is not None:
            rows = np.flatnonzero((pairs == pair).all(axis=1))
            ch = int(rows[0]) if rows.size else -1  # measured, but not in use
        elif pair is not None:
            ch = pair[0] * max(1, ds.n_rx) + pair[1]
        name = f"antenna {pair[0] + 1} to {pair[1] + 1}" if pair is not None else f"channel {ch + 1}"
        self.plot_diag.clear_curves()
        self.plot_diag.remove_markers()
        self.plot_diag.set_velocity(ds.propagation_velocity)
        if not spectrum and ch >= 0 and ds.time_signals is not None and ds.time is not None and ds.time_signals.shape[0] > 0:
            c = min(ch, ds.time_signals.shape[0] - 1)
            self.plot_diag.x_unit = "ns"
            self.plot_diag.y_unit = ""
            self.plot_diag.setTitle(f"Time signal |s(t)|, {name}")
            self.plot_diag.setLabel("bottom", "Time", units="ns")
            self.plot_diag.setLabel("left", "Magnitude")
            self.plot_diag.plot_curve(ds.time * 1e9, np.abs(ds.time_signals[c]), f"|s(t)|, {name}")
        elif ds.S is not None and ds.frequencies is not None and ds.frequencies.size > 0:
            ch_S = ds.get_channel_S()
            if ch_S is None or ch_S.shape[0] == 0:
                return
            curve = ds.S[pair] if pair is not None and ds.S.ndim == 3 else ch_S[min(max(ch, 0), ch_S.shape[0] - 1)]
            self.plot_diag.x_unit = "GHz"
            self.plot_diag.y_unit = ""
            self.plot_diag.setTitle(f"Spectrum |S(f)|, {name}")
            self.plot_diag.setLabel("bottom", "Frequency", units="GHz")
            self.plot_diag.setLabel("left", "|S|")
            self.plot_diag.plot_curve(ds.frequencies / 1e9, np.abs(curve), f"|S(f)|, {name}")

    def _on_row_clicked(self, item: Any) -> None:
        ds = self._dataset
        if ds is None or item is None:
            return
        row = item.row()
        if row < 0 or row >= len(self._checks):
            return
        chk = self._checks[row]
        name_l = chk.name.lower()

        if "geometry" in name_l and self._on_jump_panel is not None:
            self._on_jump_panel("geometry")
            return
        if "reciprocity" in name_l and self._on_jump_panel is not None:
            self._on_jump_panel("sparam")
            return

        if "finite" in name_l and ds.S is not None and ds.frequencies is not None:
            bad = np.argwhere(~np.isfinite(ds.S))
            if bad.size > 0:
                tx, rx, fi = int(bad[0, 0]), int(bad[0, 1]), int(bad[0, 2])
                self._plot_channel(ds, pair=(tx, rx), spectrum=True)
                if fi < ds.frequencies.size:
                    self.plot_diag.add_marker(float(ds.frequencies[fi] / 1e9))
                return

        if "passivity" in name_l and ds.S is not None and ds.frequencies is not None:
            mag = np.abs(ds.S)
            if np.any(np.isfinite(mag)):
                tx, rx, fi = np.unravel_index(int(np.nanargmax(mag)), mag.shape)
                self._plot_channel(ds, pair=(int(tx), int(rx)), spectrum=True)
                self.plot_diag.add_marker(float(ds.frequencies[fi] / 1e9))
                return

        if "channel amplitude balance" in name_l:
            ch_S = ds.get_channel_S()
            if ch_S is not None and ch_S.shape[0] > 1:
                rms = np.sqrt(np.mean(np.abs(ch_S) ** 2, axis=1))
                worst_ch = int(np.argmin(rms))
                self._plot_channel(ds, worst_ch)
                self.plot_diag.add_peak_marker(kind="max")
                return

        if "frequency" in name_l and ds.frequencies is not None and ds.frequencies.size >= 2:
            self._plot_channel(ds, 0, spectrum=True)
            diffs = np.diff(ds.frequencies)
            idx = int(np.argmin(diffs)) if np.any(diffs <= 0) else int(np.argmax(np.abs(diffs - np.mean(diffs))))
            self.plot_diag.add_marker(float(ds.frequencies[idx] / 1e9))

    def refresh(self, ds: MWIDataset | None) -> None:
        self._dataset = ds
        if ds is None:
            self._checks = []
            self.tbl_validation.setRowCount(0)
            self.plot_diag.clear_curves()
            self.plot_diag.remove_markers()
            self._body_stack.setCurrentIndex(0)
            return

        self._body_stack.setCurrentIndex(1)
        rep = validate_dataset(ds)
        self._checks = list(rep.checks)
        self.lbl_overall.setText(f"Overall Status: {rep.overall_status} ({len(rep.checks)} checks)")
        self.lbl_overall.setProperty("severity", rep.overall_status)
        self.lbl_overall.style().unpolish(self.lbl_overall)
        self.lbl_overall.style().polish(self.lbl_overall)

        sev_colors = {
            "Valid": QColor(theme_color("success")),
            "Warning": QColor(theme_color("warning")),
            "Critical": QColor(theme_color("error")),
        }

        self.tbl_validation.setRowCount(len(rep.checks))
        for i, chk in enumerate(rep.checks):
            it_name = QTableWidgetItem(nice_text(chk.name))
            it_sev = QTableWidgetItem(chk.severity)
            it_msg = QTableWidgetItem(nice_text(chk.message))
            col = sev_colors.get(chk.severity)
            if col is not None:
                it_sev.setForeground(col)
            self.tbl_validation.setItem(i, 0, it_name)
            self.tbl_validation.setItem(i, 1, it_sev)
            self.tbl_validation.setItem(i, 2, it_msg)

        self._plot_channel(ds, 0)
