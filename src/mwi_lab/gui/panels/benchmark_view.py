"""'Benchmark' tab of the Comparison page: how often each method finds the targets of simulated scans."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QHeaderView, QLabel, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget

from mwi_lab.experiments.benchmark_stats import rank
from mwi_lab.gui.paths import remember_dir, start_path
from mwi_lab.gui.theme import color
from mwi_lab.gui.widgets import make_primary_button, make_secondary_button

COLUMNS = ("Rank", "Method", "Found", "95 % range", "False spots", "Error (mm)", "Seconds")


class BenchmarkView(QWidget):
    run_requested = Signal()
    stop_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.btn_open = make_secondary_button("Open results…", "A JSON file saved by the benchmark tool.", self.open_results)
        self.btn_run = make_primary_button("Run quick test", "3 methods, 3 cases, 2 scans each.", self.run_requested.emit)
        self.btn_stop = make_secondary_button("Stop", "Stop the running test.", self.stop_requested.emit)
        self.btn_stop.setEnabled(False)
        for b in (self.btn_open, self.btn_run, self.btn_stop):
            bar.addWidget(b)
        bar.addStretch(1)
        root.addLayout(bar)
        self.lbl = QLabel("Press Run quick test, or open saved results.")
        self.lbl.setWordWrap(True)
        root.addWidget(self.lbl)
        split = QSplitter()
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(list(COLUMNS))
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        split.addWidget(self.table)
        self.plot = pg.PlotWidget()
        self.plot.setLabel("left", "Targets found (%)")
        split.addWidget(self.plot)
        split.setSizes([560, 420])
        root.addWidget(split, 1)

    def open_results(self, path: str | None = None) -> None:
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Open benchmark results", start_path("open", ""), "JSON (*.json)")
            remember_dir("open", path)
        if not path:
            return
        try:
            result = json.loads(Path(path).read_text(encoding="utf-8"))
            self.show_result(result)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.lbl.setText(f"This file is not a benchmark result. Choose a JSON file from the benchmark tool. ({exc})")

    def set_running(self, running: bool) -> None:
        self.btn_run.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        if running:
            self.lbl.setText("Running…")

    def show_result(self, result: dict[str, Any]) -> None:
        entries = rank(result["rows"])
        self.table.setRowCount(len(entries))
        for i, e in enumerate(entries):
            cells = (str(e["rank"]), e["algorithm"], f"{e['found']} of {e['total']}",
                     f"{100 * e['low']:.0f}–{100 * e['high']:.0f} %", f"{e['false_spots']:.2f}",
                     f"{e['error_median_mm']:.1f}" if np.isfinite(e["error_median_mm"]) else "–", f"{e['time_s']:.3f}")
            for j, text in enumerate(cells):
                self.table.setItem(i, j, QTableWidgetItem(text))
        self.plot.clear()
        x = np.arange(len(entries), dtype=float)
        share = np.array([100 * e["found"] / e["total"] if e["total"] else np.nan for e in entries])
        low, high = (np.array([100 * e[k] for e in entries]) for k in ("low", "high"))
        pen = pg.mkPen(color("accent"), width=2)
        self.plot.addItem(pg.ErrorBarItem(x=x, y=share, top=high - share, bottom=share - low, beam=0.3, pen=pen))
        self.plot.plot(x, share, pen=None, symbol="o", symbolBrush=color("accent"))
        self.plot.getAxis("bottom").setTicks([[(i, e["algorithm"]) for i, e in enumerate(entries)]])
        self.plot.setYRange(0, 100)
        self.lbl.setText(f"{len(result['rows'])} pictures, commit {result.get('commit', 'unknown')}. "
                         "Methods with the same rank cannot be told apart.")
