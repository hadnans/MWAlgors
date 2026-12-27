"""Window "Compare antennas": how alike are the antennas of a scan, or single antennas measured into files."""

from __future__ import annotations

import csv
from collections.abc import Callable
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.gui.paths import remember_dir, start_path
from mwi_lab.gui.theme.active import color as role
from mwi_lab.gui.widgets import EmptyStateWidget, FindingsList, make_primary_button, make_secondary_button
from mwi_lab.metrics.antenna_fidelity import (
    AntennaFidelity,
    compare_antennas,
    compare_reflections,
    load_antenna_files,
)
from mwi_lab.metrics.fidelity import spectral_fidelity
from mwi_lab.physics.sparam_analysis import analyze_reflection, to_db
from mwi_lab.preprocessing.frequency import build_spectral_window

SOURCES = (("This scan, transmission", "transmission"), ("This scan, reflection", "reflection"), ("Files", "files"))
COLUMNS = ("Antenna", "Kind", "Likeness", "Main resonance", "Depth", "Usable band", "Verdict")
SAME, SMALL = 0.98, 0.95          # rules of thumb
NUMBERS_UP_TO = 12                # larger matrices show colours only


class AntennaFidelityWindow(QDialog):
    def __init__(self, get_dataset: Callable[[], Any], run_async: Callable[..., Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Compare antennas")
        self.setModal(False)
        self.resize(1100, 720)
        self._get_dataset = get_dataset
        self._run_async = run_async
        self._files: tuple | None = None          # (labels, kinds, freqs, s11, notes)
        self.result_data: AntennaFidelity | None = None
        self._rows: list[list[str]] = []
        self._row_curve: list[int] = []
        self._pair = (0, 0)                       # (typical or first curve, selected curve)

        root = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.cb_source = QComboBox()
        for text, key in SOURCES:
            self.cb_source.addItem(text, userData=key)
        self.cb_source.currentIndexChanged.connect(self._source_changed)
        self.btn_open = make_secondary_button("Open antenna files…", "One .sXp file per antenna.", self.open_files)
        self.sp_low, self.sp_high = QDoubleSpinBox(), QDoubleSpinBox()
        for spin, value in ((self.sp_low, 1.0), (self.sp_high, 6.0)):
            spin.setRange(0.01, 100.0)
            spin.setDecimals(2)
            spin.setValue(value)
            spin.setToolTip("Band for antenna files. Below 1 GHz almost everything is reflected.")
        self.btn_compare = make_primary_button("Compare", "Compare the antennas.", self.compare)
        self.btn_csv = make_secondary_button("Save CSV…", "Save the matrix and the table.", self.save_csv)
        self.btn_csv.setEnabled(False)
        for widget in (self.cb_source, self.btn_open, QLabel("Band"), self.sp_low, QLabel("to"), self.sp_high, QLabel("GHz")):
            bar.addWidget(widget)
        bar.addStretch(1)
        bar.addWidget(self.btn_compare)
        bar.addWidget(self.btn_csv)
        root.addLayout(bar)

        self.stack = QStackedWidget()
        self.empty = EmptyStateWidget(
            "No results yet",
            "Open one file per antenna, or load a scan first. Then press Compare.",
            "Open antenna files…", self.open_files)
        self.stack.addWidget(self.empty)

        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 0, 0, 0)
        split = QSplitter(Qt.Orientation.Horizontal)
        self.plot_matrix = pg.PlotWidget()
        self.plot_matrix.setAspectLocked(True)
        self.plot_matrix.invertY(True)
        self.plot_matrix.scene().sigMouseClicked.connect(self._matrix_clicked)
        split.addWidget(self.plot_matrix)
        right = QSplitter(Qt.Orientation.Vertical)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(list(COLUMNS))
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.horizontalHeaderItem(6).setToolTip("Rule of thumb. A repeat measurement gives a better limit.")
        self.table.itemSelectionChanged.connect(self._row_selected)
        right.addWidget(self.table)
        self.tabs = QTabWidget()
        self.plot_pulse, self.plot_db, self.plot_diff = pg.PlotWidget(), pg.PlotWidget(), pg.PlotWidget()
        for plot, title, x, y in ((self.plot_pulse, "Pulse", "Time (ns)", "Strength"),
                                  (self.plot_db, "S11 in dB", "Frequency (GHz)", "dB"),
                                  (self.plot_diff, "Difference from typical", "Frequency (GHz)", "dB")):
            plot.setLabel("bottom", x)
            plot.setLabel("left", y)
            plot.addLegend()
            self.tabs.addTab(plot, title)
        right.addWidget(self.tabs)
        split.addWidget(right)
        split.setSizes([450, 640])
        lay.addWidget(split, 1)
        self.findings = FindingsList()
        self.findings.setMaximumHeight(130)
        lay.addWidget(self.findings)
        self.stack.addWidget(body)
        root.addWidget(self.stack, 1)
        self.refresh_sources()

    # ------------------------------------------------------------- sources
    def refresh_sources(self) -> None:
        """Only "Files" works without a scan."""
        ds = self._get_dataset()
        has_scan = ds is not None and getattr(ds, "S", None) is not None
        for i in range(2):
            self.cb_source.model().item(i).setEnabled(has_scan)
        if not has_scan:
            self.cb_source.setCurrentIndex(2)
        elif self._files is None:
            self.cb_source.setCurrentIndex(0)
        self._source_changed()

    def _source_changed(self) -> None:
        files = self.cb_source.currentData() == "files"
        self.sp_low.setEnabled(files)
        self.sp_high.setEnabled(files)

    def open_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Open antenna files", start_path("open", ""), "Touchstone (*.s1p *.s2p *.s*p)")
        if not paths:
            return
        remember_dir("open", paths[0])

        def done(loaded: tuple) -> None:
            self.set_files(*loaded)
            self.compare()

        self._run_async(lambda: load_antenna_files(paths), done, label="Reading antenna files...", guard_dataset=False)

    def set_files(self, labels, kinds, freqs, s11, notes=()) -> None:
        self._files = (list(labels), list(kinds), np.asarray(freqs), np.atleast_2d(s11), list(notes))
        self.cb_source.setCurrentIndex(2)

    # ------------------------------------------------------------- compute
    def compare(self) -> None:
        source = self.cb_source.currentData()
        if source == "files":
            if self._files is None:
                self._problem("Open antenna files first.")
                return
            labels, _, freqs, s11, notes = self._files
            band = (self.sp_low.value() * 1e9, self.sp_high.value() * 1e9)

            def work():
                result = compare_reflections(labels, freqs, s11, band)
                result.notes.extend(notes)
                return result
        else:
            ds = self._get_dataset()
            if ds is None:
                self._problem("Load a scan first, or choose Files.")
                return

            def work():
                return compare_antennas(ds, source)

        def safe():
            try:
                return work()
            except ValueError as exc:
                return str(exc)

        def done(result) -> None:
            if isinstance(result, str):
                self._problem(result)
            else:
                self._show(result, source)

        self._run_async(safe, done, label="Comparing antennas...", guard_dataset=source != "files")

    def _problem(self, text: str) -> None:
        self.result_data = None
        self.btn_csv.setEnabled(False)
        self.table.setRowCount(0)
        self.findings.set_items([("warn", text)])
        self.stack.setCurrentIndex(1)

    # ------------------------------------------------------------- show
    def _antenna_curves(self, r: AntennaFidelity, source: str) -> list[tuple[str, str, float, int, Any]]:
        """(name, kind, likeness, curve index, S11 or None) per table row."""
        if r.kind == "reflection":
            kinds = self._files[1] if source == "files" else ["antenna"] * len(r.labels)
            kind_of = dict(zip(self._files[0], kinds)) if source == "files" else {}
            return [(name, kind_of.get(name, "antenna"), float(r.to_typical[i]), i, r.spectra[i])
                    for i, name in enumerate(r.labels)]
        reflections = {}
        try:
            own = compare_antennas(self._get_dataset(), "reflection")
            reflections = {int(p[0]): own.spectra[i] for i, p in enumerate(own.pairs)}
        except ValueError:
            pass
        rows = []
        for a in sorted(set(r.pairs.ravel().tolist())):
            mine = np.flatnonzero((r.pairs == a).any(axis=1))
            worst = int(mine[np.argmin(np.nan_to_num(r.to_typical[mine], nan=2.0))])
            rows.append((f"Antenna {a + 1}", "antenna", float(r.antenna_score[a]), worst, reflections.get(a)))
        return rows

    @staticmethod
    def _repeat_limit(r: AntennaFidelity) -> tuple[float, bool]:
        """F between a file and its repeat: no smaller difference can be proven."""
        found = [r.matrix[i, r.labels.index(name[:-len(" repeat")])]
                 for i, name in enumerate(r.labels) if name.endswith(" repeat") and name[:-len(" repeat")] in r.labels]
        return (float(min(found)), True) if found else (SAME, False)

    def _show(self, r: AntennaFidelity, source: str) -> None:
        self.result_data = r
        limit, repeated = self._repeat_limit(r)
        small = min(SMALL, limit)
        f = r.freqs
        self._rows, self._row_curve, scores = [], [], []
        for name, kind, like, curve, s11 in self._antenna_curves(r, source):
            main = analysis = None
            if s11 is not None:
                try:
                    analysis = analyze_reflection(f, s11)
                    main = analysis.main
                except ValueError:
                    pass
            if not np.isfinite(like):
                verdict = "cannot be told"
            elif like >= limit:
                verdict = "same"
            elif like >= small:
                verdict = "small difference"
            else:
                verdict = "check this antenna, its cable and connector"
            if np.isfinite(like):
                scores.append((like, name, verdict))
            self._rows.append([
                name, kind, f"{like:.3f}" if np.isfinite(like) else "–",
                f"{main.f0 / 1e9:.2f} GHz" if main else "none",
                f"{main.depth_db:.1f} dB" if main else "none",
                f"{100 * analysis.matched_fraction:.0f}% of band" if analysis else "none",
                verdict,
            ])
            self._row_curve.append(curve)
        self.table.blockSignals(True)
        self.table.setRowCount(len(self._rows))
        for i, row in enumerate(self._rows):
            for j, text in enumerate(row):
                self.table.setItem(i, j, QTableWidgetItem(text))
        self.table.blockSignals(False)
        self._draw_matrix(r)
        items: list[tuple[str, str]] = []
        rest = list(r.notes)
        families = [n for n in rest if "families" in n]
        items += [("note", n) for n in families]
        if scores:
            like, name, verdict = min(scores)
            items.append(("good", "All antennas that could be judged are alike.") if verdict == "same"
                         else ("warn", f"{name} differs most (likeness {like:.3f}): {verdict}."))
        items += [("note", n) for n in rest if n not in families]
        if not repeated:
            items = items[:3] + [("note", "Measure one antenna twice (loosen and tighten the cable) "
                                          "to learn how small a difference you can trust.")]
        self.findings.set_items(items[:4])
        self.btn_csv.setEnabled(True)
        self.stack.setCurrentIndex(1)
        typical = int(np.argmax(r.matrix.sum(1)))
        self._plot_pair(typical, self._row_curve[0] if self._row_curve else typical)

    def _draw_matrix(self, r: AntennaFidelity) -> None:
        n = len(r.labels)
        self.plot_matrix.clear()
        image = pg.ImageItem(np.nan_to_num(r.matrix), axisOrder="row-major")
        image.setColorMap(pg.colormap.get("viridis"))
        image.setLevels((0.80, 1.00))
        image.setRect(QRectF(0, 0, n, n))
        self.plot_matrix.addItem(image)
        step = max(1, n // 16)
        ticks = [[(i + 0.5, r.labels[i].replace("Antenna ", "")) for i in range(0, n, step)]]
        for side in ("bottom", "left"):
            self.plot_matrix.getAxis(side).setTicks(ticks)
        if n <= NUMBERS_UP_TO:
            for i in range(n):
                for j in range(n):
                    text = pg.TextItem(f"{r.matrix[i, j]:.2f}", color="k" if r.matrix[i, j] > 0.9 else "w", anchor=(0.5, 0.5))
                    text.setPos(j + 0.5, i + 0.5)
                    self.plot_matrix.addItem(text)
        self.plot_matrix.autoRange()

    def _matrix_clicked(self, event) -> None:
        r = self.result_data
        if r is None:
            return
        p = self.plot_matrix.plotItem.vb.mapSceneToView(event.scenePos())
        col, row = int(np.floor(p.x())), int(np.floor(p.y()))
        if 0 <= row < len(r.labels) and 0 <= col < len(r.labels):
            self._plot_pair(row, col)

    def _row_selected(self) -> None:
        row = self.table.currentRow()
        if self.result_data is not None and 0 <= row < len(self._row_curve):
            self._plot_pair(int(np.argmax(self.result_data.matrix.sum(1))), self._row_curve[row])

    def _plot_pair(self, first: int, second: int) -> None:
        r = self.result_data
        self._pair = (first, second)
        f, a, b = r.freqs, r.spectra[first], r.spectra[second]
        w = build_spectral_window(f.size, window="hann")
        tau = spectral_fidelity(a, b, f, w)[2][0]
        aligned = b * np.exp(2j * np.pi * f * tau)
        if np.real(np.vdot(a * w, aligned * w)) < 0:
            aligned = -aligned
        n = 8 * f.size
        coarse = np.abs(np.fft.ifft(a * w, n))
        t0 = np.argmax(coarse) / (n * (f[1] - f[0]))
        t = t0 + np.linspace(-1.5e-9, 1.5e-9, 600)
        wave = np.exp(2j * np.pi * np.outer(t, f))
        pens = (pg.mkPen(role("accent"), width=2), pg.mkPen(role("warning"), width=2))
        for plot in (self.plot_pulse, self.plot_db, self.plot_diff):
            plot.clear()
        for spectrum, name, pen in ((a, r.labels[first], pens[0]), (aligned, r.labels[second], pens[1])):
            s = np.real(wave @ (spectrum * w))
            self.plot_pulse.plot(t * 1e9, s / max(np.abs(s).max(), 1e-300), pen=pen, name=name)
        for spectrum, name, pen in ((a, r.labels[first], pens[0]), (b, r.labels[second], pens[1])):
            self.plot_db.plot(f / 1e9, to_db(spectrum), pen=pen, name=name)
        self.plot_diff.plot(f / 1e9, to_db(b) - to_db(a), pen=pens[1], name=f"{r.labels[second]} minus {r.labels[first]}")

    # ------------------------------------------------------------- save
    def save_csv(self, path: str | None = None) -> str | None:
        r = self.result_data
        if r is None:
            return None
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "Save antenna comparison", start_path("save", "antennas.csv"), "CSV (*.csv)")
            remember_dir("save", path)
        if not path:
            return None
        with open(path, "w", newline="", encoding="utf-8-sig") as handle:
            out = csv.writer(handle)
            out.writerow(["F", *r.labels])
            out.writerows([name, *(f"{v:.4f}" for v in row)] for name, row in zip(r.labels, r.matrix))
            out.writerow([])
            out.writerow(COLUMNS)
            out.writerows(self._rows)
        return path
