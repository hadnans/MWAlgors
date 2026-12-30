"""'Analysis' tab of the S-parameter page: resonances, matched bands, impedance and link quality in plain words."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.gui.paths import remember_dir, start_path
from mwi_lab.gui.plotting import MarkerPlotWidget
from mwi_lab.gui.theme.active import color as role
from mwi_lab.gui.theme.active import readable
from mwi_lab.gui.widgets import FindingsList, TileRow, make_card, make_secondary_button
from mwi_lab.physics.sparam_analysis import (
    ReflectionAnalysis,
    Resonance,
    TransmissionAnalysis,
    analyze_reflection,
    analyze_transmission,
    input_impedance,
    resonance_shift,
    to_db,
    vswr,
)

LEVELS = (("-10 dB (usual)", -10.0), ("-6 dB (phones, small antennas)", -6.0), ("-15 dB (strict)", -15.0), ("-20 dB (very strict)", -20.0))
COLUMNS = ("Curve", "Resonance", "Depth", "Matched band", "Bandwidth", "Impedance", "Q", "Shift")


def _q_text(r: Resonance) -> tuple[str, str]:
    if r.q_fit is not None:
        return f"{r.q_fit.q_loaded:.0f}", f"loaded; {r.q_fit.q_unloaded:.0f} on its own"
    if r.q_match is not None:
        return f"{r.q_match:.1f}", "from the matched bandwidth"
    if r.band is not None and r.fractional_bandwidth > 0.3:
        return "—", "too broad for a Q"
    return "—", "no single clean resonance"


def _z_text(z: complex) -> str:
    return f"{z.real:.0f} {'+' if z.imag >= 0 else '−'} j{abs(z.imag):.0f} Ω"


class SParamAnalysisView(QWidget):
    """Shows `analyze_reflection` / `analyze_transmission` for the curves selected on the page."""

    mark_requested = Signal()
    compare_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._f = np.zeros(0)
        self._entries: list[Any] = []
        self._velocity = 299792458.0
        self._changed_by_processing = ""
        self._cache: dict[tuple[int, str], Any] = {}
        self.rows: list[tuple[int, Resonance]] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(8)

        bar = QHBoxLayout()
        self.cb_curve = QComboBox()
        self.cb_curve.setMinimumWidth(120)
        self.cb_curve.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cb_curve.setToolTip("Curve shown in detail. The table lists every curve selected on the left.")
        self.cb_curve.currentIndexChanged.connect(self._show)
        self.cb_level = QComboBox()
        for text, value in LEVELS:
            self.cb_level.addItem(text, userData=value)
        self.cb_level.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cb_level.setMinimumContentsLength(14)
        self.cb_level.setToolTip("An antenna counts as matched where S11 is below this level. At -10 dB, 90% of the power is accepted.")
        self.cb_level.currentIndexChanged.connect(self._recompute)
        self.chk_ripple = QCheckBox("Remove cable ripple")
        self.chk_ripple.setChecked(True)
        self.chk_ripple.setToolTip(
            "Dips at equal steps come from a second reflection in the cable or fixture. They are gated out before the resonances are read."
        )
        self.chk_ripple.toggled.connect(self._recompute)
        self.btn_mark = make_secondary_button("Mark on curves", "Put a marker on the main resonance of each selected curve.", self.mark_requested.emit)
        self.btn_export = make_secondary_button("Export table...", "Save the resonance table to CSV.", self.export_csv)
        bar.addWidget(self.cb_curve, 1)
        bar.addWidget(QLabel("Matched below"))
        bar.addWidget(self.cb_level)
        root.addLayout(bar)
        bar2 = QHBoxLayout()
        bar2.addWidget(self.chk_ripple)
        bar2.addStretch(1)
        bar2.addWidget(self.btn_mark)
        self.btn_compare = make_secondary_button(
            "Compare antennas…", "See how alike the antennas are.", self.compare_requested.emit)
        bar2.addWidget(self.btn_compare)
        bar2.addWidget(self.btn_export)
        root.addLayout(bar2)

        self.tiles = TileRow(["Resonance", "Depth", "Bandwidth", "Impedance", "Q", "Sweep matched", "S21 signal", "S21 delay"])
        root.addWidget(self.tiles)

        split = QSplitter(Qt.Orientation.Vertical)
        plots = QSplitter(Qt.Orientation.Horizontal)
        self.plot_rl = MarkerPlotWidget(x_label="Frequency", x_unit="GHz", y_label="|S11|", y_unit="dB")
        self.plot_z = MarkerPlotWidget(x_label="Frequency", x_unit="GHz", y_label="Impedance", y_unit="")
        self.cb_lower = QComboBox()
        self.cb_lower.addItems(["Input impedance", "VSWR", "Power accepted"])
        self.cb_lower.currentIndexChanged.connect(self._show)
        z_box = QWidget()
        zl = QVBoxLayout(z_box)
        zl.setContentsMargins(0, 0, 0, 0)
        zl.setSpacing(4)
        zl.addWidget(self.cb_lower, 0, Qt.AlignmentFlag.AlignLeft)
        zl.addWidget(self.plot_z, 1)
        for p in (self.plot_rl, self.plot_z):
            p.setMinimumSize(200, 170)
        self.plot_z.setXLink(self.plot_rl)
        plots.addWidget(self.plot_rl)
        plots.addWidget(z_box)
        plots.setSizes([560, 440])
        split.addWidget(plots)

        lower = QSplitter(Qt.Orientation.Horizontal)
        c_find, l_find = make_card("What this means")
        self.findings = FindingsList()
        l_find.addWidget(self.findings, 1)
        c_tab, l_tab = make_card("Resonances of all selected curves")
        self.tbl = QTableWidget(0, len(COLUMNS))
        self.tbl.setHorizontalHeaderLabels(COLUMNS)
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        head = self.tbl.horizontalHeader()
        head.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        head.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        self.tbl.setColumnWidth(0, 170)
        self.tbl.horizontalHeaderItem(7).setToolTip(
            "The same resonance compared with the first curve. The permittivity in the tooltip assumes the field is fully inside the material."
        )
        self.tbl.itemSelectionChanged.connect(self._on_row)
        l_tab.addWidget(self.tbl, 1)
        lower.addWidget(c_find)
        lower.addWidget(c_tab)
        lower.setSizes([420, 580])
        split.addWidget(lower)
        split.setSizes([330, 260])
        root.addWidget(split, 1)

    # ---------------------------------------------------------------- data
    def set_curves(self, freqs: np.ndarray, entries: list[Any], velocity: float, processed_note: str = "") -> None:
        """Curves to analyse (objects with ``label``, ``s11``, ``s21``)."""
        self._f, self._entries, self._velocity = freqs, entries, velocity
        self._changed_by_processing = processed_note
        self._cache.clear()
        keep = self.cb_curve.currentText()
        self.cb_curve.blockSignals(True)
        self.cb_curve.clear()
        self.cb_curve.addItems([e.label for e in entries])
        self.cb_curve.setCurrentIndex(max(0, self.cb_curve.findText(keep)))
        self.cb_curve.blockSignals(False)
        self._recompute()

    def reflection(self, i: int) -> ReflectionAnalysis | None:
        return self._analysis(i, "s11", lambda s: analyze_reflection(
            self._f, s, level_db=self.cb_level.currentData(), remove_ripple=self.chk_ripple.isChecked()))

    def transmission(self, i: int) -> TransmissionAnalysis | None:
        return self._analysis(i, "s21", lambda s: analyze_transmission(self._f, s, self._velocity))

    def _analysis(self, i: int, port: str, run: Callable[[np.ndarray], Any]) -> Any:
        key = (i, port)
        if key not in self._cache:
            s = getattr(self._entries[i], port)
            usable = s is not None and np.count_nonzero(np.isfinite(s) & (np.abs(s) > 0)) >= 8 and self._f.size >= 8
            self._cache[key] = run(s) if usable else None
        return self._cache[key]

    def main_resonances(self) -> list[tuple[str, float]]:
        """(curve label, Hz) of each selected curve's main resonance."""
        found = [(e.label, self.reflection(i)) for i, e in enumerate(self._entries)]
        return [(label, a.main.f0) for label, a in found if a is not None and a.main is not None]

    # ---------------------------------------------------------------- show
    def _recompute(self, *_args: Any) -> None:
        self._cache.clear()
        self._fill_table()
        self._show()

    def _fill_table(self) -> None:
        self.rows = []
        base: float | None = None
        shifts: dict[int, tuple[str, str]] = {}
        for i in range(len(self._entries)):
            a = self.reflection(i)
            if a is None or a.main is None:
                continue
            if base is None:
                base = a.main.f0
                shifts[id(a.main)] = ("reference", "The other curves are compared with this one.")
            else:
                same = min(a.resonances, key=lambda r: abs(r.f0 - base))  # the deepest dip may be another resonance
                d = resonance_shift(base, same.f0)
                shifts[id(same)] = (f"{d['shift_hz'] / 1e6:+.0f} MHz ({100 * d['relative']:+.1f}%)",
                             f"Effective permittivity ×{d['eps_eff_ratio']:.2f}, if the field is fully inside the material.")
            self.rows += [(i, r) for r in a.resonances]
        self.tbl.blockSignals(True)
        self.tbl.setRowCount(len(self.rows))
        for row, (i, r) in enumerate(self.rows):
            a = self.reflection(i)
            main = a is not None and r is a.main
            band = f"{r.band[0] / 1e9:.2f} – {r.band[1] / 1e9:.2f} GHz" if r.band else "not matched"
            q, q_tip = _q_text(r)
            shift, shift_tip = shifts.get(id(r)) or (r.harmonic, "Near a multiple of the lowest resonance." if r.harmonic else "")
            cells = [
                (self._entries[i].label, self._entries[i].label),
                (f"{r.f0 / 1e9:.3f} GHz", "Main (deepest) resonance" if main else "Further resonance"),
                (f"{r.depth_db:.1f} dB", f"VSWR {r.vswr:.2f}"),
                (band, "The band reaches the edge of the sweep, so it is wider than shown." if r.band_cut else ""),
                (f"{'≥ ' if r.band_cut else ''}{r.bandwidth / 1e6:.0f} MHz" if r.band else "—", ""),
                (_z_text(r.z), "At the resonance"),
                (q, q_tip),
                (shift, shift_tip),
            ]
            for col, (text, tip) in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setToolTip(tip)
                if main and col == 1:
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                self.tbl.setItem(row, col, item)
        self.tbl.blockSignals(False)

    def _on_row(self) -> None:
        row = self.tbl.currentRow()
        if 0 <= row < len(self.rows):
            self.cb_curve.setCurrentIndex(self.rows[row][0])

    def _show(self, *_args: Any) -> None:
        for p in (self.plot_rl, self.plot_z):
            p.clear_curves()
        for item in getattr(self, "_decor", []):
            self.plot_rl.removeItem(item)
        self._decor: list[Any] = []
        i = self.cb_curve.currentIndex()
        if not 0 <= i < len(self._entries):
            self.tiles.clear()
            self.findings.set_items([("note", "Select a curve on the left.")])
            return
        refl, trans = self.reflection(i), self.transmission(i)
        items = [("warn", self._changed_by_processing)] if self._changed_by_processing else []
        if refl is None:
            items.append(("note", "No reflection (S11) was measured for this curve."))
        else:
            items += refl.findings
            self._draw_reflection(refl)
        if trans is not None:
            items += trans.findings
        self.findings.set_items(items)
        self._fill_tiles(refl, trans)

    def _fill_tiles(self, a: ReflectionAnalysis | None, t: TransmissionAnalysis | None) -> None:
        r = a.main if a is not None else None
        q, q_tip = _q_text(r) if r else ("—", "")
        self.tiles.set_values([
            (f"{r.f0 / 1e9:.3f} GHz", f"{len(a.resonances)} found" if a and len(a.resonances) > 1 else "deepest S11 dip") if r else ("—", "none found"),
            (f"{r.depth_db:.1f} dB", f"VSWR {r.vswr:.2f}") if r else ("—", ""),
            ((f"{'≥ ' if r.band_cut else ''}{r.bandwidth / 1e6:.0f} MHz", f"{100 * r.fractional_bandwidth:.0f}% of centre") if r.band else ("—", f"never below {a.level_db:g} dB")) if r else ("—", ""),
            (_z_text(r.z), "at the resonance") if r else ("—", ""),
            (q, q_tip),
            (f"{100 * a.matched_fraction:.0f}%", f"below {a.level_db:g} dB") if a else ("—", ""),
            ((f"{t.snr_db:.0f} dB", "above the noise") if t.snr_db is not None else (f"{t.peak_db:.1f} dB", "peak; noise unknown")) if t else ("—", "not measured"),
            (f"{t.delay_s * 1e9:.2f} ns", f"{t.path_m * 100:.1f} cm path") if t and (t.snr_db is None or t.snr_db >= 6) else ("—", ""),
        ])

    def _draw_reflection(self, a: ReflectionAnalysis) -> None:
        f = a.f / 1e9
        p = self.plot_rl
        if a.clean is not a.s11:
            p.plot_curve(f, to_db(a.s11), "as measured", color=role("text_disabled"), width=1.0)
        p.plot_curve(f, to_db(a.clean), "ripple removed" if a.clean is not a.s11 else "S11", color="#38BDF8", width=2.2)
        p.plot_curve(f, np.full(f.size, a.level_db), f"{a.level_db:g} dB", color="#F59E0B", width=1.0, style=Qt.PenStyle.DashLine)
        shade = pg.mkColor(role("success"))
        shade.setAlpha(38)
        for lo, hi in a.bands:
            band = pg.LinearRegionItem([lo / 1e9, hi / 1e9], movable=False, brush=pg.mkBrush(shade), pen=pg.mkPen(None))
            band.setZValue(-10)
            self._add_decor(band)
        ink = pg.mkColor(readable("#EF4444"))
        dots = pg.ScatterPlotItem([r.f0 / 1e9 for r in a.resonances], [r.depth_db for r in a.resonances],
                                  size=10, brush=pg.mkBrush(ink), pen=pg.mkPen(role("plot_bg"), width=2))
        dots.setZValue(40)
        self._add_decor(dots)
        for r in sorted(a.resonances, key=lambda x: x.depth_db)[:6]:
            text = pg.TextItem(f"{r.f0 / 1e9:.2f}", color=ink, anchor=(0.5, -0.25))
            text.setPos(r.f0 / 1e9, r.depth_db)
            text.setZValue(41)
            self._add_decor(text)
        lowest = min(float(np.min(to_db(a.clean))), a.level_db)
        p.setYRange(lowest - 5.0, 2.0)
        p.setXRange(float(f[0]), float(f[-1]), padding=0.02)

        z = self.plot_z
        kind = self.cb_lower.currentText()
        if kind == "Input impedance":
            imp = input_impedance(a.clean, a.z0)
            z.setLabel("left", "Ω")
            z.y_unit = "Ω"
            z.plot_curve(f, np.clip(imp.real, -500, 1000), "resistance R", color="#38BDF8")
            z.plot_curve(f, np.clip(imp.imag, -500, 500), "reactance X", color="#E69F00")
            z.plot_curve(f, np.full(f.size, a.z0), f"{a.z0:g} Ω", color=role("text_muted"), width=1.0, style=Qt.PenStyle.DashLine)
            top = float(np.clip(np.percentile(np.abs(imp), 90), 2 * a.z0, 500))
            z.setYRange(-0.6 * top, top)
        elif kind == "VSWR":
            z.setLabel("left", "VSWR")
            z.y_unit = ""
            z.plot_curve(f, np.minimum(vswr(a.clean), 20.0), "VSWR", color="#38BDF8")
            z.plot_curve(f, np.full(f.size, 2.0), "2:1", color="#F59E0B", width=1.0, style=Qt.PenStyle.DashLine)
            z.setYRange(1.0, 6.0)
        else:
            z.setLabel("left", "%")
            z.y_unit = "%"
            z.plot_curve(f, 100.0 * np.clip(1.0 - np.abs(a.clean) ** 2, 0.0, 1.0), "power accepted", color="#22C55E")
            z.setYRange(0.0, 102.0)

    def _add_decor(self, item: Any) -> None:
        self.plot_rl.addItem(item, ignoreBounds=True)
        self._decor.append(item)

    # ---------------------------------------------------------------- export
    def table(self) -> pd.DataFrame:
        """One row per resonance, in SI units."""
        out = []
        for i, r in self.rows:
            a = self.reflection(i)
            out.append({
                "curve": self._entries[i].label, "resonance_hz": r.f0, "is_main": a is not None and r is a.main,
                "depth_db": r.depth_db, "vswr": r.vswr, "resistance_ohm": r.z.real, "reactance_ohm": r.z.imag,
                "level_db": self.cb_level.currentData(), "band_low_hz": r.band[0] if r.band else np.nan,
                "band_high_hz": r.band[1] if r.band else np.nan, "bandwidth_hz": r.bandwidth, "band_reaches_sweep_edge": r.band_cut,
                "q_loaded": r.q_fit.q_loaded if r.q_fit else np.nan, "q_unloaded": r.q_fit.q_unloaded if r.q_fit else np.nan,
                "q_from_bandwidth": r.q_match if r.q_match is not None else np.nan,
                "cable_ripple_spacing_hz": a.ripple.spacing_hz if a is not None and a.ripple else np.nan,
            })
        return pd.DataFrame(out)

    def export_csv(self, path: str | None = None) -> str | None:
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "Export Resonance Table", start_path("save", "resonances.csv"), "CSV (*.csv)")
            remember_dir("save", path)
        if not path:
            return None
        self.table().to_csv(path, index=False)
        return path
