"""The tabs beside a picture: its spots, the paths at one spot, and the focus slider (ENHANCEMENT_PLAN 9.4)."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QLabel,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.gui.picture_tiles import MARKS
from mwi_lab.gui.theme import color
from mwi_lab.gui.widgets import make_secondary_button
from mwi_lab.metrics.spots import Spot, find_spots, focus_sweep, in_step, path_trace, paths_at

SHOW_PATHS_FROM = 7  # with 3 paths chance looks the same


def _plot(x_label: str, y_label: str) -> pg.PlotWidget:
    plot = pg.PlotWidget()
    plot.setLabel("bottom", x_label)
    plot.setLabel("left", y_label)
    plot.setMinimumHeight(140)
    return plot


class SpotsView(QWidget):
    """Place, level, width and grade of each spot. A click opens its paths."""

    def __init__(self, on_pick: Callable[[float, float], None], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.spots: list[Spot] = []
        lay = QVBoxLayout(self)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Place (mm)", "Below strongest", "Width", "Grade"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.cellClicked.connect(lambda row, _c: on_pick(self.spots[row].x_m, self.spots[row].y_m))
        lay.addWidget(self.table)

    def show_result(self, result: Any) -> None:
        self.spots = [] if result is None or result.normalized_image is None else find_spots(result)
        grade = ((getattr(result, "metadata", None) or {}).get("evidence") or {}).get("grade")
        self.table.setRowCount(len(self.spots))
        for row, s in enumerate(self.spots):
            mark = MARKS[grade][0] if grade and row == 0 else "not tested"
            values = [f"{s.x_m * 1e3:.0f}, {s.y_m * 1e3:.0f}", f"{s.db_below:.1f} dB", f"{s.width_m * 1e3:.0f} mm", mark]
            for col, value in enumerate(values):
                self.table.setItem(row, col, QTableWidgetItem(value))


class PathsView(QWidget):
    """One bar per antenna pair: up = in step with the spot, down = against it."""

    def __init__(self, picture: Any, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._picture = picture
        self._shown: tuple | None = None
        lay = QVBoxLayout(self)
        self.lbl = QLabel("Click the picture or a spot to see which antenna pairs make it.")
        self.lbl.setWordWrap(True)
        lay.addWidget(self.lbl)
        self.bars = _plot("antenna pair", "in step (up) / against")
        self.bars.scene().sigMouseMoved.connect(lambda pos: self._on_hover(self._bar_at(pos)))
        self.bars.scene().sigMouseClicked.connect(lambda ev: self.show_trace(self._bar_at(ev.scenePos())))
        lay.addWidget(self.bars, 1)
        self.trace = _plot("time (ns)", "signal")
        lay.addWidget(self.trace, 1)

    def show_spot(self, ds: Any, x_m: float, y_m: float) -> None:
        self.bars.clear()
        self.trace.clear()
        self._shown = None
        try:
            paths, share = paths_at(ds, x_m, y_m)
        except ValueError as exc:
            self.lbl.setText(str(exc))
            return
        n = len(paths.pairs)
        if n < SHOW_PATHS_FROM:
            self.lbl.setText(f"Only {n} antenna pairs: with so few, chance looks the same. Shown from {SHOW_PATHS_FROM} pairs.")
            return
        self._shown = (ds, paths, share, x_m, y_m)
        good = in_step(share)
        x = np.arange(n)
        for mask, role in ((good, "success"), (~good, "warning")):
            if mask.any():
                self.bars.addItem(pg.BarGraphItem(x=x[mask], height=share[mask], width=0.8, brush=pg.mkBrush(color(role))))
        step = max(1, n // 8)
        self.bars.getAxis("bottom").setTicks([[(i, f"{a + 1}→{b + 1}") for i, (a, b) in enumerate(paths.pairs)][::step]])
        self.lbl.setText(f"At {x_m * 1e3:.0f}, {y_m * 1e3:.0f} mm: {int(good.sum())} of {n} pairs are in step. "
                         "Point at a bar to see its path, click it for its signal.")

    def _bar_at(self, scene_pos: Any) -> int:
        vb = self.bars.getPlotItem().vb
        if self._shown is None or not vb.sceneBoundingRect().contains(scene_pos):
            return -1
        i = int(round(vb.mapSceneToView(scene_pos).x()))
        return i if 0 <= i < len(self._shown[1].pairs) else -1

    def _on_hover(self, i: int) -> None:
        if i < 0 or self._shown is None:
            self._picture.draw_path(None)
            return
        _, paths, _, x, y = self._shown
        self._picture.draw_path([paths.tx[i][:2], (x, y), paths.rx[i][:2]])

    def show_trace(self, i: int) -> None:
        if i < 0 or self._shown is None:
            return
        ds, paths, _, x, y = self._shown
        t, envelope, expected = path_trace(ds, paths, i, x, y)
        self.trace.clear()
        self.trace.plot(t, envelope, pen=pg.mkPen(color("accent"), width=2))
        self.trace.addItem(pg.InfiniteLine(expected, angle=90, pen=pg.mkPen(color("warning"), width=2),
                                           label="expected", labelOpts={"position": 0.9}))
        a, b = paths.pairs[i]
        self.trace.setTitle(f"{a + 1}→{b + 1}: expected arrival {expected:.2f} ns")


class FocusView(QWidget):
    """Permittivity from half to double: the picture follows the slider, the curve shows where it is sharpest."""

    def __init__(self, on_use: Callable[[float], None], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._focus = None
        lay = QVBoxLayout(self)
        self.lbl = QLabel("Open this tab with a scan loaded to try other permittivities.")
        self.lbl.setWordWrap(True)
        lay.addWidget(self.lbl)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setAccessibleName("Permittivity of the medium")
        self.slider.valueChanged.connect(self._show)
        lay.addWidget(self.slider)
        self.picture = pg.PlotWidget()
        self.picture.setAspectLocked(True)
        self.image = pg.ImageItem()
        self.image.setColorMap(pg.colormap.get("inferno"))
        self.picture.addItem(self.image)
        self.picture.setMinimumHeight(180)
        lay.addWidget(self.picture, 2)
        self.curve = _plot("permittivity εr", "strongest spot")
        self.marker = pg.InfiniteLine(angle=90)
        lay.addWidget(self.curve, 1)
        self.btn_use = make_secondary_button("Use this value", "Set the medium to this permittivity (can be undone).",
                                             lambda: self._focus is not None and on_use(self.value()))
        self.btn_use.setEnabled(False)
        lay.addWidget(self.btn_use)

    def value(self) -> float:
        return float(self._focus.eps[self.slider.value()]) if self._focus is not None else 0.0

    def set_scan(self, ds: Any, domain: Any) -> None:
        self._focus = None
        self.curve.clear()
        self.image.clear()
        try:
            focus = focus_sweep(ds, domain) if ds is not None else None
        except ValueError as exc:
            self.lbl.setText(str(exc))
            focus = None
        self.btn_use.setEnabled(focus is not None)
        self.slider.setEnabled(focus is not None)
        if focus is None:
            return
        self._focus = focus
        self.curve.plot(focus.eps, focus.strength, pen=pg.mkPen(color("accent"), width=2))
        self.curve.addItem(self.marker)
        self.slider.blockSignals(True)
        self.slider.setRange(0, len(focus.eps) - 1)
        self.slider.setValue(int(np.argmin(np.abs(focus.eps - ds.permittivity_bg))))
        self.slider.blockSignals(False)
        self._show()

    def _show(self, *_: Any) -> None:
        f = self._focus
        if f is None:
            return
        i = self.slider.value()
        self.image.setImage(f.pictures[i].T, levels=(0.0, 1.0))
        x, y = f.grid_x * 1e3, f.grid_y * 1e3
        self.image.setRect(pg.QtCore.QRectF(x[0], y[0], x[-1] - x[0], y[-1] - y[0]))
        self.marker.setValue(float(f.eps[i]))
        best = float(f.eps[int(np.argmax(f.strength))])
        self.lbl.setText(f"εr = {f.eps[i]:.2f}. The spot is strongest at εr = {best:.2f}.")
