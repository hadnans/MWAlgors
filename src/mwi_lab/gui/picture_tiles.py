"""A picture and nothing else: axis range = picture range, square pixels, the grade ring."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget

from mwi_lab.gui.theme import color

MARKS = {"supported": ("✓ Supported", "success"), "weak": ("? Weak", "warning"), "not supported": ("✗ Not supported", "error")}


def picture_db(result: Any, floor: float, slice_z: Optional[int] = None) -> np.ndarray:
    """The picture in dB with the common floor; of a volume, the slice through its peak."""
    arr = np.asarray(result.normalized_image, dtype=np.float64)
    if arr.ndim == 3:
        k = int(np.nanargmax(np.nanmax(arr, axis=(0, 1)))) if slice_z is None else slice_z
        arr = arr[:, :, min(k, arr.shape[2] - 1)]
    return np.clip(10.0 * np.log10(np.maximum(arr, 10.0 ** (floor / 10.0))), floor, 0.0)


def place_text(result: Any) -> str:
    found = (result.metadata or {}).get("evidence") or (result.target_localization or {}).get("primary_location")
    if not found:
        return "no spot"
    x, y = found.get("x_m", found.get("x")), found.get("y_m", found.get("y"))
    return f"x {float(x) * 1e3:.0f}, y {float(y) * 1e3:.0f} mm"


class PictureTile(QWidget):
    """Holds the plot at the picture's own aspect, as large as the room allows, so the axes are the picture's."""

    def __init__(self, arr: np.ndarray, grid_x: np.ndarray, grid_y: np.ndarray, levels: tuple[float, float],
                 evidence: Optional[dict] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        x = np.asarray(grid_x, dtype=np.float64) * 1e3
        y = np.asarray(grid_y, dtype=np.float64) * 1e3
        self.x_range, self.y_range = (float(x[0]), float(x[-1])), (float(y[0]), float(y[-1]))
        self.plot = pg.PlotWidget(self)
        item = self.plot.getPlotItem()
        item.layout.setContentsMargins(0, 0, 0, 0)
        item.hideAxis("left")
        item.hideAxis("bottom")
        item.hideButtons()
        item.setMenuEnabled(False)
        self.plot.setMouseEnabled(False, False)
        self.image = pg.ImageItem(np.asarray(arr).T, levels=levels)
        self.image.setColorMap(pg.colormap.get("inferno"))
        self.image.setRect(pg.QtCore.QRectF(x[0], y[0], x[-1] - x[0], y[-1] - y[0]))
        item.addItem(self.image)
        grade = (evidence or {}).get("grade")
        if grade in ("supported", "weak"):
            turn = np.linspace(0, 2 * np.pi, 90)
            r = 1e3 * evidence.get("radius_m", 0.01)
            style = Qt.PenStyle.SolidLine if grade == "supported" else Qt.PenStyle.DashLine
            item.plot(1e3 * evidence["x_m"] + r * np.cos(turn), 1e3 * evidence["y_m"] + r * np.sin(turn),
                      pen=pg.mkPen(color(MARKS[grade][1]), width=2, style=style))
        item.vb.setRange(xRange=self.x_range, yRange=self.y_range, padding=0)
        self.setMinimumSize(180, 180)
        self.setToolTip(f"x {x[0]:.0f} to {x[-1]:.0f} mm, y {y[0]:.0f} to {y[-1]:.0f} mm")

    def resizeEvent(self, ev: Any) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(ev)
        ratio = abs((self.y_range[1] - self.y_range[0]) / (self.x_range[1] - self.x_range[0] or 1.0)) or 1.0
        w = int(min(self.width(), self.height() / ratio))
        h = int(round(w * ratio))
        self.plot.setGeometry((self.width() - w) // 2, 0, w, h)
        self.plot.getPlotItem().vb.setRange(xRange=self.x_range, yRange=self.y_range, padding=0)
