"""The last pictures beside the main one: click shows one, holding flips to it and back, a pin collects up to five."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import QHBoxLayout, QScrollArea, QToolButton, QVBoxLayout, QWidget

from mwi_lab.gui.picture_tiles import MARKS, picture_db

SHOWN = 8
PINS = 5


def _icon(result: Any) -> QIcon:
    level = ((picture_db(result, -35.0) + 35.0) / 35.0)[::-1]
    rgb = np.ascontiguousarray(pg.colormap.get("inferno").map(level, mode="byte")[..., :3])
    img = QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1], QImage.Format.Format_RGB888)
    return QIcon(QPixmap.fromImage(img.copy()).scaled(40, 40))


class _Thumb(QToolButton):
    """A click and a hold are two things."""

    clicked_short = Signal()
    held = Signal(bool)

    def __init__(self) -> None:
        super().__init__()
        self._holding = False
        self._timer = QTimer(self, singleShot=True, interval=350)
        self._timer.timeout.connect(self._hold)
        self.pressed.connect(self._timer.start)
        self.released.connect(self._release)

    def _hold(self) -> None:
        self._holding = True
        self.held.emit(True)

    def _release(self) -> None:
        self._timer.stop()
        if self._holding:
            self._holding = False
            self.held.emit(False)
        else:
            self.clicked_short.emit()


class PictureStrip(QScrollArea):
    def __init__(self, on_show: Callable[[Any], None], on_pins: Callable[[list], None], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._on_show, self._on_pins = on_show, on_pins
        self._records: list = []
        self._pinned: list[str] = []
        self.current = ""  # run id of the picture in view
        self.setWidgetResizable(True)
        self.setFrameShape(QScrollArea.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFixedWidth(136)
        self.hide()

    def set_records(self, records: list) -> None:
        self._records = [r for r in records if r.result.normalized_image is not None][-SHOWN:]
        if self._records:
            self.current = self._records[-1].run_id
        host = QWidget()
        column = QVBoxLayout(host)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(4)
        self.thumbs: list[_Thumb] = []
        for rec in self._records:
            cell = QHBoxLayout()
            cell.setSpacing(2)
            thumb = _Thumb()
            grade = (rec.result.metadata.get("evidence") or {}).get("grade")
            thumb.setIcon(_icon(rec.result))
            thumb.setIconSize(QSize(40, 40))
            thumb.setText(MARKS[grade][0][0] if grade else "")
            thumb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            thumb.setToolTip(f"{rec.result.algorithm_name}: {MARKS[grade][0][2:] if grade else 'not graded'}\n"
                             "Click to show it, hold to compare with the picture in view.")
            thumb.clicked_short.connect(lambda r=rec: self._show(r))
            thumb.held.connect(lambda on, r=rec: self._peek(r, on))
            pin = QToolButton()
            pin.setText("Pinned" if rec.run_id in self._pinned else "Pin")
            pin.setCheckable(True)
            pin.setChecked(rec.run_id in self._pinned)
            pin.setToolTip(f"Put up to {PINS} pictures side by side on the Comparison page.")
            pin.toggled.connect(lambda on, rid=rec.run_id, b=pin: self._pin(rid, on, b))
            cell.addWidget(thumb)
            cell.addWidget(pin)
            column.addLayout(cell)
            self.thumbs.append(thumb)
        column.addStretch(1)
        self.setWidget(host)
        self.setVisible(len(self._records) > 1)

    def _show(self, rec: Any) -> None:
        self.current = rec.run_id
        self._on_show(rec)

    def _peek(self, rec: Any, on: bool) -> None:
        back = next((r for r in self._records if r.run_id == self.current), None)
        target = rec if on else back
        if target is not None:
            self._on_show(target)

    def _pin(self, run_id: str, on: bool, button: QToolButton) -> None:
        if on and len(self._pinned) >= PINS:
            button.setChecked(False)
            return
        if on and run_id not in self._pinned:
            self._pinned.append(run_id)
        elif not on and run_id in self._pinned:
            self._pinned.remove(run_id)
        else:
            return
        button.setText("Pinned" if on else "Pin")
        self._on_pins([r for r in self._records if r.run_id in self._pinned])
