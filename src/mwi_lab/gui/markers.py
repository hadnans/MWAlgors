"""Markers: `Marker` on 1-D plots (line, a dot on each labelled curve, value chip), `ImageCursor` on images.

The line's position is the marker's position. Everything animated here (pop-in, dot size, a chip sliding to a
free place) is only decoration on top of it, so readouts are right at once even while something still moves.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

import pyqtgraph as pg
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QVariantAnimation, Signal

from mwi_lab.gui import motion
from mwi_lab.gui.theme.active import color as role
from mwi_lab.gui.theme.active import readable

if TYPE_CHECKING:
    from PySide6.QtWidgets import QWidget

    from mwi_lab.gui.plotting import MarkerPlotWidget

GRAB_PX = 7  # how far from the line the mouse still takes hold of it
CHIP_GAP_PX = 9  # between the line and its chip
_POP_MS, _GROW_MS, _SNAP_MS, _SLIDE_MS = 260, 120, 140, 180
_DOT_PX = 10.0


class _MarkerLine(pg.InfiniteLine):
    def __init__(self, marker: "Marker", pos: float) -> None:
        super().__init__(pos=pos, angle=90, movable=True)
        self._marker = marker
        self._maxMarkerSize = GRAB_PX  # pyqtgraph sizes the grab area from this
        self.setCursor(Qt.CursorShape.SizeHorCursor)

    def setMovable(self, m: bool) -> None:  # noqa: N802 - pyqtgraph API
        super().setMovable(m)
        shape = Qt.CursorShape.SizeHorCursor if m else Qt.CursorShape.ArrowCursor
        self.setCursor(shape)
        if hasattr(self, "_marker"):  # pyqtgraph calls this from its constructor too
            self._marker.label.setCursor(shape)

    def setMouseHover(self, hover: bool) -> None:  # noqa: N802 - pyqtgraph API
        super().setMouseHover(hover)
        self._marker.set_hover(hover)

    def mouseDragEvent(self, ev: Any) -> None:  # noqa: N802 - pyqtgraph API
        if self.movable and ev.isStart():
            self._marker.stop_snap()
        super().mouseDragEvent(ev)

    def mouseClickEvent(self, ev: Any) -> None:  # noqa: N802 - pyqtgraph API
        super().mouseClickEvent(ev)
        if ev.button() == Qt.MouseButton.LeftButton:
            self._marker.owner.select_marker(self._marker.marker_id)


class _ChipBox(pg.TextItem):
    """Rounded value box in the colours of the theme."""

    def __init__(self) -> None:
        super().__init__(anchor=(0, 0))
        font = self.textItem.font()
        font.setPointSizeF(8.5)
        self.setFont(font)
        self.textItem.document().setDocumentMargin(6)
        self.restyle(pg.mkColor("#FFFFFF"), False)

    def restyle(self, ink: Any, strong_edge: bool) -> None:
        fill = pg.mkColor(role("bg_surface"))
        fill.setAlpha(238)
        self.fill_brush = pg.mkBrush(fill)
        self.edge = ink if strong_edge else pg.mkColor(role("border"))
        self.accent = ink
        self.update()

    def size_px(self) -> tuple[float, float]:
        r = self.textItem.boundingRect()
        return r.width(), r.height()

    def paint(self, p: Any, *args: Any) -> None:
        super().paint(p, *args)  # no pen or brush set: only keeps pyqtgraph's transform up to date
        r = self.boundingRect().adjusted(0.5, 0.5, -0.5, -0.5)
        p.setRenderHint(p.RenderHint.Antialiasing, True)
        p.setPen(pg.mkPen(self.edge, width=1))
        p.setBrush(self.fill_brush)
        p.drawRoundedRect(r, 6, 6)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(pg.mkBrush(self.accent))
        p.drawRoundedRect(QRectF(r.left() + 1.5, r.top() + 6, 2.5, r.height() - 12), 1.25, 1.25)


class _Chip(_ChipBox):
    """Dragging it moves the marker, like dragging the line."""

    def __init__(self, marker: "Marker") -> None:
        super().__init__()
        self._marker = marker
        self.setCursor(Qt.CursorShape.SizeHorCursor)

    def hoverEvent(self, ev: Any) -> None:  # noqa: N802 - pyqtgraph API
        inside = not ev.isExit() and self._marker.line.movable
        self._marker.set_hover(bool(inside and ev.acceptDrags(Qt.MouseButton.LeftButton)))

    def mouseDragEvent(self, ev: Any) -> None:  # noqa: N802 - pyqtgraph API
        line = self._marker.line
        if ev.button() != Qt.MouseButton.LeftButton or not line.movable:
            ev.ignore()
            return
        ev.accept()
        view = self._marker.owner.getPlotItem().vb
        if ev.isStart():
            self._marker.stop_snap()
            line.moving = True
            self._grab = float(line.value()) - view.mapSceneToView(ev.buttonDownScenePos()).x()
        if not line.moving:
            return
        line.setValue(self._grab + view.mapSceneToView(ev.scenePos()).x())
        if ev.isFinish():
            line.moving = False
            line.sigPositionChangeFinished.emit(line)

    def mouseClickEvent(self, ev: Any) -> None:  # noqa: N802 - pyqtgraph API
        if ev.button() == Qt.MouseButton.LeftButton:
            ev.accept()
            self._marker.owner.select_marker(self._marker.marker_id)
        else:
            ev.ignore()


class _Animated(QObject):
    """Named animations; starting one ends the running one of the same name."""

    def __init__(self, owner: "QWidget") -> None:
        super().__init__(owner)
        self.owner: Any = owner
        self._anims: dict[str, QVariantAnimation] = {}

    def _run(self, key: str, start: Any, end: Any, on_value: Any, ms: int, on_done: Any = None) -> None:
        old = self._anims.pop(key, None)
        if old is not None:
            old.stop()
            old.deleteLater()
        if start == end or not self.owner.isVisible():
            on_value(end)
            if on_done is not None:
                on_done()
            return
        anim = motion.animate(self, start, end, on_value, ms, on_done)
        if anim is not None:
            self._anims[key] = anim

    def stop_animations(self) -> None:
        for anim in self._anims.values():
            anim.stop()
        self._anims.clear()


class Marker(_Animated):
    """One vertical cursor. ``curve`` is the curve it was placed on; its value comes first in the chip."""

    def __init__(self, owner: "MarkerPlotWidget", marker_id: int, x_pos: float, color: str, curve: Optional[str] = None) -> None:
        super().__init__(owner)
        self.marker_id = marker_id
        self.color = color
        self.curve = curve
        self.line = _MarkerLine(self, x_pos)
        self.dot = pg.ScatterPlotItem()
        self.label = _Chip(self)
        self.line.setZValue(55)
        self.dot.setZValue(58)
        self.label.setZValue(60)
        self._hover = False
        self._selected = False
        self._grow = 1.0  # dot size factor
        self._halo = 0.0  # 0..1, strength of the ring around the main dot
        self._points: list[tuple[float, float, str]] = []
        self._place: Optional[QPointF] = None  # chip: x = 0 right of the line .. 1 left of it, y = px from the top
        self._place_goal: Optional[QPointF] = None
        self.restyle()
        self.line.sigPositionChanged.connect(self._moved)
        self.line.sigPositionChangeFinished.connect(self._move_finished)

    @property
    def x(self) -> float:
        """Marker position in data units (handles a logarithmic x-axis)."""
        v = float(self.line.value())
        return float(10.0 ** v) if self.owner.log_x else v

    @property
    def dragging(self) -> bool:
        """Held by the mouse, or still settling on a sample after it."""
        return bool(self.line.moving) or "snap" in self._anims

    # ---- moving ----
    def _moved(self) -> None:
        self.owner._on_marker_moved(self)

    def _move_finished(self) -> None:
        if self.owner.snap_to_samples:
            self.owner._snap_marker(self)
        self._refresh_emphasis()
        self.owner._flush_markers_changed()

    def glide_to(self, pos: float) -> None:
        """Ease the line to ``pos`` (view units); used when a released marker settles on a sample."""
        self._run("snap", float(self.line.value()), float(pos), self.line.setValue, _SNAP_MS, self._settled)

    def _settled(self) -> None:
        anim = self._anims.pop("snap", None)
        if anim is not None:
            anim.deleteLater()
        self._refresh_emphasis()
        self.owner._flush_markers_changed()

    def stop_snap(self) -> None:
        anim = self._anims.pop("snap", None)
        if anim is not None:
            anim.stop()

    # ---- look ----
    def set_color(self, color: str) -> None:
        self.color = color
        self.restyle()
        self.owner._update_label(self)
        self.owner.markers_changed.emit()

    def restyle(self) -> None:
        """Pens and fills from the marker colour and the current theme."""
        ink = pg.mkColor(readable(self.color.upper()))
        calm = pg.mkColor(ink)
        calm.setAlpha(255 if self._selected else 150)
        self.line.setPen(pg.mkPen(calm, width=1.6 if self._selected else 1.2))
        self.line.setHoverPen(pg.mkPen(ink, width=2.2))
        self.label.restyle(ink, self._selected)
        self._draw_dots()

    def set_selected(self, on: bool) -> None:
        if on != self._selected:
            self._selected = on
            self.restyle()

    def set_hover(self, on: bool) -> None:
        if on == self._hover:
            return
        self._hover = on
        if on:
            self.owner._hide_crosshair()
        self._refresh_emphasis()

    @property
    def hovered(self) -> bool:
        return self._hover

    def _refresh_emphasis(self) -> None:
        strong = self._hover or self.dragging
        pen = self.line.hoverPen if strong else self.line.pen
        if self.line.currentPen is not pen:
            self.line.currentPen = pen
            self.line.update()
        self._run("halo", self._halo, 1.0 if strong else 0.0, self._set_halo, _GROW_MS)

    def _set_halo(self, value: float) -> None:
        self._halo = value
        self._draw_dots()

    def set_points(self, points: list[tuple[float, float, str]]) -> None:
        """(x, y, curve colour) in view units; the first one is the marker's own curve."""
        self._points = points
        self._draw_dots()

    def _draw_dots(self) -> None:
        self.dot.setVisible(bool(self._points))
        if not self._points:
            return
        ring = pg.mkPen(role("plot_bg"), width=2)
        ink = pg.mkColor(readable(self.color.upper()))
        spots = []
        for i, (x, y, curve_color) in reversed(list(enumerate(self._points))):
            if i == 0 and self._halo > 0.01:
                glow = pg.mkColor(ink)
                glow.setAlpha(int(70 * self._halo))
                spots.append({"pos": (x, y), "size": _DOT_PX * (1.0 + 1.2 * self._halo), "brush": pg.mkBrush(glow), "pen": pg.mkPen(None)})
            size = (_DOT_PX + 2.0 * self._halo if i == 0 else _DOT_PX - 2.0) * self._grow
            fill = ink if i == 0 else pg.mkColor(readable(curve_color))
            spots.append({"pos": (x, y), "size": max(size, 0.1), "brush": pg.mkBrush(fill), "pen": ring})
        self.dot.setData(spots)

    # ---- chip place ----
    def place_chip(self, left: bool, top_px: float) -> None:
        """Put the chip beside the line, ``top_px`` below the plot's top edge; slides there if it already shows."""
        goal = QPointF(1.0 if left else 0.0, top_px)
        if self._place is None:
            self._place = self._place_goal = goal
        elif goal != self._place_goal:
            self._place_goal = goal
            self._run("chip", QPointF(self._place), goal, self._set_place, _SLIDE_MS)
        self._apply_place()

    def _set_place(self, place: QPointF) -> None:
        self._place = QPointF(place)
        self._apply_place()

    def _apply_place(self) -> None:
        assert self._place is not None
        vb = self.owner.getPlotItem().vb
        px_w, px_h = vb.viewPixelSize()
        side = self._place.x()
        (_, _), (_, top) = vb.viewRange()
        self.label.setAnchor((side, 0))
        self.label.setPos(float(self.line.value()) + (1.0 - 2.0 * side) * CHIP_GAP_PX * px_w, top - self._place.y() * px_h)

    # ---- animation ----
    def pop_in(self) -> None:
        """Entrance: line and chip fade in while the dot grows with a small overshoot."""

        def step(t: float) -> None:
            self.line.setOpacity(t)
            self.label.setOpacity(t)
            self._grow = 1.0 + 2.2 * (t - 1.0) ** 3 + 1.2 * (t - 1.0) ** 2  # ease-out-back
            self._draw_dots()

        self._run("pop", 0.0, 1.0, step, _POP_MS)

    def pulse(self) -> None:
        """Point out a marker that is already there."""
        self._run("halo", 1.0, 1.0 if self._hover else 0.0, self._set_halo, 3 * _GROW_MS)

    def dispose(self) -> None:
        """Take the marker off its plot."""
        self.stop_animations()
        for item in (self.line, self.dot, self.label):
            self.owner.removeItem(item)
        self.deleteLater()


class _CutLine(pg.InfiniteLine):
    """Thin light line with a dark edge, so it shows on every colour map and on the page around the image."""

    def __init__(self, cursor: "ImageCursor", angle: float) -> None:
        super().__init__(pos=0.0, angle=angle, movable=True, pen=pg.mkPen("#FFFFFF", width=1.2), hoverPen=pg.mkPen("#FFFFFF", width=2.2))
        self._cursor = cursor
        self._maxMarkerSize = GRAB_PX
        self.setCursor(Qt.CursorShape.SizeHorCursor if angle == 90 else Qt.CursorShape.SizeVerCursor)

    def paint(self, p: Any, *args: Any) -> None:
        a, b = (pg.Point(v, 0) for v in self._endPoints)
        for color, extra in ((pg.mkColor(15, 23, 42, 130), 2.0), (pg.mkColor(255, 255, 255, 235), 0.0)):
            p.setPen(pg.mkPen(color, width=self.currentPen.widthF() + extra))
            p.drawLine(a, b)

    def mouseDragEvent(self, ev: Any) -> None:  # noqa: N802 - pyqtgraph API
        if ev.isStart():
            self._cursor.stop_animations()
        super().mouseDragEvent(ev)


class _CursorGrip:
    """Mouse handling shared by the ring and the chip: dragging moves the cursor in both directions."""

    _cursor: "ImageCursor"

    def hoverEvent(self, ev: Any) -> None:  # noqa: N802 - pyqtgraph API
        self._cursor.set_hover(bool(not ev.isExit() and ev.acceptDrags(Qt.MouseButton.LeftButton)))

    def mouseDragEvent(self, ev: Any) -> None:  # noqa: N802 - pyqtgraph API
        if ev.button() != Qt.MouseButton.LeftButton:
            ev.ignore()
            return
        ev.accept()
        cur = self._cursor
        if ev.isStart():
            cur.stop_animations()
            self._grab = cur.pos() - cur.view.mapSceneToView(ev.buttonDownScenePos())
        cur.move_to(self._grab + cur.view.mapSceneToView(ev.scenePos()))

    def mouseClickEvent(self, ev: Any) -> None:  # noqa: N802 - pyqtgraph API
        if ev.button() == Qt.MouseButton.LeftButton:
            ev.accept()  # a click on the cursor itself does not move it
        else:
            ev.ignore()


class _Ring(_CursorGrip, pg.ScatterPlotItem):
    def __init__(self, cursor: "ImageCursor") -> None:
        pg.ScatterPlotItem.__init__(self)
        self._cursor = cursor
        self.setCursor(Qt.CursorShape.SizeAllCursor)


class _CursorChip(_CursorGrip, _ChipBox):
    def __init__(self, cursor: "ImageCursor") -> None:
        _ChipBox.__init__(self)
        self._cursor = cursor
        self.setCursor(Qt.CursorShape.SizeAllCursor)


class ImageCursor(_Animated):
    """Crosshair on an image: two cut lines, a ring where they cross and a value chip. All of them can be dragged."""

    moved = Signal()
    _RING_PX, _GRIP_PX, _GAP_PX = 15.0, 26.0, 16.0

    def __init__(self, owner: "QWidget", plot: pg.PlotItem) -> None:
        super().__init__(owner)
        self.view = plot.vb
        self.v_line, self.h_line = _CutLine(self, 90), _CutLine(self, 0)
        self.ring, self.chip = _Ring(self), _CursorChip(self)
        self._halo = 0.0
        self._hover = False
        self._side: Optional[QPointF] = None  # chip anchor: x 0 right .. 1 left, y 1 above .. 0 below
        self._side_goal: Optional[QPointF] = None
        for z, item in ((55, self.v_line), (55, self.h_line), (58, self.ring), (60, self.chip)):
            item.setZValue(z)
            plot.addItem(item, ignoreBounds=True)
        for line in (self.v_line, self.h_line):
            line.sigPositionChanged.connect(self._on_moved)
        self.view.sigRangeChanged.connect(self._place)
        self.view.sigResized.connect(self._place)
        self.restyle()
        self.set_visible(False)

    def pos(self) -> QPointF:
        return QPointF(float(self.v_line.value()), float(self.h_line.value()))

    def set_bounds(self, x: tuple[float, float], y: tuple[float, float]) -> None:
        """Keep the cursor inside the image."""
        for line, ends in ((self.v_line, x), (self.h_line, y)):
            line.blockSignals(True)
            line.setBounds((min(ends), max(ends)))
            line.blockSignals(False)

    def set_visible(self, on: bool) -> None:
        for item in (self.v_line, self.h_line, self.ring):
            item.setVisible(on)
        self._place()

    def move_to(self, pos: QPointF) -> None:
        """Both lines at once, reported once."""
        self.v_line.blockSignals(True)
        self.v_line.setValue(pos.x())
        self.v_line.blockSignals(False)
        self.h_line.blockSignals(True)
        self.h_line.setValue(pos.y())
        self.h_line.blockSignals(False)
        self._on_moved()

    def glide_to(self, pos: QPointF) -> None:
        self._run("move", self.pos(), pos, self.move_to, _SLIDE_MS)

    def set_html(self, text: str) -> None:
        self.chip.setHtml(text)
        self._place()

    def restyle(self) -> None:
        self.chip.restyle(pg.mkColor(role("accent_fg")), False)
        self._draw_ring()

    def set_hover(self, on: bool) -> None:
        if on != self._hover:
            self._hover = on
            self._run("halo", self._halo, 1.0 if on else 0.0, self._set_halo, _GROW_MS)

    def _set_halo(self, value: float) -> None:
        self._halo = value
        self._draw_ring()

    def _on_moved(self) -> None:
        self._draw_ring()
        self._place()
        self.moved.emit()

    def _draw_ring(self) -> None:
        p = self.pos()
        at = (p.x(), p.y())
        size = self._RING_PX + 4.0 * self._halo
        self.ring.setData([
            {"pos": at, "size": self._GRIP_PX, "pen": pg.mkPen(None), "brush": pg.mkBrush(255, 255, 255, int(60 * self._halo))},
            {"pos": at, "size": size, "pen": pg.mkPen(15, 23, 42, 170, width=4.5), "brush": pg.mkBrush(None)},
            {"pos": at, "size": size, "pen": pg.mkPen("#FFFFFF", width=2.2), "brush": pg.mkBrush(None)},
        ])

    def _place(self, *_args: Any) -> None:
        """Chip above right of the ring, on another side near an edge, hidden where it would cover a small image."""
        w, h = self.chip.size_px()
        px_w, px_h = self.view.viewPixelSize()
        width, height = self.view.width(), self.view.height()
        show = self.ring.isVisible() and bool(px_w and px_h) and width >= 1.8 * w and height >= 2.5 * h
        self.chip.setVisible(show)
        if not show:
            return
        (x0, _), (_, y1) = self.view.viewRange()
        p = self.pos()
        from_left, from_top = (p.x() - x0) / px_w, (y1 - p.y()) / px_h
        goal = QPointF(
            1.0 if from_left + self._GAP_PX + w > width and from_left - self._GAP_PX - w >= 0 else 0.0,
            1.0 if from_top - self._GAP_PX - h >= 0 else 0.0,
        )
        if self._side is None:
            self._side = goal
        elif goal != self._side_goal:
            self._run("side", QPointF(self._side), goal, self._set_side, _SLIDE_MS)
        self._side_goal = goal
        self._apply_side()

    def _set_side(self, side: QPointF) -> None:
        self._side = QPointF(side)
        self._apply_side()

    def _apply_side(self) -> None:
        assert self._side is not None
        px_w, px_h = self.view.viewPixelSize()
        p, sx, sy = self.pos(), self._side.x(), self._side.y()
        self.chip.setAnchor((sx, sy))
        self.chip.setPos(p.x() + (1.0 - 2.0 * sx) * self._GAP_PX * px_w, p.y() - (1.0 - 2.0 * sy) * self._GAP_PX * px_h)
