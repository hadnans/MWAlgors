"""Plot markers, driven with real mouse events."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from mwi_lab.gui import motion
from mwi_lab.gui.plotting import MarkerPlotWidget, MarkerTableWidget

LEFT, NONE = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton


@pytest.fixture()
def plot():
    app = QApplication.instance() or QApplication([])
    p = MarkerPlotWidget(x_unit="GHz", y_unit="dB")
    p.resize(900, 500)
    x = np.linspace(1.0, 6.0, 51)
    p.plot_curve(x, 0 * x - 10.0, "low")
    p.plot_curve(x, 0 * x + 10.0, "high")
    p.set_legend_position("hidden")
    p.show()
    app.processEvents()
    app.processEvents()
    yield p
    p.close()


def _at(p: MarkerPlotWidget, x: float, y: float) -> QPoint:
    return p.mapFromScene(p.getPlotItem().vb.mapViewToScene(QPointF(x, y)))


def _send(p: MarkerPlotWidget, kind: QEvent.Type, pos: QPoint, button=NONE, buttons=NONE) -> None:
    ev = QMouseEvent(kind, QPointF(pos), QPointF(p.viewport().mapToGlobal(pos)), button, buttons, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(p.viewport(), ev)
    QTest.qWait(12)  # pyqtgraph skips moves that follow too fast


def _double_click(p: MarkerPlotWidget, at: QPoint) -> None:
    """The four events Windows sends; QTest.mouseDClick adds a press that pyqtgraph takes for a single click."""
    _send(p, QEvent.Type.MouseMove, at)
    _send(p, QEvent.Type.MouseButtonPress, at, LEFT, LEFT)
    _send(p, QEvent.Type.MouseButtonRelease, at, LEFT)
    _send(p, QEvent.Type.MouseButtonDblClick, at, LEFT, LEFT)
    _send(p, QEvent.Type.MouseButtonRelease, at, LEFT)


def _drag(p: MarkerPlotWidget, start: QPoint, dx: int) -> None:
    _send(p, QEvent.Type.MouseMove, start)
    _send(p, QEvent.Type.MouseButtonPress, start, LEFT, LEFT)
    for i in range(1, 11):
        _send(p, QEvent.Type.MouseMove, start + QPoint(dx * i // 10, 0), NONE, LEFT)
    _send(p, QEvent.Type.MouseButtonRelease, start + QPoint(dx, 0), LEFT)
    QTest.qWait(250)  # let it settle on a sample


def test_double_click_marks_the_curve_under_the_mouse(plot) -> None:
    _double_click(plot, _at(plot, 3.02, 9.8))
    (m,) = plot.markers
    assert m.curve == "high"
    assert m.x == pytest.approx(3.0)
    assert m._points[0][1] == pytest.approx(10.0)
    assert len(m._points) == 2  # a dot on the other curve as well
    before = plot.viewRange()
    _double_click(plot, _at(plot, 3.0, 0.0) + QPoint(3, 0))
    assert len(plot.markers) == 1, "double-clicking a marker selects it instead of stacking a second one"
    assert plot.viewRange() == before


@pytest.mark.parametrize("handle", ["line", "chip"])
def test_line_and_chip_can_both_be_dragged(plot, handle: str) -> None:
    m = plot.add_marker(2.0)
    QApplication.processEvents()
    table = MarkerTableWidget()
    table.track(plot, "p")
    if handle == "line":
        start = _at(plot, 2.0, 0.0) + QPoint(5, 0)  # a few pixels beside the line is close enough
    else:
        start = plot.mapFromScene(m.label.sceneBoundingRect().center())
    px = _at(plot, 3.0, 0.0).x() - _at(plot, 2.0, 0.0).x()
    _drag(plot, start, px)
    assert not m.dragging
    assert m.x == pytest.approx(3.0, abs=0.051)
    assert min(abs(np.linspace(1, 6, 51) - m.x)) < 1e-9  # settled on a sample
    assert "3" in table.item(0, 2).text()


def test_frozen_markers_stay(plot) -> None:
    m = plot.add_marker(2.0)
    plot.set_markers_frozen(True)
    _drag(plot, plot.mapFromScene(m.label.sceneBoundingRect().center()), 120)
    assert m.x == pytest.approx(2.0)


def test_animated_marker_ends_in_the_same_place(plot, monkeypatch) -> None:
    monkeypatch.setattr(motion, "enabled", lambda: True)
    m = plot.add_marker(2.0)
    assert m.x == 2.0  # right at once, while it still fades in
    m.line.setValue(2.44)
    m._move_finished()
    assert m.dragging  # still settling
    QTest.qWait(500)
    assert not m.dragging and m.x == pytest.approx(2.4)
    assert m.line.opacity() == 1.0 and m._grow == pytest.approx(1.0)
    m._move_finished()
    plot.add_marker(4.0)
    plot.remove_markers()  # while one is still animating
    QTest.qWait(100)
    assert plot.markers == []


def test_chips_stay_in_the_plot_and_apart(plot) -> None:
    for x in (1.0, 2.9, 3.0, 3.1, 6.0):
        plot.add_marker(x)
    QApplication.processEvents()
    boxes = [m.label.sceneBoundingRect() for m in plot.markers]
    view = plot.getPlotItem().vb.sceneBoundingRect().adjusted(-1, -1, 1, 1)
    assert all(view.contains(b) for b in boxes)
    assert not any(a.intersects(b) for i, a in enumerate(boxes) for b in boxes[i + 1:])


def test_markers_keep_their_curve_in_a_session(plot) -> None:
    plot.add_marker(2.0, curve="high")
    plot.import_markers_state(plot.export_markers_state())
    assert plot.markers[0].curve == "high"
