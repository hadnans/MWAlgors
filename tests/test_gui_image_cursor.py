"""The cursor on reconstructed images, driven with real mouse and key events."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from mwi_lab.gui import motion
from mwi_lab.gui.plotting import ImageMarkerWidget

LEFT, RIGHT, NONE = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton, Qt.MouseButton.NoButton
GX = np.linspace(-0.05, 0.05, 101)
GY = np.linspace(-0.04, 0.04, 81)


@pytest.fixture()
def view():
    app = QApplication.instance() or QApplication([])
    w = ImageMarkerWidget()
    w.resize(900, 700)
    img = -((GX[None, :] - 0.01) ** 2 + (GY[:, None] + 0.02) ** 2) * 5e3
    w.set_image(img, GX, GY, ground_truth_xy=[(0.01, -0.02)])
    w.show()
    app.processEvents()
    app.processEvents()
    yield w
    w.close()


def _px(w: ImageMarkerWidget, x: float, y: float) -> QPoint:
    return w.glw.mapFromScene(w.plot_img.vb.mapViewToScene(QPointF(x, y)))


def _send(w, kind, pos: QPoint, button=NONE, buttons=NONE) -> None:
    port = w.glw.viewport()
    ev = QMouseEvent(kind, QPointF(pos), QPointF(port.mapToGlobal(pos)), button, buttons, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(port, ev)
    QTest.qWait(12)


def _click(w, pos: QPoint, button=LEFT) -> None:
    _send(w, QEvent.Type.MouseMove, pos)
    _send(w, QEvent.Type.MouseButtonPress, pos, button, button)
    _send(w, QEvent.Type.MouseButtonRelease, pos, button)
    QTest.qWait(250)


def _drag(w, start: QPoint, by: QPoint) -> None:
    _send(w, QEvent.Type.MouseMove, start)
    _send(w, QEvent.Type.MouseButtonPress, start, LEFT, LEFT)
    for i in range(1, 11):
        _send(w, QEvent.Type.MouseMove, start + QPoint(by.x() * i // 10, by.y() * i // 10), NONE, LEFT)
    _send(w, QEvent.Type.MouseButtonRelease, start + by, LEFT)


def _is_at(w, x: float, y: float) -> bool:
    p = w.cursor_2d.pos()
    return abs(p.x() - x) < 6e-4 and abs(p.y() - y) < 6e-4


def test_starts_on_the_peak_and_a_left_click_moves_it(view) -> None:
    assert _is_at(view, 0.01, -0.02)
    assert "val=-0.000" in view.lbl_readout.text() or "val=0.000" in view.lbl_readout.text()
    _click(view, _px(view, -0.03, 0.02))
    assert _is_at(view, -0.03, 0.02)
    assert "dist to GT=56." in view.lbl_readout.text()
    np.testing.assert_allclose(view._xcut_curve.getData()[1], view._data[60, :])


@pytest.mark.parametrize("handle", ["ring", "chip", "line"])
def test_every_part_can_be_dragged(view, handle: str) -> None:
    here, there = _px(view, 0.01, -0.02), _px(view, -0.01, 0.01)
    assert view.cursor_2d.chip.isVisible()
    start = {
        "ring": here + QPoint(5, 5),
        "chip": view.glw.mapFromScene(view.cursor_2d.chip.sceneBoundingRect().center()),
        "line": _px(view, 0.01, 0.03) + QPoint(5, 0),
    }[handle]
    _drag(view, start, there - here)
    assert _is_at(view, -0.01, -0.02 if handle == "line" else 0.01)


def test_cursor_stays_on_the_image(view) -> None:
    _drag(view, _px(view, 0.01, -0.02), QPoint(3000, 3000))
    assert _is_at(view, 0.05, -0.04)


def test_profiles_keep_their_scale_while_moving(view) -> None:
    before = view.plot_xcut.viewRange()[1]
    view.cursor_2d.move_to(QPointF(-0.05, 0.04))
    QApplication.processEvents()
    assert view.plot_xcut.viewRange()[1] == before


def test_arrow_keys_step_one_pixel(view) -> None:
    QTest.keyClick(view.glw, Qt.Key.Key_Right)
    QTest.keyClick(view.glw, Qt.Key.Key_Up, Qt.KeyboardModifier.ShiftModifier)
    assert _is_at(view, 0.011, -0.01)


def test_right_click_leaves_it_alone(view, monkeypatch) -> None:
    monkeypatch.setattr(view.plot_img.vb, "raiseContextMenu", lambda ev: None)
    _click(view, _px(view, -0.03, 0.02), RIGHT)
    assert _is_at(view, 0.01, -0.02)


def test_animated_click_ends_there_and_a_new_image_wins(view, monkeypatch) -> None:
    monkeypatch.setattr(motion, "enabled", lambda: True)
    _click(view, _px(view, -0.03, 0.02))
    QTest.qWait(200)
    assert _is_at(view, -0.03, 0.02)
    view.cursor_2d.glide_to(QPointF(0.04, 0.03))
    view.set_image(view._data, GX, GY)
    QTest.qWait(300)
    assert _is_at(view, 0.01, -0.02)
    view.clear_image()
    assert not view.cursor_2d.ring.isVisible() and not view.cursor_2d.chip.isVisible()
