"""Short transitions for page changes, theme changes and the tutorial.

A transition never animates live widgets: it blends still pictures of them in one opaque overlay, so
plots are drawn once and not once per frame. The overlay lets clicks through, and the real widgets are
already in their final state underneath, so nothing waits for an animation.

Nothing moves in offscreen runs or when Windows is set to show no animations.
"""

from __future__ import annotations

import ctypes
import sys
from functools import lru_cache
from typing import Any, Callable, Optional

from PySide6.QtCore import QAbstractAnimation, QEasingCurve, QEvent, QObject, QPointF, QRect, Qt, QVariantAnimation
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import QWidget

from mwi_lab.gui.paths import os_headless
from mwi_lab.gui.theme import color

PAGE_MS = 170
THEME_MS = 260
MOVE_MS = 240
_RISE_PX = 10


@lru_cache(maxsize=1)
def enabled() -> bool:
    """False when the user turned animations off in Windows, and in offscreen runs."""
    if os_headless():
        return False
    if sys.platform == "win32":
        value = ctypes.c_int(1)
        spi_getclientareaanimation = 0x1042
        if ctypes.windll.user32.SystemParametersInfoW(spi_getclientareaanimation, 0, ctypes.byref(value), 0):
            return bool(value.value)
    return True


def animate(
    parent: QObject,
    start: Any,
    end: Any,
    on_value: Callable[[Any], None],
    ms: int = MOVE_MS,
    on_done: Optional[Callable[[], None]] = None,
) -> Optional[QVariantAnimation]:
    """Ease `on_value` from `start` to `end`. Jumps straight to `end` when motion is off."""
    if not enabled():
        on_value(end)
        if on_done is not None:
            on_done()
        return None
    anim = QVariantAnimation(parent)
    anim.setStartValue(start)
    anim.setEndValue(end)
    anim.setDuration(ms)
    anim.setEasingCurve(QEasingCurve.Type.OutCubic)
    anim.valueChanged.connect(on_value)
    if on_done is not None:
        anim.finished.connect(on_done)
    anim.start(QAbstractAnimation.DeletionPolicy.KeepWhenStopped)
    return anim


class _Blend(QWidget):
    """Opaque picture over `area` of `host`, going from `before` (or the page colour) to `after`."""

    def __init__(self, host: QWidget, area: QRect, before: Optional[QPixmap], after: Optional[QPixmap], rise: int) -> None:
        super().__init__(host)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setGeometry(area)
        self.before, self.after = before, after
        self._rise = rise
        self._t = 0.0
        self._ground = QColor(color("bg_window"))
        self._anim: Optional[QVariantAnimation] = None
        host.installEventFilter(self)

    def play(self, ms: int) -> None:
        self._anim = animate(self, 0.0, 1.0, self._step, ms, self.finish)

    def _step(self, t: float) -> None:
        self._t = t
        self.update()

    def finish(self) -> None:
        if self._anim is not None:
            self._anim.stop()
        self.hide()
        self.deleteLater()

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API
        if event.type() == QEvent.Type.Resize:
            self.finish()  # the pictures no longer fit
        return False

    def paintEvent(self, _event: Any) -> None:  # noqa: N802 - Qt API
        p = QPainter(self)
        p.fillRect(self.rect(), self._ground)
        if self.before is not None:
            p.drawPixmap(0, 0, self.before)
        if self.after is not None:
            p.setOpacity(self._t)
            p.drawPixmap(QPointF(0.0, self._rise * (1.0 - self._t)), self.after)
        p.end()


def fade_in(host: QWidget, page: Optional[QWidget]) -> None:
    """Fade `page`, already showing inside `host`, in from the page colour while it rises a few pixels."""
    if not enabled() or page is None or not host.isVisible():
        return
    stop(host)
    area = QRect(page.mapTo(host, page.rect().topLeft()), page.size())
    blend = _Blend(host, area, None, page.grab(), _RISE_PX)
    blend.show()
    blend.raise_()
    blend.play(PAGE_MS)


def stop(host: QWidget) -> None:
    """End the transitions running directly on `host`."""
    for old in host.findChildren(_Blend, options=Qt.FindChildOption.FindDirectChildrenOnly):
        old.finish()


def cross_fade(host: QWidget, change: Callable[[], None], ms: int = THEME_MS) -> None:
    """Run `change` behind a still picture of `host`, then blend to the new look."""
    if not enabled() or not host.isVisible():
        change()
        return
    stop(host)
    blend = _Blend(host, host.rect(), host.grab(), None, 0)
    blend.show()
    blend.raise_()
    blend.repaint()
    try:
        change()
        blend.hide()
        blend.after = host.grab()
        blend.show()
        blend.raise_()
    except Exception:
        blend.finish()
        raise
    blend.play(ms)
