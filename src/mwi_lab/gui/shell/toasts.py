"""Non-modal bottom-right notification (GUI Redesign Phase 8)."""

from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import QEvent, QObject, QPoint, QTimer
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QWidget

from mwi_lab.gui import motion

TOAST_TIMEOUT_MS = 4000
_MARGIN = 16


class Toast(QFrame):
    """Child of the main window; closes itself after `timeout_ms`. One per parent."""

    def __init__(
        self,
        parent: QWidget,
        text: str,
        action_text: str = "",
        on_action: Optional[Callable[[], None]] = None,
        timeout_ms: int = TOAST_TIMEOUT_MS,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("Toast")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        self.lbl = QLabel(text)
        lay.addWidget(self.lbl)
        self.btn_action: Optional[QPushButton] = None
        if action_text:
            self.btn_action = QPushButton(action_text)
            self.btn_action.setProperty("variant", "primary")

            def _clicked() -> None:
                if on_action is not None:
                    on_action()
                self.dismiss()

            self.btn_action.clicked.connect(_clicked)
            lay.addWidget(self.btn_action)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.dismiss)
        self._timeout_ms = timeout_ms
        parent.installEventFilter(self)

    # -- API ---------------------------------------------------------------
    @classmethod
    def show_toast(
        cls,
        parent: QWidget,
        text: str,
        action_text: str = "",
        on_action: Optional[Callable[[], None]] = None,
        timeout_ms: int = TOAST_TIMEOUT_MS,
    ) -> "Toast":
        old = getattr(parent, "_active_toast", None)
        if old is not None:
            old.dismiss()
        toast = cls(parent, text, action_text, on_action, timeout_ms)
        parent._active_toast = toast  # type: ignore[attr-defined]
        toast.adjustSize()
        toast.reposition()
        toast.show()
        toast.raise_()
        rest = toast.pos()
        motion.animate(toast, rest + QPoint(0, 24), rest, toast._slide)
        toast._timer.start(toast._timeout_ms)
        return toast

    def _slide(self, pos: QPoint) -> None:
        self.move(pos)

    def reposition(self) -> None:
        p = self.parentWidget()
        if p is None:
            return
        self.move(p.width() - self.width() - _MARGIN, p.height() - self.height() - _MARGIN - 28)

    def dismiss(self) -> None:
        self._timer.stop()
        p = self.parentWidget()
        if p is not None:
            p.removeEventFilter(self)
            if getattr(p, "_active_toast", None) is self:
                p._active_toast = None  # type: ignore[attr-defined]
        self.hide()
        self.deleteLater()

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API
        if event.type() == QEvent.Type.Resize:
            self.reposition()
        return False
