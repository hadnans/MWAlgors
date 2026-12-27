"""Far-left icon rail that switches workspaces (Phase 3)."""

from __future__ import annotations

from typing import Any, Optional, Sequence

from PySide6.QtCore import QRectF, Qt, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QIcon, QPainter
from PySide6.QtWidgets import QButtonGroup, QToolButton, QVBoxLayout, QWidget

from mwi_lab.gui import motion
from mwi_lab.gui.shell.workspace import WorkspaceSpec
from mwi_lab.gui.theme import color, set_icon

_WIDTH = 52
_BUTTON = 40


class RailButton(QToolButton):
    """Icon that paints only its hover tint; the bar paints the highlight, so that can slide between buttons."""

    def __init__(self, icon_name: str, tooltip: str, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("ActivityButton")
        self.setToolTip(tooltip)
        self.setAccessibleName(tooltip)
        self.setFixedSize(_BUTTON, _BUTTON)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._ring = False  # focus that came from the keyboard
        set_icon(self, icon_name, "rail_fg", "accent_text")

    def focusInEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        self._ring = event.reason() in (Qt.FocusReason.TabFocusReason, Qt.FocusReason.BacktabFocusReason)
        super().focusInEvent(event)

    def focusOutEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        self._ring = False
        super().focusOutEvent(event)

    def paintEvent(self, _event: Any) -> None:  # noqa: N802 - Qt API
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.isChecked() and (self.underMouse() or self.isDown()):
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(color("rail_hover")))
            p.drawRoundedRect(QRectF(self.rect()), 9, 9)
        if self._ring:
            p.setPen(QColor(color("rail_fg")))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 8, 8)
        state = QIcon.State.On if self.isChecked() else QIcon.State.Off
        side = 20
        at = (_BUTTON - side) // 2
        self.icon().paint(p, at, at, side, side, Qt.AlignmentFlag.AlignCenter, QIcon.Mode.Normal, state)
        p.end()


SIMPLE_WORKSPACES = ("home", "workbench", "data", "report")


class ActivityBar(QWidget):
    """Vertical stack of checkable workspace buttons; emits `workspace_requested(str)`."""

    workspace_requested = Signal(str)

    def __init__(self, workspaces: Sequence[WorkspaceSpec], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ActivityBar")
        self.setFixedWidth(_WIDTH)
        self._mark_y: Optional[float] = None  # top of the highlight behind the active button
        self._active: Optional[RailButton] = None
        self._anim: Optional[QVariantAnimation] = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins((_WIDTH - _BUTTON) // 2, 8, (_WIDTH - _BUTTON) // 2, 8)
        lay.setSpacing(4)

        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._buttons: dict[str, RailButton] = {}

        for ws in workspaces:
            btn = RailButton(ws.icon, f"{ws.title} ({ws.shortcut})", self)
            btn.setCheckable(True)
            btn.clicked.connect(lambda _checked=False, wid=ws.id: self.workspace_requested.emit(wid))
            self._group.addButton(btn)
            self._buttons[ws.id] = btn
            lay.addWidget(btn)

        lay.addStretch(1)
        self._simple = False

        self.btn_settings = RailButton("settings", "View and layout settings", self)
        lay.addWidget(self.btn_settings)
        self.btn_help = RailButton("help-circle", "Help and tutorial", self)
        lay.addWidget(self.btn_help)

    def button(self, workspace_id: str) -> QToolButton | None:
        return self._buttons.get(workspace_id)

    def set_active(self, workspace_id: str) -> None:
        """Check the button for `workspace_id` and slide the highlight to it."""
        for wid, btn in self._buttons.items():
            btn.setChecked(wid == workspace_id)
        self._show_buttons(workspace_id)
        self.layout().activate()
        self._active = self._buttons.get(workspace_id)
        if self._anim is not None:
            self._anim.stop()
            self._anim.deleteLater()
            self._anim = None
        if self._active is None:
            return
        target = float(self._active.y())
        if self._mark_y is None or not self.isVisible():
            self._move_mark(target)
        else:
            self._anim = motion.animate(self, self._mark_y, target, self._move_mark)

    def set_simple(self, simple: bool, current: str) -> None:
        self._simple = simple
        self.set_active(current)

    def _show_buttons(self, current: str) -> None:
        """In simple mode a page reached another way (palette, "Why?") still shows where one is."""
        for wid, btn in self._buttons.items():
            btn.setVisible(not self._simple or wid in SIMPLE_WORKSPACES or wid == current)

    def _move_mark(self, y: float) -> None:
        self._mark_y = y
        self.update()

    def resizeEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self.layout().activate()
        if self._active is not None:
            self._move_mark(float(self._active.y()))

    def paintEvent(self, _event: Any) -> None:  # noqa: N802 - Qt API
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(color("rail_bg")))
        p.fillRect(self.width() - 1, 0, 1, self.height(), QColor(color("border")))  # edge against the page
        if self._mark_y is not None and self._active is not None:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(color("accent")))
            p.drawRoundedRect(QRectF((_WIDTH - _BUTTON) / 2, self._mark_y, _BUTTON, _BUTTON), 9, 9)
        p.end()
