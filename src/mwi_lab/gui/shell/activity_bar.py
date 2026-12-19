"""Far-left 48 px icon strip that switches workspaces (Phase 3)."""

from __future__ import annotations

from typing import Sequence

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QButtonGroup, QToolButton, QVBoxLayout, QWidget

from mwi_lab.gui.shell.workspace import WorkspaceSpec
from mwi_lab.gui.theme import icon as theme_icon


class ActivityBar(QWidget):
    """Vertical stack of checkable workspace buttons; emits `workspace_requested(str)`."""

    workspace_requested = Signal(str)

    def __init__(self, workspaces: Sequence[WorkspaceSpec], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ActivityBar")
        self.setFixedWidth(48)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 8, 0, 8)
        lay.setSpacing(2)

        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._buttons: dict[str, QToolButton] = {}

        for ws in workspaces:
            btn = QToolButton(self)
            btn.setObjectName("ActivityButton")
            btn.setCheckable(True)
            btn.setIcon(theme_icon(ws.icon))
            btn.setToolTip(f"{ws.title} ({ws.shortcut})")
            btn.setFixedSize(40, 40)
            btn.clicked.connect(lambda _checked=False, wid=ws.id: self.workspace_requested.emit(wid))
            self._group.addButton(btn)
            self._buttons[ws.id] = btn
            lay.addWidget(btn)

        lay.addStretch(1)

        self.btn_settings = QToolButton(self)
        self.btn_settings.setObjectName("ActivityButton")
        self.btn_settings.setIcon(theme_icon("settings"))
        self.btn_settings.setToolTip("Settings")
        self.btn_settings.setFixedSize(40, 40)
        lay.addWidget(self.btn_settings)

        self.btn_help = QToolButton(self)
        self.btn_help.setObjectName("ActivityButton")
        self.btn_help.setIcon(theme_icon("help-circle"))
        self.btn_help.setToolTip("Help")
        self.btn_help.setFixedSize(40, 40)
        lay.addWidget(self.btn_help)

    def set_active(self, workspace_id: str) -> None:
        """Check the button for `workspace_id` and restyle `[active="..."]` on all of them."""
        for wid, btn in self._buttons.items():
            is_active = wid == workspace_id
            btn.setChecked(is_active)
            btn.setProperty("active", "true" if is_active else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)
