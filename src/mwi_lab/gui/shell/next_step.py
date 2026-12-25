"""Thin bar under the stepper: one sentence, one button, one close button."""

from __future__ import annotations

from typing import Callable

from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QToolButton, QWidget

from mwi_lab.gui.theme import set_icon
from mwi_lab.gui.widgets import make_primary_button
from mwi_lab.pipelines.guidance import next_step

__all__ = ["NextStepBar", "next_step"]


class NextStepBar(QFrame):
    def __init__(self, on_action: Callable[[str], None], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("NextStepBar")
        self.target = ""
        self.holder = None  # the toolbar action, when the bar sits in a toolbar
        self._content: tuple[str, str, str] | None = None
        self._dismissed: tuple[str, str, str] | None = None
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 3, 4, 3)
        self.label = QLabel("")
        lay.addWidget(self.label)
        self.button = make_primary_button("Next", "Do the next step.", lambda *_: on_action(self.target))
        lay.addWidget(self.button)
        lay.addStretch(1)
        self.btn_close = QToolButton()
        set_icon(self.btn_close, "x", "text_muted")
        self.btn_close.setAccessibleName("Hide this hint")
        self.btn_close.setToolTip("Hide this hint until the next step changes.")
        self.btn_close.clicked.connect(self._dismiss)
        lay.addWidget(self.btn_close)

    def set_content(self, content: tuple[str, str, str]) -> None:
        self._content = content
        text, button, self.target = content
        self.label.setText(text)
        self.button.setText(button)
        self._show(content != self._dismissed)

    def _dismiss(self) -> None:
        self._dismissed = self._content
        self._show(False)

    def _show(self, shown: bool) -> None:
        (self.holder or self).setVisible(shown)
