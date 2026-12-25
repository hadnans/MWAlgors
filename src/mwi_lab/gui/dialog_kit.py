"""Shared parts of the dialogs: a heading with an icon, an inline notice, key caps and one accent button."""

from __future__ import annotations

from typing import Any, Callable, Optional

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from mwi_lab.gui.theme import set_icon
from mwi_lab.gui.widgets import safe_text


class IconLabel(QLabel):
    """A label that shows an icon of the set and follows the theme."""

    def __init__(self, name: str = "", role: str = "accent_fg", size: int = 20, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._size = size
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if name:
            set_icon(self, name, role)

    def setIcon(self, icon: QIcon) -> None:  # noqa: N802 - `set_icon` calls it like a button
        self.setPixmap(icon.pixmap(QSize(self._size, self._size), self.devicePixelRatioF()))


def dialog_head(icon: str, title: str, text: str = "") -> QWidget:
    """What the dialog is for, in one line."""
    head = QWidget()
    row = QHBoxLayout(head)
    row.setContentsMargins(0, 0, 0, 4)
    row.setSpacing(12)
    badge = IconLabel(icon, size=22)
    badge.setObjectName("DialogIcon")
    badge.setFixedSize(40, 40)
    row.addWidget(badge, 0, Qt.AlignmentFlag.AlignTop)
    words = QVBoxLayout()
    words.setSpacing(1)
    lbl_title = QLabel(title)
    lbl_title.setProperty("role", "dialog_title")
    words.addWidget(lbl_title)
    if text:
        lbl_text = QLabel(text)
        lbl_text.setProperty("role", "muted")
        lbl_text.setWordWrap(True)
        words.addWidget(lbl_text)
    row.addLayout(words, 1)
    return head


class Notice(QFrame):
    """Says inside the dialog what is wrong or what will happen. Hidden while there is nothing to say."""

    _LOOK = {
        "error": ("x-circle", "error"), "warning": ("alert-triangle", "warning"),
        "success": ("check-circle", "success"), "info": ("info", "accent_fg"),
    }

    def __init__(self, parent: Optional[QWidget] = None, keep_space: bool = False) -> None:
        super().__init__(parent)
        self.setObjectName("Notice")
        self.kind = ""
        row = QHBoxLayout(self)
        row.setContentsMargins(10, 7, 10, 7)
        row.setSpacing(9)
        self.icon = IconLabel(size=18)
        self.label = QLabel("")
        self.label.setWordWrap(True)
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        row.addWidget(self.icon, 0, Qt.AlignmentFlag.AlignTop)
        row.addWidget(self.label, 1)
        if keep_space:  # the rest of the dialog stays where it is when a message comes or goes
            policy = self.sizePolicy()
            policy.setRetainSizeWhenHidden(True)
            self.setSizePolicy(policy)
        self.hide()

    def say(self, kind: str, text: str) -> None:
        """Show `text` as "error", "warning", "success" or "info"; an empty text hides the notice."""
        self.label.setText(text)
        if text and kind != self.kind:
            self.kind = kind
            set_icon(self.icon, *self._LOOK[kind])
            self.setProperty("kind", kind)
            self.style().unpolish(self)
            self.style().polish(self)
        self.setVisible(bool(text))

    def text(self) -> str:
        return self.label.text()


def dialog_buttons(
    dialog: QDialog, ok: str = "OK", cancel: str = "Cancel", on_ok: Optional[Callable[[], Any]] = None
) -> tuple[QDialogButtonBox, QPushButton]:
    """Cancel and the one action of the dialog, which is the accent button and what Enter does."""
    box = QDialogButtonBox()
    if cancel:
        other = box.addButton(safe_text(cancel), QDialogButtonBox.ButtonRole.RejectRole)
        other.setAutoDefault(False)
    btn = box.addButton(safe_text(ok), QDialogButtonBox.ButtonRole.AcceptRole)
    btn.setProperty("variant", "primary")
    btn.setDefault(True)
    box.accepted.connect(on_ok or dialog.accept)
    box.rejected.connect(dialog.reject)
    return box, btn


def key_caps(shortcut: str) -> QWidget:
    """A shortcut such as "Ctrl+Shift+S" drawn as keys."""
    host = QWidget()
    row = QHBoxLayout(host)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(4)
    for part in split_keys(shortcut):
        cap = QLabel(part)
        cap.setObjectName("KeyCap")
        cap.setAlignment(Qt.AlignmentFlag.AlignCenter)
        row.addWidget(cap)
    return host


def split_keys(shortcut: str) -> list[str]:
    """ "Ctrl++" is Ctrl and the plus key, "Ctrl+K" is Ctrl and K. """
    parts = shortcut.split("+")
    if len(parts) > 1 and parts[-1] == "" and parts[-2] == "":
        parts = [*parts[:-2], "+"]
    return [p for p in parts if p]


def dialog_card(title: str = "") -> tuple[QFrame, QVBoxLayout]:
    """A bordered area of a dialog with an optional heading."""
    card = QFrame()
    card.setObjectName("DialogCard")
    lay = QVBoxLayout(card)
    lay.setContentsMargins(14, 11, 14, 13)
    lay.setSpacing(8)
    if title:
        lbl = QLabel(title)
        lbl.setProperty("role", "card_title")
        lay.addWidget(lbl)
    return card, lay
