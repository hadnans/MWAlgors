"""Enter starts a computation; its button then says how long it took."""

from __future__ import annotations

from typing import Any, Sequence

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QAbstractButton, QStackedWidget


def enter_runs(button: QAbstractButton) -> None:
    """Enter anywhere on the button's page or tab presses it. Esc (the Cancel action) stops it."""
    page: Any = button
    while page.parentWidget() is not None and not isinstance(page.parentWidget(), QStackedWidget):
        page = page.parentWidget()
    for key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
        shortcut = QShortcut(QKeySequence(key), page)
        shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        shortcut.activated.connect(button.click)


def note_run_time(widgets: Sequence[Any] | None, seconds: float) -> None:
    """Keep the tooltip and add how long the last run took."""
    for button in widgets or ():
        if isinstance(button, QAbstractButton):
            tip = button.toolTip().split("\nLast run:")[0]
            button.setToolTip(f"{tip}\nLast run: {seconds:.1f} s.")
