"""One error window for panels and controllers: what happened, what to do, details folded."""

from __future__ import annotations

from PySide6.QtWidgets import QMessageBox, QWidget

from mwi_lab.gui.errors import explain_error
from mwi_lab.gui.paths import os_headless

_DO = "Try again. If it happens again, open Show Details and keep the text."


def show_problem(parent: QWidget | None, title: str, msg: str) -> None:
    if os_headless():
        return
    heading, plain, _action = explain_error(msg)
    if heading == "Something went wrong":
        heading, plain = title, f"{plain}\n{_DO}"
    box = QMessageBox(QMessageBox.Icon.Warning, title, heading, parent=parent)
    box.setInformativeText(plain)
    if msg.strip() not in plain:
        box.setDetailedText(msg)
    box.exec()
