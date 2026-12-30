"""A drop-down that shows plain names while the code keeps reading and setting the internal keys."""

from __future__ import annotations

from typing import Any, Iterable

from PySide6.QtWidgets import QComboBox

from mwi_lab.gui.words import nice_name


class KeyCombo(QComboBox):
    def addItems(self, keys: Iterable[str]) -> None:  # noqa: N802 - Qt API
        for key in keys:
            self.addItem(nice_name(key), str(key))

    def currentText(self) -> str:  # noqa: N802 - Qt API
        key = self.currentData()
        return key if isinstance(key, str) else super().currentText()

    def findText(self, text: str, *flags: Any) -> int:  # noqa: N802 - Qt API
        at = self.findData(text)
        return at if at >= 0 else super().findText(text, *flags)

    def setCurrentText(self, text: str) -> None:  # noqa: N802 - Qt API
        at = self.findText(text)
        if at >= 0:
            self.setCurrentIndex(at)
        else:
            super().setCurrentText(text)
