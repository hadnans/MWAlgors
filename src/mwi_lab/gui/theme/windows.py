"""Which windows carry the stylesheet.

The stylesheet is set on each window, not on the application. Every plot owns about a hundred hidden
context-menu widgets outside any window, and an application stylesheet restyles all of them: a theme
switch took 8 s that way and takes a fraction of a second this way. Those menus are styled when they open.
Windows with a parent inherit from it; a window without one must call `style_window`.
"""

from __future__ import annotations

import weakref
from typing import Any

from PySide6.QtWidgets import QMenu, QWidget
from shiboken6 import isValid

_sheet = ""
_windows: list[weakref.ref[Any]] = []


def set_sheet(sheet: str) -> None:
    """Use `sheet` for every window registered so far and from now on."""
    global _sheet
    _sheet = sheet
    alive = [ref for ref in _windows if (w := ref()) is not None and isValid(w)]
    _windows[:] = alive
    for ref in alive:
        ref().setStyleSheet(sheet)


def style_window(window: QWidget) -> None:
    """Give a window without a parent the theme, now and after each theme change."""
    if all(ref() is not window for ref in _windows):
        _windows.append(weakref.ref(window))
    window.setStyleSheet(_sheet)


def style_menu_on_open(menu: QMenu | None) -> None:
    """Style a menu that belongs to no window the next time it opens in another theme."""
    if menu is None or menu.property("styledOnOpen"):
        return
    menu.setProperty("styledOnOpen", True)
    ref = weakref.ref(menu)

    def refresh() -> None:
        target = ref()
        if target is not None and target.styleSheet() != _sheet:
            target.setStyleSheet(_sheet)

    menu.aboutToShow.connect(refresh)
