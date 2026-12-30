"""Theme-aware SVG icon loading.

Bundled Lucide icons (ISC licence, see resources/icons/LICENSE-lucide.txt)
use `stroke="currentColor"`. `icon()` substitutes the palette colour for
`currentColor`, rasterises through `QSvgRenderer` and caches the result.
"""

from __future__ import annotations

import weakref
from functools import lru_cache
from pathlib import Path
from typing import Any

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from shiboken6 import isValid

from . import active
from .tokens import PALETTES, ThemeName

_SHARPNESS = 3  # drawn larger than shown, so icons stay sharp on scaled displays
_ICONS_DIR = Path(__file__).resolve().parent.parent / "resources" / "icons"

#: Buttons and actions whose icon follows the theme: (weak reference, name, role, role when checked).
_bound: list[tuple[weakref.ref[Any], str, str, str]] = []


def set_theme(theme: ThemeName) -> None:
    """Switch the active theme and recolour every icon set with `set_icon`."""
    active.set_current(theme)
    _render_pixmap.cache_clear()
    alive = []
    for entry in _bound:
        target = entry[0]()
        if target is not None and isValid(target):
            target.setIcon(_build(*entry[1:]))
            alive.append(entry)
    _bound[:] = alive


def _color_for_role(theme: ThemeName, role: str) -> str:
    palette = PALETTES[theme]
    return palette.get(role, palette["text"])


@lru_cache(maxsize=512)
def _render_pixmap(name: str, role: str, size: int, theme: ThemeName) -> QPixmap:
    svg_path = _ICONS_DIR / f"{name}.svg"
    markup = svg_path.read_text(encoding="utf-8")
    color = _color_for_role(theme, role)
    markup = markup.replace("currentColor", color)

    renderer = QSvgRenderer(QByteArray(markup.encode("utf-8")))
    pixmap = QPixmap(QSize(size, size) * _SHARPNESS)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    renderer.render(painter)
    painter.end()
    pixmap.setDevicePixelRatio(_SHARPNESS)
    return pixmap


def _build(name: str, role: str, checked_role: str, size: int = 18) -> QIcon:
    theme = active.current()
    out = QIcon()
    for state, state_role in ((QIcon.State.Off, role), (QIcon.State.On, checked_role or role)):
        out.addPixmap(_render_pixmap(name, state_role, size, theme), QIcon.Mode.Normal, state)
        out.addPixmap(_render_pixmap(name, "text_disabled", size, theme), QIcon.Mode.Disabled, state)
    return out


def icon(name: str, role: str = "text", size: int = 18) -> QIcon:
    """Return a `QIcon` for a bundled Lucide icon, recoloured for the active theme."""
    return _build(name, role, "", size)


def set_icon(target: Any, name: str, role: str = "text", checked_role: str = "") -> None:
    """Give a button or action an icon that is recoloured when the theme changes."""
    _bound[:] = [e for e in _bound if e[0]() is not target]
    _bound.append((weakref.ref(target), name, role, checked_role))
    target.setIcon(_build(name, role, checked_role))


def available_icons() -> list[str]:
    """List the bundled icon names (without the `.svg` suffix)."""
    return sorted(p.stem for p in _ICONS_DIR.glob("*.svg"))
