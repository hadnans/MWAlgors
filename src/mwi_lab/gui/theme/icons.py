"""Theme-aware SVG icon loading.

Bundled Lucide icons (ISC licence, see resources/icons/LICENSE-lucide.txt)
use `stroke="currentColor"`. `icon()` substitutes the palette colour for
`currentColor`, rasterises through `QSvgRenderer` and caches the result.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from .tokens import PALETTES, ThemeName

_ICONS_DIR = Path(__file__).resolve().parent.parent / "resources" / "icons"

_current_theme: ThemeName = "dark"


def set_theme(theme: ThemeName) -> None:
    """Record the active theme so `icon()` can resolve role colours without it."""
    global _current_theme
    _current_theme = theme
    _render_pixmap.cache_clear()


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
    pixmap = QPixmap(QSize(size, size))
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    renderer.render(painter)
    painter.end()
    return pixmap


def icon(name: str, role: str = "text", size: int = 18) -> QIcon:
    """Return a `QIcon` for a bundled Lucide icon, recoloured for the active theme."""
    pixmap = _render_pixmap(name, role, size, _current_theme)
    return QIcon(pixmap)


def available_icons() -> list[str]:
    """List the bundled icon names (without the `.svg` suffix)."""
    return sorted(p.stem for p in _ICONS_DIR.glob("*.svg"))
