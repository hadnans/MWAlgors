"""The theme in use, and colours that must stay readable on it."""

from __future__ import annotations

import colorsys
from functools import lru_cache

from .tokens import PALETTES, ThemeName

_current: ThemeName = "dark"


def set_current(theme: ThemeName) -> None:
    global _current
    _current = theme


def current() -> ThemeName:
    return _current


def color(role: str) -> str:
    """Hex colour of a palette role in the theme in use."""
    return PALETTES[_current][role]


def _luminance(hex_color: str) -> float:
    def lin(v: float) -> float:
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

    r, g, b = (lin(int(hex_color[i : i + 2], 16) / 255) for i in (1, 3, 5))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    """WCAG contrast ratio of two #RRGGBB colours, 1 to 21."""
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


@lru_cache(maxsize=512)
def _readable(hex_color: str, theme: ThemeName, ratio: float) -> str:
    background = PALETTES[theme]["bg_card"]
    h, light, s = colorsys.rgb_to_hls(*(int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5)))
    step = -0.02 if _luminance(background) > 0.5 else 0.02
    out = hex_color
    while contrast(out, background) < ratio and 0.0 < light < 1.0:
        light = min(1.0, max(0.0, light + step))
        out = "#" + "".join(f"{round(v * 255):02X}" for v in colorsys.hls_to_rgb(h, light, s))
    return out


def readable(hex_color: str, ratio: float = 3.0) -> str:
    """`hex_color` with its hue kept, darkened or lightened until it stands out from the theme's cards.

    Use 3.0 for lines and symbols, 4.5 for text. Data colours are chosen once, for any theme.
    """
    return _readable(hex_color, _current, ratio)
