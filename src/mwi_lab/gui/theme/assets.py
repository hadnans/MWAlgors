"""Arrow, tick and message images for the stylesheet.

QSS draws these only from files, and they must match the theme, so they are written once per
process to a temporary folder that is removed on exit.
"""

from __future__ import annotations

import tempfile
from functools import lru_cache
from pathlib import Path

_ICONS = Path(__file__).resolve().parent.parent / "resources" / "icons"
_PATHS = {
    "down": "M4 6l4 4 4-4",
    "up": "M4 10l4-4 4 4",
    "right": "M6 4l4 4-4 4",
    "check": "M3.5 8.5l3 3 6-7",
    "dash": "M4 8h8",
}


@lru_cache(maxsize=1)
def _folder() -> tempfile.TemporaryDirectory:  # type: ignore[type-arg]
    return tempfile.TemporaryDirectory(prefix="mwi_lab_qss_", ignore_cleanup_errors=True)


@lru_cache(maxsize=64)
def icon_url(name: str, color: str) -> str:
    """`url("...")` of an icon of the set drawn in `color`."""
    path = Path(_folder().name) / f"{name}_{color.lstrip('#')}.svg"
    path.write_text((_ICONS / f"{name}.svg").read_text(encoding="utf-8").replace("currentColor", color), encoding="utf-8")
    return f'url("{path.as_posix()}")'


@lru_cache(maxsize=64)
def asset_url(shape: str, color: str) -> str:
    """`url("...")` of `shape` drawn in `color`."""
    path = Path(_folder().name) / f"{shape}_{color.lstrip('#')}.svg"
    path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 16 16" fill="none" '
        f'stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        f'<path d="{_PATHS[shape]}"/></svg>',
        encoding="utf-8",
    )
    return f'url("{path.as_posix()}")'
