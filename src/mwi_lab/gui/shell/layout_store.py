"""`QSettings` persistence of window geometry, dock state, theme, density and
the last active workspace (Phase 3). Restore is skipped under
`os_headless()` so offscreen test runs stay deterministic.
"""

from __future__ import annotations

import os
from typing import Any

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QMainWindow

_ORG = "mwi_lab"
_APP = "mwi_lab"
STATE_VERSION = 3  # raise it when the default layout changes: older saved dock layouts are then ignored


def _os_headless() -> bool:
    """True for offscreen / minimal Qt platforms (tests, CI). Duplicated from
    `controllers._common.os_headless` to avoid importing the controllers
    package (and its panel/dialog imports) from `gui/shell`."""
    return os.environ.get("QT_QPA_PLATFORM", "").lower() in ("offscreen", "minimal")


class LayoutStore:
    """Thin wrapper over one `QSettings("mwi_lab", "mwi_lab")` instance."""

    def __init__(self) -> None:
        self._settings = QSettings(_ORG, _APP)

    def save(self, win: QMainWindow, theme: str, density: str, workspace_id: str) -> None:
        s = self._settings
        s.setValue("geometry", win.saveGeometry())
        s.setValue("windowState", win.saveState(STATE_VERSION))
        s.setValue("theme", theme)
        s.setValue("density", density)
        s.setValue("lastWorkspace", workspace_id)

    def restore(self, win: QMainWindow) -> dict[str, Any] | None:
        if _os_headless():
            return None
        s = self._settings
        geometry = s.value("geometry")
        if geometry is not None:
            win.restoreGeometry(geometry)
        state = s.value("windowState")
        if state is not None:
            win.restoreState(state, STATE_VERSION)
        return {
            "theme": s.value("theme"),
            "density": s.value("density"),
            "workspace_id": s.value("lastWorkspace"),
        }

    def clear(self) -> None:
        self._settings.clear()
