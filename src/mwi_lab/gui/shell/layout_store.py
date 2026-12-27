"""`QSettings` persistence of window geometry, dock state, theme, density and
the last active workspace (Phase 3). Restore is skipped under
`os_headless()` so offscreen test runs stay deterministic.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QMainWindow

from mwi_lab.gui.paths import os_headless as _os_headless
from mwi_lab.gui.theme.tokens import PALETTES

_ORG = "mwi_lab"
_APP = "mwi_lab"
STATE_VERSION = 4  # raise it when the default layout changes: older saved dock layouts are then ignored


class LayoutStore:
    """Thin wrapper over one `QSettings("mwi_lab", "mwi_lab")` instance."""

    def __init__(self) -> None:
        self._settings = QSettings(_ORG, _APP)

    def theme(self) -> str:
        """Theme of the last session; dark when there is none, and always dark when headless."""
        saved = "" if _os_headless() else str(self._settings.value("theme", "") or "")
        return saved if saved in PALETTES else "dark"

    def simple_mode(self) -> bool:
        """Only Home, Data, Picture and Report in the left bar. The first start is simple; headless never is."""
        return not _os_headless() and str(self._settings.value("mode", "simple")) == "simple"

    def set_simple_mode(self, simple: bool) -> None:
        if not _os_headless():
            self._settings.setValue("mode", "simple" if simple else "all")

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
