"""Persistent app settings and the folder each kind of file dialog starts in."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QSettings

_LAST_DIRS: dict[str, str] = {}


def app_settings() -> QSettings | None:
    """The app's persistent settings, or None when headless (tests must not touch them)."""
    if os.environ.get("QT_QPA_PLATFORM", "").lower() in ("offscreen", "minimal"):
        return None
    return QSettings("mwi_lab", "mwi_lab")


def start_dir(kind: str) -> str:
    """Folder a file dialog of this kind ("open", "save", "coordinates", "empty") should start in."""
    folder = _LAST_DIRS.get(kind, "")
    if not folder and (settings := app_settings()) is not None:
        folder = str(settings.value(f"lastDir/{kind}", "") or "")
    return folder if folder and Path(folder).is_dir() else ""


def start_path(kind: str, filename: str) -> str:
    """Suggested path for a save dialog."""
    return os.path.join(start_dir(kind), filename)


def remember_dir(kind: str, path: str) -> None:
    """Remember the folder of a chosen file or directory for the next dialog of this kind."""
    if not path:
        return
    p = Path(path)
    folder = str(p if p.is_dir() else p.parent)
    _LAST_DIRS[kind] = folder
    if (settings := app_settings()) is not None:
        settings.setValue(f"lastDir/{kind}", folder)


def os_headless() -> bool:
    """True for offscreen / minimal Qt platforms (tests, CI): never open modal dialogs there."""
    return os.environ.get("QT_QPA_PLATFORM", "").lower() in ("offscreen", "minimal")
