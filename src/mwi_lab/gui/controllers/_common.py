"""Helpers shared by app.py and the controllers."""

from __future__ import annotations

import os

from mwi_lab.gui.paths import app_settings, remember_dir, start_dir, start_path  # noqa: F401 - re-exported
from mwi_lab.logging_config import get_logger

_log = get_logger("gui.app")  # same logger name as before the split, so log output is unchanged


def os_headless() -> bool:
    """True for offscreen / minimal Qt platforms (tests, CI): never open modal dialogs there."""
    return os.environ.get("QT_QPA_PLATFORM", "").lower() in ("offscreen", "minimal")
