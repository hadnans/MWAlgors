"""Helpers shared by app.py and the controllers."""

from __future__ import annotations

from mwi_lab.gui.paths import app_settings, os_headless, remember_dir, start_dir, start_path  # noqa: F401 - re-exported
from mwi_lab.logging_config import get_logger

_log = get_logger("gui.app")  # same logger name as before the split, so log output is unchanged
