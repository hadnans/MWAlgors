"""One autosave file in the app data folder, so a crash does not lose work. Off when headless."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QObject, QStandardPaths, QTimer

from mwi_lab.gui.session import write_payload
from mwi_lab.logging_config import get_logger

_log = get_logger("gui.autosave")
DELAY_MS = 30_000


class Autosave(QObject):
    def __init__(self, collect: Callable[[], Any], enabled: bool, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.enabled = enabled
        self._collect = collect
        self._thread: threading.Thread | None = None
        base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation)
        self.path = Path(base or Path.home() / ".mwi_lab") / "autosave.mwisession"
        self.recovered = self.path.with_name("recovered.mwisession")
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(DELAY_MS)
        self._timer.timeout.connect(self.save_now)
        if enabled:
            try:  # keep the file of a crashed run out of the way of this run's autosaves
                if self.path.is_file():
                    self.path.replace(self.recovered)
            except OSError as exc:
                _log.warning("Could not keep the autosave: %s", exc)

    def has_recovery(self) -> bool:
        return self.enabled and self.recovered.is_file()

    def touch(self) -> None:
        """Something changed: save 30 s after the last change."""
        if self.enabled:
            self._timer.start()

    def save_now(self) -> None:
        if not self.enabled:
            return
        if self._thread is not None and self._thread.is_alive():
            self._timer.start()
            return
        payload = self._collect()
        if payload is None:
            return

        def _write() -> None:
            try:
                write_payload(self.path, payload)
            except Exception as exc:  # noqa: BLE001 - autosave must never disturb the user
                _log.warning("Autosave failed: %s", exc)

        self._thread = threading.Thread(target=_write, daemon=True)
        self._thread.start()

    def discard(self) -> None:
        """A normal close: the autosave is no longer needed."""
        self._timer.stop()
        if not self.enabled:
            return
        if self._thread is not None:
            self._thread.join(timeout=30.0)
        try:
            self.path.unlink(missing_ok=True)
        except OSError as exc:
            _log.warning("Could not delete the autosave: %s", exc)
