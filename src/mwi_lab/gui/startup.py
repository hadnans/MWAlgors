"""Loading screen and start-up sequence of the desktop app.

Keep the module-level imports light (Qt and logging only): this file must be able to draw the loading
screen before NumPy, SciPy, pyqtgraph and the panels are imported, which takes most of the start-up time.
"""

from __future__ import annotations

import importlib
import math
import sys
import threading
import time
from typing import Any, Optional, Sequence

from PySide6.QtCore import QEventLoop, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import QApplication, QWidget

from mwi_lab import __version__
from mwi_lab.gui.errors import install_global_excepthook, report_exception
from mwi_lab.logging_config import configure_logging, get_logger

_log = get_logger("gui.startup")

#: (message, modules, progress in % once they are loaded). None of these may create Qt objects on import,
#: because they are imported on a worker thread to keep the loading screen moving.
LIBRARY_STEPS: tuple[tuple[str, tuple[str, ...], int], ...] = (
    ("Loading numerical libraries", ("numpy", "scipy.signal"), 30),
    ("Loading data and Touchstone support", ("pandas", "skrf"), 42),
    ("Loading machine-learning tools", ("sklearn",), 48),
)
#: Copied from the dark palette: importing mwi_lab.gui.theme would load pyqtgraph and matplotlib first.
COLORS = {
    "bg_window": "#11161D",
    "border": "#2B3647",
    "text": "#E6EDF5",
    "text_muted": "#9FB0C3",
    "accent_hover": "#14B8A6",
}
INTERFACE_DONE = 65  # the rest, up to 100 %, is the main window itself


class LoadingScreen(QWidget):
    """Frameless start-up window: title, current step and progress bar."""

    WIDTH, HEIGHT = 560, 320

    def __init__(self) -> None:
        super().__init__(None, Qt.WindowType.SplashScreen | Qt.WindowType.FramelessWindowHint)
        self.setWindowTitle("MWI Lab is starting")
        self.setFixedSize(self.WIDTH, self.HEIGHT)
        self.message = "Starting"
        self.value = 0
        self._t0 = time.monotonic()
        self._finished = False
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            self.move(screen.availableGeometry().center() - self.rect().center())

    def set_progress(self, message: str, value: int) -> None:
        """Show a step. Paints at once, so it also works while the GUI thread is busy."""
        self.message = message
        self.value = max(self.value, min(100, int(value)))
        self.setAccessibleDescription(f"{message}, {self.value} %")
        self.repaint()

    def finish(self) -> None:
        self._finished = True
        self.close()

    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        # Alt+F4 here would quit the app halfway through its imports.
        event.setAccepted(self._finished)

    def paintEvent(self, _event: Any) -> None:  # noqa: N802 - Qt API
        c = COLORS
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(c["bg_window"]))
        self._paint_array(p, c)

        def text(x: float, y: float, w: float, px: int, color: str, s: str, bold: bool = False,
                 align: Qt.AlignmentFlag = Qt.AlignmentFlag.AlignLeft) -> None:
            font = QFont("Segoe UI")
            font.setPixelSize(px)
            font.setBold(bold)
            p.setFont(font)
            p.setPen(QColor(c[color]))
            p.drawText(QRectF(x, y, w, px * 1.6), align | Qt.AlignmentFlag.AlignVCenter, s)

        text(32, 88, 300, 34, "text", "MWI Lab", bold=True)
        text(32, 142, 300, 14, "text_muted", "Microwave Imaging & Sensing")
        text(32, 163, 300, 14, "text_muted", "Analysis Laboratory")
        text(32, 251, 420, 13, "text", self.message)
        text(self.WIDTH - 132, 251, 100, 13, "text_muted", f"v{__version__}", align=Qt.AlignmentFlag.AlignRight)

        bar = QRectF(32, 282, self.WIDTH - 64, 4)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(c["border"]))
        p.drawRoundedRect(bar, 2, 2)
        if self.value:
            p.setBrush(QColor(c["accent_hover"]))
            p.drawRoundedRect(QRectF(bar.x(), bar.y(), bar.width() * self.value / 100, bar.height()), 2, 2)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(c["border"]), 1))
        p.drawRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5))
        p.end()

    def _paint_array(self, p: QPainter, c: dict[str, str]) -> None:
        """A ring of antennas around a target, with waves travelling out from the target."""
        centre, radius, n = QPointF(430, 132), 82.0, 16
        p.setBrush(Qt.BrushStyle.NoBrush)
        phase = ((time.monotonic() - self._t0) / 2.4) % 1.0
        for k in range(3):
            frac = (phase + k / 3) % 1.0
            wave = QColor(c["accent_hover"])
            wave.setAlphaF(0.75 * (1.0 - frac))
            p.setPen(QPen(wave, 1.6))
            r = 9 + frac * (radius - 18)
            p.drawEllipse(centre, r, r)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(c["text_muted"]))
        for i in range(n):
            a = 2 * math.pi * i / n
            p.drawEllipse(centre + QPointF(radius * math.cos(a), radius * math.sin(a)), 3.2, 3.2)
        p.setBrush(QColor(c["accent_hover"]))
        p.drawEllipse(centre, 6, 6)


def _import_in_background(modules: Sequence[str], app: QApplication, splash: LoadingScreen) -> None:
    """Import on a worker thread while the loading screen keeps repainting. Re-raises import errors here."""
    errors: list[BaseException] = []

    def _work() -> None:
        try:
            for name in modules:
                importlib.import_module(name)
        except BaseException as exc:  # noqa: BLE001 - handed to the GUI thread below
            errors.append(exc)

    worker = threading.Thread(target=_work, name="startup-imports", daemon=True)
    worker.start()
    while worker.is_alive():
        worker.join(0.03)
        splash.update()
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 10)
    if errors:
        raise errors[0]


def _close_exe_splash() -> None:
    """The packaged exe shows a still picture while it unpacks; ours replaces it."""
    if not getattr(sys, "frozen", False):
        return
    try:
        import pyi_splash

        pyi_splash.close()
    except Exception as exc:  # noqa: BLE001 - only cosmetic, must not stop the app
        _log.warning("Could not close the unpacking picture: %s", exc)


def load_main_window(app: QApplication, splash: LoadingScreen) -> Any:
    """Import everything the app needs and build the main window, reporting each step."""
    done = splash.value
    for message, modules, after in LIBRARY_STEPS:
        splash.set_progress(message, done)
        _import_in_background(modules, app, splash)
        done = after
    splash.set_progress("Loading plots and panels", done)
    from mwi_lab.gui.app import MWILabMainWindow  # GUI thread: pyqtgraph sets up Qt on import
    from mwi_lab.gui.shell import LayoutStore

    def _window_step(message: str, fraction: float) -> None:
        splash.set_progress(message, round(INTERFACE_DONE + fraction * (100 - INTERFACE_DONE)))

    return MWILabMainWindow(initial_theme=LayoutStore().theme(), on_progress=_window_step)


def launch_gui(argv: Optional[list[str]] = None) -> int:
    started = time.perf_counter()
    log_path = configure_logging()
    install_global_excepthook()
    _log.info("Launching mwi_lab GUI v%s (log: %s)", __version__, log_path)
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(argv or sys.argv)
    splash = LoadingScreen()
    splash.show()
    app.processEvents()
    _close_exe_splash()
    try:
        win = load_main_window(app, splash)
    except Exception as exc:  # noqa: BLE001 - tell the user instead of vanishing
        report_exception("MWI Lab could not start", exc)
        splash.finish()
        if any(w.isVisible() for w in app.topLevelWidgets()):
            app.exec()  # until the error window is dismissed
        return 1
    win.show()
    splash.finish()

    from mwi_lab.algorithms.registry import DISCOVERY_ERRORS

    _log.info("Ready in %.1f s: %d algorithms, %d failed to load",
              time.perf_counter() - started, len(win.registry), len(DISCOVERY_ERRORS))
    return app.exec()
