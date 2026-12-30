"""Global exception hooks, Qt message routing, and crash logging for mwi_lab.

No uncaught exception or Qt fatal/critical log may silently vanish:
- ``faulthandler`` writes native/segfault tracebacks to ``logs/crash.log``.
- ``sys.excepthook`` and ``threading.excepthook`` log to ``logs/mwi_lab.log`` and
  present a non-blocking ErrorDialog (with expandable traceback + Copy Details).
- ``qInstallMessageHandler`` routes Qt warnings/errors into ``logs/mwi_lab.log``.
"""

from __future__ import annotations

from pathlib import Path
from types import TracebackType
from typing import Callable, Optional, TextIO
import faulthandler
import os
import re
import sys
import threading
import traceback

from mwi_lab.logging_config import default_log_dir, get_logger

_log = get_logger("gui.errors")
_installed = False
_qt_handler_installed = False
_crash_stream: Optional[TextIO] = None
_dialog_hook: Optional[Callable[[str], None]] = None
_captured_errors: list[str] = []


def _headless() -> bool:
    return os.environ.get("QT_QPA_PLATFORM", "").lower() in ("offscreen", "minimal")


def get_captured_errors() -> list[str]:
    """Return errors captured during this session (for diagnostics & tests)."""
    return list(_captured_errors)


def clear_captured_errors() -> None:
    """Reset the in-memory captured-error list (for test isolation)."""
    _captured_errors.clear()


#: (pattern, title, plain text, action id). First match wins. An action id is a page id or a window handler.
_EXPLANATIONS: tuple[tuple[str, str, str, Optional[str]], ...] = (
    (r"contain(s)? .*invalid values|NaN/Inf", "The data has invalid values",
     "Some readings are missing or infinite (NaN). Open Validation to see which antenna pair, then export that "
     "measurement again or leave the pair out.", "data.validation"),
    (r"are all zero", "The data is empty",
     "Every reading is zero. Check that the right files were loaded, and that the empty scan is not the same file "
     "as the target scan.", None),
    (r"non-uniform frequency grid|uniformly spaced frequency", "The frequency steps are uneven",
     "This algorithm needs equal frequency steps. Use one that reads the spectrum directly, such as "
     "Backpropagation (BPA), or measure with a linear sweep.", None),
    (r"strictly ascending|single frequency", "One frequency is not enough",
     "This algorithm needs a frequency sweep. Measure several frequencies or pick another algorithm.", None),
    (r"no stable solution|invalid numbers with these settings", "These settings do not work",
     "The calculation became unstable. Reset the settings, or increase the smoothing or loading value.", None),
    (r"antenna_positions|antenna positions", "Antenna positions are missing",
     "The app does not know where the antennas are. Open Geometry and add their positions.", "imaging.geometry"),
    (r"empty scan is missing", "The empty scan does not match",
     "The empty scan lacks some antenna pairs of the target scan. Load an empty scan with the same pairs.",
     "signal.preprocessing"),
    (r"empty scan covers", "The empty scan has another band",
     "The empty scan does not cover the frequencies of the target scan. Measure or load one over the same band.",
     "signal.preprocessing"),
    (r"rotation subtraction|maps every channel|rotation-subtracted|equal spacing", "Rotation needs equal spacings",
     "Rotation subtraction needs several pairs with the same antenna spacing around a ring. "
     "Use an empty scan instead.", "signal.preprocessing"),
    (r"multistatic", "More antenna pairs are needed",
     "This algorithm needs signals between different antennas. Load such a scan or pick another algorithm.", None),
    (r"time_signals|time signals", "Time signals are needed",
     "The data must be converted to time signals first. Convert it, then run again.",
     "_on_auto_prepare_time_domain"),
    (r"memoryerror|out of memory|unable to allocate|grid too large", "Not enough memory",
     "The imaging grid is too large for this computer. Open Geometry and use fewer pixels.", "imaging.geometry"),
    (r"no such file|permission denied|unsupported .*(format|file)|could not (read|parse)|unicodedecodeerror|"
     r"no touchstone|error tokenizing", "The file could not be read",
     "The app could not read this file. Check that it exists, is not open elsewhere and is a supported format.",
     "_on_load_single_file"),
)

_ACTION_TEXT = {
    "imaging.geometry": "Open Geometry",
    "data.validation": "Open Validation",
    "signal.preprocessing": "Open Preprocessing",
    "_on_auto_prepare_time_domain": "Convert to time signals",
    "_on_load_single_file": "Open another file",
}


def action_text(action_id: str) -> str:
    return _ACTION_TEXT.get(action_id, "Open")


def explain_error(msg: str) -> tuple[str, str, Optional[str]]:
    """(title, plain words, action id or None) for an error message, without any traceback."""
    head, sep, tail = str(msg).partition("Traceback (most recent call last)")
    lines = [ln.strip() for ln in head.splitlines() if ln.strip()]
    if sep:
        lines += [ln.strip() for ln in tail.splitlines() if ln.strip()][-1:]
    text = " ".join(lines)
    for pattern, title, plain, action in _EXPLANATIONS:
        if re.search(pattern, text, re.IGNORECASE):
            return title, plain, action
    return "Something went wrong", (lines[-1] if lines else "An unknown error occurred."), None


def enable_faulthandler(log_dir: Optional[Path] = None) -> Path:
    """Enable Python faulthandler writing to ``logs/crash.log``."""
    global _crash_stream
    target_dir = Path(log_dir) if log_dir is not None else default_log_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    crash_path = target_dir / "crash.log"
    if _crash_stream is None or _crash_stream.closed:
        _crash_stream = crash_path.open("a", encoding="utf-8")
        try:
            faulthandler.enable(file=_crash_stream, all_threads=True)
        except Exception:  # noqa: BLE001 - e.g. redirected stderr in pytest
            faulthandler.enable(all_threads=True)
    return crash_path


def _create_and_show_dialog(text: str, title: str = "Unexpected Error") -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QDialog, QHBoxLayout, QLabel, QPlainTextEdit, QVBoxLayout

    app = QApplication.instance()
    if app is None:
        return
    heading, summary, _action = explain_error(text)
    if len(summary) > 320:
        summary = summary[:319] + "…"

    from mwi_lab.gui.dialog_kit import dialog_head
    from mwi_lab.gui.theme.windows import style_window
    from mwi_lab.gui.widgets import make_primary_button, make_secondary_button

    dlg = QDialog()
    style_window(dlg)
    dlg.setWindowTitle(title)
    dlg.setModal(False)
    dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    dlg.resize(600, 190)

    lay = QVBoxLayout(dlg)
    lay.setContentsMargins(16, 14, 16, 14)
    lay.setSpacing(10)
    lay.addWidget(dialog_head("alert-triangle", heading, "The app keeps running. If something looks odd afterwards, save the session and restart."))
    lbl = QLabel(summary)
    lbl.setWordWrap(True)
    lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    lay.addWidget(lbl)
    where = QLabel(f"The details are also in {default_log_dir() / 'mwi_lab.log'}.")
    where.setProperty("role", "muted")
    where.setWordWrap(True)
    lay.addWidget(where)

    tb_box = QPlainTextEdit()
    tb_box.setReadOnly(True)
    tb_box.setPlainText(text)
    tb_box.setVisible(False)
    tb_box.setMinimumHeight(180)
    lay.addWidget(tb_box, 1)

    row = QHBoxLayout()
    btn_toggle = make_secondary_button("Show details")
    btn_copy = make_secondary_button("Copy details")
    btn_close = make_primary_button("Close")
    row.addWidget(btn_toggle)
    row.addWidget(btn_copy)
    row.addStretch(1)
    row.addWidget(btn_close)
    lay.addLayout(row)

    def _toggle() -> None:
        vis = not tb_box.isVisible()
        tb_box.setVisible(vis)
        btn_toggle.setText("Hide details" if vis else "Show details")
        dlg.resize(600, 420 if vis else 190)

    def _copy() -> None:
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(text)
        btn_copy.setText("Copied")

    btn_toggle.clicked.connect(_toggle)
    btn_copy.clicked.connect(_copy)
    btn_close.clicked.connect(dlg.close)
    dlg.show()


def show_error_dialog(text: str, title: str = "Unexpected Error") -> None:
    """Thread-safe non-blocking error reporting (marshals to GUI thread if needed)."""
    _captured_errors.append(text)
    if _dialog_hook is not None:
        _dialog_hook(text)
        return
    if _headless():
        return
    try:
        from PySide6.QtCore import QMetaObject, QThread, Qt
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance()
        if app is None:
            return
        if QThread.currentThread() is app.thread():
            _create_and_show_dialog(text, title=title)
        else:
            # Marshal safely onto the GUI thread without blocking the worker
            from PySide6.QtCore import QTimer

            QTimer.singleShot(0, app, lambda: _create_and_show_dialog(text, title=title))
    except Exception:  # noqa: BLE001 - never raise from the hook itself
        pass


def report_exception(context: str, exc: BaseException) -> str:
    """Format, log, and surface an exception caught in a GUI slot or handler."""
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    msg = f"{context}: {exc}\n\n{tb}"
    _log.error("%s", msg)
    show_error_dialog(msg, title=context)
    return msg


def _excepthook(exc_type: type[BaseException], exc: BaseException, tb: Optional[TracebackType]) -> None:
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc, tb)
        return
    text = "".join(traceback.format_exception(exc_type, exc, tb))
    _log.error("Uncaught exception:\n%s", text)
    show_error_dialog(text)


def _thread_hook(args: threading.ExceptHookArgs) -> None:
    text = "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback))
    _log.error("Uncaught exception in thread %s:\n%s", getattr(args.thread, "name", "?"), text)
    show_error_dialog(text, title=f"Thread Error ({getattr(args.thread, 'name', '?')})")


#: Harmless, very frequent Qt messages (thread-timer noise from worker threads, offscreen fonts) -> DEBUG.
_QT_NOISE = ("registerTimer", "QObject::startTimer", "QObject::killTimer", "propagateSizeHints", "QFont::")
_noise_counts: dict[str, int] = {}


def _qt_message_handler(mode: object, context: object, message: str) -> None:
    from PySide6.QtCore import QtMsgType

    for pat in _QT_NOISE:
        if pat in message:
            n = _noise_counts.get(pat, 0) + 1
            _noise_counts[pat] = n
            if n in (1, 10, 100, 1000):  # keep a trace without flooding the log
                _log.debug("[Qt noise x%d] %s", n, message)
            return

    cat = getattr(context, "category", "qt")
    line = getattr(context, "line", 0)
    txt = f"[Qt:{cat}:{line}] {message}"
    if mode == QtMsgType.QtFatalMsg:
        _log.critical(txt)
        show_error_dialog(txt, title="Qt Fatal Message")
    elif mode == QtMsgType.QtCriticalMsg:
        _log.error(txt)
    elif mode == QtMsgType.QtWarningMsg:
        _log.warning(txt)
    elif mode == QtMsgType.QtInfoMsg:
        _log.info(txt)
    else:
        _log.debug(txt)


def install_qt_message_handler() -> None:
    """Route Qt warning/critical/fatal logs into ``logs/mwi_lab.log`` (idempotent)."""
    global _qt_handler_installed
    if _qt_handler_installed:
        return
    try:
        from PySide6.QtCore import qInstallMessageHandler

        qInstallMessageHandler(_qt_message_handler)
        _qt_handler_installed = True
    except Exception:  # noqa: BLE001
        pass


def install_global_excepthook(dialog_hook: Optional[Callable[[str], None]] = None) -> None:
    """Install faulthandler, sys/threading excepthooks, and Qt message handler (idempotent)."""
    global _installed, _dialog_hook
    if dialog_hook is not None:
        _dialog_hook = dialog_hook
    enable_faulthandler()
    install_qt_message_handler()
    if _installed:
        return
    sys.excepthook = _excepthook
    threading.excepthook = _thread_hook
    _installed = True
