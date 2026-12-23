"""The loading screen: real steps in order, and start-up errors are not swallowed."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from mwi_lab.gui import startup

SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.fixture()
def app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_loading_screen_opens_before_the_heavy_imports() -> None:
    code = (
        "import sys; import mwi_lab.gui.startup; "
        "print([m for m in ('numpy', 'scipy', 'pandas', 'pyqtgraph', 'matplotlib') if m in sys.modules])"
    )
    env = dict(os.environ, PYTHONPATH=str(SRC))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=60)
    assert out.stdout.strip() == "[]", out.stdout + out.stderr


def test_colours_match_the_dark_theme() -> None:
    from mwi_lab.gui.theme.tokens import PALETTES

    assert startup.COLORS.items() <= PALETTES["dark"].items()


def test_steps_reach_100_and_never_go_back(app: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    splash = startup.LoadingScreen()
    seen: list[tuple[str, int]] = []
    original = splash.set_progress

    def record(message: str, value: int) -> None:
        original(message, value)
        seen.append((message, value))

    monkeypatch.setattr(splash, "set_progress", record)
    win = startup.load_main_window(app, splash)
    values = [v for _, v in seen]
    assert values == sorted(values) and values[-1] == 100
    assert len(win.registry) > 0
    assert not splash.grab().isNull()
    splash.finish()
    win.close()


def test_import_error_reaches_the_caller(app: QApplication) -> None:
    splash = startup.LoadingScreen()
    with pytest.raises(ModuleNotFoundError):
        startup._import_in_background(["mwi_lab_no_such_module"], app, splash)


def test_closing_the_loading_screen_early_is_ignored(app: QApplication) -> None:
    splash = startup.LoadingScreen()
    splash.show()
    assert not splash.close()
    splash.finish()
    assert not splash.isVisible()
