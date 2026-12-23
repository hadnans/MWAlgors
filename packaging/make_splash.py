"""Redraw packaging/splash.png, the still picture the exe shows while it unpacks.

    .venv\\Scripts\\python.exe packaging\\make_splash.py

Run it after changing the look of ``mwi_lab.gui.startup.LoadingScreen``.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from mwi_lab.gui.startup import LoadingScreen  # noqa: E402

app = QApplication([])
screen = LoadingScreen()
screen.message = "Unpacking"
image = QImage(screen.size(), QImage.Format.Format_RGB32)
screen.render(image)
if not image.save(str(ROOT / "packaging" / "splash.png")):
    raise SystemExit("Could not write packaging/splash.png")
