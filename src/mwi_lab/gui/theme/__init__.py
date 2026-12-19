"""Centralized Fusion QSS theming for mwi_lab.

Single source of design tokens (`tokens.py`), QSS generation (`qss.py`),
themed SVG icons (`icons.py`) and PyQtGraph/Matplotlib re-theming
(`plots.py`). No `setStyleSheet(...)` with a literal colour outside this
package.
"""

from __future__ import annotations

import matplotlib
import pyqtgraph as pg
from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication

from . import icons
from .plots import apply_plot_theme_everywhere, style_plot_widget
from .qss import DensityName, build_qss
from .tokens import COLORBLIND_CURVE_PALETTE, PALETTES, ThemeName, TOKENS

__all__ = [
    "COLORBLIND_CURVE_PALETTE",
    "DensityName",
    "PALETTES",
    "ThemeName",
    "TOKENS",
    "apply_plot_theme_everywhere",
    "apply_theme",
    "build_qss",
    "icon",
    "icons",
    "style_plot_widget",
]

icon = icons.icon

_style_initialized = False


def apply_theme(
    app: QApplication, theme: ThemeName = "dark", density: DensityName = "comfortable"
) -> None:
    """Apply Fusion style, clean 10pt font, QSS theme, and matching PyQtGraph + Matplotlib colors."""
    global _style_initialized
    if not _style_initialized or app.style().objectName().lower() != "fusion":
        app.setStyle("Fusion")
        app.setFont(QFont("Segoe UI", TOKENS["font_size_pt"]))
        _style_initialized = True

    icons.set_theme(theme)

    c = PALETTES[theme]
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor(c["bg_window"]))
    pal.setColor(QPalette.ColorRole.WindowText, QColor(c["text"]))
    pal.setColor(QPalette.ColorRole.Base, QColor(c["bg_input"]))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor(c["bg_surface"]))
    pal.setColor(QPalette.ColorRole.Text, QColor(c["text"]))
    pal.setColor(QPalette.ColorRole.Button, QColor(c["bg_card"]))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor(c["text"]))
    pal.setColor(QPalette.ColorRole.Highlight, QColor(c["accent"]))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor(c["accent_text"]))
    app.setPalette(pal)

    app.setStyleSheet(build_qss(theme, density))
    pg.setConfigOptions(antialias=True, background=c["plot_bg"], foreground=c["plot_fg"])
    matplotlib.rcParams.update(
        {
            "figure.facecolor": c["plot_bg"],
            "axes.facecolor": c["plot_bg"],
            "axes.edgecolor": c["plot_fg"],
            "axes.labelcolor": c["plot_fg"],
            "xtick.color": c["plot_fg"],
            "ytick.color": c["plot_fg"],
            "text.color": c["plot_fg"],
        }
    )
