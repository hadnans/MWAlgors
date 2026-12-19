"""Centralized Dark & Light scientific Fusion QSS theming for mwi_lab.

Single source of design tokens: colours, 8 px spacing, 6 px radii, semantic
success/warn/error tokens, colour-blind-safe curve palette, and live
PyQtGraph + Matplotlib re-theming. No inline setStyleSheet calls outside this file.
"""

from __future__ import annotations

from typing import Literal
import matplotlib
import pyqtgraph as pg
from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication

ThemeName = Literal["dark", "light"]

TOKENS = {
    "grid_px": 8,
    "radius_px": 6,
    "font_family": '"Segoe UI", "Inter", "Arial", sans-serif',
    "mono_family": '"Consolas", "Cascadia Mono", monospace',
    "font_size_pt": 10,
}

# Colour-blind-safe Okabe-Ito curve palette
COLORBLIND_CURVE_PALETTE = [
    "#38BDF8",  # sky blue
    "#E69F00",  # orange
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#F0E442",  # yellow
    "#0072B2",  # blue
    "#D55E00",  # vermilion
    "#94A3B8",  # slate
]

PALETTES: dict[ThemeName, dict[str, str]] = {
    "dark": {
        "bg_window": "#11161D",
        "bg_surface": "#18202A",
        "bg_card": "#1D2633",
        "bg_input": "#131922",
        "bg_sidebar": "#151C25",
        "border": "#2B3647",
        "border_hover": "#3D4D63",
        "text": "#E6EDF5",
        "text_muted": "#94A3B8",
        "accent": "#0D9488",
        "accent_hover": "#14B8A6",
        "accent_pressed": "#0F766E",
        "accent_text": "#FFFFFF",
        "success": "#22C55E",
        "warning": "#F59E0B",
        "error": "#EF4444",
        "plot_bg": "#11161D",
        "plot_fg": "#E6EDF5",
        "selection_bg": "#153E3B",
        "header_bg": "#212B38",
    },
    "light": {
        "bg_window": "#F4F6F9",
        "bg_surface": "#FFFFFF",
        "bg_card": "#FFFFFF",
        "bg_input": "#F9FAFB",
        "bg_sidebar": "#EBF0F5",
        "border": "#D1D9E4",
        "border_hover": "#94A3B8",
        "text": "#0F172A",
        "text_muted": "#475569",
        "accent": "#0F766E",
        "accent_hover": "#0D9488",
        "accent_pressed": "#115E59",
        "accent_text": "#FFFFFF",
        "success": "#15803D",
        "warning": "#B45309",
        "error": "#DC2626",
        "plot_bg": "#FFFFFF",
        "plot_fg": "#0F172A",
        "selection_bg": "#CCFBF1",
        "header_bg": "#F1F5F9",
    },
}


def build_qss(theme: ThemeName) -> str:
    """Generate the complete application QSS stylesheet for the given theme."""
    c = PALETTES[theme]
    r = TOKENS["radius_px"]
    return f"""
    QMainWindow, QWidget {{
        background-color: {c['bg_window']};
        color: {c['text']};
        font-family: {TOKENS['font_family']};
        font-size: {TOKENS['font_size_pt']}pt;
    }}

    QMenuBar {{
        background-color: {c['bg_surface']};
        border-bottom: 1px solid {c['border']};
        padding: 2px 6px;
    }}
    QMenuBar::item {{
        padding: 4px 10px;
        border-radius: 4px;
    }}
    QMenuBar::item:selected {{
        background-color: {c['selection_bg']};
    }}
    QMenu {{
        background-color: {c['bg_surface']};
        border: 1px solid {c['border']};
        padding: 4px;
    }}
    QMenu::item {{
        padding: 6px 20px;
        border-radius: 4px;
    }}
    QMenu::item:selected {{
        background-color: {c['accent']};
        color: {c['accent_text']};
    }}

    QToolBar {{
        background-color: {c['bg_surface']};
        border-bottom: 1px solid {c['border']};
        spacing: 6px;
        padding: 4px 8px;
    }}

    QDockWidget {{
        titlebar-close-icon: none;
        font-weight: 600;
    }}
    QDockWidget::title {{
        background-color: {c['header_bg']};
        border-bottom: 1px solid {c['border']};
        padding: 5px 8px;
    }}

    QListWidget#SidebarNav {{
        background-color: {c['bg_sidebar']};
        border: none;
        border-right: 1px solid {c['border']};
        padding: 8px 6px;
        outline: 0;
        font-size: 10pt;
    }}
    QListWidget#SidebarNav::item {{
        padding: 8px 10px;
        margin: 2px 0px;
        border-radius: {r}px;
        color: {c['text_muted']};
    }}
    QListWidget#SidebarNav::item:hover {{
        background-color: {c['bg_card']};
        color: {c['text']};
    }}
    QListWidget#SidebarNav::item:selected {{
        background-color: {c['accent']};
        color: {c['accent_text']};
        font-weight: 600;
    }}

    QTabWidget::pane {{
        border: 1px solid {c['border']};
        border-radius: {r}px;
        background-color: {c['bg_window']};
    }}
    QTabBar::tab {{
        background-color: {c['bg_surface']};
        color: {c['text_muted']};
        border: 1px solid {c['border']};
        border-bottom: none;
        padding: 6px 14px;
        margin-right: 2px;
        border-top-left-radius: {r}px;
        border-top-right-radius: {r}px;
    }}
    QTabBar::tab:selected {{
        background-color: {c['bg_card']};
        color: {c['text']};
        font-weight: 600;
    }}

    QGroupBox {{
        background-color: {c['bg_card']};
        border: 1px solid {c['border']};
        border-radius: {r}px;
        margin-top: 14px;
        padding: 12px 12px 10px 12px;
        font-weight: 600;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        subcontrol-position: top left;
        left: 12px;
        padding: 0 6px;
        color: {c['text']};
        background-color: {c['bg_card']};
        border-radius: 4px;
    }}

    QLabel {{
        background-color: transparent;
    }}
    QLabel[role="muted"] {{
        color: {c['text_muted']};
        font-size: 9.5pt;
    }}
    QLabel[role="section_header"] {{
        font-size: 13pt;
        font-weight: 700;
        color: {c['text']};
    }}
    QLabel[role="status_pill"] {{
        background-color: {c['bg_card']};
        border: 1px solid {c['border']};
        border-radius: {r}px;
        padding: 2px 8px;
        font-size: 9pt;
    }}
    QLabel[severity="Valid"], QLabel[severity="success"] {{
        color: {c['success']};
        border-color: {c['success']};
    }}
    QLabel[severity="Warning"], QLabel[severity="warning"] {{
        color: {c['warning']};
        border-color: {c['warning']};
    }}
    QLabel[severity="Critical"], QLabel[severity="error"] {{
        color: {c['error']};
        border-color: {c['error']};
    }}

    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
        background-color: {c['bg_input']};
        color: {c['text']};
        border: 1px solid {c['border']};
        border-radius: {r}px;
        padding: 4px 8px;
        min-height: 24px;
    }}
    QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{
        border-color: {c['border_hover']};
    }}
    QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
        border: 1.5px solid {c['accent']};
    }}
    QComboBox::drop-down {{
        border: none;
        width: 22px;
    }}
    QComboBox QAbstractItemView {{
        background-color: {c['bg_surface']};
        color: {c['text']};
        selection-background-color: {c['accent']};
        selection-color: {c['accent_text']};
        border: 1px solid {c['border']};
    }}

    QPlainTextEdit, QTextEdit {{
        background-color: {c['bg_input']};
        color: {c['text']};
        border: 1px solid {c['border']};
        border-radius: {r}px;
        padding: 6px;
        font-family: {TOKENS['mono_family']};
        font-size: 9.5pt;
    }}

    QTableWidget, QListWidget {{
        background-color: {c['bg_input']};
        alternate-background-color: {c['bg_surface']};
        color: {c['text']};
        border: 1px solid {c['border']};
        border-radius: {r}px;
        gridline-color: {c['border']};
    }}
    QHeaderView::section {{
        background-color: {c['header_bg']};
        color: {c['text']};
        border: none;
        border-bottom: 1px solid {c['border']};
        border-right: 1px solid {c['border']};
        padding: 5px 8px;
        font-weight: 600;
    }}

    QPushButton {{
        background-color: transparent;
        color: {c['text']};
        border: 1px solid {c['border']};
        border-radius: {r}px;
        padding: 5px 14px;
        min-height: 26px;
        font-weight: 500;
    }}
    QPushButton:hover {{
        background-color: {c['bg_surface']};
        border-color: {c['accent']};
    }}
    QPushButton:pressed {{
        background-color: {c['selection_bg']};
    }}
    QPushButton:disabled {{
        color: {c['text_muted']};
        border-color: {c['border']};
        opacity: 0.5;
    }}

    QPushButton[variant="primary"] {{
        background-color: {c['accent']};
        color: {c['accent_text']};
        border: 1px solid {c['accent']};
        font-weight: 600;
    }}
    QPushButton[variant="primary"]:hover {{
        background-color: {c['accent_hover']};
        border-color: {c['accent_hover']};
    }}
    QPushButton[variant="primary"]:pressed {{
        background-color: {c['accent_pressed']};
    }}
    QPushButton[variant="primary"]:disabled {{
        background-color: {c['border']};
        color: {c['text_muted']};
        border-color: {c['border']};
    }}

    QPushButton[variant="danger"] {{
        background-color: transparent;
        color: {c['error']};
        border: 1px solid {c['error']};
        font-weight: 600;
    }}
    QPushButton[variant="danger"]:hover {{
        background-color: {c['error']};
        color: #FFFFFF;
    }}

    QCheckBox {{
        spacing: 8px;
        background-color: transparent;
    }}
    QCheckBox::indicator {{
        width: 16px;
        height: 16px;
        border-radius: 4px;
        border: 1px solid {c['border']};
        background-color: {c['bg_input']};
    }}
    QCheckBox::indicator:checked {{
        background-color: {c['accent']};
        border-color: {c['accent']};
    }}

    QSplitter::handle {{
        background-color: {c['border']};
        width: 2px;
        height: 2px;
    }}

    QScrollArea {{
        border: none;
        background-color: transparent;
    }}

    QStatusBar {{
        background-color: {c['bg_surface']};
        border-top: 1px solid {c['border']};
        padding: 2px 8px;
    }}
    QStatusBar::item {{
        border: none;
    }}
    QProgressBar {{
        border: 1px solid {c['border']};
        border-radius: 4px;
        background-color: {c['bg_input']};
        text-align: center;
        max-height: 14px;
    }}
    QProgressBar::chunk {{
        background-color: {c['accent']};
        border-radius: 3px;
    }}

    QToolButton#PlotCornerBtn {{
        background-color: {c['bg_card']};
        color: {c['text']};
        border: 1px solid {c['border']};
        border-radius: 4px;
        padding: 2px 6px;
        font-size: 9pt;
    }}
    QToolButton#PlotCornerBtn:hover {{
        background-color: {c['accent']};
        color: {c['accent_text']};
        border-color: {c['accent']};
    }}

    QFrame#DetachedPlaceholder {{
        background-color: {c['bg_surface']};
        border: 1px dashed {c['border_hover']};
        border-radius: {r}px;
    }}
    """


_style_initialized = False


def apply_theme(app: QApplication, theme: ThemeName = "dark") -> None:
    """Apply Fusion style, clean 10pt font, QSS theme, and matching PyQtGraph + Matplotlib colors."""
    global _style_initialized
    if not _style_initialized or app.style().objectName().lower() != "fusion":
        app.setStyle("Fusion")
        app.setFont(QFont("Segoe UI", TOKENS["font_size_pt"]))
        _style_initialized = True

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

    app.setStyleSheet(build_qss(theme))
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


def style_plot_widget(plot: pg.PlotWidget | pg.GraphicsLayoutWidget, theme: ThemeName) -> None:
    """Update an existing PyQtGraph PlotWidget or GraphicsLayoutWidget's colors."""
    c = PALETTES[theme]
    plot.setBackground(c["plot_bg"])
    if isinstance(plot, pg.PlotWidget):
        plots = [plot.getPlotItem()]
    else:
        plots = [it for it in plot.ci.items if isinstance(it, pg.PlotItem)]
    for pi in plots:
        for axis_name in ("bottom", "left", "top", "right"):
            ax = pi.getAxis(axis_name)
            ax.setPen(c["plot_fg"])
            ax.setTextPen(c["plot_fg"])
        title_txt = pi.titleLabel.text
        if title_txt:
            pi.setTitle(title_txt, color=c["plot_fg"])
        legend = getattr(pi, "legend", None)
        if legend is not None:
            legend.setLabelTextColor(c["plot_fg"])
            for _sample, label in legend.items:
                label.setText(label.text, color=c["plot_fg"])
