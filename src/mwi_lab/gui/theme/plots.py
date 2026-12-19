"""PyQtGraph plot re-theming."""

from __future__ import annotations

import pyqtgraph as pg
from PySide6.QtWidgets import QWidget

from .tokens import PALETTES, ThemeName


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


def apply_plot_theme_everywhere(root_widget: QWidget, theme: ThemeName) -> None:
    """Re-theme every PyQtGraph plot widget found under `root_widget`."""
    for widget in root_widget.findChildren(pg.PlotWidget):
        style_plot_widget(widget, theme)
    for widget in root_widget.findChildren(pg.GraphicsLayoutWidget):
        style_plot_widget(widget, theme)
