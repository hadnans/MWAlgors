"""PyQtGraph plot re-theming."""

from __future__ import annotations

import pyqtgraph as pg
from PySide6.QtWidgets import QWidget

from .active import readable
from .tokens import PALETTES, ThemeName
from .windows import style_menu_on_open


def style_plot_widget(plot: pg.PlotWidget | pg.GraphicsLayoutWidget, theme: ThemeName) -> None:
    """Update an existing PyQtGraph PlotWidget or GraphicsLayoutWidget's colors."""
    c = PALETTES[theme]
    plot.setBackground(c["plot_bg"])
    if isinstance(plot, pg.PlotWidget):
        plots = [plot.getPlotItem()]
    else:
        plots = [it for it in plot.ci.items if isinstance(it, pg.PlotItem)]
    for curve in getattr(plot, "_curves", {}).values():  # MarkerPlotWidget: data colours follow the theme too
        pen = pg.mkPen(curve.item.opts["pen"])
        pen.setColor(pg.mkColor(readable(curve.color)))
        curve.item.setPen(pen)
    for marker in getattr(plot, "markers", []):
        marker.set_color(marker.color)
    image_view = getattr(plot, "image_view", None)  # ImageMarkerWidget: cursor and profile curves
    if image_view is not None:
        image_view.restyle()
    scene = plot.scene()
    for bar in [it for it in scene.items() if isinstance(it, pg.ColorBarItem)] if scene is not None else []:
        bar.axis.setPen(c["plot_fg"])
        bar.axis.setTextPen(c["plot_fg"])
    for pi in plots:
        style_menu_on_open(pi.ctrlMenu)
        style_menu_on_open(pi.vb.menu)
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
            box, edge = pg.mkColor(c["plot_bg"]), pg.mkColor(c["plot_fg"])
            box.setAlpha(215)
            edge.setAlpha(60)
            legend.setBrush(pg.mkBrush(box))
            legend.setPen(pg.mkPen(edge, width=1))
            for _sample, label in legend.items:
                label.setText(label.text, color=c["plot_fg"])


def apply_plot_theme_everywhere(root_widget: QWidget, theme: ThemeName) -> None:
    """Re-theme every PyQtGraph plot widget found under `root_widget`."""
    for widget in root_widget.findChildren(pg.PlotWidget):
        style_plot_widget(widget, theme)
    for widget in root_widget.findChildren(pg.GraphicsLayoutWidget):
        style_plot_widget(widget, theme)
