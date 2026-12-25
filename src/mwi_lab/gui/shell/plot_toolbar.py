"""PlotToolbar: one compact action strip for every plot (Phase 7).

The strip only *calls* existing widget methods (`autoRange`, `add_marker`,
`auto_peak_search`, `enable_region_selection`, `PlotDetachController`, ...).
It is duck-typed so `gui/plotting.py` never has to import this module at load time.
Styling comes from the theme (`QToolButton#PlotCornerBtn`), so it follows all themes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

from PySide6.QtCore import QSize
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QMenu,
    QToolButton,
    QWidget,
)

from mwi_lab.gui.paths import remember_dir, start_path
from mwi_lab.gui.theme import set_icon

# Width reserved at the right edge for PlotDetachController's own corner buttons.
_CORNER_RESERVED_PX = 66


#: Hidden first when the plot is too narrow for the whole strip; all of them are in the right-click menu or have a key.
_HIDE_ORDER = ("linkx", "region", "copy", "freeze", "refresh", "peak", "legend", "marker", "crosshair", "export")


def dress_plot_button(btn: QToolButton, icon_name: str, tip: str) -> None:
    """The one look of every small button on a plot."""
    btn.setObjectName("PlotCornerBtn")
    set_icon(btn, icon_name, "text_muted", "accent_fg")
    btn.setIconSize(QSize(14, 14))
    btn.setToolTip(tip)
    btn.setAccessibleName(tip)
    btn.setFixedSize(24, 22)


class PlotToolbar(QFrame):
    """Icon strip attached to the top-right corner of a plot widget.

    `plot` is a `MarkerPlotWidget` (all actions) or an `ImageMarkerWidget`
    (view / copy / export / pop-out subset). With `overlay=False` the strip is a
    normal child widget the caller places in a layout.
    """

    def __init__(self, plot: Any, overlay: bool = True) -> None:
        super().__init__(plot)
        self.plot = plot
        self._overlay = overlay
        self.buttons: dict[str, QToolButton] = {}
        self._refresh_cb: Optional[Callable[[], None]] = None
        self.setObjectName("PlotToolbar")

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)

        is_marker = hasattr(plot, "add_marker")
        self._add("refresh", "refresh-cw", "Refresh graph from latest data/settings (without re-running)", self._refresh_plot)
        self._add("autorange", "scan", "Auto-range (reset zoom)", self._auto_range)
        if is_marker:
            self._add("crosshair", "crosshair", "Crosshair (C)", self._toggle_crosshair, checkable=True)
            self._add("marker", "map-pin", "Add marker (M)", lambda: plot.add_marker(snap=plot.snap_to_samples))
            self._add("freeze", "lock", "Freeze / lock markers (L)", self._toggle_freeze_markers, checkable=True)
            self._add("peak", "mountain", "Peak search (max 3)", lambda: plot.auto_peak_search(3, kind="max"))
            self._add("region", "region", "Shaded region selector", self._toggle_region, checkable=True)
            self._add("linkx", "link-2", "Sync markers with linked plots", self._toggle_link, checkable=True)
            self._add_legend_button()
        self._add("copy", "copy", "Copy plot image to clipboard", self.copy_image)
        self._add_export_button(is_marker)
        if not overlay:
            self._add("pop", "external-link", "Pop out plot", lambda: self._detach_call("toggle_detach"))
            self._add("fullscreen", "maximize", "Fullscreen plot (F11)", lambda: self._detach_call("toggle_fullscreen"))

        self._stashed_links: list[Any] = []
        self.sync_state()
        if overlay:
            self.reposition()
            self.raise_()

    # ---- construction helpers ----
    def _add(
        self, key: str, icon_name: str, tip: str, fn: Callable[[], None], checkable: bool = False
    ) -> QToolButton:
        btn = QToolButton(self)
        dress_plot_button(btn, icon_name, tip)
        btn.setCheckable(checkable)
        btn.setAutoRaise(False)
        btn.clicked.connect(lambda _checked=False, f=fn: f())
        self.layout().addWidget(btn)
        self.buttons[key] = btn
        return btn

    def _add_legend_button(self) -> None:
        btn = QToolButton(self)
        dress_plot_button(btn, "list", "Legend: place it, float it or hide it")
        btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(btn)
        menu.addAction("Float Legend (Independent Window)", lambda: self.plot.float_legend())
        menu.addSeparator()
        menu.addAction("Where it covers least", lambda: self.plot.set_legend_position("auto"))
        menu.addAction("Dock Top-Right", lambda: self.plot.set_legend_position("top-right"))
        menu.addAction("Dock Top-Left", lambda: self.plot.set_legend_position("top-left"))
        menu.addAction("Dock Bottom-Right", lambda: self.plot.set_legend_position("bottom-right"))
        menu.addAction("Dock Bottom-Left", lambda: self.plot.set_legend_position("bottom-left"))
        menu.addSeparator()
        menu.addAction("Hide Legend", lambda: self.plot.set_legend_position("hidden"))
        btn.setMenu(menu)
        self.layout().addWidget(btn)
        self.buttons["legend"] = btn

    def _add_export_button(self, with_csv: bool) -> None:
        btn = QToolButton(self)
        dress_plot_button(btn, "download", "Export plot (PNG / SVG" + (" / CSV)" if with_csv else ")"))
        btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(btn)
        menu.addAction("Export PNG...", lambda: self.export_to("png"))
        menu.addAction("Export SVG...", lambda: self.export_to("svg"))
        if with_csv:
            menu.addAction("Export CSV...", lambda: self.export_to("csv"))
        btn.setMenu(menu)
        self.layout().addWidget(btn)
        self.buttons["export"] = btn

    # ---- geometry ----
    def reposition(self) -> None:
        """Dock the strip left of the detach controller's corner buttons."""
        if not self._overlay:
            return
        w = self.plot.width()
        if w < 120:
            return
        pi = getattr(self.plot, "plotItem", None)
        title = getattr(pi, "titleLabel", None)
        titled = title is not None and title.isVisible()
        if titled:
            title.setAttr("justify", "left")
        room = w - _CORNER_RESERVED_PX - 8 - (min(w // 2, int(title.boundingRect().width()) + 50) if titled else 0)
        step = 24 + self.layout().spacing()
        fits = max(1, room // step)
        extra = len(self.buttons) - fits
        hidden = set([k for k in _HIDE_ORDER if k in self.buttons][:extra]) if extra > 0 else set()
        for key, btn in self.buttons.items():
            btn.setVisible(key not in hidden)
        if pi is not None:  # a row of its own above the curves, unless a title gives one
            top = 1 if titled else 25
            margins = pi.layout.getContentsMargins()
            if margins[1] != top:
                pi.layout.setContentsMargins(margins[0], top, margins[2], margins[3])
        self.adjustSize()
        self.move(max(0, w - _CORNER_RESERVED_PX - self.width() - 2), 2)
        self.raise_()

    # ---- state sync ----
    def sync_state(self) -> None:
        """Refresh checkable buttons from the plot's current state."""
        p = self.plot
        if "crosshair" in self.buttons:
            self.buttons["crosshair"].setChecked(bool(getattr(p, "crosshair_enabled", False)))
            if "freeze" in self.buttons:
                self.buttons["freeze"].setChecked(bool(getattr(p, "markers_frozen", False)))
            self.buttons["region"].setChecked(getattr(p, "_region", None) is not None)
            has_links = bool(getattr(p, "_linked_plots", [])) or bool(self._stashed_links)
            self.buttons["linkx"].setEnabled(has_links)
            self.buttons["linkx"].setChecked(bool(getattr(p, "_linked_plots", [])))

    def set_refresh_callback(self, fn: Optional[Callable[[], None]]) -> None:
        """Register a callback invoked when the user clicks Refresh."""
        self._refresh_cb = fn

    # ---- actions (delegate to existing widget methods) ----
    def _refresh_plot(self) -> None:
        if self._refresh_cb is not None:
            self._refresh_cb()
        elif hasattr(self.plot, "refresh_plot"):
            self.plot.refresh_plot()
        else:
            self._auto_range()
            self.plot.update()
        self.sync_state()

    def _auto_range(self) -> None:
        p = self.plot
        if hasattr(p, "autoRange"):
            p.autoRange()
        elif hasattr(p, "plot_img"):
            p.plot_img.autoRange()

    def _toggle_freeze_markers(self) -> None:
        p = self.plot
        if hasattr(p, "toggle_markers_frozen"):
            p.toggle_markers_frozen()
        self.sync_state()

    def _toggle_crosshair(self) -> None:
        p = self.plot
        p.crosshair_enabled = not p.crosshair_enabled
        if not p.crosshair_enabled:
            p._hide_crosshair()
        self.sync_state()

    def _toggle_region(self) -> None:
        p = self.plot
        p.enable_region_selection(p._region is None)
        self.sync_state()

    def _toggle_link(self) -> None:
        p = self.plot
        if p._linked_plots:
            self._stashed_links = list(p._linked_plots)
            p._linked_plots.clear()
        else:
            p._linked_plots.extend(self._stashed_links)
            self._stashed_links = []
        self.sync_state()

    def _detach_call(self, method: str) -> None:
        getattr(self.plot._detach, method)()

    def _target_item(self) -> Any:
        p = self.plot
        return p.getPlotItem() if hasattr(p, "getPlotItem") else p.plot_img

    def copy_image(self) -> None:
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setPixmap(self.plot.grab())

    def export_to(self, kind: str, path: Optional[str] = None) -> Optional[str]:
        """Export PNG / SVG / CSV via pyqtgraph exporters (Qt file dialog when `path` is None)."""
        import pyqtgraph.exporters as pgx

        filters = {"png": "PNG (*.png)", "svg": "SVG (*.svg)", "csv": "CSV (*.csv)"}
        if path is None:
            path, _ = QFileDialog.getSaveFileName(self, f"Export {kind.upper()}", start_path("save", f"plot.{kind}"), filters[kind])
            remember_dir("save", path)
        if not path:
            return None
        item = self._target_item()
        if kind == "png":
            if hasattr(self.plot, "glw"):
                self.plot.glw.grab().save(path, "PNG")
            else:
                try:
                    pgx.ImageExporter(item).export(path)
                    if not Path(path).exists() or Path(path).stat().st_size == 0:
                        self.plot.grab().save(path, "PNG")
                except Exception:  # noqa: BLE001
                    self.plot.grab().save(path, "PNG")
        elif kind == "svg":
            pgx.SVGExporter(item).export(path)
        else:
            pgx.CSVExporter(item).export(path)
        return str(Path(path))


def install_plot_toolbar(plot: QWidget, overlay: bool = True) -> PlotToolbar:
    """Create a `PlotToolbar` for `plot`, keep it docked on resize, and stash it as `plot.plot_toolbar`."""
    tb = PlotToolbar(plot, overlay=overlay)
    plot.plot_toolbar = tb  # type: ignore[attr-defined]
    return tb
