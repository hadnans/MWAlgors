"""Marker-enabled 1D and 2D plotting shared across the entire mwi_lab GUI.

Provides:
- ``decimate_minmax``: min/max envelope decimation keeping peaks/notches intact for >1e6 curves.
- ``MarkerPlotWidget``: PyQtGraph PlotWidget with crosshair readout (C), up to 10 draggable
  persistent markers (M / double-click) with coloured sample dots, arrow-key nudging,
  delta markers (dx, dy, slope, 1/dx time or 0.5*v*dt distance), peak/min/-3dB/Q/first-arrival
  auto-markers, shaded region selection (mean/max/RMS + Use as Gate/Crop), cross-plot linking,
  zoom/pan axis locks, and session serialization.
- ``MarkerTableWidget``: sortable table mirror of one or more ``MarkerPlotWidget`` instances
  with clipboard copy and CSV export.
- ``ImageMarkerWidget``: 2D reconstruction viewer with draggable target point marker, live X/Y
  line profile cuts, adjustable dB floor / colormap, and ground-truth vs detected peak markers.
"""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from typing import Any, Callable, Optional
import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QCursor, QFont, QFontMetrics, QKeyEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QApplication,
    QBoxLayout,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMenu,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from scipy.signal import find_peaks

from mwi_lab import C0

from mwi_lab.gui.markers import CHIP_GAP_PX, GRAB_PX, ImageCursor, Marker
from mwi_lab.gui.widgets import ElidedLabel
from mwi_lab.gui.theme import set_icon
from mwi_lab.gui.theme.active import color as role
from mwi_lab.gui.theme.active import readable
from mwi_lab.gui.paths import remember_dir, start_path

MARKER_COLORS = ["#f5c542", "#ff6b9a", "#4dd4ac", "#9c8cff", "#ff9f43", "#56ccf2", "#a3e635", "#f472b6", "#38bdf8", "#fb7185"]
# Colour-blind-safe Okabe-Ito / Tol inspired palette
CURVE_COLORS = ["#38BDF8", "#E69F00", "#009E73", "#CC79A7", "#F0E442", "#0072B2", "#D55E00", "#94A3B8"]
MAX_MARKERS = 10


def decimate_minmax(x: np.ndarray, y: np.ndarray, max_points: int = 4000) -> tuple[np.ndarray, np.ndarray]:
    """Filter non-finite values and min/max decimate large curves so rendering stays <5 ms."""
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    n = min(x_arr.size, y_arr.size)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    x_arr = x_arr[:n]
    y_arr = y_arr[:n]
    finite = np.isfinite(x_arr) & np.isfinite(y_arr)
    if not np.all(finite):
        x_arr = x_arr[finite]
        y_arr = y_arr[finite]
    n = x_arr.size
    if n <= max_points or max_points < 4:
        return x_arr, y_arr

    n_buckets = max(2, max_points // 2)
    edges = np.linspace(0, n, n_buckets + 1, dtype=np.int64)
    out_x = np.empty(n_buckets * 2, dtype=np.float64)
    out_y = np.empty(n_buckets * 2, dtype=np.float64)
    k = 0
    for i in range(n_buckets):
        a, b = int(edges[i]), int(edges[i + 1])
        if b <= a:
            continue
        seg_y = y_arr[a:b]
        i_min = a + int(np.argmin(seg_y))
        i_max = a + int(np.argmax(seg_y))
        if i_min <= i_max:
            out_x[k], out_y[k] = x_arr[i_min], y_arr[i_min]
            out_x[k + 1], out_y[k + 1] = x_arr[i_max], y_arr[i_max]
        else:
            out_x[k], out_y[k] = x_arr[i_max], y_arr[i_max]
            out_x[k + 1], out_y[k + 1] = x_arr[i_min], y_arr[i_min]
        k += 2
    return out_x[:k], out_y[:k]


def _unit_scale_to_si(unit: str) -> tuple[str, float]:
    """Return ('freq'|'time'|'dist'|'other', multiplier_to_SI)."""
    u = unit.strip().lower()
    if u == "hz":
        return "freq", 1.0
    if u == "khz":
        return "freq", 1e3
    if u == "mhz":
        return "freq", 1e6
    if u == "ghz":
        return "freq", 1e9
    if u == "s":
        return "time", 1.0
    if u == "ms":
        return "time", 1e-3
    if u == "us":
        return "time", 1e-6
    if u == "ns":
        return "time", 1e-9
    if u == "ps":
        return "time", 1e-12
    if u == "m":
        return "dist", 1.0
    if u == "mm":
        return "dist", 1e-3
    return "other", 1.0


_SI_BASE = {"freq": "Hz", "time": "s", "dist": "m"}


def format_si(value: float, unit: str = "", precision: int = 4) -> str:
    """Engineering-unit formatting: 8.74e-11 s -> '87.4 ps', 2.45e9 Hz -> '2.45 GHz', -18.6 dB -> '-18.60 dB'.

    Already-prefixed units (GHz, ns, mm) are converted to their SI base first so the prefix is chosen
    from the value itself. Non-SI units (dB, deg, %) print with fixed decimals.
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(v):
        return "—"
    u = (unit or "").strip()
    if not u:
        return f"{v:.{precision}g}"
    if u.lower() in ("db", "dbm", "dbi", "deg", "°", "%", "rad"):
        return f"{v:.2f} {u}"
    kind, scale = _unit_scale_to_si(u)
    if kind in _SI_BASE:
        return pg.siFormat(v * scale, precision=precision, suffix=_SI_BASE[kind])
    return f"{v:.{precision}g} {u}"


class FloatingLegendWindow(QFrame):
    """The legend as a lone borderless box: drag it anywhere, on or off the plot and across monitors."""

    def __init__(self, owner: "MarkerPlotWidget") -> None:
        super().__init__(owner, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint)
        self.owner = owner
        self._grab = None  # cursor offset inside the box while it is being dragged
        self.setCursor(Qt.CursorShape.SizeAllCursor)
        self.setWindowTitle(f"Legend — {owner.plot_name()}")
        self.setMinimumWidth(190)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)
        self._items_host = QWidget(self)
        self._items_lay = QVBoxLayout(self._items_host)
        self._items_lay.setContentsMargins(0, 0, 0, 0)
        self._items_lay.setSpacing(4)
        lay.addWidget(self._items_host)
        btn_dock = QPushButton("Back to the plot", self)
        btn_dock.clicked.connect(owner.dock_legend)
        lay.addWidget(btn_dock)

    def rebuild(self) -> None:
        from PySide6.QtWidgets import QCheckBox
        while self._items_lay.count():
            child = self._items_lay.takeAt(0)
            if child.widget() is not None:
                child.widget().deleteLater()
        for name, c in self.owner._curves.items():
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(6)
            swatch = QLabel("━━")
            swatch.setStyleSheet(f"color: {readable(c.color)}; font-weight: bold;")
            cb = QCheckBox(name)
            cb.setChecked(c.visible)
            cb.toggled.connect(lambda on, n=name: self.owner.set_curve_visible(n, on))
            row.addWidget(swatch)
            row.addWidget(cb, 1)
            holder = QWidget(self._items_host)
            holder.setLayout(row)
            self._items_lay.addWidget(holder)
        self.adjustSize()

    def mousePressEvent(self, ev: Any) -> None:  # noqa: N802
        if ev.button() == Qt.MouseButton.LeftButton:
            self._grab = ev.globalPosition().toPoint() - self.pos()
            ev.accept()

    def mouseMoveEvent(self, ev: Any) -> None:  # noqa: N802
        if self._grab is not None and ev.buttons() & Qt.MouseButton.LeftButton:
            self.move(ev.globalPosition().toPoint() - self._grab)
            ev.accept()

    def mouseReleaseEvent(self, ev: Any) -> None:  # noqa: N802
        self._grab = None

    def closeEvent(self, ev: Any) -> None:  # noqa: N802
        self.owner._on_floating_legend_closed()
        super().closeEvent(ev)


class LegendSample(pg.ItemSample):
    """Legend swatch: thick rounded line + the curve's symbol; a struck-out ghost when the curve is hidden."""

    def paint(self, p: Any, *args: Any) -> None:  # noqa: D401 - Qt API
        from PySide6.QtGui import QPen

        opts = self.item.opts
        p.setRenderHint(p.RenderHint.Antialiasing)
        pen = pg.mkPen(opts.get("pen"))
        col = pen.color()
        if not self.item.isVisible():
            col.setAlpha(70)
        q = QPen(col)
        q.setWidthF(3.0)
        q.setCapStyle(Qt.PenCapStyle.RoundCap)
        q.setStyle(pen.style())
        p.setPen(q)
        p.drawLine(2, 10, 18, 10)
        if not self.item.isVisible():
            q2 = QPen(pg.mkColor("#94A3B8"))
            q2.setWidthF(1.2)
            p.setPen(q2)
            p.drawLine(3, 16, 17, 4)


def short_curve_names(names: list[str]) -> dict[str, str]:
    """Drop the prefix all names share (e.g. 'dataset_name [P1->P1] S11' -> '[P1->P1] S11')."""
    if len(names) < 2:
        return {n: n for n in names}
    import os.path

    pre = os.path.commonprefix(names)
    cut = max(pre.rfind(" "), pre.rfind("_"), pre.rfind("/"))
    pre = pre[: cut + 1] if cut >= 0 else ""
    return {n: (n[len(pre):] or n) for n in names}


def _auto_legend_columns(n: int) -> int:
    return 1 if n <= 4 else (2 if n <= 10 else 3)


@dataclass
class _Curve:
    name: str
    x: np.ndarray
    y: np.ndarray
    item: pg.PlotDataItem
    color: str
    width: float = 1.8
    visible: bool = True
    _sorted: Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = field(default=None, repr=False)

    def finite_sorted(self) -> tuple[np.ndarray, np.ndarray]:
        """Finite samples in x order, kept until new data arrives (a drag asks for them on every move)."""
        if self._sorted is None or self._sorted[0] is not self.x or self._sorted[1] is not self.y:
            ok = np.isfinite(self.x) & np.isfinite(self.y)
            xs, ys = self.x[ok], self.y[ok]
            order = np.argsort(xs, kind="stable")
            self._sorted = (self.x, self.y, xs[order], ys[order])
        return self._sorted[2], self._sorted[3]


class _DetachedPlaceholder(QFrame):
    """Lightweight placeholder left in the original layout slot while a plot is popped out."""

    def __init__(self, title: str, on_dock: Callable[[], None], on_focus: Callable[[], None], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("DetachedPlaceholder")
        self.setMinimumSize(180, 120)
        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.setSpacing(8)
        lbl = QLabel(f"'{title}' is open in a floating window")
        lbl.setProperty("role", "muted")
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setWordWrap(True)
        lay.addWidget(lbl)

        row = QHBoxLayout()
        row.setSpacing(8)
        btn_focus = QPushButton("Bring to Front")
        btn_focus.clicked.connect(on_focus)
        btn_dock = QPushButton("Back to the page")
        btn_dock.setProperty("variant", "primary")
        btn_dock.clicked.connect(on_dock)
        row.addStretch(1)
        row.addWidget(btn_focus)
        row.addWidget(btn_dock)
        row.addStretch(1)
        lay.addLayout(row)


class FloatingPlotWindow(QMainWindow):
    """Independent top-level window hosting a popped-out plot (supports multi-monitor drag & F11 fullscreen)."""

    def __init__(
        self,
        title: str,
        on_dock_back: Callable[[], None],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self._on_dock_back = on_dock_back
        self._docking = False
        self.setWindowTitle(f"mwi_lab — {title}")
        self.resize(1100, 720)

        tb = QToolBar("Plot Window Controls", self)
        tb.setMovable(False)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb)

        lbl_t = QLabel(f"  {title}  ")
        lbl_t.setProperty("role", "status_pill")
        tb.addWidget(lbl_t)

        spacer = QWidget()
        spacer.setSizePolicy(spacer.sizePolicy().Policy.Expanding, spacer.sizePolicy().Policy.Preferred)
        tb.addWidget(spacer)

        self.btn_ontop = QPushButton(" Stay on top")
        self.btn_ontop.setCheckable(True)
        self.btn_ontop.setToolTip("Keep this window in front of all others.")
        set_icon(self.btn_ontop, "pin", "text", "accent_fg")
        self.btn_ontop.toggled.connect(self._toggle_on_top)
        tb.addWidget(self.btn_ontop)

        self.btn_fs = QPushButton(" Full screen")
        self.btn_fs.setCheckable(True)
        self.btn_fs.setToolTip("Fill the screen (F11). Esc goes back.")
        set_icon(self.btn_fs, "maximize", "text", "accent_fg")
        self.btn_fs.clicked.connect(self.toggle_fullscreen)
        tb.addWidget(self.btn_fs)

        self.btn_dock = QPushButton(" Back to the page")
        self.btn_dock.setProperty("variant", "primary")
        self.btn_dock.setToolTip("Close this window and put the plot back where it was.")
        set_icon(self.btn_dock, "minimize", "accent_text")
        self.btn_dock.clicked.connect(self.close)
        tb.addWidget(self.btn_dock)

    def _toggle_on_top(self, on: bool) -> None:
        was_fs = self.isFullScreen()
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, bool(on))
        if was_fs:
            self.showFullScreen()
        else:
            self.show()

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
            self.btn_fs.setChecked(False)
        else:
            self.showFullScreen()
            self.btn_fs.setChecked(True)

    def keyPressEvent(self, ev: QKeyEvent) -> None:  # noqa: N802
        if ev.key() == Qt.Key.Key_F11:
            self.toggle_fullscreen()
            ev.accept()
            return
        if ev.key() == Qt.Key.Key_Escape:
            if self.isFullScreen():
                self.showNormal()
                self.btn_fs.setChecked(False)
            else:
                self.close()
            ev.accept()
            return
        super().keyPressEvent(ev)

    def closeEvent(self, ev: Any) -> None:  # noqa: N802
        if not self._docking:
            self._docking = True
            self._on_dock_back()
        super().closeEvent(ev)


class _DragDetachButton(QToolButton):
    """Corner Pop-Out button that also supports dragging directly out of the GUI window."""

    def __init__(self, on_click: Callable[[], None], on_drag_out: Callable[[QPoint], None], parent: QWidget) -> None:
        super().__init__(parent)
        self._on_click = on_click
        self._on_drag_out = on_drag_out
        self._press_pos: Optional[QPoint] = None
        self._dragged = False

    def mousePressEvent(self, ev: Any) -> None:  # noqa: N802
        if ev.button() == Qt.MouseButton.LeftButton:
            self._press_pos = ev.globalPosition().toPoint()
            self._dragged = False
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev: Any) -> None:  # noqa: N802
        if self._press_pos is not None and not self._dragged:
            cur = ev.globalPosition().toPoint()
            if (cur - self._press_pos).manhattanLength() >= 22:
                self._dragged = True
                self._press_pos = None
                self._on_drag_out(cur)
                return
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev: Any) -> None:  # noqa: N802
        was_dragged = self._dragged
        self._press_pos = None
        self._dragged = False
        super().mouseReleaseEvent(ev)
        if not was_dragged and ev.button() == Qt.MouseButton.LeftButton and self.rect().contains(ev.position().toPoint()):
            self._on_click()


class PlotDetachController:
    """Manages popping any plot widget out into a FloatingPlotWindow (drag/click/F11) and docking it back."""

    def __init__(self, target: QWidget, title: str = "Plot", corner_buttons: bool = True) -> None:
        self.target = target
        self.title = title
        self._floating: Optional[FloatingPlotWindow] = None
        self._placeholder: Optional[_DetachedPlaceholder] = None
        self._slot_info: Optional[tuple[Any, ...]] = None
        self._btn_pop: Optional[_DragDetachButton] = None
        self._btn_fs: Optional[QToolButton] = None

        if corner_buttons:
            self._install_corner_buttons()

    def _install_corner_buttons(self) -> None:
        from mwi_lab.gui.shell.plot_toolbar import dress_plot_button  # lazy: avoids import cycle

        self._btn_pop = _DragDetachButton(self.toggle_detach, self._pop_at_cursor, self.target)
        dress_plot_button(self._btn_pop, "external-link", "Pop out plot (or drag out onto another monitor)")
        self._btn_pop.setCursor(Qt.CursorShape.SizeAllCursor)

        self._btn_fs = QToolButton(self.target)
        dress_plot_button(self._btn_fs, "maximize", "Fullscreen plot (F11)")
        self._btn_fs.clicked.connect(self.toggle_fullscreen)

        self._btn_pop.raise_()
        self._btn_fs.raise_()
        self.position_corner_buttons()

    def position_corner_buttons(self) -> None:
        if self._btn_pop is None or self._btn_fs is None:
            return
        w = self.target.width()
        if w < 80:
            return
        self._btn_fs.move(w - 32, 2)
        self._btn_pop.move(w - 58, 2)
        self._btn_fs.raise_()
        self._btn_pop.raise_()

    def is_detached(self) -> bool:
        return self._floating is not None

    def _pop_at_cursor(self, global_pos: QPoint) -> None:
        if not self.is_detached():
            self.pop_out()
        if self._floating is not None:
            self._floating.move(global_pos.x() - self._floating.width() // 2, max(0, global_pos.y() - 20))
            wh = self._floating.windowHandle()
            if wh is not None:
                try:
                    wh.startSystemMove()
                except Exception:  # noqa: BLE001
                    pass

    def pop_out(self, fullscreen: bool = False) -> None:
        if self._floating is not None:
            if fullscreen:
                self._floating.toggle_fullscreen()
            else:
                self._floating.raise_()
                self._floating.activateWindow()
            return

        parent_w = self.target.parentWidget()
        if parent_w is None:
            return
        main_win = self.target.window()
        ph = _DetachedPlaceholder(
            self.title,
            on_dock=self.dock_back,
            on_focus=lambda: (self._floating.raise_(), self._floating.activateWindow()) if self._floating else None,
            parent=parent_w,
        )

        if isinstance(parent_w, QSplitter):
            idx = parent_w.indexOf(self.target)
            sizes = parent_w.sizes()
            self._slot_info = ("splitter", parent_w, idx, sizes)
            parent_w.replaceWidget(idx, ph)
            parent_w.setSizes(sizes)
        elif isinstance(parent_w, QStackedWidget):
            idx = parent_w.indexOf(self.target)
            was_current = parent_w.currentWidget() is self.target
            self._slot_info = ("stack", parent_w, idx, was_current)
            parent_w.removeWidget(self.target)
            parent_w.insertWidget(idx, ph)
            if was_current:
                parent_w.setCurrentWidget(ph)
        else:
            lay = parent_w.layout()
            if isinstance(lay, QGridLayout):
                idx = lay.indexOf(self.target)
                if idx < 0:
                    return
                r, c, rs, cs = lay.getItemPosition(idx)
                self._slot_info = ("grid", lay, r, c, rs, cs)
                lay.removeWidget(self.target)
                lay.addWidget(ph, r, c, rs, cs)
            elif isinstance(lay, QBoxLayout):
                idx = lay.indexOf(self.target)
                if idx < 0:
                    return
                stretch = lay.stretch(idx)
                self._slot_info = ("box", lay, idx, stretch)
                lay.removeWidget(self.target)
                lay.insertWidget(idx, ph, stretch)
            else:
                return

        self._placeholder = ph
        win = FloatingPlotWindow(self.title, on_dock_back=self.dock_back, parent=main_win)
        win.setCentralWidget(self.target)
        self.target.show()
        self._floating = win
        if self._btn_pop is not None:
            set_icon(self._btn_pop, "minimize", "text_muted", "accent_fg")
            self._btn_pop.setToolTip("Dock plot back into main workspace")

        if fullscreen:
            win.showFullScreen()
            win.btn_fs.setChecked(True)
        else:
            win.show()

    def dock_back(self) -> None:
        win = self._floating
        ph = self._placeholder
        slot = self._slot_info
        self._floating = None
        self._placeholder = None
        self._slot_info = None

        if win is not None:
            win._docking = True
            win.takeCentralWidget()
        if ph is not None and slot is not None:
            kind = slot[0]
            if kind == "splitter":
                _, sp, _idx, sizes = slot
                cur_idx = sp.indexOf(ph)
                if cur_idx >= 0:
                    sp.replaceWidget(cur_idx, self.target)
                    sp.setSizes(sizes)
            elif kind == "stack":
                _, st, _idx, _cur = slot
                cur_idx = st.indexOf(ph)
                show_it = st.currentWidget() is ph
                st.removeWidget(ph)
                st.insertWidget(max(0, cur_idx), self.target)
                if show_it:
                    st.setCurrentWidget(self.target)
            elif kind == "grid":
                _, lay, r, c, rs, cs = slot
                lay.removeWidget(ph)
                lay.addWidget(self.target, r, c, rs, cs)
            elif kind == "box":
                _, lay, _idx, stretch = slot
                cur_idx = lay.indexOf(ph)
                lay.removeWidget(ph)
                lay.insertWidget(max(0, cur_idx), self.target, stretch)
            ph.deleteLater()
        self.target.show()
        if self._btn_pop is not None:
            set_icon(self._btn_pop, "external-link", "text_muted", "accent_fg")
            self._btn_pop.setToolTip("Pop out plot (or drag out onto another monitor)")
        if win is not None:
            win.close()
            win.deleteLater()

    def toggle_detach(self) -> None:
        if self.is_detached():
            self.dock_back()
        else:
            self.pop_out(fullscreen=False)

    def toggle_fullscreen(self) -> None:
        if self._floating is not None:
            self._floating.toggle_fullscreen()
        else:
            self.pop_out(fullscreen=True)


def make_plot_detachable(widget: QWidget, title: str = "Plot") -> PlotDetachController:
    """Attach Pop-Out + Drag-Out + Fullscreen (F11) controls to any QWidget plot."""
    ctrl = PlotDetachController(widget, title=title, corner_buttons=True)
    orig_resize = widget.resizeEvent

    def _wrapped_resize(ev: Any) -> None:
        orig_resize(ev)
        ctrl.position_corner_buttons()

    widget.resizeEvent = _wrapped_resize  # type: ignore[method-assign]
    widget._detach_ctrl = ctrl  # type: ignore[attr-defined]
    return ctrl


_NO_SI_PREFIX = ("dB", "GHz", "ns", "ps", "mm", "deg", "°", "%")


class MarkerPlotWidget(pg.PlotWidget):
    """Reusable PlotWidget with crosshair, persistent & auto markers, region selection, and linking."""

    markers_changed = Signal()
    cursor_readout = Signal(str)
    region_changed = Signal(float, float, dict)
    region_action_requested = Signal(str, float, float)  # ("gate"|"crop", x0, x1)
    curves_visibility_changed = Signal()

    def __init__(
        self,
        parent: Any = None,
        title: str = "",
        x_label: str = "",
        y_label: str = "",
        x_unit: str = "",
        y_unit: str = "",
        name: str = "",  # what windows and lists call the plot when a title above the curves would only repeat the card's
    ) -> None:
        super().__init__(parent=parent)
        self.x_unit, self.y_unit = x_unit, y_unit
        self._name = name
        self._title = ""
        self.velocity_m_s: float = C0
        self.snap_to_samples: bool = True
        self.crosshair_enabled: bool = True
        self.markers_frozen: bool = False
        self._floating_legend: Optional[FloatingLegendWindow] = None
        self.selected_marker_id: Optional[int] = None
        self.delta_ref_id: Optional[int] = None
        self.log_x: bool = False
        self.max_label_curves: int = 3
        self._line_width_scale: float = 1.0
        self._updating_sync: bool = False
        self._linked_plots: list[tuple["MarkerPlotWidget", Callable[[float], float]]] = []

        if title:
            self.setTitle(title)
        if x_label:
            self.setLabel("bottom", x_label, units=x_unit or None)
        if y_label:
            self.setLabel("left", y_label, units=y_unit or None)
        self.showGrid(x=True, y=True, alpha=0.25)
        fg = pg.mkColor(pg.getConfigOption("foreground"))
        bg = pg.mkColor(pg.getConfigOption("background"))
        bg.setAlpha(215)
        border = pg.mkColor(fg)
        border.setAlpha(60)
        self.legend = self.addLegend(
            offset=(-10, 10),
            labelTextColor=fg,
            labelTextSize="9pt",
            brush=pg.mkBrush(bg),
            pen=pg.mkPen(border, width=1),
            sampleType=LegendSample,
            verSpacing=-4,
            horSpacing=14,
        )
        self.legend.setToolTip("Click a swatch to hide/show its curve. Drag to pull the legend out as its own box.")
        self.legend.mouseDragEvent = self._on_legend_drag  # replaces pyqtgraph's in-plot move
        self._legend_grab = None
        self.legend.setZValue(90)
        self.legend.sigSampleClicked.connect(self._on_legend_sample_clicked)
        self.legend_position: str = "top-right"
        self._legend_auto = True  # until the user picks a corner
        self._legend_timer = QTimer(self)  # after the curves have their final range
        self._legend_timer.setSingleShot(True)
        self._legend_timer.setInterval(40)
        self._legend_timer.timeout.connect(self._find_legend_corner)
        self.legend.setVisible(False)  # shown once a curve exists

        self._curves: dict[str, _Curve] = {}
        self.markers: list[Marker] = []
        self._next_id = 1
        self._changed_timer = QTimer(self)  # while a marker is dragged, tables follow at 20 Hz and not on every move
        self._changed_timer.setSingleShot(True)
        self._changed_timer.setInterval(50)
        self._changed_timer.timeout.connect(self.markers_changed)
        self._follows_drag = False  # a linked plot is dragging this plot's marker

        # Crosshair lines + compact readout chip
        self._ch_v = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#94A3B8", width=1.0, style=Qt.PenStyle.DotLine))
        self._ch_h = pg.InfiniteLine(angle=0, movable=False, pen=pg.mkPen("#94A3B8", width=1.0, style=Qt.PenStyle.DotLine))
        self._ch_dot = pg.ScatterPlotItem(size=7, brush=pg.mkBrush("#38BDF8"), pen=pg.mkPen("#FFFFFF", width=1.0))
        self._ch_chip = pg.TextItem(anchor=(0, 1), color="#E6EDF5", fill=pg.mkBrush(17, 22, 29, 200))
        for it in (self._ch_v, self._ch_h, self._ch_dot, self._ch_chip):
            it.setZValue(50)
            it.setVisible(False)
            self.addItem(it, ignoreBounds=True)

        # Optional region selector
        self._region: Optional[pg.LinearRegionItem] = None

        self.getPlotItem().vb.sigRangeChanged.connect(self._on_range_changed)
        self.scene().sigMouseClicked.connect(self._on_scene_click)
        self.scene().sigMouseMoved.connect(self._on_mouse_moved)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._detach = PlotDetachController(self, title=name or title or x_label or "Plot", corner_buttons=True)
        self._install_menu()
        from mwi_lab.gui.shell.plot_toolbar import install_plot_toolbar  # lazy: avoids import cycle

        self.plot_toolbar = install_plot_toolbar(self, overlay=True)
        self.destroyed.connect(self._on_destroyed)

    def plot_name(self) -> str:
        return self._name or self._title or "Plot"

    def setTitle(self, title: Optional[str] = None, **args: Any) -> None:  # noqa: N802 - pyqtgraph API
        self._title = title or ""
        self.getPlotItem().setTitle(title, **args)
        self._place_toolbar()

    def setLabel(self, axis: str, text: Optional[str] = None, units: Optional[str] = None, **args: Any) -> None:  # noqa: N802
        """No 'ndB' or 'kGHz', and no '(x0.001)' beside a plain number."""
        self.getAxis(axis).enableAutoSIPrefix(bool(units) and units not in _NO_SI_PREFIX)
        if axis in ("bottom", "left"):  # markers say the unit the axis shows, also after a relabel
            setattr(self, "x_unit" if axis == "bottom" else "y_unit", units or "")
        self.getPlotItem().setLabel(axis, text=text, units=units, **args)

    def _place_toolbar(self) -> None:
        """Put the toolbar in the corner and end the title before it."""
        item = self.getPlotItem()
        if item is None or not hasattr(self, "plot_toolbar"):  # a closed plot is resized once more
            return
        label = item.titleLabel
        if self._title and label.text != self._title:
            label.setText(self._title)  # the toolbar hides buttons for a long title first
        self.plot_toolbar.reposition()
        if self._title:
            room = self.plot_toolbar.x() - max(48, self.getAxis("left").width()) - 8
            font = QFont(label.item.font())
            font.setPointSize(11)
            short = QFontMetrics(font).elidedText(self._title, Qt.TextElideMode.ElideRight, int(room))
            if 2 * len(short) < len(self._title):  # not worth reading; the axes still say what is drawn
                short = ""
            if short != self._title:
                label.setText(short)
                self.plot_toolbar.reposition()
            label.setToolTip(self._title if short != self._title else "")

    def set_hint(self, text: str) -> None:
        """The sentence shown while the plot has no curve."""
        self._hint_text = text
        self._show_hint()

    def _show_hint(self) -> None:
        hint = getattr(self, "lbl_empty", None)
        if hint is None:
            hint = self.lbl_empty = QLabel(self)
            hint.setProperty("role", "muted")
            hint.setWordWrap(True)
            hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
            hint.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        hint.setText(getattr(self, "_hint_text", "Nothing to show yet."))
        hint.setGeometry(self.width() // 8, self.height() // 2 - 30, 3 * self.width() // 4, 60)
        hint.setVisible(not getattr(self, "_curves", None))

    def resizeEvent(self, ev: Any) -> None:  # noqa: N802 - Qt API
        self._show_hint()
        super().resizeEvent(ev)
        if hasattr(self, "_detach"):
            self._detach.position_corner_buttons()
        if hasattr(self, "plot_toolbar"):
            self._place_toolbar()
            self.plot_toolbar.sync_state()
            self._name_legend_entries()
            self._legend_timer.start()

    def close(self) -> None:
        self._legend_timer.stop()
        for m in self.markers:
            m.stop_animations()  # pyqtgraph drops the plot item here
        super().close()

    def pop_out(self, fullscreen: bool = False) -> None:
        self._detach.pop_out(fullscreen=fullscreen)

    def dock_back(self) -> None:
        self._detach.dock_back()

    def toggle_fullscreen(self) -> None:
        self._detach.toggle_fullscreen()

    def is_detached(self) -> bool:
        return self._detach.is_detached()

    def _on_destroyed(self) -> None:
        self._linked_plots.clear()
        if hasattr(self, "_detach") and self._detach._floating is not None:
            self._detach._floating.close()

    # ---- curves (reuses PlotDataItem + decimates huge arrays) ----
    def plot_curve(
        self,
        x: np.ndarray,
        y: np.ndarray,
        name: str,
        color: Optional[str] = None,
        width: float = 1.8,
        style: Any = None,
    ) -> pg.PlotDataItem:
        x_full = np.asarray(x, dtype=np.float64).ravel()
        y_full = np.asarray(y, dtype=np.float64).ravel()
        n = min(x_full.size, y_full.size)
        x_full = x_full[:n]
        y_full = y_full[:n]

        x_draw, y_draw = decimate_minmax(x_full, y_full, max_points=4000)

        existing = self._curves.get(name)
        if existing is not None:
            col = color or existing.color
            pen = pg.mkPen(readable(col), width=width * self._line_width_scale, style=style) if style is not None else pg.mkPen(readable(col), width=width * self._line_width_scale)
            existing.x = x_full
            existing.y = y_full
            existing.color = col
            existing.width = width
            existing.item.setData(x_draw, y_draw, pen=pen)
            existing.item.setVisible(existing.visible)
            self._refresh_labels()
            return existing.item

        col = color or CURVE_COLORS[len(self._curves) % len(CURVE_COLORS)]
        pen = pg.mkPen(readable(col), width=width * self._line_width_scale, style=style) if style is not None else pg.mkPen(readable(col), width=width * self._line_width_scale)
        item = self.plot(x_draw, y_draw, pen=pen, name=name)
        self._curves[name] = _Curve(name=name, x=x_full, y=y_full, item=item, color=col, width=width)
        self._show_hint()
        if self.legend is not None:
            self.legend.setColumnCount(_auto_legend_columns(len(self._curves)))
            self._name_legend_entries()
            self.legend.setVisible(self.legend_position not in ("hidden", "floating"))
            self._legend_timer.start()
        if self._floating_legend is not None:
            self._floating_legend.rebuild()
        self._refresh_labels()
        return item

    # ---- legend ----
    def _name_legend_entries(self) -> None:
        """Leave out what all names share, and the start of a name too long for the plot; its end tells curves apart."""
        if self.legend is None or not self._curves:
            return
        short = short_curve_names(list(self._curves))
        per_column = (self.width() - 110) / _auto_legend_columns(len(self._curves)) - 40  # without the axis and the swatch
        limit = max(10, int(per_column / QFontMetrics(QFont(self.font().family(), 9)).averageCharWidth()))
        changed = False
        for sample, label in self.legend.items:
            name = next((n for n, c in self._curves.items() if c.item is sample.item), None)
            if name is None:
                continue
            text = short[name] if len(short[name]) <= limit else "…" + short[name][1 - limit:]
            if label.text != text:
                label.setText(text)
                changed = True
        if changed:  # the box was made for the old names, and only grows by itself
            for _sample, label in self.legend.items:
                label.resize(label.minimumSize())
            self.legend.updateSize()
            if self.legend_position not in ("hidden", "floating"):
                self._anchor_legend(self.legend_position)

    def _find_legend_corner(self) -> None:
        """Move the legend to the corner where it covers least of the curves."""
        item = self.getPlotItem()
        if item is None or not self._legend_auto or self.legend is None or not self.legend.isVisible() or not self._curves:
            return
        item.vb.updateAutoRange()
        area, box = item.vb.sceneBoundingRect(), self.legend.sceneBoundingRect()
        (x0, x1), (y0, y1) = item.vb.viewRange()
        if area.width() < 1 or area.height() < 1 or x1 <= x0 or y1 <= y0:
            return
        left, right = area.left() + 10, area.right() - 10 - box.width()
        top, bottom = area.top() + 10, area.bottom() - 30 - box.height()
        corners = {"top-right": (right, top), "top-left": (left, top), "bottom-right": (right, bottom), "bottom-left": (left, bottom)}
        covered = dict.fromkeys(corners, 0.0)
        for curve in self._curves.values():
            x, y = curve.item.getData()
            if not curve.visible or x is None or len(x) < 2:
                continue
            at = np.linspace(0, len(x) - 1, 400)  # a line between two far points can cross the box too
            px = area.left() + (np.interp(at, np.arange(len(x)), x) - x0) / (x1 - x0) * area.width()
            py = area.bottom() - (np.interp(at, np.arange(len(y)), y) - y0) / (y1 - y0) * area.height()
            for name, (cx, cy) in corners.items():
                covered[name] += float(np.mean((px >= cx) & (px <= cx + box.width()) & (py >= cy) & (py <= cy + box.height())))
        best = min(covered, key=covered.__getitem__)
        if covered[best] < covered.get(self.legend_position, np.inf) - 0.02:  # no jump for next to nothing
            self.legend_position = best
            self._anchor_legend(best)
            self._layout_marker_labels()

    def _on_legend_drag(self, ev: Any) -> None:
        """Dragging the in-plot legend tears it off; the box then follows the cursor until release."""
        if ev.button() != Qt.MouseButton.LeftButton:
            ev.ignore()
            return
        ev.accept()  # keeps the plot from panning
        cursor = ev.screenPos()
        cursor = QPoint(int(cursor.x()), int(cursor.y()))
        if ev.isStart():
            start = ev.buttonDownScreenPos()
            corner = self.mapToGlobal(self.mapFromScene(self.legend.sceneBoundingRect().topLeft()))
            self._legend_grab = QPoint(int(start.x()), int(start.y())) - corner
            self.float_legend()
        if self._floating_legend is not None and self._legend_grab is not None:
            self._floating_legend.move(cursor - self._legend_grab)
        if ev.isFinish():
            self._legend_grab = None

    def showEvent(self, ev: Any) -> None:  # noqa: N802 - Qt API
        super().showEvent(ev)
        if getattr(self, "_floating_legend", None) is not None:
            self._floating_legend.show()

    def hideEvent(self, ev: Any) -> None:  # noqa: N802 - Qt API
        """A separate window does not hide with its plot (page switch), so do it here."""
        if getattr(self, "_floating_legend", None) is not None:
            self._floating_legend.hide()
        super().hideEvent(ev)

    def _on_legend_sample_clicked(self, item: Any) -> None:
        for c in self._curves.values():
            if c.item is item:
                c.visible = bool(item.isVisible())
        self._refresh_labels()
        self.curves_visibility_changed.emit()

    def show_all_curves(self) -> None:
        for name in self._curves:
            self.set_curve_visible(name, True)
        if self.legend is not None:
            self.legend.update()
        self.curves_visibility_changed.emit()

    def float_legend(self) -> None:
        """Detach the legend into an independent movable tool window."""
        self.legend_position = "floating"
        if self.legend is not None:
            self.legend.setVisible(False)
        if self._floating_legend is None:
            self._floating_legend = FloatingLegendWindow(self)
            self._floating_legend.rebuild()
            corner = self.mapToGlobal(QPoint(max(0, self.width() - self._floating_legend.width() - 12), 40))
            self._floating_legend.move(corner)
        else:
            self._floating_legend.rebuild()
        self._floating_legend.show()
        self._floating_legend.raise_()
        self._layout_marker_labels()

    def dock_legend(self, where: str = "auto") -> None:
        """Dock the floating legend back inside the plot."""
        if self._floating_legend is not None:
            win = self._floating_legend
            self._floating_legend = None
            win.close()
            win.deleteLater()
        self.set_legend_position(where)

    def _on_floating_legend_closed(self) -> None:
        if self._floating_legend is not None:
            self._floating_legend = None
            self.set_legend_position("auto")

    def set_markers_frozen(self, frozen: bool) -> None:
        """Lock/unlock all markers so they cannot be accidentally dragged or nudged."""
        self.markers_frozen = bool(frozen)
        for m in self.markers:
            m.line.setMovable(not self.markers_frozen)
            self._update_label(m)
        self.markers_changed.emit()

    def toggle_markers_frozen(self) -> bool:
        self.set_markers_frozen(not self.markers_frozen)
        return self.markers_frozen

    def set_legend_position(self, where: str) -> None:
        """'auto' (fewest curves behind it) | 'top-right' | 'top-left' | 'bottom-right' | 'bottom-left' | 'floating' | 'hidden'."""
        if where == "floating":
            self.float_legend()
            return
        if self._floating_legend is not None:
            win = self._floating_legend
            self._floating_legend = None
            win.close()
            win.deleteLater()
        self._legend_auto = where == "auto"
        self.legend_position = "top-right" if self._legend_auto else where
        if self.legend is None:
            return
        if where == "hidden":
            self.legend.setVisible(False)
            return
        self.legend.setVisible(True)
        self._anchor_legend(self.legend_position)
        self._find_legend_corner()

    def _anchor_legend(self, where: str) -> None:
        anchors = {
            "top-right": ((1, 0), (1, 0), (-10, 10)),
            "top-left": ((0, 0), (0, 0), (10, 10)),
            "bottom-right": ((1, 1), (1, 1), (-10, -30)),
            "bottom-left": ((0, 1), (0, 1), (10, -30)),
        }
        item_pos, parent_pos, offset = anchors.get(where, anchors["top-right"])
        self.legend.anchor(itemPos=item_pos, parentPos=parent_pos, offset=offset)

    def clear_curves(self) -> None:
        for c in self._curves.values():
            self.removeItem(c.item)
        self._curves.clear()
        self._show_hint()
        if self.legend is not None:
            self.legend.clear()
            self.legend.setVisible(False)
        self._hide_crosshair()
        self._refresh_labels()

    def curve_names(self) -> list[str]:
        return list(self._curves.keys())

    def set_curve_visible(self, name: str, visible: bool) -> None:
        c = self._curves.get(name)
        if c is not None:
            c.visible = bool(visible)
            c.item.setVisible(bool(visible))
            self._refresh_labels()

    def set_line_width_scale(self, scale: float) -> None:
        self._line_width_scale = max(0.5, float(scale))
        for c in self._curves.values():
            p = c.item.opts.get("pen")
            col = c.color
            style = p.style() if p is not None else Qt.PenStyle.SolidLine
            c.item.setPen(pg.mkPen(col, width=c.width * self._line_width_scale, style=style))

    def set_log_x(self, on: bool) -> None:
        """Toggle a log10 x-axis; markers keep their data-unit positions."""
        xs = [m.x for m in self.markers]
        self.getPlotItem().setLogMode(x=on, y=False)
        self.log_x = bool(on)
        for m, x in zip(self.markers, xs):
            m.stop_snap()
            m.line.setValue(np.log10(x) if on and x > 0 else x)
        self._refresh_labels()

    def set_velocity(self, v_m_s: float) -> None:
        if v_m_s > 0:
            self.velocity_m_s = float(v_m_s)
            self._refresh_labels()
            self.markers_changed.emit()

    def value_at(self, name: str, x: float) -> float:
        """Linear interpolation of curve ``name`` at ``x`` (NaN outside the data range)."""
        c = self._curves.get(name)
        if c is None:
            return float("nan")
        xs, ys = c.finite_sorted()
        if xs.size == 0:
            return float("nan")
        if x < xs[0] or x > xs[-1]:
            return float("nan")
        return float(np.interp(x, xs, ys))

    def _nearest_sample_x(self, x: float, curve_name: Optional[str] = None) -> float:
        if not self._curves:
            return x
        c = self._curves.get(curve_name) if curve_name else next((cv for cv in self._curves.values() if cv.visible), None)
        if c is None or c.x.size == 0:
            return x
        ok = np.isfinite(c.x)
        if not np.any(ok):
            return x
        xs = c.x[ok]
        idx = int(np.argmin(np.abs(xs - x)))
        return float(xs[idx])

    # ---- markers ----
    def add_marker(self, x: Optional[float] = None, snap: bool = False, color: Optional[str] = None, curve: Optional[str] = None) -> Marker:
        """Add a marker at ``x`` (data units). ``curve`` names the curve it belongs to; default: the first visible one."""
        if len(self.markers) >= MAX_MARKERS:
            self.markers.pop(0).dispose()
        if x is None:
            (x0, x1), _ = self.viewRange()
            x = 0.5 * (x0 + x1)
            if self.log_x:
                x = float(10.0 ** x)
            if self._curves:
                c = next(iter(self._curves.values()))
                if c.x.size:
                    x = float(np.nanmedian(c.x))
        if snap:
            x = self._nearest_sample_x(x, curve)
        col = color or MARKER_COLORS[(self._next_id - 1) % len(MARKER_COLORS)]
        pos = float(np.log10(x)) if self.log_x and x > 0 else float(x)
        m = Marker(self, self._next_id, pos, col, curve)
        m.line.setMovable(not self.markers_frozen)
        self._next_id += 1
        for item in (m.line, m.dot, m.label):
            self.addItem(item, ignoreBounds=True)  # a marker must not make the plot rescale
        self.markers.append(m)
        self.select_marker(m.marker_id)
        self._update_label(m)
        m.pop_in()
        self.markers_changed.emit()
        self._propagate_linked_marker(m.x)
        return m

    def select_marker(self, marker_id: Optional[int]) -> None:
        """The selected marker is drawn stronger; arrow keys and Delete act on it."""
        self.selected_marker_id = marker_id
        for m in self.markers:
            m.set_selected(m.marker_id == marker_id)

    def delete_marker(self, marker_id: int) -> None:
        m = next((mk for mk in self.markers if mk.marker_id == marker_id), None)
        if m is None:
            return
        self.markers.remove(m)
        m.dispose()
        if self.delta_ref_id == marker_id:
            self.delta_ref_id = None
        if self.selected_marker_id == marker_id:
            self.select_marker(self.markers[-1].marker_id if self.markers else None)
        self._refresh_labels()
        self.markers_changed.emit()

    def add_peak_marker(self, curve: Optional[str] = None, kind: str = "max") -> Optional[Marker]:
        if not self._curves:
            return None
        c = self._curves[curve] if curve and curve in self._curves else next(iter(self._curves.values()))
        if c.y.size == 0 or not np.any(np.isfinite(c.y)):
            return None
        idx = int(np.nanargmax(c.y) if kind == "max" else np.nanargmin(c.y))
        return self.add_marker(float(c.x[idx]), curve=c.name)

    def auto_peak_search(self, n_peaks: int = 3, curve: Optional[str] = None, kind: str = "max") -> list[Marker]:
        """Drop up to N markers at the highest peaks (kind='max') or deepest notches (kind='min')."""
        if not self._curves:
            return []
        c = self._curves[curve] if curve and curve in self._curves else next(iter(self._curves.values()))
        ok = np.isfinite(c.x) & np.isfinite(c.y)
        if np.sum(ok) < 3:
            m = self.add_peak_marker(c.name, kind=kind)
            return [m] if m else []
        xs, ys = c.x[ok], c.y[ok]
        y_work = ys if kind == "max" else -ys
        span = float(np.max(y_work) - np.min(y_work))
        dist = max(1, xs.size // max(6, n_peaks * 3))
        pk_idx, _ = find_peaks(y_work, prominence=max(span * 0.05, 1e-12), distance=dist)
        if pk_idx.size == 0:
            pk_idx = np.array([int(np.argmax(y_work))], dtype=np.int64)
        order = pk_idx[np.argsort(y_work[pk_idx])[::-1]][:n_peaks]
        return [self.add_marker(float(xs[i])) for i in order]

    def auto_3db_bandwidth(self, curve: Optional[str] = None, resonance_notch: bool = False) -> dict[str, float]:
        """Find -3 dB (or +3 dB around notch) bandwidth and Q = f0 / BW; drops M1/M2 markers."""
        if not self._curves:
            return {}
        c = self._curves[curve] if curve and curve in self._curves else next(iter(self._curves.values()))
        ok = np.isfinite(c.x) & np.isfinite(c.y)
        if np.sum(ok) < 3:
            return {}
        xs, ys = c.x[ok], c.y[ok]
        order = np.argsort(xs)
        xs, ys = xs[order], ys[order]

        is_db = "db" in self.y_unit.lower()
        if resonance_notch:
            i0 = int(np.argmin(ys))
            y0 = float(ys[i0])
            target = (y0 + 3.0) if is_db else (y0 * np.sqrt(2.0))
            cond = ys >= target
        else:
            i0 = int(np.argmax(ys))
            y0 = float(ys[i0])
            target = (y0 - 3.0) if is_db else (y0 / np.sqrt(2.0))
            cond = ys <= target

        left_candidates = np.where(cond[: i0 + 1])[0]
        right_candidates = np.where(cond[i0:])[0]
        x_left = float(xs[left_candidates[-1]]) if left_candidates.size else float(xs[0])
        x_right = float(xs[i0 + right_candidates[0]]) if right_candidates.size else float(xs[-1])

        m_left = self.add_marker(x_left)
        m_right = self.add_marker(x_right)
        self.set_delta_reference(m_left.marker_id)
        bw = abs(x_right - x_left)
        x0 = float(xs[i0])
        q_val = (x0 / bw) if bw > 0 else float("inf")
        return {"center_x": x0, "x_left": x_left, "x_right": x_right, "bandwidth": bw, "Q": q_val, "m_left": m_left.marker_id, "m_right": m_right.marker_id}

    def auto_first_arrival(self, curve: Optional[str] = None, threshold_frac: float = 0.15) -> Optional[Marker]:
        """Time-domain helper: place a marker at the first sample exceeding ``threshold_frac`` of peak."""
        if not self._curves:
            return None
        c = self._curves[curve] if curve and curve in self._curves else next(iter(self._curves.values()))
        ok = np.isfinite(c.x) & np.isfinite(c.y)
        if not np.any(ok):
            return None
        xs, ys = c.x[ok], c.y[ok]
        is_db = "db" in self.y_unit.lower()
        if is_db:
            pk = float(np.max(ys))
            thresh = pk + 20.0 * np.log10(max(threshold_frac, 1e-6))
            hits = np.where(ys >= thresh)[0]
        else:
            mag = np.abs(ys)
            pk = float(np.max(mag))
            hits = np.where(mag >= threshold_frac * pk)[0]
        if hits.size == 0:
            return self.add_peak_marker(c.name, kind="max")
        return self.add_marker(float(xs[int(hits[0])]))

    def set_delta_reference(self, marker_id: Optional[int]) -> None:
        self.delta_ref_id = marker_id
        self._refresh_labels()
        self.markers_changed.emit()

    def remove_markers(self) -> None:
        for m in self.markers:
            m.dispose()
        self.markers.clear()
        self.delta_ref_id = None
        self.selected_marker_id = None
        self.markers_changed.emit()

    def marker_readout(self) -> list[dict[str, Any]]:
        """Rows of (marker, x, curve, y, dx, dy, equiv) for tables, reports and tests."""
        ref = next((m for m in self.markers if m.marker_id == self.delta_ref_id), None)
        kind, scale = _unit_scale_to_si(self.x_unit)
        rows: list[dict[str, Any]] = []
        for m in self.markers:
            for name in self._curves:
                y = self.value_at(name, m.x)
                row: dict[str, Any] = {"marker": f"M{m.marker_id}", "x": m.x, "curve": name, "y": y}
                if ref is not None and ref is not m:
                    dx = m.x - ref.x
                    y_ref = self.value_at(name, ref.x)
                    dy = y - y_ref
                    row["dx"] = dx
                    row["dy"] = dy
                    row["slope"] = (dy / dx) if abs(dx) > 1e-30 else float("nan")
                    dx_si = abs(dx) * scale
                    if kind == "freq" and dx_si > 0:
                        row["equiv"] = f"dt={1.0 / dx_si * 1e9:.3f} ns"
                    elif kind == "time" and dx_si > 0:
                        row["equiv"] = f"dR={0.5 * self.velocity_m_s * dx_si * 1e3:.2f} mm"
                rows.append(row)
        return rows

    # ---- cross-plot linking ----
    def link_x_to(self, other: "MarkerPlotWidget", transform: Optional[Callable[[float], float]] = None, link_viewbox: bool = True) -> None:
        """Link marker x-positions (and optionally ViewBox x-range when transform is identity)."""
        fn = transform or (lambda x: x)
        if not any(o is other for o, _ in self._linked_plots):
            self._linked_plots.append((other, fn))
        if transform is None and link_viewbox:
            # Never create a mutual ViewBox XLink cycle (causes infinite sigRangeChanged ping-pong in PyQtGraph)
            other_linked = other.getPlotItem().vb.state.get("linkedViews", [None, None])[0]
            if other_linked is not self.getPlotItem().vb:
                self.getPlotItem().vb.setXLink(other.getPlotItem().vb)

    def _propagate_linked_marker(self, x_val: float) -> None:
        if self._updating_sync:
            return
        self._updating_sync = True
        try:
            for other, fn in self._linked_plots:
                if other._updating_sync:
                    continue
                try:
                    other._updating_sync = True
                    x_other = fn(x_val)
                    if other.markers:
                        other._follows_drag = any(m.dragging for m in self.markers)
                        other.markers[-1].stop_snap()
                        pos = float(np.log10(x_other)) if other.log_x and x_other > 0 else float(x_other)
                        other.markers[-1].line.setValue(pos)
                    else:
                        other.add_marker(x_other)
                finally:
                    other._follows_drag = False
                    other._updating_sync = False
        finally:
            self._updating_sync = False

    # ---- region selection ----
    def enable_region_selection(self, on: bool = True) -> None:
        if on and self._region is None:
            if self._curves:
                c = next((cv for cv in self._curves.values() if cv.visible and cv.x.size > 0), next(iter(self._curves.values())))
                ok = np.isfinite(c.x)
                if np.any(ok):
                    x0, x1 = float(np.min(c.x[ok])), float(np.max(c.x[ok]))
                    if self.log_x and x0 > 0 and x1 > 0:
                        x0, x1 = float(np.log10(x0)), float(np.log10(x1))
                else:
                    (x0, x1), _ = self.viewRange()
            else:
                (x0, x1), _ = self.viewRange()
            span = max(x1 - x0, 1e-9)
            r0, r1 = x0 + 0.25 * span, x0 + 0.75 * span
            self._region = pg.LinearRegionItem(
                values=[r0, r1],
                brush=pg.mkBrush(56, 189, 248, 35),
                pen=pg.mkPen("#38BDF8", width=1.2),
            )
            self._region.sigRegionChanged.connect(self._on_region_changed)
            self.addItem(self._region)
            self._on_region_changed()
        elif not on and self._region is not None:
            self.removeItem(self._region)
            self._region = None

    def region_stats(self) -> dict[str, Any]:
        if self._region is None or not self._curves:
            return {}
        r0, r1 = self._region.getRegion()
        if self.log_x:
            r0, r1 = 10.0 ** r0, 10.0 ** r1
        lo, hi = min(r0, r1), max(r0, r1)
        c = next((cv for cv in self._curves.values() if cv.visible), next(iter(self._curves.values())))
        mask = (c.x >= lo) & (c.x <= hi) & np.isfinite(c.y)
        if not np.any(mask):
            return {"x0": lo, "x1": hi, "count": 0}
        ys = c.y[mask]
        return {
            "x0": lo,
            "x1": hi,
            "curve": c.name,
            "count": int(ys.size),
            "mean": float(np.mean(ys)),
            "max": float(np.max(ys)),
            "min": float(np.min(ys)),
            "rms": float(np.sqrt(np.mean(ys ** 2))),
        }

    def _on_region_changed(self) -> None:
        st = self.region_stats()
        if st:
            self.region_changed.emit(st["x0"], st["x1"], st)

    # ---- serialization (session persistence) ----
    def export_markers_state(self) -> list[dict[str, Any]]:
        return [
            {
                "id": m.marker_id,
                "x": m.x,
                "color": m.color,
                "curve": m.curve,
                "is_delta_ref": m.marker_id == self.delta_ref_id,
            }
            for m in self.markers
        ]

    def import_markers_state(self, items: list[dict[str, Any]]) -> None:
        self.remove_markers()
        for item in items:
            m = self.add_marker(float(item["x"]), color=item.get("color"), curve=item.get("curve"))
            if item.get("is_delta_ref"):
                self.set_delta_reference(m.marker_id)

    # ---- internals ----
    def _fmt(self, v: float, unit: str) -> str:
        return format_si(v, unit)

    def _snap_marker(self, m: Marker) -> None:
        x_snap = self._nearest_sample_x(m.x, m.curve if m.curve in self._curves else None)
        pos = float(np.log10(x_snap)) if self.log_x and x_snap > 0 else float(x_snap)
        if abs(pos - float(m.line.value())) > 1e-15:
            m.glide_to(pos)

    def _marker_curves(self, m: Marker) -> list[str]:
        """Curves shown in the marker's chip, its own curve first."""
        visible = [n for n, c in self._curves.items() if c.visible]
        if m.curve in visible:
            visible.remove(m.curve)
            visible.insert(0, m.curve)
        return visible if len(visible) <= self.max_label_curves else visible[:1]

    def _update_label(self, m: Marker) -> None:
        self._fill_label(m)
        self._layout_marker_labels()

    def _fill_label(self, m: Marker) -> None:
        """Set the marker's chip text and its dots from the curves' values at its position."""
        muted = role("text_muted")
        ink = readable(m.color.upper(), 4.5)
        ref = next((r for r in self.markers if r.marker_id == self.delta_ref_id), None)
        if ref is m:
            ref = None
        lock = "🔒 " if self.markers_frozen else ""
        lines = [f'{lock}<b style="color:{ink}">M{m.marker_id}</b>&nbsp; <b>{html.escape(self._fmt(m.x, self.x_unit))}</b>']
        short = short_curve_names([n for n, c in self._curves.items() if c.visible])
        x_draw = float(m.line.value())
        points: list[tuple[float, float, str]] = []
        for name in self._marker_curves(m):
            y = self.value_at(name, m.x)
            curve_color = self._curves[name].color
            if np.isfinite(y):
                points.append((x_draw, y, curve_color))
            txt = (
                f'<span style="color:{readable(curve_color)}">●</span> '
                f'<span style="color:{muted}">{html.escape(short.get(name, name))}</span>&nbsp; {html.escape(self._fmt(y, self.y_unit))}'
            )
            if ref is not None:
                dy = y - self.value_at(name, ref.x)
                txt += f' <span style="color:{muted}">(Δy {html.escape(self._fmt(dy, self.y_unit))})</span>'
            lines.append(txt)
        if ref is not None:
            dx = m.x - ref.x
            kind, scale = _unit_scale_to_si(self.x_unit)
            extra = ""
            dx_si = abs(dx) * scale
            if kind == "freq" and dx_si > 0:
                extra = f" | 1/Δf={1.0 / dx_si * 1e9:.2f} ns"
            elif kind == "time" and dx_si > 0:
                extra = f" | ΔR={0.5 * self.velocity_m_s * dx_si * 1e3:.1f} mm"
            lines.append(f'<span style="color:{muted}">Δx: {html.escape(self._fmt(dx, self.x_unit) + extra)}</span>')
        m.label.setHtml(f'<div style="color:{role("text")}; white-space:nowrap; margin-left:5px">' + "<br>".join(lines) + "</div>")
        m.set_points(points)

    def _layout_marker_labels(self) -> None:
        """Give each chip the highest free place beside its line, clear of the other chips and the legend."""
        if not self.markers:
            return
        vb = self.getPlotItem().vb
        px_w = vb.viewPixelSize()[0]
        (x0, _), _ = self.viewRange()
        width, height = vb.width(), vb.height()
        if not px_w or width <= 0:  # view not laid out yet
            return
        gap = 4.0
        taken: list[QRectF] = []
        if self.legend is not None and self.legend.isVisible() and self._curves:
            taken.append(vb.mapFromScene(self.legend.sceneBoundingRect()).boundingRect())
        for m in sorted(self.markers, key=lambda mk: float(mk.line.value())):
            line_px = (float(m.line.value()) - x0) / px_w
            w, h = m.label.size_px()
            fits_right = line_px + CHIP_GAP_PX + w <= width
            fits_left = line_px - CHIP_GAP_PX - w >= 0
            sides = [False, True] if fits_right or not fits_left else [True, False]
            best: Optional[tuple[float, bool, QRectF]] = None
            for left in sides:
                if left != sides[0] and not (fits_left if left else fits_right):
                    continue
                box = QRectF(line_px - CHIP_GAP_PX - w if left else line_px + CHIP_GAP_PX, gap, w, h)
                while (hit := next((t for t in taken if t.intersects(box)), None)) is not None:
                    box.moveTop(hit.bottom() + gap)
                if best is None:
                    best = (box.top(), left, box)
                if box.bottom() <= height:
                    best = (box.top(), left, box)
                    break
            assert best is not None
            top, left, box = best
            if box.bottom() > height:  # no free place: stay in sight, over the others
                top = max(gap, height - h - gap)
                box.moveTop(top)
            taken.append(box)
            m.place_chip(left, top)

    def _on_range_changed(self) -> None:
        self._layout_marker_labels()

    def _refresh_labels(self) -> None:
        for m in self.markers:
            self._fill_label(m)
        self._layout_marker_labels()

    def _on_marker_moved(self, m: Marker) -> None:
        if self.selected_marker_id != m.marker_id:
            self.select_marker(m.marker_id)
        if m.marker_id == self.delta_ref_id:
            self._refresh_labels()  # the other chips show differences to this one
        else:
            self._update_label(m)
        if m.dragging or self._follows_drag:
            if not self._changed_timer.isActive():
                self._changed_timer.start()
        else:
            self.markers_changed.emit()
        self._propagate_linked_marker(m.x)

    def _flush_markers_changed(self) -> None:
        """Report a finished drag now instead of at the next timer tick."""
        self._changed_timer.stop()
        self.markers_changed.emit()

    def _hide_crosshair(self) -> None:
        for it in (self._ch_v, self._ch_h, self._ch_dot, self._ch_chip):
            it.setVisible(False)

    def _nearest_curve_point(self, scene_pos: Any) -> Optional[tuple[_Curve, float, float]]:
        """The visible curve closest to a scene position, with its sample there (data units)."""
        pt = self.getPlotItem().vb.mapSceneToView(scene_pos)
        mx, my = float(pt.x()), float(pt.y())
        x_data = float(10.0 ** mx) if self.log_x else mx
        (vx0, vx1), (vy0, vy1) = self.viewRange()
        dx_span = max(abs(vx1 - vx0), 1e-12)
        dy_span = max(abs(vy1 - vy0), 1e-12)
        best: Optional[tuple[_Curve, float, float]] = None
        best_dist = float("inf")
        for c in self._curves.values():
            xs, ys = c.finite_sorted()
            if not c.visible or xs.size == 0:
                continue
            idx = int(np.argmin(np.abs(xs - x_data)))
            sx, sy = float(xs[idx]), float(ys[idx])
            sx_view = float(np.log10(sx)) if self.log_x and sx > 0 else sx
            d = ((sx_view - mx) / dx_span) ** 2 + ((sy - my) / dy_span) ** 2
            if d < best_dist:
                best_dist, best = d, (c, sx, sy)
        return best

    def _on_mouse_moved(self, scene_pos: Any) -> None:
        if not self.crosshair_enabled or not self._curves:
            self._hide_crosshair()
            return
        if any(m.dragging or m.hovered for m in self.markers):
            self._hide_crosshair()
            return
        vb = self.getPlotItem().vb
        if not vb.sceneBoundingRect().contains(scene_pos):
            self._hide_crosshair()
            return
        hit = self._nearest_curve_point(scene_pos)
        if hit is None:
            self._hide_crosshair()
            return
        best_curve, best_x, best_y = hit
        (vx0, vx1), (vy0, vy1) = self.viewRange()
        dx_span = max(abs(vx1 - vx0), 1e-12)
        dy_span = max(abs(vy1 - vy0), 1e-12)

        x_draw = float(np.log10(best_x)) if self.log_x and best_x > 0 else best_x
        self._ch_v.setValue(x_draw)
        self._ch_h.setValue(best_y)
        self._ch_dot.setData([x_draw], [best_y])
        self._ch_chip.setText(
            f"{best_curve.name}  |  x={self._fmt(best_x, self.x_unit)}  |  y={self._fmt(best_y, self.y_unit)}"
        )
        self._ch_chip.setPos(vx0 + 0.015 * dx_span, vy0 + 0.04 * dy_span)
        for it in (self._ch_v, self._ch_h, self._ch_dot, self._ch_chip):
            it.setVisible(True)
        self.cursor_readout.emit(
            f"{best_curve.name}: x={self._fmt(best_x, self.x_unit)}, y={self._fmt(best_y, self.y_unit)}"
        )

    def _on_scene_click(self, ev: Any) -> None:
        vb = self.getPlotItem().vb
        if not ev.double() or ev.button() != Qt.MouseButton.LeftButton or not vb.sceneBoundingRect().contains(ev.scenePos()):
            return
        view_x = float(vb.mapSceneToView(ev.scenePos()).x())
        px_w = vb.viewPixelSize()[0]
        near = min(self.markers, key=lambda m: abs(float(m.line.value()) - view_x), default=None)
        on_chip = next((m for m in self.markers if m.label.sceneBoundingRect().contains(ev.scenePos())), None)
        if on_chip is not None or (near is not None and abs(float(near.line.value()) - view_x) <= GRAB_PX * px_w):
            there = on_chip or near
            self.select_marker(there.marker_id)  # no second marker on top of the first
            there.pulse()
            return
        hit = self._nearest_curve_point(ev.scenePos())
        x = float(10.0 ** view_x) if self.log_x else view_x
        self.add_marker(x, snap=self.snap_to_samples, curve=hit[0].name if hit else None)

    def keyPressEvent(self, ev: QKeyEvent) -> None:  # noqa: N802 - Qt API
        key = ev.key()
        if key == Qt.Key.Key_C:
            self.crosshair_enabled = not self.crosshair_enabled
            if not self.crosshair_enabled:
                self._hide_crosshair()
            if hasattr(self, "plot_toolbar"):
                self.plot_toolbar.sync_state()
            ev.accept()
            return
        if key == Qt.Key.Key_M:
            self.add_marker(snap=self.snap_to_samples)
            ev.accept()
            return
        if key == Qt.Key.Key_L:
            self.toggle_markers_frozen()
            if hasattr(self, "plot_toolbar"):
                self.plot_toolbar.sync_state()
            ev.accept()
            return
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right) and self.markers and self._curves and not self.markers_frozen:
            m = next((mk for mk in self.markers if mk.marker_id == self.selected_marker_id), self.markers[-1])
            c = next((cv for cv in self._curves.values() if cv.visible), next(iter(self._curves.values())))
            xs = np.sort(c.x[np.isfinite(c.x)])
            if xs.size > 0:
                cur_idx = int(np.argmin(np.abs(xs - m.x)))
                step = 10 if (ev.modifiers() & Qt.KeyboardModifier.ShiftModifier) else 1
                new_idx = int(np.clip(cur_idx + (-step if key == Qt.Key.Key_Left else step), 0, xs.size - 1))
                x_new = float(xs[new_idx])
                m.line.setValue(float(np.log10(x_new)) if self.log_x and x_new > 0 else x_new)
            ev.accept()
            return
        if key == Qt.Key.Key_Delete and self.selected_marker_id is not None:
            self.delete_marker(self.selected_marker_id)
            ev.accept()
            return
        if key == Qt.Key.Key_F11:
            self.toggle_fullscreen()
            ev.accept()
            return
        super().keyPressEvent(ev)

    def _copy_latest_marker(self) -> None:
        rows = self.marker_readout()
        if not rows:
            return
        txt = "\n".join(f"{r['marker']} | {r['curve']} | x={r['x']:.6g} | y={r['y']:.6g}" for r in rows)
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(txt)

    def _emit_region_action(self, kind: str) -> None:
        st = self.region_stats()
        if st:
            self.region_action_requested.emit(kind, float(st["x0"]), float(st["x1"]))

    def _install_menu(self) -> None:
        vb = self.getPlotItem().vb
        menu = vb.menu
        menu.addSeparator()

        m_menu = QMenu("Markers & Cursors", menu)
        for text, fn in (
            ("Add marker (M / double-click)", lambda: self.add_marker(snap=self.snap_to_samples)),
            ("Peak search (max 3)", lambda: self.auto_peak_search(3, kind="max")),
            ("Min / notch search (3)", lambda: self.auto_peak_search(3, kind="min")),
            ("-3 dB bandwidth & Q", lambda: self.auto_3db_bandwidth(resonance_notch=False)),
            ("Notch resonance Q", lambda: self.auto_3db_bandwidth(resonance_notch=True)),
            ("Find first arrival (time)", lambda: self.auto_first_arrival()),
            ("Set M1 as delta reference",
             lambda: self.set_delta_reference(self.markers[0].marker_id if self.markers else None)),
            ("Copy marker readout", self._copy_latest_marker),
            ("Delete selected marker",
             lambda: self.delete_marker(self.selected_marker_id) if self.selected_marker_id else None),
            ("Clear all markers", self.remove_markers),
        ):
            act = QAction(text, m_menu)
            act.triggered.connect(fn)
            m_menu.addAction(act)
        menu.addMenu(m_menu)

        r_menu = QMenu("Region & View", menu)
        act_ch = QAction("Toggle Crosshair (C)", r_menu)
        act_ch.triggered.connect(lambda: setattr(self, "crosshair_enabled", not self.crosshair_enabled))
        act_reg_on = QAction("Toggle Shaded Region Selector", r_menu)
        act_reg_on.triggered.connect(lambda: self.enable_region_selection(self._region is None))
        act_gate = QAction("Use Shaded Region as Time Gate", r_menu)
        act_gate.triggered.connect(lambda: self._emit_region_action("gate"))
        act_crop = QAction("Use Shaded Region as Freq Crop", r_menu)
        act_crop.triggered.connect(lambda: self._emit_region_action("crop"))
        act_reset = QAction("Reset Zoom (Auto Range)", r_menu)
        act_reset.triggered.connect(lambda: self.autoRange())
        act_lock_x = QAction("Lock X Axis", r_menu)
        act_lock_x.setCheckable(True)
        act_lock_x.toggled.connect(lambda chk: vb.setMouseEnabled(x=not chk, y=vb.state["mouseEnabled"][1]))
        act_lock_y = QAction("Lock Y Axis", r_menu)
        act_lock_y.setCheckable(True)
        act_lock_y.toggled.connect(lambda chk: vb.setMouseEnabled(x=vb.state["mouseEnabled"][0], y=not chk))
        act_pop = QAction("Pop Out / Dock Plot Window", r_menu)
        act_pop.triggered.connect(self._detach.toggle_detach)
        act_fs = QAction("Fullscreen Plot (F11)", r_menu)
        act_fs.triggered.connect(self._detach.toggle_fullscreen)
        for a in (act_ch, act_reg_on, act_gate, act_crop, act_reset, act_lock_x, act_lock_y, act_pop, act_fs):
            r_menu.addAction(a)
        menu.addMenu(r_menu)


class MarkerTableWidget(QTableWidget):
    """Sortable table mirror of one or more MarkerPlotWidgets' readouts with copy & CSV export."""

    def __init__(self, plots: Optional[list[MarkerPlotWidget]] = None, parent: Any = None) -> None:
        super().__init__(0, 8, parent)
        self.setHorizontalHeaderLabels(["Plot", "Marker", "x", "Curve", "y", "Δx", "Δy", "Equiv / Slope"])
        hh = self.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        for col in (0, 3, 7):
            hh.setSectionResizeMode(col, QHeaderView.ResizeMode.Stretch)
        for col in (1,):
            hh.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setWordWrap(False)
        self.setAlternatingRowColors(False)
        self.verticalHeader().setVisible(False)
        self.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.setSortingEnabled(False)
        self._plots: list[tuple[str, MarkerPlotWidget]] = []
        for p in plots or []:
            self.track(p, p.plot_name())

    def track(self, plot: MarkerPlotWidget, name: str) -> None:
        if any(p is plot for _, p in self._plots):
            return
        self._plots.append((name, plot))
        plot.markers_changed.connect(self.refresh)

    def refresh(self) -> None:
        """One block of rows per plot (plot name shown once), values in engineering units."""
        from PySide6.QtGui import QBrush, QColor

        sorting = self.isSortingEnabled()
        self.setSortingEnabled(False)
        rows = [(n, p, r) for n, p in self._plots for r in p.marker_readout()]
        self.setRowCount(len(rows))
        prev_plot = None
        shade = False
        for i, (n, p, r) in enumerate(rows):
            if n != prev_plot:
                shade = not shade
            dx = format_si(r["dx"], p.x_unit) if "dx" in r else "—"
            dy = format_si(r["dy"], p.y_unit) if "dy" in r else "—"
            eq = str(r.get("equiv", f"slope={r['slope']:.4g}" if "slope" in r and np.isfinite(r["slope"]) else "—"))
            vals = [n if n != prev_plot else "", r["marker"], format_si(r["x"], p.x_unit), r["curve"],
                    format_si(r["y"], p.y_unit), dx, dy, eq]
            m = next((mk for mk in p.markers if f"M{mk.marker_id}" == r["marker"]), None)
            for j, v in enumerate(vals):
                it = QTableWidgetItem(v)
                it.setToolTip(f"{n} · {r['marker']} · {r['curve']}")
                if shade:
                    it.setBackground(QBrush(QColor(127, 127, 127, 22)))
                if j == 1 and m is not None:
                    it.setForeground(QBrush(QColor(readable(m.color.upper(), 4.5))))
                self.setItem(i, j, it)
            prev_plot = n
        self.setSortingEnabled(sorting)

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for n, p in self._plots:
            for r in p.marker_readout():
                rows.append({"plot": n, **r})
        return pd.DataFrame(rows)

    def copy_to_clipboard(self) -> str:
        df = self.to_dataframe()
        txt = df.to_csv(index=False) if not df.empty else ""
        cb = QApplication.clipboard()
        if cb is not None and txt:
            cb.setText(txt)
        return txt

    def export_csv(self, path: Optional[str] = None) -> Optional[str]:
        df = self.to_dataframe()
        if df.empty:
            return None
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "Export Marker Table", start_path("save", "markers.csv"), "CSV (*.csv)")
            remember_dir("save", path)
        if not path:
            return None
        df.to_csv(path, index=False)
        return path


class ImageMarkerWidget(QWidget):
    """2D reconstruction image viewer with point marker, X/Y line profile cuts, and GT vs peak overlays."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._data: Optional[np.ndarray] = None
        self._gx: Optional[np.ndarray] = None
        self._gy: Optional[np.ndarray] = None
        self._gt_targets: list[tuple[float, float]] = []

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)

        top_bar = QHBoxLayout()
        top_bar.setContentsMargins(0, 0, 0, 0)
        top_bar.setSpacing(6)
        self.lbl_readout = QLabel("Click image to inspect pixel & X/Y profile cuts")
        self.lbl_readout.setMinimumWidth(1)  # long text is cut, it does not widen the image
        self.lbl_readout.setProperty("role", "status_pill")
        top_bar.addWidget(self.lbl_readout, 1)

        self._detach = PlotDetachController(self, title="Reconstruction Image & Cuts", corner_buttons=False)
        self.btn_pop_img = _DragDetachButton(self._detach.toggle_detach, self._detach._pop_at_cursor, self)
        from mwi_lab.gui.shell.plot_toolbar import dress_plot_button  # lazy: avoids import cycle

        dress_plot_button(self.btn_pop_img, "external-link", "Pop out the image (or drag it onto another monitor)")
        self.btn_pop_img.setCursor(Qt.CursorShape.SizeAllCursor)
        self.btn_fs_img = QToolButton(self)
        dress_plot_button(self.btn_fs_img, "maximize", "Show the image on the full screen (F11)")
        self.btn_fs_img.clicked.connect(self._detach.toggle_fullscreen)
        from mwi_lab.gui.shell.plot_toolbar import install_plot_toolbar  # lazy: avoids import cycle

        self.plot_toolbar = install_plot_toolbar(self, overlay=False)
        # The toolbar owns Pop out / Fullscreen here; keep the legacy buttons as hidden aliases.
        self.plot_toolbar.buttons.pop("pop").hide()
        self.plot_toolbar.buttons.pop("fullscreen").hide()
        top_bar.addWidget(self.plot_toolbar)
        top_bar.addWidget(self.btn_pop_img)
        top_bar.addWidget(self.btn_fs_img)
        lay.addLayout(top_bar)
        self.top_bar = top_bar

        self._profiles_on = True
        self.glw = pg.GraphicsLayoutWidget()
        lay.addWidget(self.glw, 1)

        # Row 0: Main 2D map (col 0) + Y profile cut (col 1)
        self.plot_img = self.glw.addPlot(row=0, col=0)
        self.plot_img.setAspectLocked(True)
        self.plot_img.setLabel("bottom", "X", units="m")
        self.plot_img.setLabel("left", "Y", units="m")

        self.img_item = pg.ImageItem()
        self.plot_img.addItem(self.img_item)
        self.cbar = pg.ColorBarItem(values=(-35, 0), colorMap=pg.colormap.get("inferno"))
        self.cbar.setImageItem(self.img_item, insert_in=self.plot_img)

        self._gt_scatter = pg.ScatterPlotItem(size=12, symbol="+", pen=pg.mkPen("#22C55E", width=2.2), brush=pg.mkBrush(34, 197, 94, 160))
        self._pk_scatter = pg.ScatterPlotItem(size=11, symbol="d", pen=pg.mkPen("#F59E0B", width=1.8), brush=pg.mkBrush(245, 158, 11, 180))
        for it in (self._gt_scatter, self._pk_scatter):
            self.plot_img.addItem(it)
        self.cursor_2d = ImageCursor(self, self.plot_img)
        self.glw.image_view = self  # found by the theme switch

        # Y cut profile on right
        self.plot_ycut = self.glw.addPlot(row=0, col=1)
        self.plot_ycut.setMaximumWidth(180)
        self.plot_ycut.setYLink(self.plot_img)
        self.plot_ycut.getAxis("left").setScale(1e3)  # millimetres, like the image beside it
        self.plot_ycut.showGrid(x=True, y=True, alpha=0.25)
        self._ycut_curve = self.plot_ycut.plot(pen=pg.mkPen("#38BDF8", width=1.6))

        # X cut profile below
        self.plot_xcut = self.glw.addPlot(row=1, col=0)
        self.plot_xcut.setMaximumHeight(150)
        self.plot_xcut.setXLink(self.plot_img)
        self.plot_xcut.getAxis("bottom").setScale(1e3)
        self.plot_xcut.showGrid(x=True, y=True, alpha=0.25)
        self._xcut_curve = self.plot_xcut.plot(pen=pg.mkPen("#14B8A6", width=1.6))

        self.cursor_2d.moved.connect(self._update_cuts)
        self.cbar.sigLevelsChanged.connect(self._fit_profiles)
        self.glw.scene().sigMouseClicked.connect(self._on_click)
        self._hover_only = False
        self.glw.scene().sigMouseMoved.connect(self._on_hover)
        self.glw.installEventFilter(self)
        self.lbl_trust = ElidedLabel("")  # takes the readout's place: a line of its own would shrink the picture
        self.chk_everything = QCheckBox("Show everything")
        self.chk_everything.setToolTip("Colour the whole picture, also what chance alone would give.")
        self.chk_everything.toggled.connect(self._everything_toggled)
        top_bar.insertWidget(1, self.lbl_trust, 1)
        top_bar.insertWidget(2, self.chk_everything)
        self.btn_why = QToolButton(self)
        self.btn_why.setText("Why?")
        self.btn_why.setToolTip("What keeps this picture from being trusted more, and how to fix it.")
        self.btn_why.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.btn_why.setMenu(QMenu(self.btn_why))
        top_bar.insertWidget(2, self.btn_why)
        self.btn_why.hide()
        self.lbl_trust.hide()
        self.chk_everything.hide()
        self._trust: tuple = (None, False, "inferno", (-35.0, 0.0))
        self._ring = pg.PlotDataItem()
        self._ring_text = pg.TextItem(anchor=(0.5, 1.2))
        self.plot_img.addItem(self._ring, ignoreBounds=True)
        self._overlay: list = []
        self._path_line = pg.PlotDataItem()
        self.plot_img.addItem(self._path_line, ignoreBounds=True)
        self.plot_img.addItem(self._ring_text, ignoreBounds=True)
        self.restyle()

    def _draw_overlay(self, meta: dict) -> None:
        """Antennas with their numbers and the phantom outline, from the result's own record."""
        for item in self._overlay:
            self.plot_img.removeItem(item)
        self._overlay = []
        k = 1e3 if getattr(self, "_mm_per_unit", 1e3) == 1.0 else 1.0  # grids given in mm, or in m
        radius = meta.get("phantom_radius_m")
        if radius:
            turn = np.linspace(0, 2 * np.pi, 120)
            self._overlay.append(pg.PlotDataItem(k * radius * np.cos(turn), k * radius * np.sin(turn),
                                                 pen=pg.mkPen(role("text_muted"), width=1, style=Qt.PenStyle.DotLine)))
        antennas = meta.get("antenna_positions")
        if antennas is not None:
            pos = np.asarray(antennas, dtype=float)[:, :2] * k
            # An antenna outside the picture is marked at its edge, in its direction: the picture keeps its size.
            half = 0.5 * np.array([abs(self._gx[-1] - self._gx[0]), abs(self._gy[-1] - self._gy[0])])
            middle = 0.5 * np.array([self._gx[-1] + self._gx[0], self._gy[-1] + self._gy[0]])
            reach = np.max(np.abs(pos - middle) / np.maximum(half, 1e-12), axis=1)
            pos = middle + (pos - middle) / np.maximum(reach, 1.0)[:, None]
            self._overlay.append(pg.ScatterPlotItem(pos[:, 0], pos[:, 1], size=9, symbol="s",
                                                    brush=pg.mkBrush(role("text_muted"))))
            for i, (x, y) in enumerate(pos):
                inward = (0.5 + 0.7 * np.sign(x - middle[0]), 0.5 - 0.7 * np.sign(y - middle[1]))
                label = pg.TextItem(str(i + 1), color=role("text_muted"), anchor=inward)
                label.setPos(x, y)
                self._overlay.append(label)
        for item in self._overlay:
            self.plot_img.addItem(item, ignoreBounds=True)

    def draw_path(self, points_m: Optional[list]) -> None:
        """One antenna pair's way through a spot; None removes it."""
        k = 1e3 if getattr(self, "_mm_per_unit", 1e3) == 1.0 else 1.0
        if points_m is None:
            self._path_line.setData([], [])
            return
        pts = np.asarray(points_m, dtype=float) * k
        self._path_line.setData(pts[:, 0], pts[:, 1], pen=pg.mkPen(role("success"), width=2))

    def set_reasons(self, reasons: list, on_fix: Callable[[str], None]) -> None:
        """The "Why?" list beside a grade that is not the best."""
        menu = self.btn_why.menu()
        menu.clear()
        for _key, sentence, button, target in reasons:
            menu.addAction(f"{sentence}  →  {button}").triggered.connect(lambda _=False, t=target: on_fix(t))
        grade = (self._trust[0] or {}).get("grade")
        self.btn_why.setVisible(bool(reasons) and grade is not None and grade != "supported")

    def _everything_toggled(self, _on: bool) -> None:
        if self._data is not None:
            self.cbar.setColorMap(pg.colormap.get(self._trust[2]))
            self._show_trust()

    def restyle(self) -> None:
        """Follow the current theme."""
        self._ycut_curve.setPen(pg.mkPen(readable("#38BDF8"), width=1.8))
        self._xcut_curve.setPen(pg.mkPen(readable("#14B8A6"), width=1.8))
        self.cursor_2d.restyle()
        self._update_cuts()

    def _fit_profiles(self, *_args: Any) -> None:
        """Profiles share the colour bar's range, so they do not rescale while the cursor moves."""
        low, high = self.cbar.levels()
        if high > low:
            self.plot_xcut.setYRange(low, high, padding=0.06)
            self.plot_ycut.setXRange(low, high, padding=0.06)

    def show_profiles(self, on: bool) -> None:
        """Show or hide the X/Y profile plots; without them the image gets the whole area."""
        self._profiles_on = on
        for plot in (self.plot_xcut, self.plot_ycut):
            plot.setVisible(on)
        self._size_profiles()

    def _size_profiles(self) -> None:
        """The profiles take at most about a quarter of the area, so the image stays the main thing."""
        on = self._profiles_on
        self.plot_ycut.setMaximumWidth(min(180, max(90, self.glw.width() // 4)) if on else 0)
        self.plot_xcut.setMaximumHeight(min(150, max(70, self.glw.height() * 27 // 100)) if on else 0)

    def resizeEvent(self, ev: Any) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(ev)
        self._size_profiles()

    def clear_image(self) -> None:
        self._data = None
        self._gt_targets = []
        self.img_item.clear()
        self._gt_scatter.setData([], [])
        self._pk_scatter.setData([], [])
        self._xcut_curve.setData([], [])
        self._ycut_curve.setData([], [])
        self.cursor_2d.stop_animations()
        self.cursor_2d.set_visible(False)
        self.lbl_readout.setText("Click image to inspect pixel & X/Y profile cuts")

    def set_axis_unit_mm(self) -> None:
        """Grids passed to `set_image` are already in millimetres."""
        self._mm_per_unit = 1.0
        for axis, name in (("bottom", "X (mm)"), ("left", "Y (mm)")):
            self.plot_img.setLabel(axis, name, units=None)
        self.plot_xcut.getAxis("bottom").setScale(1.0)
        self.plot_ycut.getAxis("left").setScale(1.0)

    def set_image(
        self,
        data_2d: np.ndarray,
        grid_x: np.ndarray,
        grid_y: np.ndarray,
        levels: tuple[float, float] = (-35.0, 0.0),
        cmap_name: str = "inferno",
        ground_truth_xy: Optional[list[tuple[float, float]]] = None,
        detected_peak_xy: Optional[tuple[float, float]] = None,
        show_peak: bool = True,
        evidence: Optional[dict] = None,
        chance_colour: bool = False,
        overlay: Optional[dict] = None,
    ) -> None:
        arr = np.asarray(data_2d, dtype=np.float64)
        self._data = arr
        self._gx = np.asarray(grid_x, dtype=np.float64)
        self._gy = np.asarray(grid_y, dtype=np.float64)
        self._gt_targets = list(ground_truth_xy or [])

        # PyQtGraph ImageItem expects [x, y] layout when rect is given in (x0, y0, w, h)
        self.img_item.setImage(arr.T, autoLevels=False, levels=levels)
        x0, x1 = float(self._gx[0]), float(self._gx[-1])
        y0, y1 = float(self._gy[0]), float(self._gy[-1])
        self.img_item.setRect(pg.QtCore.QRectF(x0, y0, x1 - x0, y1 - y0))
        try:
            self.cbar.setColorMap(pg.colormap.get(cmap_name))
        except Exception:  # noqa: BLE001
            pass
        self.cbar.setLevels(levels)

        if self._gt_targets:
            self._gt_scatter.setData([p[0] for p in self._gt_targets], [p[1] for p in self._gt_targets])
        else:
            self._gt_scatter.setData([], [])

        if detected_peak_xy is not None:
            px, py = detected_peak_xy
        else:
            iy, ix = np.unravel_index(int(np.nanargmax(arr)), arr.shape)
            px, py = float(self._gx[ix]), float(self._gy[iy])
        self._pk_scatter.setData([px] if show_peak else [], [py] if show_peak else [])
        self._hover_only = overlay is not None or not show_peak  # on a result the crosshair comes with the mouse
        self._fit_profiles()
        self.cursor_2d.stop_animations()
        self.cursor_2d.set_bounds((x0, x1), (y0, y1))
        self.cursor_2d.set_visible(True)
        self.cursor_2d.move_to(QPointF(px, py))
        if self._hover_only:
            self.cursor_2d.set_visible(False)
        self._draw_overlay(overlay or {})
        self._trust = (evidence, chance_colour, cmap_name, levels)
        self._show_trust()

    _SIGNS = {"supported": ("✓", "success"), "weak": ("?", "warning"), "not supported": ("✗", "error")}

    def _show_trust(self) -> None:
        """The grade above the picture, a ring at a spot that can be trusted, grey below the chance level."""
        evidence, chance_colour, cmap_name, levels = self._trust
        grade = (evidence or {}).get("grade")
        self.lbl_trust.setVisible(grade is not None)
        self.lbl_readout.setVisible(grade is None)
        self.chk_everything.setVisible(grade is not None and chance_colour)
        self._ring.setData([], [])
        self._ring_text.setVisible(False)
        if grade is None:
            return
        sign, tone = self._SIGNS[grade]
        if grade == "not supported":
            short = "Not supported: no agreed spot"
        else:
            short = f"{grade.capitalize()}: {evidence['paths_in_step']} of {evidence['n_paths']} paths agree"
        self.lbl_trust.setText(f"{sign} {short}")
        self.lbl_trust.setToolTip(evidence["sentence"])
        self.lbl_trust.setStyleSheet(f"color: {role(tone)}; font-weight: 600;")
        if grade == "not supported":
            self._pk_scatter.setData([], [])  # no marker on a spot that means nothing
            self.cursor_2d.set_visible(False)
            self._hover_only = True
        else:
            x, y, r = evidence["x_m"], evidence["y_m"], evidence.get("radius_m", 0.01)
            turn = np.linspace(0, 2 * np.pi, 90)
            style = Qt.PenStyle.SolidLine if grade == "supported" else Qt.PenStyle.DashLine
            self._ring.setData(x + r * np.cos(turn), y + r * np.sin(turn), pen=pg.mkPen(role(tone), width=2.5, style=style))
            self._ring_text.setText(f"{1e3 * x:.0f}, {1e3 * y:.0f} mm", color=role(tone))
            self._ring_text.setPos(x, y + r)
            self._ring_text.setVisible(True)
        if chance_colour and not self.chk_everything.isChecked():
            self._grey_below(evidence, grade, cmap_name, levels)

    def _grey_below(self, evidence: dict, grade: str, cmap_name: str, levels: tuple[float, float]) -> None:
        low, high = levels
        level = float(evidence.get("chance_level", 1.0))
        value = 10.0 * np.log10(max(level, 1e-12)) if low < 0 else level
        q = 1.0 if grade == "not supported" else float(np.clip((value - low) / (high - low), 0.0, 1.0))
        colours = pg.colormap.get(cmap_name)
        stops = list(np.linspace(0.0, q, 8)) if q > 0 else [0.0]
        rgb = [[int(40 + 150 * s)] * 3 + [255] for s in stops]
        if q < 1.0:
            for s in np.linspace(q + 1e-3, 1.0, 16):
                stops.append(float(s))
                rgb.append([int(v) for v in colours.map(float(s), mode=colours.BYTE)])
        self.cbar.setColorMap(pg.ColorMap(np.array(stops), np.array(rgb, dtype=np.ubyte)))

    def _on_hover(self, scene_pos: Any) -> None:
        if self._hover_only and self._data is not None:
            self.cursor_2d.set_visible(self.plot_img.vb.sceneBoundingRect().contains(scene_pos))

    def _on_click(self, ev: Any) -> None:
        """A left click on the image brings the cursor there."""
        if self._data is None or ev.isAccepted() or ev.button() != Qt.MouseButton.LeftButton:
            return
        if self.plot_img.vb.sceneBoundingRect().contains(ev.scenePos()):
            self.cursor_2d.glide_to(self.plot_img.vb.mapSceneToView(ev.scenePos()))

    def eventFilter(self, obj: QObject, ev: QEvent) -> bool:  # noqa: N802 - Qt API
        """Arrow keys move the cursor by one pixel, with Shift by ten; F11 fills the screen."""
        if obj is self.glw and ev.type() == QEvent.Type.KeyPress and ev.key() == Qt.Key.Key_F11:
            self._detach.toggle_fullscreen()
            return True
        if obj is self.glw and ev.type() == QEvent.Type.KeyPress and self._data is not None:
            step = {
                Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0), Qt.Key.Key_Up: (0, 1), Qt.Key.Key_Down: (0, -1),
            }.get(ev.key())
            if step is not None:
                n = 10 if ev.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1
                self.cursor_2d.stop_animations()
                ix, iy = self._cursor_pixel()
                at = []
                for grid, i, d in ((self._gx, ix, step[0]), (self._gy, iy, step[1])):
                    d = d if grid[-1] >= grid[0] else -d
                    at.append(float(grid[int(np.clip(i + n * d, 0, grid.size - 1))]))
                self.cursor_2d.move_to(QPointF(*at))
                return True
        return super().eventFilter(obj, ev)

    def _cursor_pixel(self) -> tuple[int, int]:
        at = self.cursor_2d.pos()
        return int(np.argmin(np.abs(self._gx - at.x()))), int(np.argmin(np.abs(self._gy - at.y())))

    def _update_cuts(self) -> None:
        if self._data is None or self._gx is None or self._gy is None:
            return
        at = self.cursor_2d.pos()
        xv, yv = at.x(), at.y()
        ix, iy = self._cursor_pixel()
        val = float(self._data[iy, ix])
        unit = " dB" if float(np.nanmin(self._data)) < 0 and float(np.nanmax(self._data)) <= 0.01 else " (of 1)" if 0 <= float(np.nanmin(self._data)) and float(np.nanmax(self._data)) <= 1.001 else ""
        self._xcut_curve.setData(self._gx, self._data[iy, :])
        self._ycut_curve.setData(self._data[:, ix], self._gy)

        k = getattr(self, "_mm_per_unit", 1e3)
        err_txt = ""
        muted = role("text_muted")
        rows = [
            f'<b>{xv*k:.2f}, {yv*k:.2f} mm</b>',
            f'<span style="color:{muted}">Value</span>&nbsp; {val:.3f}{unit}',
        ]
        if self._gt_targets:
            d_min = min(np.hypot(xv - gx, yv - gy) for gx, gy in self._gt_targets)
            err_txt = f"  |  dist to GT={d_min*k:.2f} mm"
            rows.append(f'<span style="color:{muted}">To true target</span>&nbsp; {d_min*k:.2f} mm')
        self.cursor_2d.set_html(f'<div style="color:{role("text")}; white-space:nowrap; margin-left:5px">' + "<br>".join(rows) + "</div>")
        self.lbl_readout.setText(f"Cursor: x={xv*k:.2f} mm, y={yv*k:.2f} mm, val={val:.3f}{unit}{err_txt}")
