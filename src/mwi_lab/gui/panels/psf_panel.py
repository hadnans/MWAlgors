"""PSF tab: how sharp an algorithm draws a point, what limits it, and which targets it can tell apart.

One point target is simulated with the antennas and the sweep of the loaded scan, and imaged.
- Image and cuts:      the spot, its two cuts and measured against possible widths
- Signal:              |S(f)| with the window, and the pulse (or the filter factors of a regularized inverse)
- Compare algorithms:  the same target with every fast method
- Two targets:         from which distance two equal targets show as two
- Where it is sharp:   smallest possible spot over the imaging area, and the measured widths along y
"""

from __future__ import annotations

import csv
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)
from scipy.ndimage import zoom

from mwi_lab.gui.words import nice_name
from mwi_lab.algorithms._core.psf import (
    WINDOW_BROADENING,
    antenna_response,
    PSFResult,
    SeparationResult,
    compute_psf,
    point_target_dataset,
    psf_vs_depth,
    resolution_map,
    separate_two_targets,
)
from mwi_lab.algorithms._core.spec import lane_color, lane_label
from mwi_lab.gui.paths import remember_dir, start_path
from mwi_lab.gui.plotting import ImageMarkerWidget, MarkerPlotWidget, format_si
from mwi_lab.gui.theme import color as theme_color
from mwi_lab.physics.tissue import list_tissues
from mwi_lab.gui.widgets import (
    TileRow,
    constrain_input,
    make_card,
    make_primary_button,
    make_secondary_button,
)

ContextFn = Callable[[], tuple[dict[str, Any], Any, Any]]  # -> (registry, dataset | None, domain)
RunAsyncFn = Callable[..., Any]

#: Adaptive methods that solve a matrix per pixel: minutes on a scan with all antenna pairs.
_SLOW = frozenset({"mvdr", "robust_capon", "eibmv_rcb_auto"})
_AUTO_LIMIT_S = 4.0  # a change of a setting recomputes by itself if the last run was this fast

_ROW_HELP = {
    "Range width": "Width of the spot at half power, away from the antennas.",
    "Cross-range width": "Width of the spot at half power, sideways.",
    "Strongest false echo": "Brightest place outside the spot, below the target.",
    "False echo across": "Highest side peak on the sideways cut.",
    "Energy outside the spot": "All the power outside the spot compared with the power inside it.",
    "Position error": "Distance from the true target to the strongest point.",
    "Computing time": "Time to compute the pictures of this point.",
}


def _mm(value: Any, digits: int = 1) -> str:
    return f"{1e3 * value:.{digits}f} mm" if value is not None and np.isfinite(value) else "—"


def _yielding(w: Any) -> Any:
    """Takes the room that is left instead of making the page scroll."""
    w.setMinimumSize(200, 110)
    w.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
    return w


class _NumberItem(QTableWidgetItem):
    """Sorts by value; missing values last."""

    def __init__(self, text: str, value: float) -> None:
        super().__init__(text)
        self.number = value if np.isfinite(value) else np.inf

    def __lt__(self, other: Any) -> bool:
        return self.number < other.number if isinstance(other, _NumberItem) else super().__lt__(other)


class PSFPanel(QWidget):
    properties_changed = Signal()  # ProvidesProperties (the form is static)

    def __init__(self, get_context: ContextFn, run_async: RunAsyncFn | None = None, get_last_result: Callable[[], Any] | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._get_context = get_context
        self._run_async = run_async
        self._get_last_result = get_last_result
        self.last: PSFResult | None = None
        self.overlay: PSFResult | None = None
        self.separation: SeparationResult | None = None
        self._band: Any = None  # shaded measured width in the cut plot
        self._compared: dict[str, tuple[PSFResult, str, str]] = {}  # id -> (result, psf_kind, name)
        self.dataset_buttons: list[QPushButton] = []
        self._number = 0  # of the newest request; older answers are dropped
        self._took_s = 0.0
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(450)
        self._timer.timeout.connect(self.compute)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(8)
        root.addWidget(self._build_controls())
        self.tiles = TileRow(["Range width", "Cross-range width", "Strongest false echo", "Position error"])
        self.tiles._cell_px = 130  # two by two beside the picture
        self.lbl_banner = QLabel("Choose an algorithm and press Compute PSF.")
        self.lbl_banner.setWordWrap(True)
        self.lbl_banner.setProperty("role", "status_pill")

        self.view_tabs = QTabWidget()
        self.view_tabs.setDocumentMode(True)
        self.view_tabs.addTab(self._build_image_view(), "Image and cuts")
        self.view_tabs.addTab(self._build_signal_view(), "Signal")
        self.view_tabs.addTab(self._build_compare_view(), "Compare algorithms")
        self.view_tabs.addTab(self._build_separation_view(), "Two targets")
        self.view_tabs.addTab(self._build_map_view(), "Where it is sharp")
        self.view_tabs.tabBar().setToolTip("How sharp an algorithm draws one point, and what your antennas and band allow.")
        root.addWidget(self.view_tabs, 1)

        # Saving and reusing (hosted by the properties dock)
        self._props = QWidget()
        pl = QVBoxLayout(self._props)
        pl.setContentsMargins(8, 8, 8, 8)
        c_save, l_save = make_card("Save and reuse")
        self.btn_use_last = make_secondary_button("Show last image", "Show the last reconstructed image of the Algorithms page here.", self.load_last_reconstructed_image)
        self.btn_export_img = make_secondary_button("Save spot image (PNG)...", "Save the image and its cuts.", self.export_psf_image)
        self.btn_export_all = make_secondary_button("Save all plots (PNG)...", "Save image, cuts, spectrum and pulse in one picture.", self.export_full_psf_view)
        self.btn_export_csv = make_secondary_button("Save cuts and table (CSV)...", "Save the numbers as text.", self.export_csv)
        for b in (self.btn_use_last, self.btn_export_img, self.btn_export_all, self.btn_export_csv):
            l_save.addWidget(b)
        pl.addWidget(c_save)
        pl.addStretch(1)

        self._mark_empty()

        for signal in (self.cb_algo.activated, self.cb_overlay.activated, self.cb_window.activated, self.chk_use_ds.toggled,
                       self.sp_x.valueChanged, self.sp_y.valueChanged):
            signal.connect(self._setting_changed)
        self.cb_material.activated.connect(self._setting_changed)
        self.cb_response.activated.connect(self._setting_changed)
        for signal in (self.cb_window.currentIndexChanged, self.cb_overlay.currentIndexChanged, self.chk_use_ds.toggled,
                       self.cb_material.currentIndexChanged, self.cb_response.currentIndexChanged):
            signal.connect(self._name_more_settings)

    # ------------------------------------------------------------------ build
    def _build_controls(self) -> QWidget:
        card = QWidget()
        lay = QVBoxLayout(card)
        lay.setContentsMargins(0, 0, 0, 0)
        self.cb_algo, self.cb_overlay, self.cb_window = QComboBox(), QComboBox(), QComboBox()
        for cb, low, high in ((self.cb_algo, 160, 420), (self.cb_overlay, 130, 420), (self.cb_window, 90, 120)):
            constrain_input(cb, low, high)
            cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cb_overlay.setToolTip("A second algorithm, drawn dashed in the cuts.")
        self.cb_window.addItems(list(WINDOW_BROADENING))
        self.cb_window.setCurrentText("hann")
        self.cb_window.setToolTip("Window over the frequencies: a softer one has weaker side echoes and a wider pulse.")
        self.sp_x, self.sp_y = QDoubleSpinBox(), QDoubleSpinBox()
        for sp, axis in ((self.sp_x, "x"), (self.sp_y, "y")):
            sp.setRange(-500.0, 500.0)
            sp.setDecimals(1)
            sp.setSingleStep(5.0)
            sp.setSuffix(" mm")
            sp.setToolTip(f"Position of the point target, {axis}.")
            constrain_input(sp, 90, 120)
        self.chk_use_ds = QCheckBox("Use loaded geometry")
        self.chk_use_ds.setChecked(True)
        self.chk_use_ds.setToolTip("Simulate with the antennas and frequencies of the loaded scan. Off: a ring of 36 antennas, 1 to 6 GHz.")
        self.btn_compute = make_primary_button("Compute PSF", "Simulate the point target, image it and measure the spot.", self.compute)
        self.btn_more = QToolButton()
        self.btn_more.setText("More settings ▾")
        self.btn_more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.btn_more.setToolTip("Window, second algorithm and geometry.")
        more = QWidget()
        form = QFormLayout(more)
        form.addRow("Window", self.cb_window)
        form.addRow("Compare with", self.cb_overlay)
        self.cb_material, self.cb_response = QComboBox(), QComboBox()
        self.cb_material.addItem("As in the scan", userData=None)
        for name in list_tissues():
            self.cb_material.addItem(nice_name(name), userData=name)
        self.cb_material.setToolTip("Send the wave through a tissue, to see the blur that comes from the tissue itself.")
        self.cb_response.addItem("Ideal", userData="ideal")
        self.cb_response.addItem("Measured", userData="measured")
        self.cb_response.setToolTip("Measured: the first wave of your empty scan stands for the antennas.")
        form.addRow("Material", self.cb_material)
        form.addRow("Antenna response", self.cb_response)
        form.addRow(self.chk_use_ds)
        menu = QMenu(self.btn_more)
        action = QWidgetAction(menu)
        action.setDefaultWidget(more)
        menu.addAction(action)
        self.btn_more.setMenu(menu)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(self.cb_algo, 1)
        row.addWidget(QLabel("Point x"))
        row.addWidget(self.sp_x)
        row.addWidget(QLabel("y"))
        row.addWidget(self.sp_y)
        row.addWidget(self.btn_compute)
        row.addWidget(self.btn_more)
        row.addStretch(1)
        lay.addLayout(row)
        return card

    def _name_more_settings(self, *_: Any) -> None:
        """The button says which hidden settings are not the usual ones."""
        changed = []
        if self.cb_window.currentText() != "hann":
            changed.append(f"window: {self.cb_window.currentText()}")
        if self.cb_overlay.currentIndex() > 0:
            changed.append("with a second algorithm")
        if not self.chk_use_ds.isChecked():
            changed.append("own ring")
        if self.cb_material.currentData():
            changed.append(nice_name(self.cb_material.currentData()))
        if self.cb_response.currentData() == "measured":
            changed.append("measured antennas")
        self.btn_more.setText(f"More settings ({', '.join(changed)}) ▾" if changed else "More settings ▾")

    @staticmethod
    def _plot(x: str, x_unit: str, y: str, y_unit: str = "") -> MarkerPlotWidget:
        p = MarkerPlotWidget(x_label=x, x_unit=x_unit, y_label=y, y_unit=y_unit)
        return _yielding(p)

    def _build_image_view(self) -> QWidget:
        self._plots_widget = QWidget()
        lay = QVBoxLayout(self._plots_widget)
        lay.setContentsMargins(0, 6, 0, 0)
        split = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        self.chk_zoom = QCheckBox("Close-up of the spot")
        self.chk_zoom.setToolTip("Off: the whole imaging area, where false echoes show.")
        self.chk_zoom.toggled.connect(self._draw_image)
        self.img = _yielding(ImageMarkerWidget())
        self.img.show_profiles(False)
        self.img.cbar.getAxis("right").setLabel("dB")
        self._outline = pg.IsocurveItem(level=-3.0)
        self._outline.setParentItem(self.img.img_item)
        self._echo_ring = pg.ScatterPlotItem(size=18, symbol="o", brush=pg.mkBrush(None))
        self._echo_text = pg.TextItem(anchor=(0.5, 1.4))
        self.img.plot_img.addItem(self._echo_ring)
        self.img.plot_img.addItem(self._echo_text)
        # In the picture's own top row, between the readout and its buttons, so that nothing overlaps.
        self.img.top_bar.insertWidget(1, self.chk_zoom)
        self.img.plot_img.setRange(xRange=(-0.1, 0.1), yRange=(-0.1, 0.1))  # millimetres before the first run
        ll.addWidget(self.img, 1)
        split.addWidget(left)
        column = QWidget()
        cl = QVBoxLayout(column)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.addWidget(self.lbl_banner)
        cl.addWidget(self.tiles)
        right = QSplitter(Qt.Orientation.Vertical)
        cl.addWidget(right, 1)
        self.plot_cut = self._plot("Offset from peak", "mm", "Level", "dB")
        right.addWidget(self.plot_cut)
        self.tbl = _yielding(QTableWidget(0, 4))
        self.tbl.setHorizontalHeaderLabels(["", "Possible", "Measured", "Verdict"])
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl.setToolTip("Possible: perfect focusing with these antennas, frequencies and window.")
        self.tbl.setContextMenuPolicy(Qt.ContextMenuPolicy.ActionsContextMenu)
        copy = QAction("Copy table", self.tbl)
        copy.triggered.connect(self.copy_table)
        self.tbl.addAction(copy)
        right.addWidget(self.tbl)
        right.setSizes([300, 210])
        scroll = QScrollArea()  # a low window scrolls this column and leaves the picture its full height
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(column)
        split.addWidget(scroll)
        split.setSizes([620, 460])
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        lay.addWidget(split)
        return self._plots_widget

    def _build_signal_view(self) -> QWidget:
        self._signal_widget = QWidget()
        lay = QVBoxLayout(self._signal_widget)
        lay.setContentsMargins(0, 6, 0, 0)
        row = QSplitter(Qt.Orientation.Horizontal)
        self.plot_f = self._plot("Frequency", "GHz", "Normalized")
        self.plot_t = self._plot("Time", "ns", "Normalized")
        row.addWidget(self.plot_f)
        row.addWidget(self.plot_t)
        lay.addWidget(row, 1)
        self.lbl_rel = QLabel("")
        self.lbl_rel.setWordWrap(True)
        self.lbl_rel.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(self.lbl_rel)
        return self._signal_widget

    def _build_compare_view(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 6, 0, 0)
        bar = QHBoxLayout()
        self.btn_compare = make_primary_button("Compare", "Image the same target with every method that focuses time signals.", self.compute_compare)
        self.chk_slow = QCheckBox("Include slow adaptive methods")
        self.chk_slow.setToolTip("MVDR and Capon solve a matrix for every pixel. With all antenna pairs this takes minutes.")
        bar.addWidget(self.btn_compare)
        bar.addWidget(self.chk_slow)
        bar.addStretch(1)
        lay.addLayout(bar)
        self.lbl_compare = QLabel("A small spot is good only together with weak false echoes. Double-click a row to open that method.")
        self.lbl_compare.setProperty("role", "muted")
        self.lbl_compare.setWordWrap(True)
        lay.addWidget(self.lbl_compare)
        self.tbl_compare = _yielding(QTableWidget(0, 6))
        self.tbl_compare.setHorizontalHeaderLabels(["Algorithm", "Range width", "Cross-range width", "Strongest false echo", "Position error", "Time"])
        self.tbl_compare.verticalHeader().setVisible(False)
        self.tbl_compare.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_compare.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tbl_compare.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_compare.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.tbl_compare.cellDoubleClicked.connect(self._open_compared)
        self.tbl_compare.itemSelectionChanged.connect(self._compare_selected)
        self.plot_choice = pg.PlotWidget()
        self.plot_choice.setLabel("bottom", "Spot area (mm²)")
        self.plot_choice.setLabel("left", "Strongest false echo (dB)")
        self.plot_choice.setToolTip("Bottom left is best: a small spot and weak false echoes.")
        _yielding(self.plot_choice)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self.tbl_compare)
        split.addWidget(self.plot_choice)
        split.setSizes([560, 420])
        self.plot_together = self._plot("Offset from peak", "mm", "Level", "dB")
        self.plot_together.hide()
        stack = QSplitter(Qt.Orientation.Vertical)
        stack.addWidget(split)
        stack.addWidget(self.plot_together)
        stack.setSizes([330, 220])
        lay.addWidget(stack, 1)
        self.btn_together = make_secondary_button("Show together", "Select two or more rows, then draw their cuts in one plot.", self.show_together)
        self.btn_together.setEnabled(False)
        bar.insertWidget(2, self.btn_together)
        return page

    def _selected_ids(self) -> list[str]:
        rows = sorted({i.row() for i in self.tbl_compare.selectedIndexes()})
        return [self.tbl_compare.item(r, 0).data(Qt.ItemDataRole.UserRole) for r in rows]

    def _compare_selected(self) -> None:
        self.btn_together.setEnabled(len([a for a in self._selected_ids() if a in self._compared]) >= 2)
        self._draw_choice()

    def _draw_choice(self) -> None:
        """One point per method: spot area against strongest false echo. Hollow: not linear."""
        plot = self.plot_choice
        plot.clear()
        points = []
        for aid, (result, kind, name) in self._compared.items():
            me = result.measured
            x = 1e6 * me.get("axial_fwhm_m", np.nan) * me.get("cross_fwhm_m", np.nan)
            y = me.get("sidelobe_db", np.nan)
            if np.isfinite(x) and np.isfinite(y):
                points.append((aid, float(x), float(y), kind, name))
        if not points:
            return
        xs, ys = np.array([p[1] for p in points]), np.array([p[2] for p in points])
        # best: low on both, each scaled to the range seen
        score = (xs - xs.min()) / (np.ptp(xs) or 1.0) + (ys - ys.min()) / (np.ptp(ys) or 1.0)
        chosen = set(self._selected_ids())
        labelled = {points[i][0] for i in np.argsort(score)[:5]} | chosen
        accent, text = theme_color("accent"), theme_color("text")
        spots = []
        for aid, x, y, kind, name in points:
            fill = pg.mkBrush(None) if kind == "effective" else pg.mkBrush(accent)
            edge = pg.mkPen(theme_color("warning"), width=3) if aid in chosen else pg.mkPen(accent, width=1.5)
            tip = f"{name}: {x:.0f} mm², {y:.0f} dB"
            if kind == "effective":
                tip += "\nNot linear: a small spot here does not prove that two targets can be told apart. Use the tab Two targets."
            spots.append({"pos": (x, y), "data": (aid, tip), "brush": fill, "pen": edge, "size": 11})
            if aid in labelled:
                label = pg.TextItem(name, color=text, anchor=(0.0, 1.0))
                label.setPos(x, y)
                plot.addItem(label, ignoreBounds=True)
        scatter = pg.ScatterPlotItem(hoverable=True, tip=lambda x, y, data: data[1])
        scatter.addPoints(spots)
        scatter.sigClicked.connect(self._point_clicked)
        plot.addItem(scatter)
        self._choice = scatter
        plot.autoRange(padding=0.15)

    def _point_clicked(self, _item: Any, points: Any, *_args: Any) -> None:
        if len(points):
            aid = points[0].data()[0]
            for row in range(self.tbl_compare.rowCount()):
                if self.tbl_compare.item(row, 0).data(Qt.ItemDataRole.UserRole) == aid:
                    self.tbl_compare.selectRow(row)

    def show_together(self) -> None:
        """The cuts of the selected methods in one plot: range solid, cross-range dashed."""
        plot = self.plot_together
        plot.clear_curves()
        chosen = [a for a in self._selected_ids() if a in self._compared]
        if len(chosen) < 2:
            return
        for i, aid in enumerate(chosen):
            result, _, name = self._compared[aid]
            colour = pg.intColor(i, hues=max(len(chosen), 6)).name()
            plot.plot_curve(1e3 * result.cut_s, result.axial_cut_db, f"{name} range", color=colour)
            plot.plot_curve(1e3 * result.cut_s, result.cross_cut_db, f"{name} cross-range", color=colour, style=Qt.PenStyle.DashLine)
        plot.setYRange(-40.0, 3.0, padding=0.0)
        plot.setXRange(-60.0, 60.0)
        plot.show()

    def _build_separation_view(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 6, 0, 0)
        bar = QHBoxLayout()
        self.cb_direction = QComboBox()
        self.cb_direction.addItem("Behind each other (range)", "range")
        self.cb_direction.addItem("Side by side (cross-range)", "cross")
        self.btn_separate = make_primary_button("Test two targets", "Image two equal targets at nine distances.", self.compute_separation)
        bar.addWidget(QLabel("Targets"))
        bar.addWidget(self.cb_direction)
        bar.addWidget(self.btn_separate)
        bar.addStretch(1)
        lay.addLayout(bar)
        self.lbl_separation = QLabel("Finds the distance from which two equal targets show as two.")
        self.lbl_separation.setWordWrap(True)
        lay.addWidget(self.lbl_separation)
        split = QSplitter(Qt.Orientation.Horizontal)
        self.plot_pair = self._plot("Along the line through both", "mm", "Level", "dB")
        self.plot_dip = self._plot("Distance between the targets", "mm", "Dip between them", "dB")
        split.addWidget(self.plot_pair)
        split.addWidget(self.plot_dip)
        lay.addWidget(split, 1)
        return page

    def _build_map_view(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 6, 0, 0)
        bar = QHBoxLayout()
        self.btn_map = make_primary_button("Draw map", "Smallest possible spot at 9 x 9 places, for your antennas, band and window.", self.compute_map)
        self.btn_sweep = make_secondary_button("Measure along y", "Widths of the chosen algorithm at five places along y.", self.compute_sweep)
        bar.addWidget(self.btn_map)
        bar.addWidget(self.btn_sweep)
        bar.addStretch(1)
        lay.addLayout(bar)
        self.lbl_map = QLabel("Shows how the smallest possible spot changes over the imaging area.")
        self.lbl_map.setWordWrap(True)
        lay.addWidget(self.lbl_map)
        split = QSplitter(Qt.Orientation.Horizontal)
        self.img_map = _yielding(ImageMarkerWidget())
        self.img_map.show_profiles(False)
        self.plot_sweep = self._plot("Target y", "mm", "Width", "mm")
        split.addWidget(self.img_map)
        split.addWidget(self.plot_sweep)
        lay.addWidget(split, 1)
        return page

    def properties_widget(self) -> QWidget | None:
        """Saving and reusing; the settings themselves are on the page."""
        return self._props

    # ------------------------------------------------------------------ registry
    def populate_registry(self, registry: dict[str, Any]) -> None:
        self.cb_algo.clear()
        self.cb_overlay.clear()
        self.cb_overlay.addItem("— none —", userData="")
        for aid, e in registry.items():
            m = e.manifest
            if e.kind != "image" or m.psf_kind == "none":
                continue
            label = f"{m.name} · {lane_label(m.input_lane)}"
            self.cb_algo.addItem(label, userData=aid)
            self.cb_overlay.addItem(label, userData=aid)
            self.cb_algo.setItemData(self.cb_algo.count() - 1, f"PSF kind: {m.psf_kind}", Qt.ItemDataRole.ToolTipRole)
        self.select("das")

    def select(self, aid: str) -> None:
        i = self.cb_algo.findData(aid)
        if i >= 0 and i != self.cb_algo.currentIndex():
            self.cb_algo.setCurrentIndex(i)
            self._setting_changed()

    # ------------------------------------------------------------------ compute
    def _setting_changed(self, *_args: Any) -> None:
        """Keep the shown result in step with the settings when that is quick; otherwise say that it is old."""
        self.clear_old_results()
        if self.last is None:
            return
        if self._run_async is not None and self._took_s < _AUTO_LIMIT_S and self.cb_algo.currentData() not in _SLOW:
            self._timer.start()
        else:
            self.lbl_banner.setText("The settings changed. Press Compute PSF to update the result.")

    def _mark_empty(self) -> None:
        """An empty plot says what to press."""
        for plot, text in ((self.plot_cut, "Press Compute PSF"), (self.plot_f, "Press Compute PSF"), (self.plot_t, "Press Compute PSF"),
                           (self.plot_choice, "Press Compare"), (self.plot_pair, "Press Test two targets"),
                           (self.plot_dip, "Press Test two targets"), (self.plot_sweep, "Press Measure along y")):
            if hasattr(plot, "set_hint"):
                plot.set_hint(text)
            else:
                plot.getPlotItem().setTitle(None if plot.listDataItems() else text)

    def clear_old_results(self, *_args: Any) -> None:
        """Compare, Two targets and the map belong to the settings and scan they were computed with."""
        if self.tbl_compare.rowCount():
            self.tbl_compare.setRowCount(0)
            self._compared = {}
            self.plot_choice.clear()
            self.plot_together.hide()
        if self.plot_pair._curves or self.plot_dip._curves:  # noqa: SLF001
            self.plot_pair.clear_curves()
            self.plot_dip.clear_curves()
            self.lbl_separation.setText("The settings or the scan changed. Press Test two targets again.")
        if self.plot_sweep._curves:  # noqa: SLF001
            self.plot_sweep.clear_curves()
            self.lbl_map.setText("The settings or the scan changed. Compute the map again.")
        self._mark_empty()

    def export_csv(self, path: str | None = None) -> str | None:
        """The numbers table, then the two cuts."""
        r = self.last
        if r is None:
            return None
        if path is None or isinstance(path, bool):
            path, _ = QFileDialog.getSaveFileName(self, "Save cuts and table", start_path("save", "psf.csv"), "CSV (*.csv)")
            remember_dir("save", path)
        if not path:
            return None
        with open(path, "w", newline="", encoding="utf-8-sig") as handle:
            out = csv.writer(handle)
            out.writerow(["Value", "Possible", "Measured", "Verdict"])
            out.writerows([self.tbl.item(i, j).text() for j in range(4)] for i in range(self.tbl.rowCount()))
            out.writerow([])
            out.writerow(["Offset (mm)", "Range (dB)", "Cross-range (dB)"])
            out.writerows((f"{1e3 * s:.3f}", f"{a:.2f}", f"{c:.2f}") for s, a, c in zip(r.cut_s, r.axial_cut_db, r.cross_cut_db))
        return path

    def _setup(self) -> tuple[dict[str, Any], Any, Any, tuple[float, float], str]:
        """(registry, template, domain, target, window) as set now."""
        registry, ds, domain = self._get_context()
        template = ds if self.chk_use_ds.isChecked() else None
        return registry, template, domain, (self.sp_x.value() * 1e-3, self.sp_y.value() * 1e-3), self.cb_window.currentText()

    def _start(self, job: Callable[[], Any], done: Callable[[Any], None], label: str, button: QPushButton) -> None:
        if self._run_async is None:
            done(job())
        else:
            self._run_async(job, done, label, trigger_widgets=[button], guard_dataset=False)

    def compute(self) -> None:
        aid, ov = self.cb_algo.currentData(), self.cb_overlay.currentData()
        if not aid:
            return
        self._timer.stop()
        registry, template, domain, r0, window = self._setup()
        self._number += 1
        number = self._number

        tissue = self.cb_material.currentData()
        measured = self.cb_response.currentData() == "measured"
        response = antenna_response(template) if measured else None
        extra = {"tissue": tissue, "response": response}

        def job() -> tuple[PSFResult, PSFResult | None, float]:
            t0 = time.perf_counter()
            main = compute_psf(registry, aid, domain, template, r0, window=window, **extra)
            if measured and response is None:
                main.notes.append("No empty scan with transmissions, so the antennas are ideal.")
            if tissue:
                plain = compute_psf(registry, aid, domain, template, r0, window=window, tissue_lossy=False, **extra)

                def spot(q: PSFResult) -> float:
                    return float(np.nanmax([q.measured.get("axial_fwhm_m", np.nan), q.measured.get("cross_fwhm_m", np.nan), 0.0]))

                if spot(plain) > 0 and spot(main) > 0:
                    main.notes.append(f"In {nice_name(tissue)} the spot is {spot(main) / spot(plain):.1f} times as wide as in a loss-free material.")
            other = None
            if ov and ov != aid:
                try:
                    other = compute_psf(registry, ov, domain, template, r0, window=window, **extra)
                except Exception as exc:  # noqa: BLE001 - the overlay is optional
                    main.notes.append(f"'{ov}' could not be computed: {exc}")
            return main, other, time.perf_counter() - t0

        def done(out: tuple[PSFResult, PSFResult | None, float]) -> None:
            if number == self._number:
                self._took_s = out[2]
                self._show(out[:2])

        self._start(job, done, "Computing PSF...", self.btn_compute)

    def compute_sweep(self) -> None:
        aid = self.cb_algo.currentData()
        if not aid:
            return
        registry, template, domain, r0, window = self._setup()
        ys = np.linspace(float(domain.y[0]) * 0.7, float(domain.y[-1]) * 0.7, 5)
        places = [(r0[0], float(y)) for y in ys]

        def done(out: dict[str, np.ndarray]) -> None:
            p = self.plot_sweep
            p.clear_curves()
            y = 1e3 * out["positions"][:, 1]
            p.plot_curve(y, 1e3 * out["axial_fwhm_m"], f"{aid} range", color=theme_color("accent"))
            p.plot_curve(y, 1e3 * out["cross_fwhm_m"], f"{aid} cross-range", color=theme_color("warning"))
            for it in p._curves.values():  # noqa: SLF001 - add symbols for the few samples
                it.item.setSymbol("o")
                it.item.setSymbolSize(7)
                it.item.setSymbolBrush(it.color)
            p.autoRange()

        self._start(lambda: psf_vs_depth(registry, aid, domain, template, places, window=window), done, "Measuring along y...", self.btn_sweep)

    def compute_map(self) -> None:
        _registry, template, domain, r0, window = self._setup()

        def done(out: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
            x, y, w = out
            good = w[np.isfinite(w)]
            if not good.size:
                self.lbl_map.setText("These antennas cannot focus in this area.")
                return
            low, high = 1e3 * float(good.min()), 1e3 * float(good.max())
            smooth = zoom(1e3 * np.where(np.isfinite(w), w, good.max()), 9, order=1, grid_mode=False)
            fx, fy = np.linspace(x[0], x[-1], smooth.shape[1]), np.linspace(y[0], y[-1], smooth.shape[0])
            self.img_map.set_image(smooth, fx, fy, levels=(low, max(high, low * 1.05)), cmap_name="viridis",
                                   ground_truth_xy=[r0])
            iy, ix = np.unravel_index(int(np.nanargmax(w)), w.shape)
            self.lbl_map.setText(
                f"The smallest possible spot is {low:.0f} mm wide at the best place and {high:.0f} mm at the worst "
                f"(x = {1e3 * x[ix]:.0f}, y = {1e3 * y[iy]:.0f} mm), in its widest direction. Colours are in mm; dark is sharp. "
                "Noise and an unknown medium make it wider."
            )

        self._start(lambda: resolution_map(point_target_dataset(template, r0), domain, window, n=9), done, "Drawing the resolution map...", self.btn_map)

    def compute_separation(self) -> None:
        aid = self.cb_algo.currentData()
        if not aid:
            return
        registry, template, _domain, r0, window = self._setup()
        direction = self.cb_direction.currentData()

        def job() -> Any:
            try:
                return separate_two_targets(registry, aid, template, r0, direction, window)
            except ValueError as exc:  # an answer for the page
                return str(exc)

        self._start(job, lambda out: self._show_separation(aid, out), "Testing two targets...", self.btn_separate)

    def compute_compare(self) -> None:
        registry, template, domain, r0, window = self._setup()
        ids = [a for a, e in registry.items() if e.kind == "image" and e.manifest.psf_kind != "none" and e.manifest.input_lane == "time_traces"]
        if not self.chk_slow.isChecked():
            ids = [a for a in ids if a not in _SLOW]
        chosen = self.cb_algo.currentData()
        if chosen and chosen not in ids and chosen not in _SLOW:
            ids.insert(0, chosen)

        def job(task_context: Any = None) -> list[tuple[str, dict[str, float], float, str]]:
            rows = []
            self._pending = {}
            for i, aid in enumerate(ids):
                if task_context is not None:
                    task_context.check_cancelled()
                    task_context.progress(int(100 * i / len(ids)), f"PSF of {aid}...")
                t0 = time.perf_counter()
                try:
                    result = compute_psf(registry, aid, domain, template, r0, window=window)
                    entry = registry[aid].manifest
                    self._pending[aid] = (result, entry.psf_kind, entry.name)
                    rows.append((aid, result.measured, time.perf_counter() - t0, ""))
                except Exception as exc:  # noqa: BLE001 - one method that cannot run must not stop the rest
                    rows.append((aid, {}, time.perf_counter() - t0, str(exc)))
            return rows

        self._start(job, lambda rows: self._show_compare(registry, rows), "Comparing the PSF of the algorithms...", self.btn_compare)

    # ------------------------------------------------------------------ display
    def refresh_theme(self) -> None:
        if self.last is not None:
            self._show((self.last, self.overlay))

    def _show(self, res: tuple[PSFResult, PSFResult | None]) -> None:
        r, ov = res
        self.last, self.overlay = r, ov
        me, th = r.measured, r.theory
        self.chk_zoom.blockSignals(True)
        self.chk_zoom.setEnabled(r.zoom_db.size > 0)
        if not r.zoom_db.size:
            self.chk_zoom.setChecked(False)
        self.chk_zoom.blockSignals(False)
        self._draw_image()

        def possible(key: str) -> str:
            v = th.get(key, np.nan)
            return f"possible {_mm(v)}" if np.isfinite(v) else ""

        side = me.get("sidelobe_db", np.nan)
        self.tiles.set_values([
            (_mm(me.get("axial_fwhm_m")), possible("axial_fwhm_m")),
            (_mm(me.get("cross_fwhm_m")), possible("cross_fwhm_m")),
            (f"{side:.0f} dB" if np.isfinite(side) else "—", "below the target"),
            (_mm(me.get("peak_error_m")), "of the strongest point"),
        ])

        # f view
        pf = self.plot_f
        pf.clear_curves()
        if r.freqs.size and r.spectrum_mag.size:
            pf.plot_curve(r.freqs / 1e9, r.spectrum_mag / (np.max(r.spectrum_mag) + 1e-30), "|S(f)| point target", color=theme_color("accent"))
            if r.window_curve.size == r.freqs.size:
                pf.plot_curve(r.freqs / 1e9, r.window_curve, f"Window {r.window}", color=theme_color("warning"), style=Qt.PenStyle.DashLine)
            pf.setXRange(float(r.freqs[0]) / 1e9, float(r.freqs[-1]) / 1e9)
            pf.setYRange(0.0, 1.05)

        # t view (or filter factors for regularized inverses)
        pt = self.plot_t
        pt.clear_curves()
        if r.filter_factors:
            pt.setLabel("bottom", "Singular value number")
            pt.setLabel("left", "Value")
            sv = r.filter_factors["singular_values"]
            n = np.arange(sv.size, dtype=np.float64)
            pt.plot_curve(n, sv / (sv[0] + 1e-30), "σ_n / σ_1", color=theme_color("text_muted"))
            pt.plot_curve(n, r.filter_factors["filter_factors"], "part kept", color=theme_color("success"))
            pt.setXRange(0, float(n[-1]))
            pt.setYRange(0.0, 1.05)
        elif r.t.size:
            pt.setLabel("bottom", "Time", units="ns")
            pt.setLabel("left", "Normalized")
            env = r.pulse_env / (np.max(r.pulse_env) + 1e-30)
            rf = r.pulse_rf / (np.max(np.abs(r.pulse_rf)) + 1e-30)
            pt.plot_curve(r.t * 1e9, rf, "Pulse", color=theme_color("text_muted"), width=1.2)
            pt.plot_curve(r.t * 1e9, env, "Envelope", color=theme_color("accent"))
            pt.plot_curve(r.t * 1e9, np.full_like(r.t, 1 / np.sqrt(2.0)), "−3 dB", color=theme_color("warning"), width=1.0, style=Qt.PenStyle.DotLine)
            i0 = int(np.argmax(env))
            w = me.get("pulse_width_s", np.nan)
            span = 6 * w if np.isfinite(w) else 1e-9
            pt.setXRange((r.t[i0] - span) * 1e9, (r.t[i0] + span) * 1e9)
            pt.setYRange(-1.05, 1.05)

        self._draw_cuts(r, ov)

        self._fill_table(r)
        self._mark_empty()
        self._explain_formulas(r)
        self._sum_up(r)

    def _draw_cuts(self, r: PSFResult, ov: PSFResult | None) -> None:
        """Both cuts, what perfect focusing would give, the -3 dB line and the measured width."""
        pc = self.plot_cut
        pc.clear_curves()
        if self._band is not None:
            pc.removeItem(self._band)
            self._band = None
        along, across, grey = theme_color("accent"), theme_color("warning"), theme_color("text_muted")
        for ideal, name in ((r.ideal_axial_db, "possible range"), (r.ideal_cross_db, "possible cross-range")):
            if ideal.size == r.cut_s.size:
                pc.plot_curve(1e3 * r.cut_s, ideal, name, color=grey, width=1.0)
        for q, style in ((r, Qt.PenStyle.SolidLine), (ov, Qt.PenStyle.DashLine)):
            if q is not None:
                pc.plot_curve(1e3 * q.cut_s, q.axial_cut_db, f"{q.algorithm_id} range", color=along, style=style)
                pc.plot_curve(1e3 * q.cut_s, q.cross_cut_db, f"{q.algorithm_id} cross-range", color=across, style=style)
        pc.plot_curve(1e3 * r.cut_s, np.full_like(r.cut_s, -3.0), "−3 dB", color=grey, width=1.0, style=Qt.PenStyle.DotLine)
        widths = [w for w in (r.measured.get("axial_fwhm_m", np.nan), r.measured.get("cross_fwhm_m", np.nan)) if np.isfinite(w)]
        spot = max(widths, default=0.0)
        if spot > 0:
            shade = pg.mkColor(along)
            shade.setAlpha(40)
            self._band = pg.LinearRegionItem((-500.0 * spot, 500.0 * spot), movable=False, brush=shade, pen=pg.mkPen(None))
            self._band.setZValue(-10)
            pc.addItem(self._band, ignoreBounds=True)
        pc.setYRange(-40.0, 3.0, padding=0.0)
        reach = 1e3 * min(4.0 * max(spot, 1e-3), float(r.cut_s[-1]))
        pc.setXRange(-reach, reach)

    def _draw_image(self, *_args: Any) -> None:
        r = self.last
        if r is None:
            return
        if self.chk_zoom.isChecked() and r.zoom_db.size:
            data, x, y = r.zoom_db, r.zoom_x, r.zoom_y
        else:
            data, x, y = r.image_db, r.grid_x, r.grid_y
        self.img.set_image(data, x, y, levels=(-40.0, 0.0), cmap_name="inferno", ground_truth_xy=[r.r0], show_peak=False)
        mark = pg.mkPen(theme_color("success"), width=2)
        self.img._gt_scatter.setSymbol("+")  # noqa: SLF001 - a small thin cross, the spot stays visible
        self.img._gt_scatter.setSize(11)  # noqa: SLF001
        self.img._gt_scatter.setPen(pg.mkPen(theme_color("success"), width=1))  # noqa: SLF001
        self.img._gt_scatter.setBrush(pg.mkBrush(None))  # noqa: SLF001
        self._outline.setPen(mark)
        self._outline.setData(np.asarray(data, dtype=np.float64).T)
        at, level = r.sidelobe_xy, r.measured.get("sidelobe_db", np.nan)
        shown = at is not None and np.isfinite(level) and x[0] <= at[0] <= x[-1] and y[0] <= at[1] <= y[-1]
        self._echo_ring.setData([at[0]] if shown else [], [at[1]] if shown else [])
        self._echo_ring.setPen(pg.mkPen("w", width=2))
        self._echo_text.setColor("w")
        self._echo_text.setText(f"false echo {level:.0f} dB".replace("-", "−") if shown else "")
        if shown:
            self._echo_text.setPos(*at)
        self.img.plot_img.autoRange(padding=0.02)

    def _fill_table(self, r: PSFResult) -> None:
        rows = r.comparison_rows()
        self.tbl.setRowCount(len(rows))
        for i, (name, possible, measured, unit) in enumerate(rows):
            def shown(value: float, unit: str = unit) -> str:
                if not np.isfinite(value):
                    return "–"
                if unit == "m":
                    return _mm(value)
                return f"{value:.0f} dB" if unit == "dB" else f"{value:.2f} s"

            verdict, good = "–", None
            if unit == "m" and np.isfinite(possible) and np.isfinite(measured) and possible > 0:
                good = measured <= 1.2 * possible
                verdict = "as good as possible" if good else "wider than needed"
            for j, text in enumerate((name, shown(possible), shown(measured), verdict)):
                item = QTableWidgetItem(text)
                item.setToolTip(_ROW_HELP[name])
                if j == 3 and good is not None:
                    item.setForeground(pg.mkColor(theme_color("success" if good else "warning")))
                self.tbl.setItem(i, j, item)
        self.tbl.resizeRowsToContents()
        self.tbl.setMinimumHeight(self.tbl.horizontalHeader().height() + self.tbl.verticalHeader().length() + 4)

    def copy_table(self) -> None:
        """The numbers as text, one row per line, ready for a spreadsheet."""
        lines = ["\t".join(self.tbl.horizontalHeaderItem(j).text() or "Value" for j in range(self.tbl.columnCount()))]
        for i in range(self.tbl.rowCount()):
            lines.append("\t".join(self.tbl.item(i, j).text() for j in range(self.tbl.columnCount())))
        QApplication.clipboard().setText("\n".join(lines))

    def _explain_formulas(self, r: PSFResult) -> None:
        th, rel = r.theory, []
        if "bandwidth_hz" in th:
            rel.append(f"Band B = {format_si(th['bandwidth_hz'], 'Hz', 3)} around {format_si(th['center_freq_hz'], 'Hz', 3)}. "
                       f"Pulse width = {WINDOW_BROADENING.get(r.window, 1.0):.2f} / B = {format_si(th['pulse_width_s'], 's', 3)}, "
                       f"which alone gives a range width of {_mm(th['band_fwhm_m'])}.")
            rel.append(f"Echoes repeat beyond {format_si(th['r_max_m'], 'm', 3)} (frequency step).")
        if "max_spacing_m" in th:
            far = th["max_spacing_m"] > 0.5 * th["lambda_min_m"]
            rel.append(f"The antennas are up to {_mm(th['max_spacing_m'], 0)} apart; half the shortest wavelength is {_mm(0.5 * th['lambda_min_m'], 0)}"
                       + (", so false echoes can appear at high frequencies." if far else "."))
        self.lbl_rel.setText("<br>".join(rel))

    def _sum_up(self, r: PSFResult) -> None:
        kind = {"linear": "Linear PSF", "effective": "Response to this one target",
                "resolution_kernel": "Resolution of the regularized inverse"}.get(r.psf_kind, r.psf_kind)
        me, th = r.measured, r.theory
        spot = np.nanmax([me.get("axial_fwhm_m", np.nan), me.get("cross_fwhm_m", np.nan), 0.0])
        text, bad = [], False
        if spot > 0:
            text.append(f"A point is drawn {_mm(spot, 0)} wide.")
        side = me.get("sidelobe_db", np.nan)
        if np.isfinite(side) and side > -10:
            text.append(f"A false echo reaches {side:.0f} dB: a target weaker than that can be hidden or invented.")
            bad = True
        ratio = spot / np.nanmax([th.get("axial_fwhm_m", np.nan), th.get("cross_fwhm_m", np.nan), 1e-9])
        if r.psf_kind == "effective":
            text.append("The method adapts to the data, so a real scene looks different; use Two targets to judge it.")
        elif r.psf_kind == "linear" and ratio > 1.3:
            text.append(f"That is {ratio:.1f} times what these antennas and this band allow.")
        extra = [n for n in r.notes if not n.startswith(("Effective PSF", "Regularized inverse", "The antennas surround", "Element spacing"))]
        bad = bad or any("mislead" in n for n in extra)
        self.lbl_banner.setText(f"{kind}. " + " ".join([*text, *extra]))
        self.lbl_banner.setProperty("severity", "Warning" if bad else "Valid")
        self.lbl_banner.style().unpolish(self.lbl_banner)
        self.lbl_banner.style().polish(self.lbl_banner)
        self.lbl_banner.setToolTip(f"Input lane colour {lane_color(self._lane_of(r.algorithm_id))}")

    def _show_separation(self, aid: str, out: Any) -> None:
        self.plot_pair.clear_curves()
        self.plot_dip.clear_curves()
        if isinstance(out, str):
            self.separation = None
            self.lbl_separation.setText(out)
            return
        self.separation = out
        gaps = 1e3 * out.separations_m
        found = np.isfinite(out.smallest_m)
        k = int(np.argmin(np.abs(out.separations_m - out.smallest_m))) if found else len(gaps) - 1
        if found:
            text = f"With {aid}, two equal targets show as two from {gaps[k]:.0f} mm on."
            text += f" At {gaps[k - 1]:.0f} mm they do not." if k else " They already do at the smallest distance tested."
        else:
            text = f"With {aid}, two equal targets do not separate cleanly up to {gaps[-1]:.0f} mm."
        self.lbl_separation.setText(text + " Tested with 3 dB between the peaks, without noise.")
        for i, ink in ((k, theme_color("accent")), (k - 1, theme_color("warning"))):
            if i >= 0:
                s, y = out.profiles[i]
                self.plot_pair.plot_curve(1e3 * s, y, f"{gaps[i]:.0f} mm apart", color=ink)
        self.plot_pair.setYRange(-30, 1)
        self.plot_pair.setXRange(float(1e3 * out.profiles[k][0][0]), float(1e3 * out.profiles[k][0][-1]))
        self.plot_dip.plot_curve(gaps, out.dip_db, "Dip", color=theme_color("accent"))
        self.plot_dip.plot_curve(gaps, np.full_like(gaps, 3.0), "needed", color=theme_color("text_muted"), width=1.0, style=Qt.PenStyle.DotLine)
        self.plot_dip.autoRange()
        self._mark_empty()

    def _show_compare(self, registry: dict[str, Any], rows: list[tuple[str, dict[str, float], float, str]]) -> None:
        t = self.tbl_compare
        t.setSortingEnabled(False)
        t.setRowCount(len(rows))
        for i, (aid, me, took, error) in enumerate(rows):
            manifest = registry[aid].manifest
            name = QTableWidgetItem(manifest.name + (" ○" if manifest.psf_kind == "effective" else ""))
            name.setData(Qt.ItemDataRole.UserRole, aid)
            if error:
                name.setToolTip(error)
            elif manifest.psf_kind == "effective":
                name.setToolTip("Not linear: a small spot here does not prove that two targets can be told apart. Use the tab Two targets.")
            t.setItem(i, 0, name)
            for j, key in enumerate(("axial_fwhm_m", "cross_fwhm_m", "sidelobe_db", "peak_error_m"), start=1):
                v = float(me.get(key, np.nan))
                shown = (f"{v:.0f} dB" if key == "sidelobe_db" else _mm(v)) if np.isfinite(v) else ("cannot run" if error and j == 1 else "—")
                t.setItem(i, j, _NumberItem(shown, v))
            t.setItem(i, 5, _NumberItem(f"{took:.1f} s", took))
        t.setSortingEnabled(True)
        t.sortItems(3, Qt.SortOrder.AscendingOrder)
        self._compared = dict(getattr(self, "_pending", {}))
        self.plot_together.hide()
        self._compare_selected()
        self._mark_empty()

    def _open_compared(self, row: int, _column: int) -> None:
        aid = self.tbl_compare.item(row, 0).data(Qt.ItemDataRole.UserRole)
        self.select(aid)
        self.view_tabs.setCurrentIndex(0)
        if not self._timer.isActive():
            self.compute()

    def load_last_reconstructed_image(self) -> None:
        """Display the already-reconstructed image from the Algorithms tab in the PSF 2D viewer."""
        res = self._get_last_result() if self._get_last_result is not None else None
        if res is None or getattr(res, "image", None) is None:
            QMessageBox.information(self, "No Reconstructed Image", "Run an imaging algorithm first, then click Use Reconstructed Image.")
            return
        img = np.asarray(res.image, dtype=np.float64)
        if img.ndim == 3:
            img = img[:, :, img.shape[2] // 2]
        mag = np.abs(img)
        mx = float(np.nanmax(mag)) if mag.size else 1.0
        img_db = 20.0 * np.log10(np.maximum(mag / max(mx, 1e-15), 1e-4))
        gx = np.asarray(res.grid_x, dtype=np.float64)
        gy = np.asarray(res.grid_y, dtype=np.float64)
        self.img.set_image(img_db, gx, gy, levels=(-40.0, 0.0), cmap_name="inferno")
        self.view_tabs.setCurrentIndex(0)
        self.lbl_banner.setText(f"Last image of '{res.algorithm_id}'. The figures above still belong to the point target.")

    def export_psf_image(self, path: str | None = None) -> str | None:
        """Export the 2D PSF image (+ colorbar & profile cuts) reliably to PNG."""
        if path is None:
            path, _ = QFileDialog.getSaveFileName(self, "Export PSF Image", start_path("save", "psf_image.png"), "PNG (*.png)")
            remember_dir("save", path)
        if not path:
            return None
        self.img.glw.grab().save(path, "PNG")
        return path

    def export_full_psf_view(self, path: str | None = None) -> str | None:
        """Export image, cuts, spectrum and pulse to a single PNG."""
        if path is None:
            path, _ = QFileDialog.getSaveFileName(self, "Export Full PSF View", start_path("save", "psf_full_view.png"), "PNG (*.png)")
            remember_dir("save", path)
        if not path:
            return None
        size = self.view_tabs.size()
        shots = []
        for page in (self._plots_widget, self._signal_widget):
            if not page.isVisible():
                page.layout().activate()  # a page that was never opened has no size yet
                page.resize(size.expandedTo(page.minimumSizeHint()))  # smaller, the picture would cut its last plot
            shots.append(page.grab())
        out = QPixmap(max(p.width() for p in shots), sum(p.height() for p in shots))
        out.fill(QColor(theme_color("bg_window")))
        painter = QPainter(out)
        y = 0
        for p in shots:
            painter.drawPixmap(0, y, p)
            y += p.height()
        painter.end()
        out.save(path, "PNG")
        return path

    def _lane_of(self, aid: str) -> str:
        registry, _, _ = self._get_context()
        e = registry.get(aid)
        return e.manifest.input_lane if e is not None else "any"
