"""PSF tab: how sharp an algorithm draws a point, what limits it, and which targets it can tell apart.

One point target is simulated with the antennas and the sweep of the loaded scan, and imaged.
- Image and cuts:      the spot, its two cuts and measured against possible widths
- Signal:              |S(f)| with the window, and the pulse (or the filter factors of a regularized inverse)
- Compare algorithms:  the same target with every fast method
- Two targets:         from which distance two equal targets show as two
- Where it is sharp:   smallest possible spot over the imaging area, and the measured widths along y
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from scipy.ndimage import zoom

from mwi_lab.algorithms._core.psf import (
    WINDOW_BROADENING,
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
from mwi_lab.gui.widgets import (
    TileRow,
    constrain_input,
    make_card,
    make_page_header,
    make_primary_button,
    make_secondary_button,
)

ContextFn = Callable[[], tuple[dict[str, Any], Any, Any]]  # -> (registry, dataset | None, domain)
RunAsyncFn = Callable[..., Any]

#: Adaptive methods that solve a matrix per pixel: minutes on a scan with all antenna pairs.
_SLOW = frozenset({"mvdr", "robust_capon", "eibmv_rcb_auto"})
_AUTO_LIMIT_S = 4.0  # a change of a setting recomputes by itself if the last run was this fast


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
        root.addWidget(make_page_header("PSF Explorer", "How sharp an algorithm draws one point, and what your antennas and band allow."))

        root.addWidget(self._build_controls())
        self.tiles = TileRow(["Range width", "Cross-range width", "Strongest false echo", "Position error"])
        root.addWidget(self.tiles)
        self.lbl_banner = QLabel("Choose an algorithm and press Compute PSF.")
        self.lbl_banner.setWordWrap(True)
        self.lbl_banner.setProperty("role", "status_pill")
        root.addWidget(self.lbl_banner)

        self.view_tabs = QTabWidget()
        self.view_tabs.setDocumentMode(True)
        self.view_tabs.addTab(self._build_image_view(), "Image and cuts")
        self.view_tabs.addTab(self._build_signal_view(), "Signal")
        self.view_tabs.addTab(self._build_compare_view(), "Compare algorithms")
        self.view_tabs.addTab(self._build_separation_view(), "Two targets")
        self.view_tabs.addTab(self._build_map_view(), "Where it is sharp")
        root.addWidget(self.view_tabs, 1)

        # Saving and reusing (hosted by the properties dock)
        self._props = QWidget()
        pl = QVBoxLayout(self._props)
        pl.setContentsMargins(8, 8, 8, 8)
        c_save, l_save = make_card("Save and reuse")
        self.btn_use_last = make_secondary_button("Show last image", "Show the last reconstructed image of the Algorithms page here.", self.load_last_reconstructed_image)
        self.btn_export_img = make_secondary_button("Save spot image (PNG)...", "Save the image and its cuts.", self.export_psf_image)
        self.btn_export_all = make_secondary_button("Save all plots (PNG)...", "Save image, cuts, spectrum and pulse in one picture.", self.export_full_psf_view)
        for b in (self.btn_use_last, self.btn_export_img, self.btn_export_all):
            l_save.addWidget(b)
        pl.addWidget(c_save)
        pl.addStretch(1)

        for signal in (self.cb_algo.activated, self.cb_overlay.activated, self.cb_window.activated, self.chk_use_ds.toggled,
                       self.sp_x.valueChanged, self.sp_y.valueChanged):
            signal.connect(self._setting_changed)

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
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        fields = ((0, 0, "Algorithm", self.cb_algo), (0, 2, "Window", self.cb_window), (0, 4, "x", self.sp_x),
                  (1, 0, "Compare with", self.cb_overlay), (1, 4, "y", self.sp_y))
        for row, col, text, widget in fields:
            label = QLabel(text)
            label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            grid.addWidget(label, row, col)
            grid.addWidget(widget, row, col + 1)
        grid.addWidget(self.chk_use_ds, 1, 2, 1, 2)
        grid.setColumnStretch(1, 3)
        grid.setColumnStretch(6, 1)
        grid.addWidget(self.btn_compute, 0, 7, 2, 1, Qt.AlignmentFlag.AlignVCenter)
        lay.addLayout(grid)
        return card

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
        ll.addWidget(self.chk_zoom)
        self.img = _yielding(ImageMarkerWidget())
        self.img.show_profiles(False)
        ll.addWidget(self.img, 1)
        split.addWidget(left)
        right = QSplitter(Qt.Orientation.Vertical)
        self.plot_cut = self._plot("Offset from peak", "mm", "Level", "dB")
        right.addWidget(self.plot_cut)
        self.tbl = _yielding(QTableWidget(0, 4))
        self.tbl.setHorizontalHeaderLabels(["", "Possible", "Measured", "Ratio"])
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl.setToolTip("Possible: perfect focusing with these antennas, frequencies and window.")
        right.addWidget(self.tbl)
        right.setSizes([300, 210])
        split.addWidget(right)
        split.setSizes([560, 520])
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
        lay.addWidget(self.tbl_compare, 1)
        return page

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
            label = f"{m.name} ({aid}) · {lane_label(m.input_lane)}"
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
        if self.last is None:
            return
        if self._run_async is not None and self._took_s < _AUTO_LIMIT_S and self.cb_algo.currentData() not in _SLOW:
            self._timer.start()
        else:
            self.lbl_banner.setText("The settings changed. Press Compute PSF to update the result.")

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

        def job() -> tuple[PSFResult, PSFResult | None, float]:
            t0 = time.perf_counter()
            main = compute_psf(registry, aid, domain, template, r0, window=window)
            other = None
            if ov and ov != aid:
                try:
                    other = compute_psf(registry, ov, domain, template, r0, window=window)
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
            p.plot_curve(y, 1e3 * out["axial_fwhm_m"], f"{aid} range", color="#38BDF8")
            p.plot_curve(y, 1e3 * out["cross_fwhm_m"], f"{aid} cross-range", color="#E69F00")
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
            for i, aid in enumerate(ids):
                if task_context is not None:
                    task_context.check_cancelled()
                    task_context.progress(int(100 * i / len(ids)), f"PSF of {aid}...")
                t0 = time.perf_counter()
                try:
                    rows.append((aid, compute_psf(registry, aid, domain, template, r0, window=window).measured, time.perf_counter() - t0, ""))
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
            pf.plot_curve(r.freqs / 1e9, r.spectrum_mag / (np.max(r.spectrum_mag) + 1e-30), "|S(f)| point target", color="#38BDF8")
            if r.window_curve.size == r.freqs.size:
                pf.plot_curve(r.freqs / 1e9, r.window_curve, f"Window {r.window}", color="#E69F00", style=Qt.PenStyle.DashLine)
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
            pt.plot_curve(n, sv / (sv[0] + 1e-30), "σ_n / σ_1", color="#94A3B8")
            pt.plot_curve(n, r.filter_factors["filter_factors"], "part kept", color="#22C55E")
            pt.setXRange(0, float(n[-1]))
            pt.setYRange(0.0, 1.05)
        elif r.t.size:
            pt.setLabel("bottom", "Time", units="ns")
            pt.setLabel("left", "Normalized")
            env = r.pulse_env / (np.max(r.pulse_env) + 1e-30)
            rf = r.pulse_rf / (np.max(np.abs(r.pulse_rf)) + 1e-30)
            pt.plot_curve(r.t * 1e9, rf, "Pulse", color="#94A3B8", width=1.2)
            pt.plot_curve(r.t * 1e9, env, "Envelope", color="#38BDF8")
            pt.plot_curve(r.t * 1e9, np.full_like(r.t, 1 / np.sqrt(2.0)), "−3 dB", color="#F59E0B", width=1.0, style=Qt.PenStyle.DotLine)
            i0 = int(np.argmax(env))
            w = me.get("pulse_width_s", np.nan)
            span = 6 * w if np.isfinite(w) else 1e-9
            pt.setXRange((r.t[i0] - span) * 1e9, (r.t[i0] + span) * 1e9)
            pt.setYRange(-1.05, 1.05)

        # cuts
        pc = self.plot_cut
        pc.clear_curves()
        for q, style in ((r, Qt.PenStyle.SolidLine), (ov, Qt.PenStyle.DashLine)):
            if q is not None:
                pc.plot_curve(1e3 * q.cut_s, q.axial_cut_db, f"{q.algorithm_id} range", color="#38BDF8", style=style)
                pc.plot_curve(1e3 * q.cut_s, q.cross_cut_db, f"{q.algorithm_id} cross-range", color="#E69F00", style=style)
        pc.plot_curve(1e3 * r.cut_s, np.full_like(r.cut_s, -3.0), "−3 dB", color="#94A3B8", width=1.0, style=Qt.PenStyle.DotLine)
        pc.setYRange(-40.0, 1.0)
        spot = np.nanmax([me.get("axial_fwhm_m", np.nan), me.get("cross_fwhm_m", np.nan), 1e-3])
        reach = 1e3 * min(max(4.0 * spot, 0.02), float(r.cut_s[-1]))
        pc.setXRange(-reach, reach)

        self._fill_table(r)
        self._explain_formulas(r)
        self._sum_up(r)

    def _draw_image(self, *_args: Any) -> None:
        r = self.last
        if r is None:
            return
        if self.chk_zoom.isChecked() and r.zoom_db.size:
            data, x, y = r.zoom_db, r.zoom_x, r.zoom_y
        else:
            data, x, y = r.image_db, r.grid_x, r.grid_y
        self.img.set_image(data, x, y, levels=(-40.0, 0.0), cmap_name="inferno", ground_truth_xy=[r.r0], detected_peak_xy=None)
        self.img.plot_img.autoRange(padding=0.02)

    def _fill_table(self, r: PSFResult) -> None:
        rows = r.comparison_rows()
        self.tbl.setRowCount(len(rows))
        for i, (q, th, me, unit) in enumerate(rows):
            ratio = me / th if np.isfinite(th) and np.isfinite(me) and abs(th) > 0 and unit != "dB" else np.nan
            vals = [q, format_si(th, unit, 3) if np.isfinite(th) else "—", format_si(me, unit, 3) if np.isfinite(me) else "—",
                    f"{ratio:.2f}" if np.isfinite(ratio) else "—"]
            for j, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if j == 3 and np.isfinite(ratio):
                    it.setForeground(pg.mkColor(theme_color("success" if ratio <= 1.25 else "warning")))
                self.tbl.setItem(i, j, it)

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
        for i, ink in ((k, "#38BDF8"), (k - 1, "#E69F00")):
            if i >= 0:
                s, y = out.profiles[i]
                self.plot_pair.plot_curve(1e3 * s, y, f"{gaps[i]:.0f} mm apart", color=ink)
        self.plot_pair.setYRange(-30, 1)
        self.plot_pair.setXRange(float(1e3 * out.profiles[k][0][0]), float(1e3 * out.profiles[k][0][-1]))
        self.plot_dip.plot_curve(gaps, out.dip_db, "Dip", color="#38BDF8")
        self.plot_dip.plot_curve(gaps, np.full_like(gaps, 3.0), "needed", color="#94A3B8", width=1.0, style=Qt.PenStyle.DotLine)
        self.plot_dip.autoRange()

    def _show_compare(self, registry: dict[str, Any], rows: list[tuple[str, dict[str, float], float, str]]) -> None:
        t = self.tbl_compare
        t.setSortingEnabled(False)
        t.setRowCount(len(rows))
        for i, (aid, me, took, error) in enumerate(rows):
            name = QTableWidgetItem(f"{registry[aid].manifest.name} ({aid})")
            name.setData(Qt.ItemDataRole.UserRole, aid)
            if error:
                name.setToolTip(error)
            t.setItem(i, 0, name)
            for j, key in enumerate(("axial_fwhm_m", "cross_fwhm_m", "sidelobe_db", "peak_error_m"), start=1):
                v = float(me.get(key, np.nan))
                shown = (f"{v:.0f} dB" if key == "sidelobe_db" else _mm(v)) if np.isfinite(v) else ("cannot run" if error and j == 1 else "—")
                t.setItem(i, j, _NumberItem(shown, v))
            t.setItem(i, 5, _NumberItem(f"{took:.1f} s", took))
        t.setSortingEnabled(True)
        t.sortItems(3, Qt.SortOrder.AscendingOrder)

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
