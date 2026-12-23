"""PSF tab: what point-spread function each algorithm implies, and how it follows from t and f.

Four linked views (Qwen §0.6):
    f  : |S(f)| of the point target + the spectral window W(f)  -> bandwidth B, step Δf
    t  : the pulse s(t) and its envelope                         -> pulse width ≈ k_w / B
    r  : the 2D PSF image (dB) with the axial / cross-range cut lines
    cut: axial and cross-range cuts (dB), optional overlay of a second algorithm
plus a theory-vs-measured table and notes (effective PSF, full-view aperture, grating lobes).
Regularized inverses show their filter factors F_n = σ_n² / (σ_n² + λ) instead of the pulse.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.gui.paths import remember_dir, start_path
from mwi_lab.algorithms._core.psf import WINDOW_BROADENING, PSFResult, compute_psf, psf_vs_depth
from mwi_lab.algorithms._core.spec import lane_color, lane_label
from mwi_lab.gui.plotting import ImageMarkerWidget, MarkerPlotWidget, format_si
from mwi_lab.gui.widgets import (
    add_form_row,
    constrain_input,
    make_card,
    make_page_header,
    make_primary_button,
    make_secondary_button,
    right_aligned_row,
    safe_text,
)

ContextFn = Callable[[], tuple[dict[str, Any], Any, Any]]  # -> (registry, dataset | None, domain)
RunAsyncFn = Callable[..., Any]


class PSFPanel(QWidget):
    properties_changed = Signal()  # ProvidesProperties (the form is static)

    def __init__(self, get_context: ContextFn, run_async: RunAsyncFn | None = None, get_last_result: Callable[[], Any] | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._get_context = get_context
        self._run_async = run_async
        self._get_last_result = get_last_result
        self.last: PSFResult | None = None
        self.overlay: PSFResult | None = None
        self.dataset_buttons: list[QPushButton] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(8)
        root.addWidget(
            make_page_header(
                "PSF Explorer",
                "Image one point target with an algorithm and compare its PSF with the theory: "
                "axial width ∝ 1/bandwidth (t), cross-range ∝ wavelength × range / aperture (f).",
            )
        )

        # ---- controls (hosted by the properties dock via properties_widget) ----
        self._props = QWidget()
        pl = QVBoxLayout(self._props)
        pl.setContentsMargins(8, 8, 8, 8)
        pl.setSpacing(8)
        c_ctl, l_ctl = make_card("PSF setup")
        form = QFormLayout()
        form.setSpacing(8)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.cb_algo = QComboBox()
        constrain_input(self.cb_algo, 200, 320)
        self.cb_overlay = QComboBox()
        constrain_input(self.cb_overlay, 160, 260)
        self.cb_window = QComboBox()
        self.cb_window.addItems(list(WINDOW_BROADENING))
        self.cb_window.setCurrentText("hann")
        self.cb_window.setToolTip("Spectral window: wider mainlobe (k_w) but lower sidelobes.")
        constrain_input(self.cb_window, 90, 120)
        self.sp_x = QDoubleSpinBox()
        self.sp_y = QDoubleSpinBox()
        for sp in (self.sp_x, self.sp_y):
            sp.setRange(-500.0, 500.0)
            sp.setDecimals(1)
            sp.setSingleStep(5.0)
            constrain_input(sp, 90, 130)
        self.chk_use_ds = QCheckBox("Use loaded geometry")
        self.chk_use_ds.setChecked(True)
        self.chk_use_ds.setToolTip("Simulate the point target with the loaded dataset's antennas and frequencies.")
        add_form_row(form, "Algorithm", self.cb_algo, help="Algorithm whose PSF is simulated.")
        add_form_row(form, "Overlay", self.cb_overlay, help="Optional second algorithm drawn dashed on the cuts.")
        add_form_row(form, "Window W(f)", self.cb_window)
        add_form_row(form, "Target x", self.sp_x, unit="mm", help="Point-target x position.")
        add_form_row(form, "Target y", self.sp_y, unit="mm", help="Point-target y position.")
        form.addRow("", self.chk_use_ds)
        l_ctl.addLayout(form)
        self.btn_sweep = make_secondary_button(
            "Depth sweep", "FWHM vs target position along y (the PSF is shift-variant).", self.compute_sweep
        )
        self.btn_compute = make_primary_button("Compute PSF", "Simulate a point target and measure the PSF.", self.compute)
        l_ctl.addLayout(right_aligned_row(self.btn_sweep, self.btn_compute))
        self.btn_use_last = make_secondary_button("Use Reconstructed Image", "Load the last reconstructed image from Algorithms into the PSF image viewer.", self.load_last_reconstructed_image)
        self.btn_export_img = make_secondary_button("Export PSF Image (PNG)...", "Export the 2D PSF image & cuts to a PNG file.", self.export_psf_image)
        self.btn_export_all = make_secondary_button("Export Full PSF View...", "Export all 4 PSF plots (f, t, 2D PSF, cuts) to a single PNG.", self.export_full_psf_view)
        l_ctl.addLayout(right_aligned_row(self.btn_use_last))
        l_ctl.addLayout(right_aligned_row(self.btn_export_img, self.btn_export_all))
        pl.addWidget(c_ctl)
        pl.addStretch(1)

        self.lbl_banner = QLabel("")
        self.lbl_banner.setWordWrap(True)
        self.lbl_banner.setProperty("role", "status_pill")
        root.addWidget(self.lbl_banner)

        # ---- plots ----
        split = QSplitter(Qt.Orientation.Horizontal)
        self._plots_widget = QWidget()
        plots = self._plots_widget
        g = QGridLayout(plots)
        g.setContentsMargins(0, 0, 0, 0)
        g.setSpacing(6)
        self.plot_f = MarkerPlotWidget(title="f: spectrum & window", x_label="Frequency", x_unit="Hz", y_label="Normalized", y_unit="")
        self.plot_t = MarkerPlotWidget(title="t: pulse", x_label="Time", x_unit="s", y_label="Normalized", y_unit="")
        self.img = ImageMarkerWidget()
        self.plot_cut = MarkerPlotWidget(title="PSF cuts", x_label="Offset from peak", x_unit="m", y_label="Level", y_unit="dB")
        for _w in (self.plot_f, self.plot_t, self.img, self.plot_cut):
            _w.setMinimumHeight(190)
            _w.setMinimumWidth(260)
        g.addWidget(self.plot_f, 0, 0)
        g.addWidget(self.plot_t, 0, 1)
        g.addWidget(self.img, 1, 0)
        g.addWidget(self.plot_cut, 1, 1)
        plots_scroll = QScrollArea()
        plots_scroll.setWidgetResizable(True)
        plots_scroll.setWidget(plots)
        split.addWidget(plots_scroll)

        side = QWidget()
        ls = QVBoxLayout(side)
        ls.setContentsMargins(6, 0, 0, 0)
        c_tab, l_tab = make_card("Theory vs measured")
        self.tbl = QTableWidget(0, 4)
        self.tbl.setHorizontalHeaderLabels(["Quantity", "Theory", "Measured", "Ratio"])
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in (1, 2, 3):
            self.tbl.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        l_tab.addWidget(self.tbl)
        ls.addWidget(c_tab, 1)
        c_rel, l_rel = make_card("t ↔ f relations")
        self.lbl_rel = QLabel("")
        self.lbl_rel.setWordWrap(True)
        self.lbl_rel.setTextFormat(Qt.TextFormat.RichText)
        l_rel.addWidget(self.lbl_rel)
        ls.addWidget(c_rel)
        split.addWidget(side)
        split.setSizes([820, 430])
        root.addWidget(split, 1)

    def properties_widget(self) -> QWidget | None:
        """Algorithm, window and target fields for the properties dock."""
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
            label = safe_text(f"{m.name} ({aid}) · {lane_label(m.input_lane)}")
            self.cb_algo.addItem(label, userData=aid)
            self.cb_overlay.addItem(label, userData=aid)
            self.cb_algo.setItemData(self.cb_algo.count() - 1, f"PSF kind: {m.psf_kind}", Qt.ItemDataRole.ToolTipRole)
        i = self.cb_algo.findData("das")
        if i >= 0:
            self.cb_algo.setCurrentIndex(i)

    def select(self, aid: str) -> None:
        i = self.cb_algo.findData(aid)
        if i >= 0:
            self.cb_algo.setCurrentIndex(i)

    # ------------------------------------------------------------------ compute
    def _job(self) -> Callable[[], tuple[PSFResult, PSFResult | None]]:
        registry, ds, domain = self._get_context()
        aid = self.cb_algo.currentData()
        ov = self.cb_overlay.currentData()
        r0 = (self.sp_x.value() * 1e-3, self.sp_y.value() * 1e-3)
        window = self.cb_window.currentText()
        template = ds if self.chk_use_ds.isChecked() else None

        def run() -> tuple[PSFResult, PSFResult | None]:
            main = compute_psf(registry, aid, domain, template, r0, window=window)
            other = None
            if ov and ov != aid:
                try:
                    other = compute_psf(registry, ov, domain, template, r0, window=window)
                except Exception as exc:  # noqa: BLE001 - the overlay is optional
                    main.notes.append(f"Overlay '{ov}' not computed: {exc}")
            return main, other

        return run

    def compute(self) -> None:
        if not self.cb_algo.currentData():
            return
        job = self._job()
        if self._run_async is None:
            self._show(job())
        else:
            self._run_async(job, self._show, "Computing PSF...", trigger_widgets=[self.btn_compute], guard_dataset=False)

    def compute_sweep(self) -> None:
        registry, ds, domain = self._get_context()
        aid = self.cb_algo.currentData()
        if not aid:
            return
        ys = np.linspace(float(domain.y[0]) * 0.7, float(domain.y[-1]) * 0.7, 5)
        pos = [(self.sp_x.value() * 1e-3, float(y)) for y in ys]
        template = ds if self.chk_use_ds.isChecked() else None
        window = self.cb_window.currentText()

        def run() -> dict[str, np.ndarray]:
            return psf_vs_depth(registry, aid, domain, template, pos, window=window)

        def done(out: dict[str, np.ndarray]) -> None:
            p = self.plot_cut
            p.clear_curves()
            p.setTitle("FWHM vs target y")
            p.x_unit, p.y_unit = "m", "m"
            p.setLabel("bottom", "Target y", units="m")
            p.setLabel("left", "FWHM", units="m")
            y = out["positions"][:, 1]
            p.plot_curve(y, out["axial_fwhm_m"], "axial FWHM", color="#38BDF8")
            p.plot_curve(y, out["cross_fwhm_m"], "cross-range FWHM", color="#E69F00")
            for it in p._curves.values():  # noqa: SLF001 - add symbols for the few samples
                it.item.setSymbol("o")
                it.item.setSymbolSize(7)
                it.item.setSymbolBrush(it.color)
            p.autoRange()

        if self._run_async is None:
            done(run())
        else:
            self._run_async(run, done, "PSF depth sweep...", trigger_widgets=[self.btn_sweep], guard_dataset=False)

    # ------------------------------------------------------------------ display
    def _show(self, res: tuple[PSFResult, PSFResult | None]) -> None:
        r, ov = res
        self.last, self.overlay = r, ov

        # f view
        pf = self.plot_f
        pf.clear_curves()
        if r.freqs.size and r.spectrum_mag.size:
            pf.plot_curve(r.freqs, r.spectrum_mag / (np.max(r.spectrum_mag) + 1e-30), "|S(f)| point target", color="#38BDF8")
            if r.window_curve.size == r.freqs.size:
                pf.plot_curve(r.freqs, r.window_curve, f"W(f) {r.window}", color="#E69F00", style=Qt.PenStyle.DashLine)
            pf.autoRange()

        # t view (or filter factors for regularized inverses)
        pt = self.plot_t
        pt.clear_curves()
        if r.filter_factors:
            pt.setTitle("Filter factors F_n (regularized inverse)")
            pt.x_unit, pt.y_unit = "", ""
            pt.setLabel("bottom", "Singular index n")
            pt.setLabel("left", "Value")
            sv = r.filter_factors["singular_values"]
            n = np.arange(sv.size, dtype=np.float64)
            pt.plot_curve(n, sv / (sv[0] + 1e-30), "σ_n / σ_1", color="#94A3B8")
            pt.plot_curve(n, r.filter_factors["filter_factors"], "F_n", color="#22C55E")
        elif r.t.size:
            pt.setTitle("t: pulse at nearest antenna")
            pt.x_unit = "s"
            pt.setLabel("bottom", "Time", units="s")
            pt.setLabel("left", "Normalized")
            env = r.pulse_env / (np.max(r.pulse_env) + 1e-30)
            rf = r.pulse_rf / (np.max(np.abs(r.pulse_rf)) + 1e-30)
            pt.plot_curve(r.t, rf, "s(t) real", color="#94A3B8", width=1.2)
            pt.plot_curve(r.t, env, "|s(t)| envelope", color="#38BDF8")
            pt.plot_curve(r.t, np.full_like(r.t, 1 / np.sqrt(2.0)), "−3 dB", color="#F59E0B", width=1.0, style=Qt.PenStyle.DotLine)
            i0 = int(np.argmax(env))
            w = r.measured.get("pulse_width_s", 0.0) or 0.0
            span = max(6 * w, 20 * (r.t[1] - r.t[0]) if r.t.size > 1 else 1e-9)
            pt.setXRange(r.t[i0] - span, r.t[i0] + span)
        pt.setYRange(-1.05 if not r.filter_factors else 0.0, 1.05)

        # r view
        self.img.set_image(r.image_db, r.grid_x, r.grid_y, levels=(-40.0, 0.0), cmap_name="inferno",
                           ground_truth_xy=[r.r0], detected_peak_xy=None)

        # cuts
        pc = self.plot_cut
        pc.clear_curves()
        pc.setTitle("PSF cuts through the peak")
        pc.x_unit, pc.y_unit = "m", "dB"
        pc.setLabel("bottom", "Offset from peak", units="m")
        pc.setLabel("left", "Level", units="dB")
        pc.plot_curve(r.cut_s, r.axial_cut_db, f"{r.algorithm_id} axial", color="#38BDF8")
        pc.plot_curve(r.cut_s, r.cross_cut_db, f"{r.algorithm_id} cross", color="#E69F00")
        if ov is not None:
            pc.plot_curve(ov.cut_s, ov.axial_cut_db, f"{ov.algorithm_id} axial", color="#38BDF8", style=Qt.PenStyle.DashLine)
            pc.plot_curve(ov.cut_s, ov.cross_cut_db, f"{ov.algorithm_id} cross", color="#E69F00", style=Qt.PenStyle.DashLine)
        pc.plot_curve(r.cut_s, np.full_like(r.cut_s, -3.0), "−3 dB", color="#94A3B8", width=1.0, style=Qt.PenStyle.DotLine)
        pc.setYRange(-40.0, 1.0)
        pc.setXRange(float(r.cut_s[0]), float(r.cut_s[-1]))

        # table
        rows = r.comparison_rows()
        self.tbl.setRowCount(len(rows))
        for i, (q, th, me, unit) in enumerate(rows):
            ratio = me / th if np.isfinite(th) and np.isfinite(me) and abs(th) > 0 and unit != "dB" else np.nan
            vals = [q, format_si(th, unit), format_si(me, unit), f"{ratio:.2f}" if np.isfinite(ratio) else "—"]
            for j, v in enumerate(vals):
                it = QTableWidgetItem(v)
                it.setToolTip(q)
                if j == 3 and np.isfinite(ratio):
                    it.setForeground(pg.mkColor("#22C55E" if 0.75 <= ratio <= 1.25 else "#F59E0B"))
                self.tbl.setItem(i, j, it)

        th = r.theory
        rel = []
        if "bandwidth_hz" in th:
            rel.append(f"B = {format_si(th['bandwidth_hz'], 'Hz')}, f<sub>c</sub> = {format_si(th['center_freq_hz'], 'Hz')}")
            rel.append(f"Pulse width ≈ k<sub>w</sub>/B = {WINDOW_BROADENING.get(r.window, 1.0):.2f}/B = {format_si(th['pulse_width_s'], 's')}")
            rel.append(f"Axial δR = k<sub>w</sub>·v/(2B) = {format_si(th['axial_fwhm_m'], 'm')}")
            rel.append(f"Unambiguous range v/(2Δf) = {format_si(th['r_max_m'], 'm')}")
        if "cross_fwhm_m" in th:
            rel.append(f"Cross-range ≈ 0.886·λ<sub>c</sub>R/(2L) = {format_si(th['cross_fwhm_m'], 'm')} "
                       f"(L = {format_si(th['aperture_m'], 'm')}, R = {format_si(th['range_m'], 'm')})")
        if "max_spacing_m" in th:
            rel.append(f"Element spacing {format_si(th['max_spacing_m'], 'm')} vs λ<sub>min</sub>/2 = {format_si(th['lambda_min_m'] / 2, 'm')}")
        self.lbl_rel.setText("<br>".join(rel))

        kind_txt = {"linear": "Linear PSF", "effective": "Effective, data-dependent PSF",
                    "resolution_kernel": "Model-resolution kernel"}.get(r.psf_kind, r.psf_kind)
        self.lbl_banner.setText(safe_text(f"{kind_txt} — " + (" ".join(r.notes) if r.notes else "Point target imaged without noise.")))
        sev = "Warning" if r.psf_kind == "effective" or any("grating" in n for n in r.notes) else "Valid"
        self.lbl_banner.setProperty("severity", sev)
        self.lbl_banner.style().unpolish(self.lbl_banner)
        self.lbl_banner.style().polish(self.lbl_banner)
        col = lane_color(self._lane_of(r.algorithm_id))
        self.lbl_banner.setToolTip(f"Input lane colour {col}")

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
        self.lbl_banner.setText(safe_text(f"Loaded reconstructed image from '{res.algorithm_id}' — ready to inspect or export."))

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
        """Export all 4 PSF plots (f, t, 2D PSF, cuts) to a single PNG."""
        if path is None:
            path, _ = QFileDialog.getSaveFileName(self, "Export Full PSF View", start_path("save", "psf_full_view.png"), "PNG (*.png)")
            remember_dir("save", path)
        if not path:
            return None
        self._plots_widget.grab().save(path, "PNG")
        return path

    def _lane_of(self, aid: str) -> str:
        registry, _, _ = self._get_context()
        e = registry.get(aid)
        return e.manifest.input_lane if e is not None else "any"
