"""Comparison, Synced Image Diff & Channel Reduction Study Panel."""

from __future__ import annotations

from typing import Any, Callable, Optional
import numpy as np
import pandas as pd
import pyqtgraph as pg
import html
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QScrollArea,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.gui.paths import remember_dir, start_path
from mwi_lab.core.compatibility import check_algorithm_compatibility
from mwi_lab.gui.volume_viewer import peak_indices
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.experiments.manager import ExperimentRecord
from mwi_lab.gui.plotting import CURVE_COLORS, MarkerPlotWidget, make_plot_detachable
from mwi_lab.gui.widgets import (
    ReflowGrid,
    constrain_input,
    make_card,
    make_page_header,
    make_primary_button,
    make_secondary_button,
    make_split_toggle,
    right_aligned_row,
    safe_text,
)


from mwi_lab.gui.plotting import ImageMarkerWidget


class ComparisonPanel(QWidget):
    """Compare recorded runs (synced side-by-side/diff images, sortable metrics, Fairness Guard) & compare datasets."""

    def __init__(
        self,
        on_compare: Callable[[], None],
        on_channel_reduction: Callable[[], None],
        on_multi_compare: Optional[Callable[[], None]] = None,
        on_open_run: Optional[Callable[[str], None]] = None,
        registry: Optional[dict[str, Any]] = None,
        on_multi_cancel: Optional[Callable[[], None]] = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._registry = dict(registry or {})
        self._on_open_run = on_open_run
        self._has_dataset = False
        self.dataset_buttons: list[QPushButton] = []
        self._records: list[ExperimentRecord] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(8)
        root.addWidget(
            make_page_header(
                "Comparison & Channel Reduction Lab",
                "Compare algorithms on the same scan, and see how few channels are enough.",
            )
        )

        splitter = QSplitter(Qt.Orientation.Vertical)

        # Top: Sortable Recorded Runs Table
        c_hist, l_hist = make_card("Recorded Experiment Runs (Click headers to sort)")
        self.tbl_history = QTableWidget(0, 10)
        self.tbl_history.setAlternatingRowColors(True)
        self.tbl_history.setSortingEnabled(True)
        self.tbl_history.setHorizontalHeaderLabels(
            ["Run ID", "Algorithm", "Channels", "SMR (dB)", "Peak/background (dB)", "CR", "CNR (dB)", "FWHM (mm)", "Loc Err (mm)", "Runtime (s)"]
        )
        hdr = self.tbl_history.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in range(1, 10):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        if on_open_run is not None:
            self.tbl_history.cellDoubleClicked.connect(
                lambda row, _col: on_open_run(self.tbl_history.item(row, 0).text())
            )
        self.tbl_history.setToolTip("Double-click a run to open its image in a window.")
        self.tbl_history.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        l_hist.addWidget(self.tbl_history)

        self.btn_compare = make_secondary_button(
            "Fairness-Check All Runs",
            "Verify that compared runs vary only the intended independent variable (Fairness Guard).",
            on_compare,
        )
        self.btn_cr = make_primary_button(
            "Run Channel Reduction Study",
            "Compare DAS vs CF-DAS across N, N/2, and N/4 uniform aperture channels.",
            on_channel_reduction,
        )
        self.dataset_buttons.append(self.btn_cr)
        l_hist.addLayout(right_aligned_row(self.btn_compare, self.btn_cr))

        # Bottom Tabs: Visual Image Comparison vs Channel Reduction + Fairness Guard vs Dataset Diff
        bot_tabs = QTabWidget()

        # Tab 1: Channel Reduction + Fairness Guard
        tab_cr = QWidget()
        bot_split = QSplitter(Qt.Orientation.Horizontal, tab_cr)
        tab_cr_lay = QVBoxLayout(tab_cr)
        tab_cr_lay.setContentsMargins(4, 4, 4, 4)

        c_txt, l_txt = make_card("Comparison Table & Fairness Guard Warnings")
        self.txt_comp_out = QPlainTextEdit()
        self.txt_comp_out.setReadOnly(True)
        l_txt.addWidget(self.txt_comp_out)

        c_plt, l_plt = make_card("Peak over background vs channel count")
        self.plot_cr = MarkerPlotWidget(name="Channel Reduction Curve", x_label="Channels", y_label="Peak over background", y_unit="dB")
        l_plt.addWidget(self.plot_cr)

        bot_split.addWidget(c_txt)
        bot_split.addWidget(c_plt)
        bot_split.setSizes([560, 520])
        self.btn_split = make_split_toggle(
            bot_split, "Toggle between side-by-side and stacked layout.", side_by_side=True
        )
        tab_cr_lay.addLayout(right_aligned_row(self.btn_split))
        tab_cr_lay.addWidget(bot_split)

        # Tab 2: Synced Side-by-Side & Difference Images
        tab_img = QWidget()
        img_lay = QVBoxLayout(tab_img)
        img_lay.setContentsMargins(6, 6, 6, 6)
        sel_row = QHBoxLayout()
        sel_row.addWidget(QLabel("Run A:"))
        self.cb_run_a = QComboBox()
        constrain_input(self.cb_run_a, 180, 260)
        self.cb_run_a.currentIndexChanged.connect(self._update_image_compare)
        sel_row.addWidget(self.cb_run_a)

        sel_row.addWidget(QLabel("Run B:"))
        self.cb_run_b = QComboBox()
        constrain_input(self.cb_run_b, 180, 260)
        self.cb_run_b.currentIndexChanged.connect(self._update_image_compare)
        sel_row.addWidget(self.cb_run_b)
        sel_row.addStretch(1)
        img_lay.addLayout(sel_row)

        self.glw_cmp = pg.GraphicsLayoutWidget()
        self.p_img_a = self.glw_cmp.addPlot(row=0, col=0, title="Run A (dB)")
        self.p_img_b = self.glw_cmp.addPlot(row=0, col=1, title="Run B (dB)")
        self.p_img_diff = self.glw_cmp.addPlot(row=0, col=2, title="|A - B| Difference")
        for p in (self.p_img_a, self.p_img_b, self.p_img_diff):
            p.setAspectLocked(True)
        self.p_img_b.setXLink(self.p_img_a)
        self.p_img_b.setYLink(self.p_img_a)
        self.p_img_diff.setXLink(self.p_img_a)
        self.p_img_diff.setYLink(self.p_img_a)

        self.it_a, self.it_b, self.it_diff = pg.ImageItem(), pg.ImageItem(), pg.ImageItem()
        self.p_img_a.addItem(self.it_a)
        self.p_img_b.addItem(self.it_b)
        self.p_img_diff.addItem(self.it_diff)
        make_plot_detachable(self.glw_cmp, "Synced Image Comparison")
        img_lay.addWidget(self.glw_cmp, 1)

        # Tab 3: Dataset Raw vs Active Comparison
        tab_ds = QWidget()
        ds_lay = QVBoxLayout(tab_ds)
        ds_lay.setContentsMargins(6, 6, 6, 6)
        self.plot_ds_cmp = MarkerPlotWidget(
            title="Dataset Comparison (Raw vs Active Processed)",
            x_label="Frequency / Time",
            y_label="Magnitude",
        )
        ds_lay.addWidget(self.plot_ds_cmp, 1)

        # Tab 0: 1-Click Multi-Algorithm Comparison (2-5 algorithms side-by-side + metric cards)
        tab_multi = QWidget()
        m_lay = QVBoxLayout(tab_multi)
        m_lay.setContentsMargins(6, 6, 6, 6)
        m_lay.setSpacing(6)
        sel_bar = QHBoxLayout()
        self.lbl_multi_count = QLabel("")
        self.lbl_multi_count.setProperty("role", "muted")
        sel_bar.addWidget(self.lbl_multi_count)
        self._multi_checks: dict[str, QCheckBox] = {}
        first = [("das", "DAS"), ("dmas", "DMAS"), ("cf_das", "CF-DAS"), ("gcf_das", "GCF-DAS"), ("bpa", "BPA"),
                 ("born_tikhonov", "Tikhonov"), ("tv_regularization", "TV Reg"), ("csi", "CSI")]
        known = {a for a, _ in first}
        first += [(a, e.manifest.name) for a, e in self._registry.items() if e.kind == "image" and a not in known]
        default_checked = {"das", "dmas", "cf_das", "born_tikhonov", "csi"}
        for aid, lbl in first:
            chk = QCheckBox(safe_text(lbl if len(lbl) <= 34 else lbl[:33] + "…"))
            chk.setToolTip(lbl)
            chk.setChecked(aid in default_checked)
            chk.toggled.connect(lambda *_: self._update_multi_button())
            self._multi_checks[aid] = chk
        scroll_checks = QScrollArea()
        scroll_checks.setWidgetResizable(True)
        scroll_checks.setWidget(ReflowGrid(list(self._multi_checks.values()), 260))
        scroll_checks.setMaximumHeight(112)
        m_lay.addWidget(scroll_checks)
        sel_bar.addStretch(1)
        self.btn_multi_cmp = make_primary_button(
            "Run 1-Click Comparison",
            "Run the 2–5 checked algorithms on the active dataset and display side-by-side images with peak over background, CNR, SMR and FWHM.",
            on_multi_compare,
        )
        self.btn_multi_cmp.setEnabled(on_multi_compare is not None)
        self.dataset_buttons.append(self.btn_multi_cmp)
        self.btn_export_multi = make_secondary_button(
            "Export PNG...",
            "Save the side-by-side multi-algorithm comparison grid as PNG.",
            self._export_multi_png,
        )
        self.btn_multi_cancel = make_secondary_button("Cancel", "Stop the running comparison.", on_multi_cancel)
        self.btn_multi_cancel.setEnabled(False)
        sel_bar.addWidget(self.btn_multi_cancel)
        sel_bar.addWidget(self.btn_export_multi)
        sel_bar.addWidget(self.btn_multi_cmp)
        m_lay.addLayout(sel_bar)

        self.multi_cards_host = QWidget()
        self.multi_cards_lay = QHBoxLayout(self.multi_cards_host)
        self.multi_cards_lay.setContentsMargins(4, 4, 4, 4)
        self.multi_cards_lay.setSpacing(10)
        self.multi_cards_lay.addWidget(QLabel("The images appear here side by side, with their quality numbers."))
        scroll_m = QScrollArea()
        scroll_m.setWidgetResizable(True)
        scroll_m.setWidget(self.multi_cards_host)
        m_lay.addWidget(scroll_m, 1)
        self._last_multi_records: list[ExperimentRecord] = []

        bot_tabs.addTab(tab_multi, safe_text("1-Click Multi-Algorithm Comparison"))
        bot_tabs.addTab(tab_cr, safe_text("Metrics & Channel Reduction"))
        bot_tabs.addTab(tab_img, safe_text("Synced Image Side-by-Side / Diff"))
        bot_tabs.addTab(tab_ds, safe_text("Dataset Raw vs Active"))

        splitter.addWidget(c_hist)
        splitter.addWidget(bot_tabs)
        splitter.setSizes([250, 410])
        root.addWidget(splitter, 1)

    def refresh_history(self, records: list[ExperimentRecord]) -> None:
        self._records = list(records)
        sorting = self.tbl_history.isSortingEnabled()
        self.tbl_history.setSortingEnabled(False)
        self.tbl_history.setRowCount(len(records))
        for i, r in enumerate(records):
            smr = r.metrics.get("SMR_dB")
            peak = r.metrics.get("peak_over_background_dB")
            cr = r.metrics.get("CR_linear")
            cnr = r.metrics.get("CNR_dB")
            fwhm = r.metrics.get("fwhm_x_m")
            le = r.metrics.get("localization_error_m")
            vals = [
                r.run_id,
                r.algorithm_id,
                str(r.n_channels),
                f"{smr:.2f}" if smr is not None else "-",
                f"{peak:.2f}" if peak is not None else "-",
                f"{cr:.2f}" if cr is not None else "-",
                f"{cnr:.2f}" if cnr is not None else "-",
                f"{fwhm*1e3:.2f}" if fwhm is not None else "-",
                f"{le*1e3:.2f}" if le is not None else "-",
                f"{r.result.runtime_s:.3f}",
            ]
            for j, v in enumerate(vals):
                self.tbl_history.setItem(i, j, QTableWidgetItem(v))
        self.tbl_history.setSortingEnabled(sorting)

        self.cb_run_a.blockSignals(True)
        self.cb_run_b.blockSignals(True)
        self.cb_run_a.clear()
        self.cb_run_b.clear()
        for r in records:
            lbl = f"{r.run_id} ({r.algorithm_id})"
            self.cb_run_a.addItem(lbl)
            self.cb_run_b.addItem(lbl)
        if len(records) >= 2:
            self.cb_run_a.setCurrentIndex(len(records) - 2)
            self.cb_run_b.setCurrentIndex(len(records) - 1)
        self.cb_run_a.blockSignals(False)
        self.cb_run_b.blockSignals(False)
        self._update_image_compare()

    def _update_image_compare(self) -> None:
        ia, ib = self.cb_run_a.currentIndex(), self.cb_run_b.currentIndex()
        if not self._records or ia < 0 or ib < 0 or ia >= len(self._records) or ib >= len(self._records):
            return
        ra, rb = self._records[ia].result, self._records[ib].result
        if ra.normalized_image is None or rb.normalized_image is None:
            return
        arr_a = ra.log_image_db if ra.log_image_db is not None else ra.normalized_image
        arr_b = rb.log_image_db if rb.log_image_db is not None else rb.normalized_image
        self.it_a.setImage(arr_a.T, autoLevels=True)
        self.it_b.setImage(arr_b.T, autoLevels=True)
        if ra.normalized_image.shape == rb.normalized_image.shape:
            diff = np.abs(ra.normalized_image - rb.normalized_image)
            self.it_diff.setImage(diff.T, autoLevels=True)
            self.p_img_diff.setTitle(f"|{ra.algorithm_id} - {rb.algorithm_id}| (max={np.max(diff):.3f})")
        self.p_img_a.setTitle(f"A: {ra.algorithm_id}")
        self.p_img_b.setTitle(f"B: {rb.algorithm_id}")

    def refresh_dataset_comparison(self, raw_ds: Optional[MWIDataset], active_ds: Optional[MWIDataset]) -> None:
        self.plot_ds_cmp.clear_curves()
        if active_ds is None:
            return
        if active_ds.S is not None and active_ds.frequencies is not None:
            f = active_ds.frequencies / 1e9
            ch = active_ds.get_channel_S()
            if ch is not None and ch.shape[0] > 0:
                self.plot_ds_cmp.x_unit = "GHz"
                self.plot_ds_cmp.plot_curve(f, np.abs(ch[0]), "Active |S_0(f)|", color="#14B8A6")
            if raw_ds is not None and raw_ds.S is not None and raw_ds.frequencies is not None:
                rch = raw_ds.get_channel_S()
                if rch is not None and rch.shape[0] > 0:
                    self.plot_ds_cmp.plot_curve(
                        raw_ds.frequencies / 1e9, np.abs(rch[0]), "Raw |S_0(f)|", color="#94A3B8", style=Qt.PenStyle.DashLine
                    )

    def plot_channel_reduction(self, df: pd.DataFrame) -> None:
        self.plot_cr.clear_curves()
        for idx, (aid, grp) in enumerate(df.groupby("algorithm_id")):
            grp_s = grp.sort_values("channel_count")
            if grp_s["peak_over_background_dB"].notna().any():
                self.plot_cr.plot_curve(
                    grp_s["channel_count"].to_numpy(),
                    grp_s["peak_over_background_dB"].to_numpy(),
                    str(aid),
                    color=CURVE_COLORS[idx % len(CURVE_COLORS)],
                    width=2.0,
                )

    def selected_multi_algorithms(self) -> list[str]:
        return [aid for aid, chk in self._multi_checks.items() if chk.isChecked() and chk.isEnabled()]

    def _update_multi_button(self) -> None:
        if not hasattr(self, "btn_multi_cmp"):
            return
        n = len(self.selected_multi_algorithms())
        self.lbl_multi_count.setText(f"{n} chosen" if 2 <= n <= 5 else f"{n} chosen. Choose 2 to 5.")
        self.btn_multi_cmp.setEnabled(self._has_dataset and 2 <= n <= 5)

    def refresh_compatibility(self, ds: Optional[MWIDataset], context: dict[str, Any]) -> None:
        """Disable the algorithms that cannot run on the loaded data, with the reason."""
        self._has_dataset = ds is not None
        for aid, chk in self._multi_checks.items():
            entry = self._registry.get(aid)
            if entry is None:
                continue
            reason = ""
            if ds is not None:
                comp = check_algorithm_compatibility(entry.manifest, ds, context=context)
                auto = (
                    ds.time_signals is None and ds.S is not None and ds.frequencies is not None
                    and all("time_signals" in r for r in comp.reasons)
                )
                if not comp.can_run and not auto:
                    reason = "; ".join(comp.reasons)
            chk.setEnabled(not reason)
            chk.setToolTip(f"{entry.manifest.name}\n{reason}" if reason else entry.manifest.name)
        self._update_multi_button()

    def show_multi_comparison(
        self,
        records: list[ExperimentRecord],
        db_floor: float = -35.0,
        failures: Optional[list[tuple[str, str]]] = None,
    ) -> None:
        """One card per run (shared scale, floor and slice) and one per failed or skipped algorithm."""
        self._last_multi_records = list(records)
        while self.multi_cards_lay.count():
            item = self.multi_cards_lay.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()

        eps = 10.0 ** (db_floor / 10.0)
        slice_z: Optional[int] = None
        for rec in records:
            res, m = rec.result, rec.metrics or {}
            card = QFrame()
            card.setFrameShape(QFrame.Shape.StyledPanel)
            card.setMinimumWidth(340)
            cl = QVBoxLayout(card)
            title = QLabel(f"<b>{html.escape(res.algorithm_name)}</b>")
            title.setWordWrap(True)
            title.setAlignment(Qt.AlignmentFlag.AlignCenter)
            cl.addWidget(title)

            arr = np.asarray(res.normalized_image, dtype=np.float64)
            if arr.ndim == 3:
                if slice_z is None:
                    slice_z = peak_indices(arr)[2]
                arr = arr[:, :, min(slice_z, arr.shape[2] - 1)]
            view = ImageMarkerWidget()
            view.set_axis_unit_mm()
            view.setMinimumHeight(300)
            view.set_image(
                np.clip(10.0 * np.log10(np.maximum(arr, eps)), db_floor, 0.0),
                np.asarray(res.grid_x) * 1e3,
                np.asarray(res.grid_y) * 1e3,
                levels=(db_floor, 0.0),
            )
            cl.addWidget(view, 1)

            def _f(k: str, s: float = 1.0, u: str = "") -> str:
                v = m.get(k)
                return f"{float(v)*s:.2f}{u}" if isinstance(v, (int, float)) and np.isfinite(v) else "—"

            entry = self._registry.get(rec.algorithm_id)
            kind = entry.manifest.output_kind if entry is not None else ""
            tags = ["quantitative" if kind == "quantitative_contrast" else "qualitative"]
            if m.get("reference_status") == "reference_free_only":
                tags.append("estimated, no ground truth")
            if "slice_z_m" in m and res.grid_z is not None and slice_z is not None:
                tags.append(f"slice z={float(res.grid_z[min(slice_z, len(res.grid_z) - 1)]) * 1e3:+.1f} mm")
            kpi = QLabel(
                f"Peak over background: <b>{_f('peak_over_background_dB', 1.0, ' dB')}</b> | CNR: <b>{_f('CNR_dB', 1.0, ' dB')}</b> | "
                f"SMR: <b>{_f('SMR_dB', 1.0, ' dB')}</b><br>"
                f"FWHM x: <b>{_f('fwhm_x_m', 1e3, ' mm')}</b> | FWHM y: <b>{_f('fwhm_y_m', 1e3, ' mm')}</b><br>"
                f"Runtime: <b>{res.runtime_s:.3f} s</b><br><i>{', '.join(tags)}</i>"
            )
            kpi.setAlignment(Qt.AlignmentFlag.AlignCenter)
            kpi.setWordWrap(True)
            cl.addWidget(kpi)
            if self._on_open_run is not None:
                cl.addWidget(make_secondary_button(
                    "Open in window", "Open this run in its own window.",
                    lambda _checked=False, rid=rec.run_id: self._on_open_run(rid),
                ))
            self.multi_cards_lay.addWidget(card)

        for aid, reason in failures or []:
            card = QFrame()
            card.setFrameShape(QFrame.Shape.StyledPanel)
            card.setMinimumWidth(240)
            cl = QVBoxLayout(card)
            entry = self._registry.get(aid)
            name = entry.manifest.name if entry is not None else aid
            text = QLabel(f"<b>{html.escape(name)}</b><br><br>Not run: {html.escape(reason)}")
            text.setWordWrap(True)
            cl.addWidget(text)
            cl.addStretch(1)
            self.multi_cards_lay.addWidget(card)
        self.multi_cards_lay.addStretch(1)

    def _export_multi_png(self) -> None:
        if not self._last_multi_records:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Side-by-Side Comparison PNG", start_path("save", "multi_algo_comparison.png"), "PNG (*.png)")
        remember_dir("save", path)
        if path:
            self.multi_cards_host.grab().save(path, "PNG")
