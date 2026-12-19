"""Comparison, Synced Image Diff & Channel Reduction Study Panel."""

from __future__ import annotations

from typing import Callable, Optional
import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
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

from mwi_lab.core.dataset import MWIDataset
from mwi_lab.experiments.manager import ExperimentRecord
from mwi_lab.gui.plotting import CURVE_COLORS, MarkerPlotWidget, make_plot_detachable
from mwi_lab.gui.widgets import (
    constrain_input,
    make_card,
    make_page_header,
    make_primary_button,
    make_secondary_button,
    make_split_toggle,
    right_aligned_row,
    safe_text,
)


class ComparisonPanel(QWidget):
    """Compare recorded runs (synced side-by-side/diff images, sortable metrics, Fairness Guard) & compare datasets."""

    def __init__(
        self,
        on_compare: Callable[[], None],
        on_channel_reduction: Callable[[], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.dataset_buttons: list[QPushButton] = []
        self._records: list[ExperimentRecord] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(8)
        root.addWidget(
            make_page_header(
                "Comparison & Channel Reduction Lab",
                "Compare reconstruction images (synced zoom + difference), sort quantitative metrics, check Fairness Guard, and sweep channel counts.",
            )
        )

        splitter = QSplitter(Qt.Orientation.Vertical)

        # Top: Sortable Recorded Runs Table
        c_hist, l_hist = make_card("Recorded Experiment Runs (Click headers to sort)")
        self.tbl_history = QTableWidget(0, 10)
        self.tbl_history.setAlternatingRowColors(True)
        self.tbl_history.setSortingEnabled(True)
        self.tbl_history.setHorizontalHeaderLabels(
            ["Run ID", "Algorithm", "Channels", "SMR (dB)", "SCR (dB)", "CR", "CNR (dB)", "FWHM (mm)", "Loc Err (mm)", "Runtime (s)"]
        )
        hdr = self.tbl_history.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in range(1, 10):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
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

        c_plt, l_plt = make_card("SCR vs Channel Count")
        self.plot_cr = MarkerPlotWidget(title="Channel Reduction Curve", x_label="Channels", y_label="SCR", y_unit="dB")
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
            scr = r.metrics.get("SCR_dB")
            cr = r.metrics.get("CR_linear")
            cnr = r.metrics.get("CNR_dB")
            fwhm = r.metrics.get("fwhm_x_m")
            le = r.metrics.get("localization_error_m")
            vals = [
                r.run_id,
                r.algorithm_id,
                str(r.n_channels),
                f"{smr:.2f}" if smr is not None else "-",
                f"{scr:.2f}" if scr is not None else "-",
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
            if grp_s["SCR_dB"].notna().any():
                self.plot_cr.plot_curve(
                    grp_s["channel_count"].to_numpy(),
                    grp_s["SCR_dB"].to_numpy(),
                    str(aid),
                    color=CURVE_COLORS[idx % len(CURVE_COLORS)],
                    width=2.0,
                )
