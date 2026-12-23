"""Algorithms panel: task-oriented browser (role -> input lane), typed parameter form, inspector, results.

Layout
------
Left column
    Workflow bar ......... Calibrate / Preprocess / Reconstruct / Regularize / Post-process / Features & ML
    Browser .............. QTreeWidget grouped by ROLE, each row shows the INPUT LANE chip + status dot
    Header strip ......... lane / role / output / regularizer / kind / PSF badges of the selection
    Inspector tabs ....... Parameters (ParamSpec form, JSON under "Advanced") | Principle | Requirements | PSF
Right column
    Result stack ......... image view (image / postprocess kinds) or analysis plot (analysis kind)
    Metric cards ......... key numbers instead of a JSON dump (raw JSON stays available)

Everything here is driven by the algorithm file's SPEC / PARAMS / KIND, so adding an algorithm file
adds it to this panel with no GUI change.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor, QIcon, QPixmap, QPainter
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStyledItemDelegate,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QMenu,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.gui.errors import explain_error
from mwi_lab.algorithms._core.spec import (
    KINDS,
    LANES,
    OUTPUT_KINDS,
    REGULARIZERS,
    ROLES,
    lane_color,
    lane_label,
    role_label,
)
from mwi_lab.algorithms.registry import RegisteredAlgorithm
from mwi_lab.gui.volume_viewer import peak_indices
from mwi_lab.core.compatibility import check_algorithm_compatibility
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.gui.plotting import ImageMarkerWidget, MarkerPlotWidget, format_si
from mwi_lab.gui.widgets import (
    constrain_input,
    make_card,
    make_danger_button,
    FormRow,
    make_page_header,
    make_primary_button,
    make_scroll_column,
    right_aligned_row,
    safe_text,
)

#: Workflow-bar chip -> roles it shows.
WORKFLOW_FILTERS: list[tuple[str, tuple[str, ...]]] = [
    ("All", ()),
    ("Calibrate", ("calibration",)),
    ("Preprocess", ("preprocessing",)),
    ("Reconstruct", ("reconstruction",)),
    ("Regularize / Invert", ("regularized_inverse", "nonlinear_inverse")),
    ("Post-process", ("postprocessing",)),
    ("Features & ML", ("feature_extraction", "learned")),
]

#: Short codes for the narrow "Input" column; the full text is the tooltip.
LANE_CODES = {"time_traces": "s(t)", "freq_complex": "S(f)", "multistatic_K": "K(f)", "image": "Image", "features": "Feat", "any": "Any"}


class _LaneDelegate(QStyledItemDelegate):
    """Draw the Input column as a short code; the item keeps the full text (and tooltip)."""

    def initStyleOption(self, option, index) -> None:  # noqa: N802 - Qt API
        super().initStyleOption(option, index)
        code = index.data(Qt.ItemDataRole.UserRole)
        if code:
            option.text = code


STATUS_COLORS = {"ok": "#22C55E", "auto": "#0EA5E9", "warn": "#F59E0B", "blocked": "#475569", "unknown": "#94A3B8", "unavailable": "#EF4444"}

PSF_TEXT = {
    "linear": "True linear PSF: the image of a point target. Its axial width follows the bandwidth (t) and its "
              "cross-range width follows aperture and wavelength (f).",
    "effective": "Effective PSF: the algorithm is nonlinear or adapts to the data, so its response to one point "
                 "target is only a guide; it changes with clutter, SNR and the number of targets.",
    "resolution_kernel": "Model-resolution kernel R = V F Vᴴ: a regularized inverse blurs the true contrast by R. "
                         "Raising λ shrinks the filter factors F and widens the kernel.",
    "none": "No meaningful PSF (nonlinear / learned / preprocessing). Inspect a point-target reconstruction instead.",
}


def _dot_icon(color: str, size: int = 10) -> QIcon:
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor(color))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawEllipse(0, 0, size - 1, size - 1)
    p.end()
    return QIcon(pm)


def _badge(text: str, color: str, tooltip: str = "") -> str:
    """Coloured-dot label that reads well on dark and light themes (Qt rich text has no rgba borders)."""
    del tooltip  # QLabel rich text ignores per-span tooltips; the widget tooltip carries the detail
    return f'<span style="color:{color}; font-weight:600;">●</span>&nbsp;{text}'


#: Shown in the "Recommended" group at the top of the tree, with when to use each.
RECOMMENDED = {
    "das": "first look, most robust",
    "dmas": "less clutter than DAS",
    "cf_das": "sharper, suppresses side lobes",
    "born_tikhonov": "estimates contrast, weak targets",
}


class MetricCard(QFrame):
    """Small 'label / big value' tile."""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("metric_card")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(0)
        self.lbl_title = QLabel(title)
        self.lbl_title.setProperty("role", "muted")
        self.lbl_value = QLabel("—")
        f = self.lbl_value.font()
        f.setPointSizeF(f.pointSizeF() * 1.15)
        f.setBold(True)
        self.lbl_value.setFont(f)
        lay.addWidget(self.lbl_title)
        lay.addWidget(self.lbl_value)

    def set_value(self, text: str, tooltip: str = "") -> None:
        self.lbl_value.setText(text)
        self.setToolTip(tooltip)


#: (metrics key, card title, unit, scale)
METRIC_CARDS: list[tuple[str, str, str, float]] = [
    ("localization_error_m", "Localization error", "m", 1.0),
    ("SCR_dB", "SCR", "dB", 1.0),
    ("CNR_dB", "CNR", "dB", 1.0),
    ("SMR_dB", "SMR", "dB", 1.0),
    ("fwhm_x_m", "FWHM x", "m", 1.0),
    ("fwhm_y_m", "FWHM y", "m", 1.0),
    ("runtime_s", "Runtime", "s", 1.0),
    ("peak_memory_mb", "Peak memory", "MB", 1.0),
]


class AlgorithmsPanel(QWidget):
    """Task-oriented algorithm browser, typed parameter form, inspector and result view."""

    psf_requested = Signal(str)
    fix_requested = Signal(str)  # page id or window handler that removes what blocks the run
    properties_changed = Signal()  # ProvidesProperties: the inspector must re-fetch the form

    def __init__(
        self,
        on_algo_changed: Callable[[], None],
        on_run_algorithm: Callable[[], None],
        on_scale_changed: Callable[[], None],
        on_cancel_algorithm: Callable[[], None] | None = None,
        on_auto_prepare_time: Callable[[], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.dataset_buttons: list[QPushButton] = []
        self._on_algo_changed = on_algo_changed
        self._on_scale_changed = on_scale_changed
        self._on_run_algorithm = on_run_algorithm
        self._on_auto_prepare_time = on_auto_prepare_time
        self._registry: dict[str, RegisteredAlgorithm] = {}
        self._param_widgets: dict[str, QWidget] = {}
        self._param_types: dict[str, str] = {}
        self._syncing_params = False
        self._last_result: ReconstructionResult | None = None
        self._last_gt: list[tuple[float, float]] = []
        self._role_filter: tuple[str, ...] = ()
        self._compat: dict[str, tuple[str, str]] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(8)
        root.addWidget(
            make_page_header(
                "Algorithms",
                "Pick a task, then an algorithm. The coloured chip shows what data it reads: "
                "time traces s(t), complex spectrum S(f), the multistatic matrix K(f), or an image.",
            )
        )

        # ---- workflow bar ----
        wf = QHBoxLayout()
        wf.setSpacing(4)
        self.workflow_buttons: list[QPushButton] = []
        for i, (label, roles) in enumerate(WORKFLOW_FILTERS):
            b = QPushButton(("→ " if i > 1 else "") + label.replace("&", "&&"))
            b.setCheckable(True)
            b.setChecked(i == 0)
            b.setProperty("role", "workflow_chip")
            b.setToolTip("Show all algorithms" if not roles else "Show: " + ", ".join(role_label(r) for r in roles))
            b.clicked.connect(lambda _=False, r=roles, btn=b: self._set_role_filter(r, btn))
            wf.addWidget(b)
            self.workflow_buttons.append(b)
        wf.addStretch(1)
        root.addLayout(wf)

        # ---- run bar: always on the page, whichever docks are open ----
        run_bar = QFrame()
        run_bar.setObjectName("run_bar")
        run_bar.setFrameShape(QFrame.Shape.StyledPanel)
        rb = QHBoxLayout(run_bar)
        rb.setContentsMargins(8, 6, 8, 6)
        rb.setSpacing(8)
        self.btn_run_main = make_primary_button("▶  Run", "Run the selected algorithm (F5).", on_run_algorithm)
        self.btn_run_main.setMinimumSize(130, 36)
        self.btn_cancel_main = make_danger_button("Cancel", "Stop the running algorithm.", on_cancel_algorithm)
        self.btn_cancel_main.setMinimumHeight(36)
        self.btn_cancel_main.setVisible(False)
        self.lbl_run_name = QLabel("")
        font = self.lbl_run_name.font()
        font.setBold(True)
        self.lbl_run_name.setFont(font)
        self.lbl_run_name.setMinimumWidth(1)
        self.lbl_run_state = QLabel("")
        self.lbl_run_state.setWordWrap(True)
        self.btn_run_fix = QPushButton("")
        self.btn_run_fix.setVisible(False)
        self._run_fix_action = ""
        self.btn_run_fix.clicked.connect(lambda: self.fix_requested.emit(self._run_fix_action))
        texts = QVBoxLayout()
        texts.setSpacing(0)
        texts.addWidget(self.lbl_run_name)
        texts.addWidget(self.lbl_run_state)
        rb.addWidget(self.btn_run_main)
        rb.addWidget(self.btn_cancel_main)
        rb.addLayout(texts, 1)
        rb.addWidget(self.btn_run_fix)
        root.addWidget(run_bar)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # ===== left column =====
        left_inner = QWidget()
        left = QVBoxLayout(left_inner)
        left.setContentsMargins(0, 0, 8, 0)
        left.setSpacing(8)

        c_br, l_br = make_card("Algorithm browser")
        filter_row = QHBoxLayout()
        self.ed_search = QLineEdit()
        self.ed_search.setPlaceholderText("Search (DMAS, MUSIC, Tikhonov, #12 …)   Ctrl+F")
        self.ed_search.setClearButtonEnabled(True)
        self.ed_search.textChanged.connect(self._filter_list)
        self.cb_category = QComboBox()  # input-lane filter
        self.cb_category.addItem("All inputs", userData="")
        for lane, (lbl, col, desc) in LANES.items():
            self.cb_category.addItem(_dot_icon(col), lbl, userData=lane)
            self.cb_category.setItemData(self.cb_category.count() - 1, desc, Qt.ItemDataRole.ToolTipRole)
        self.cb_category.setToolTip("Filter by the data the algorithm consumes.")
        constrain_input(self.cb_category, 160, 220)
        self.cb_category.currentIndexChanged.connect(self._filter_list)
        self.chk_runnable = QCheckBox("Runnable only")
        self.chk_runnable.setToolTip("Hide algorithms that cannot run on the loaded dataset.")
        self.chk_runnable.toggled.connect(self._filter_list)
        filter_row.addWidget(self.ed_search, 1)
        l_br.addLayout(filter_row)
        filter_row2 = QHBoxLayout()
        filter_row2.addWidget(QLabel("Input:"))
        filter_row2.addWidget(self.cb_category, 1)
        filter_row2.addWidget(self.chk_runnable)
        l_br.addLayout(filter_row2)
        prep_row = QHBoxLayout()
        self.lbl_runnable_count = QLabel("Runnable: —")
        self.lbl_runnable_count.setProperty("role", "muted")
        self.btn_auto_ifft = QPushButton("Auto-Prepare s(t) (IFFT)")
        self.btn_auto_ifft.setToolTip("Compute time-domain s(t) from S(f)/Δf so all time-domain algorithms become immediately ready.")
        if on_auto_prepare_time is not None:
            self.btn_auto_ifft.clicked.connect(on_auto_prepare_time)
        else:
            self.btn_auto_ifft.setVisible(False)
        self.dataset_buttons.append(self.btn_auto_ifft)
        prep_row.addWidget(self.lbl_runnable_count, 1)
        prep_row.addWidget(self.btn_auto_ifft)
        l_br.addLayout(prep_row)

        self.tree_algos = QTreeWidget()
        self.tree_algos.setColumnCount(3)
        self.tree_algos.setItemDelegateForColumn(1, _LaneDelegate(self.tree_algos))
        self.tree_algos.setHeaderLabels(["Algorithm", "Input", "Algorithm #"])
        self.tree_algos.setRootIsDecorated(True)
        self.tree_algos.setUniformRowHeights(True)
        self.tree_algos.setMinimumHeight(180)
        self.tree_algos.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.tree_algos.setAlternatingRowColors(True)
        self.tree_algos.setIndentation(14)
        self.tree_algos.header().setStretchLastSection(False)
        self.tree_algos.header().setMinimumSectionSize(44)
        self.tree_algos.header().setSectionResizeMode(0, self.tree_algos.header().ResizeMode.Stretch)
        self.tree_algos.header().setSectionResizeMode(1, self.tree_algos.header().ResizeMode.ResizeToContents)
        self.tree_algos.header().setSectionResizeMode(2, self.tree_algos.header().ResizeMode.ResizeToContents)
        self.tree_algos.currentItemChanged.connect(self._on_tree_selected)
        self.tree_algos.itemDoubleClicked.connect(lambda item, _col: self._on_run_algorithm() if item and item.data(0, Qt.ItemDataRole.UserRole) else None)
        l_br.setSpacing(6)
        l_br.addWidget(self.tree_algos, 1)

        legend_html = (
            "<br>".join(_badge(v[0], v[1]) for k, v in LANES.items() if k != "any")
            + "<br><br><b>Status:</b> "
            + " &nbsp; ".join(f'<span style="color:{c}">●</span>&nbsp;{t}' for t, c in
                       [("runs", STATUS_COLORS["ok"]), ("warnings", STATUS_COLORS["warn"]),
                        ("blocked", STATUS_COLORS["blocked"]), ("needs data/model", STATUS_COLORS["unavailable"])])
        )
        self.lbl_legend = QToolButton()
        self.lbl_legend.setText("?")
        self.lbl_legend.setAccessibleName("Input-lane and status color legend")
        self.lbl_legend.setToolTip(legend_html)
        prep_row.insertWidget(1, self.lbl_legend)

        f_sel = QFormLayout()
        f_sel.setSpacing(6)
        self.cb_algo = QComboBox()
        self.cb_algo.setMinimumWidth(220)
        self.cb_algo.setToolTip("Quick pick: any registered algorithm.")
        self.cb_algo.currentIndexChanged.connect(self._on_combo_selected)
        self.lbl_compat = QLabel("Compatibility: Load a dataset first")
        self.lbl_compat.setProperty("role", "status_pill")
        self.lbl_compat.setWordWrap(True)
        f_sel.addRow("Selected:", self.cb_algo)
        f_sel.addRow("Status:", self.lbl_compat)
        l_br.addLayout(f_sel)
        left.addWidget(c_br, 2)

        # header strip + inspector
        c_ins, l_ins = make_card("Inspector")
        self.lbl_badges = QLabel("")
        self.lbl_badges.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_badges.setWordWrap(True)
        l_ins.addWidget(self.lbl_badges)
        self.lbl_principle = QLabel("")
        self.lbl_principle.setWordWrap(True)
        self.lbl_principle.setProperty("role", "muted")
        l_ins.addWidget(self.lbl_principle)

        self.inspector = QTabWidget()
        # Parameters tab
        tab_p = QWidget()
        lp = QVBoxLayout(tab_p)
        lp.setContentsMargins(4, 6, 4, 4)
        self.param_form_host = QWidget()
        self.param_form = QFormLayout(self.param_form_host)
        self.param_form.setContentsMargins(0, 4, 0, 4)
        self.param_form.setSpacing(6)
        self.param_form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        lp.addWidget(self.param_form_host)
        self.chk_advanced = QCheckBox("Advanced: edit raw JSON")
        self.chk_advanced.setToolTip("The exact dictionary passed to the algorithm. Edits here override the form.")
        lp.addWidget(self.chk_advanced)
        self.txt_params = QPlainTextEdit("{}")
        self.txt_params.setMaximumHeight(110)
        self.txt_params.setToolTip("Editable JSON dictionary passed to the selected algorithm.")
        self.txt_params.setVisible(False)
        self.chk_advanced.toggled.connect(self.txt_params.setVisible)
        lp.addWidget(self.txt_params)
        self.btn_reset = QPushButton("Reset to defaults")
        self.btn_reset.setToolTip("Restore the algorithm file's default parameters.")
        self.btn_reset.clicked.connect(self._reset_params)
        lp.addWidget(self.btn_reset, 0, Qt.AlignmentFlag.AlignLeft)
        lp.addStretch(1)
        tab_p_scroll = QScrollArea()
        tab_p_scroll.setWidgetResizable(True)
        tab_p_scroll.setWidget(tab_p)
        self.inspector.addTab(tab_p_scroll, "Parameters")
        # Principle tab
        self.txt_edu = QPlainTextEdit()
        self.txt_edu.setReadOnly(True)
        self.inspector.addTab(self.txt_edu, "Principle")
        # Requirements tab
        self.txt_req = QPlainTextEdit()
        self.txt_req.setReadOnly(True)
        self.inspector.addTab(self.txt_req, "Requirements")
        # PSF tab
        tab_psf = QWidget()
        lpsf = QVBoxLayout(tab_psf)
        self.lbl_psf = QLabel("")
        self.lbl_psf.setWordWrap(True)
        self.lbl_psf.setTextFormat(Qt.TextFormat.RichText)
        lpsf.addWidget(self.lbl_psf)
        self.btn_psf = QPushButton("Open in PSF tab")
        self.btn_psf.setToolTip("Simulate a point target and compare the measured PSF with the t/f theory.")
        self.btn_psf.clicked.connect(lambda: self.psf_requested.emit(self.current_id()))
        lpsf.addWidget(self.btn_psf, 0, Qt.AlignmentFlag.AlignLeft)
        lpsf.addStretch(1)
        self.inspector.addTab(tab_psf, "PSF")
        self.inspector.setMinimumHeight(240)
        l_ins.addWidget(self.inspector, 1)

        self.lbl_kind = QLabel("")
        self.lbl_kind.setProperty("role", "muted")
        self.lbl_kind.setWordWrap(True)
        self.btn_run = make_primary_button(
            "Run Selected Algorithm",
            "Run the selected algorithm in the background (F5). Transforms update the dataset, "
            "analyses plot curves, post-processing works on the last image.",
            on_run_algorithm,
        )
        self.btn_cancel = make_danger_button(
            "Cancel",
            "Request cooperative cancellation of the active algorithm task.",
            on_cancel_algorithm,
        )
        self.btn_cancel.setEnabled(False)
        self.dataset_buttons.append(self.btn_run)
        run_row = QHBoxLayout()
        run_row.addWidget(self.lbl_kind, 1)
        run_row.addLayout(right_aligned_row(self.btn_cancel, self.btn_run))
        l_ins.addLayout(run_row)
        # The Inspector card (parameter form, Advanced JSON, Run/Cancel) is hosted by the
        # right-hand properties dock via `properties_widget()`; the widgets are unchanged.
        self._props_card = c_ins

        # ===== right column =====
        right_w = QWidget()
        right = QVBoxLayout(right_w)
        right.setContentsMargins(8, 0, 0, 0)
        right.setSpacing(8)

        c_img, l_img = make_card("Result")
        top_img = QHBoxLayout()
        top_img.addWidget(QLabel("Scale:"))
        self.cb_scale = QComboBox()
        self.cb_scale.addItems(["dB", "Normalized Linear [0..1]"])
        self.cb_scale.setToolTip("Log-compressed dB or linear normalized intensity.")
        constrain_input(self.cb_scale, 130, 190)
        self.cb_scale.currentIndexChanged.connect(on_scale_changed)
        top_img.addWidget(self.cb_scale)
        top_img.addWidget(QLabel("Floor:"))
        self.sp_db_floor = QDoubleSpinBox()
        self.sp_db_floor.setRange(-80.0, -5.0)
        self.sp_db_floor.setSingleStep(5.0)
        self.sp_db_floor.setSuffix(" dB")
        self.sp_db_floor.setValue(-35.0)
        constrain_input(self.sp_db_floor, 90, 120)
        self.sp_db_floor.valueChanged.connect(lambda *_: self.redraw_image(self._last_result, self._last_gt))
        top_img.addWidget(self.sp_db_floor)
        top_img.addWidget(QLabel("Colormap:"))
        self.cb_cmap = QComboBox()
        self.cb_cmap.addItems(["inferno", "viridis", "plasma", "cividis", "gray"])
        constrain_input(self.cb_cmap, 100, 130)
        self.cb_cmap.currentIndexChanged.connect(lambda *_: self.redraw_image(self._last_result, self._last_gt))
        top_img.addWidget(self.cb_cmap)
        top_img.addStretch(1)
        l_img.addLayout(top_img)
        # Second row: one row needs about 1000 px and does not fit beside the browser on a laptop screen.
        top_img = QHBoxLayout()
        self.btn_refresh_result = QPushButton("↻ Refresh")
        self.btn_refresh_result.setToolTip("Re-read current display settings and dataset overlays without re-running the algorithm.")
        self.btn_refresh_result.clicked.connect(lambda: self.redraw_image(self._last_result, self._last_gt))
        top_img.addWidget(self.btn_refresh_result)
        self.btn_popout_result = QPushButton("Pop Out Window")
        self.btn_popout_result.setToolTip("Open the current reconstruction in an independent floating window so you can compare multiple algorithms.")
        top_img.addWidget(self.btn_popout_result)
        self.chk_multi_window = QCheckBox("New window per run")
        self.chk_multi_window.setToolTip("Automatically open each completed algorithm run in its own independent result window.")
        top_img.addWidget(self.chk_multi_window)
        top_img.addStretch(1)
        self.lbl_result_title = QLabel("")
        self.lbl_result_title.setProperty("role", "muted")
        self.lbl_result_title.setMinimumWidth(1)  # a long name is cut, it does not widen the page
        top_img.addWidget(self.lbl_result_title)
        self.btn_next_step = QToolButton()
        self.btn_next_step.setText("Next step ▸")
        self.btn_next_step.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.btn_next_step.setMenu(QMenu(self.btn_next_step))
        top_img.addWidget(self.btn_next_step)
        l_img.addLayout(top_img)

        # 3D Volume Slice Controls (auto-shown when result is 3D [ny, nx, nz])
        self.slice_bar = QWidget()
        sb_lay = QHBoxLayout(self.slice_bar)
        sb_lay.setContentsMargins(0, 0, 0, 0)
        sb_lay.setSpacing(6)
        sb_lay.addWidget(QLabel("Slice:"))
        self.cb_slice_axis = QComboBox()
        self.cb_slice_axis.addItems(["Z (XY slice)", "Y (XZ slice)", "X (YZ slice)"])
        constrain_input(self.cb_slice_axis, 110, 140)
        self.cb_slice_axis.currentIndexChanged.connect(self._on_slice_axis_changed)
        sb_lay.addWidget(self.cb_slice_axis)
        self.sl_slice = QSlider(Qt.Orientation.Horizontal)
        self.sl_slice.setMinimum(0)
        self.sl_slice.setMaximum(0)
        self.sl_slice.valueChanged.connect(lambda *_: self.redraw_image(self._last_result, self._last_gt))
        sb_lay.addWidget(self.sl_slice, 1)
        self.lbl_slice_pos = QLabel("—")
        self.lbl_slice_pos.setProperty("role", "muted")
        self.lbl_slice_pos.setMinimumWidth(115)
        sb_lay.addWidget(self.lbl_slice_pos)
        self.btn_montage = QPushButton("2D Montage")
        self.btn_montage.setToolTip("View multiple 2D slices across Z, Y, or X in a single grid and export PNG.")
        self.btn_montage.clicked.connect(self._on_open_montage)
        sb_lay.addWidget(self.btn_montage)
        self.btn_open_3d = QPushButton("3D View (Plotly)")
        self.btn_open_3d.setToolTip("Open interactive 3D volume with XY/XZ/YZ slices & spherical ROI in browser.")
        self.btn_open_3d.clicked.connect(self._on_open_3d_view)
        sb_lay.addWidget(self.btn_open_3d)
        self.slice_bar.setVisible(False)
        l_img.addWidget(self.slice_bar)

        self.result_stack = QStackedWidget()
        self.img_view = ImageMarkerWidget()
        self.plot_analysis = MarkerPlotWidget(title="Analysis")
        self.result_stack.addWidget(self.img_view)
        self.result_stack.addWidget(self.plot_analysis)
        self.result_stack.setMinimumHeight(260)
        l_img.addWidget(self.result_stack, 1)
        self.lbl_run_notes = QLabel("")
        self.lbl_run_notes.setWordWrap(True)
        self.lbl_run_notes.setProperty("role", "muted")
        self.lbl_run_notes.setVisible(False)
        l_img.addWidget(self.lbl_run_notes)

        right_vsplit = QSplitter(Qt.Orientation.Vertical)
        right_vsplit.addWidget(c_img)

        c_met, l_met = make_card("Metrics")
        grid = QGridLayout()
        grid.setSpacing(6)
        self.metric_cards: dict[str, MetricCard] = {}
        for i, (key, title, _u, _s) in enumerate(METRIC_CARDS):
            card = MetricCard(title)
            self.metric_cards[key] = card
            grid.addWidget(card, i // 4, i % 4)
        l_met.addLayout(grid)
        self.chk_raw_metrics = QCheckBox("Show all metrics (JSON)")
        l_met.addWidget(self.chk_raw_metrics)
        self.txt_metrics = QPlainTextEdit()
        self.txt_metrics.setReadOnly(True)
        self.txt_metrics.setMaximumHeight(130)
        self.txt_metrics.setVisible(False)
        self.chk_raw_metrics.toggled.connect(self.txt_metrics.setVisible)
        l_met.addWidget(self.txt_metrics)
        right_vsplit.addWidget(c_met)
        right_vsplit.setStretchFactor(0, 4)
        right_vsplit.setStretchFactor(1, 1)
        right_vsplit.setSizes([520, 150])
        right.addWidget(right_vsplit, 1)

        # Each column scrolls on its own when the page is small, and neither can be dragged out of view.
        splitter.addWidget(make_scroll_column(left_inner, 300))
        splitter.addWidget(make_scroll_column(right_w, 320))
        splitter.setChildrenCollapsible(False)
        right_vsplit.setChildrenCollapsible(False)
        splitter.setStretchFactor(0, 40)
        splitter.setStretchFactor(1, 60)
        splitter.setSizes([430, 620])
        root.addWidget(splitter, 1)

    # ------------------------------------------------------------------ ProvidesProperties
    def properties_widget(self) -> QWidget | None:
        """Parameter form, Advanced JSON toggle and Run/Cancel, for the properties dock."""
        return self._props_card

    # ------------------------------------------------------------------ run bar
    def set_run_state(self, name: str, text: str, can_run: bool, severity: str, fix: str = "", fix_text: str = "") -> None:
        """Show what the Run button will do, or in plain words why it cannot run and how to fix that."""
        self.lbl_run_name.setText(safe_text(name))
        self.lbl_run_name.setToolTip(name)
        self.lbl_run_state.setText(safe_text(text))
        self.lbl_run_state.setProperty("severity", severity)
        self.lbl_run_state.style().unpolish(self.lbl_run_state)
        self.lbl_run_state.style().polish(self.lbl_run_state)
        self.btn_run_main.setEnabled(can_run)
        self._run_fix_action = fix
        self.btn_run_fix.setText(safe_text(fix_text))
        self.btn_run_fix.setVisible(bool(fix))

    def set_running(self, running: bool) -> None:
        """Swap Run for Cancel while an algorithm works."""
        self.btn_run_main.setVisible(not running)
        self.btn_cancel_main.setVisible(running)
        self.btn_cancel_main.setEnabled(running)

    # ------------------------------------------------------------------ registry / browser
    def current_id(self) -> str:
        d = self.cb_algo.currentData()
        return str(d) if d else ""

    def populate_registry(self, registry: dict[str, RegisteredAlgorithm]) -> None:
        self._registry = registry
        self.cb_algo.blockSignals(True)
        self.cb_algo.clear()
        for aid, entry in registry.items():
            m = entry.manifest
            qnum = f"#{m.original_number} " if m.original_number else ""
            self.cb_algo.addItem(_dot_icon(lane_color(m.input_lane)), safe_text(f"{qnum}{m.name}  ({aid})"), userData=aid)
        self.cb_algo.blockSignals(False)
        self._filter_list()

    def _set_role_filter(self, roles: tuple[str, ...], btn: QPushButton) -> None:
        for b in self.workflow_buttons:
            b.setChecked(b is btn)
        self._role_filter = roles
        self._filter_list()

    def _filter_list(self) -> None:
        q = self.ed_search.text().strip().lower()
        lane = self.cb_category.currentData() or ""
        cur = self.current_id()
        runnable_only = self.chk_runnable.isChecked()

        self.tree_algos.blockSignals(True)
        self.tree_algos.clear()
        groups: dict[str, QTreeWidgetItem] = {}
        recommended: dict[str, QTreeWidgetItem] = {}
        role_order = sorted(ROLES, key=lambda r: (ROLES[r][1], list(ROLES).index(r)))
        sel_item: QTreeWidgetItem | None = None
        for aid, entry in self._registry.items():
            m = entry.manifest
            if self._role_filter and m.role not in self._role_filter:
                continue
            if lane and m.input_lane != lane:
                continue
            hay = f"{aid} {m.name} #{m.original_number} {m.category} {m.regularizer} {lane_label(m.input_lane)}".lower()
            if q and q not in hay:
                continue
            status, tip = self._compat.get(aid, ("unknown", "Load a dataset to evaluate compatibility."))
            if entry.kind == "unavailable":
                status, tip = "unavailable", entry.manifest.implementation_status
            if runnable_only and status not in ("ok", "auto", "warn"):
                continue
            if m.role not in groups:
                g = QTreeWidgetItem([role_label(m.role), "", ""])
                g.setFlags(g.flags() & ~Qt.ItemFlag.ItemIsSelectable)
                f = g.font(0)
                f.setBold(True)
                g.setFont(0, f)
                g.setToolTip(0, ROLES.get(m.role, ("", 0, ""))[2])
                groups[m.role] = g
            if status == "blocked":
                reason = tip.split(": ", 1)[-1].split("; ")[0]
                title, plain, _ = explain_error(reason)
                tip = f"Why? {reason if title == 'Something went wrong' else plain}"
            it = QTreeWidgetItem([m.name, lane_label(m.input_lane), str(m.original_number or "—")])
            it.setData(1, Qt.ItemDataRole.UserRole, LANE_CODES.get(m.input_lane, ""))
            it.setToolTip(1, lane_label(m.input_lane))
            it.setData(0, Qt.ItemDataRole.UserRole, aid)
            it.setIcon(0, _dot_icon(STATUS_COLORS[status]))
            it.setToolTip(0, f"{m.name} ({aid})\n{tip}")
            it.setForeground(1, QBrush(QColor(lane_color(m.input_lane))))
            it.setToolTip(1, LANES.get(m.input_lane, ("", "", ""))[2])
            if status == "blocked":
                it.setForeground(0, QBrush(QColor(STATUS_COLORS["blocked"])))
            groups[m.role].addChild(it)
            if aid == cur:
                sel_item = it
            if aid in RECOMMENDED:
                copy = it.clone()
                copy.setText(0, f"{m.name}: {RECOMMENDED[aid]}")
                copy.setToolTip(0, f"{m.name} ({aid})\n{RECOMMENDED[aid]}\n{tip}")
                recommended[aid] = copy
        if recommended:
            top = QTreeWidgetItem(["Recommended", "", ""])
            top.setFlags(top.flags() & ~Qt.ItemFlag.ItemIsSelectable)
            font = top.font(0)
            font.setBold(True)
            top.setFont(0, font)
            for aid in RECOMMENDED:
                if aid in recommended:
                    top.addChild(recommended[aid])
            self.tree_algos.addTopLevelItem(top)
        for r in role_order:
            if r in groups:
                self.tree_algos.addTopLevelItem(groups[r])
                groups[r].setText(0, f"{role_label(r)}  ({groups[r].childCount()})")
        self.tree_algos.expandAll()
        if sel_item is not None:
            self.tree_algos.setCurrentItem(sel_item)
        self.tree_algos.blockSignals(False)

    def update_compatibility(self, dataset: MWIDataset | None, context: dict[str, Any]) -> None:
        self._compat.clear()
        runnable_n = 0
        total_n = len(self._registry)
        if dataset is not None:
            can_auto_ifft = dataset.time_signals is None and dataset.S is not None and dataset.frequencies is not None
            for aid, entry in self._registry.items():
                comp = check_algorithm_compatibility(entry.manifest, dataset, context=context)
                if entry.manifest.requires_calibration_standards:
                    runnable_n += 1
                    self._compat[aid] = ("ok", "Opens calibration dialog")
                elif comp.can_run:
                    runnable_n += 1
                    self._compat[aid] = ("warn", "; ".join(comp.warnings)) if comp.warnings else ("ok", "Compatible")
                elif can_auto_ifft and len(comp.reasons) == 1 and "time_signals" in comp.reasons[0]:
                    runnable_n += 1
                    self._compat[aid] = ("auto", "Ready (will auto-compute s(t) from S(f)/Δf on Run)")
                else:
                    self._compat[aid] = ("blocked", f"{comp.status}: " + "; ".join(comp.reasons))
        if hasattr(self, "lbl_runnable_count"):
            self.lbl_runnable_count.setText(f"Runnable: {runnable_n} / {total_n}" if dataset is not None else "Runnable: load a dataset")
        if hasattr(self, "btn_auto_ifft") and self._on_auto_prepare_time is not None:
            needs_ifft = dataset is not None and dataset.time_signals is None and dataset.S is not None and dataset.frequencies is not None
            self.btn_auto_ifft.setVisible(needs_ifft)
        self._filter_list()

    def _on_tree_selected(self, current: QTreeWidgetItem | None, _prev: QTreeWidgetItem | None) -> None:
        if current is None:
            return
        aid = current.data(0, Qt.ItemDataRole.UserRole)
        if not aid:
            return
        idx = self.cb_algo.findData(aid)
        if idx >= 0 and idx != self.cb_algo.currentIndex():
            self.cb_algo.setCurrentIndex(idx)

    def _on_combo_selected(self) -> None:
        aid = self.current_id()
        it = self._find_tree_item(aid)
        if it is not None:
            self.tree_algos.blockSignals(True)
            self.tree_algos.setCurrentItem(it)
            self.tree_algos.blockSignals(False)
        self.show_algorithm(aid)
        self._on_algo_changed()

    def _find_tree_item(self, aid: str) -> QTreeWidgetItem | None:
        for i in range(self.tree_algos.topLevelItemCount()):
            g = self.tree_algos.topLevelItem(i)
            for j in range(g.childCount()):
                if g.child(j).data(0, Qt.ItemDataRole.UserRole) == aid:
                    return g.child(j)
        return None

    # ------------------------------------------------------------------ inspector
    def show_algorithm(self, aid: str) -> None:
        """Fill header strip, parameters, principle, requirements and PSF tabs from the algorithm file."""
        entry = self._registry.get(aid)
        if entry is None:
            return
        m = entry.manifest
        doc = m.documentation or {}
        badges = [
            _badge("Input: " + lane_label(m.input_lane), lane_color(m.input_lane), LANES.get(m.input_lane, ("", "", ""))[2]),
            _badge(role_label(m.role), "#0EA5E9", ROLES.get(m.role, ("", 0, ""))[2]),
            _badge("Output: " + OUTPUT_KINDS.get(m.output_kind, m.output_kind), "#A3A3A3"),
        ]
        if m.regularizer != "none":
            reg = REGULARIZERS.get(m.regularizer, m.regularizer)
            if m.regularization_param:
                reg += f" ({m.regularization_param})"
            badges.append(_badge("Regularizer: " + reg, "#EAB308"))
        badges.append(_badge("PSF: " + m.psf_kind.replace("_", " "), "#F472B6", PSF_TEXT.get(m.psf_kind, "")))
        if m.original_number:
            badges.append(_badge(f"Algorithm #{m.original_number}", "#64748B"))
        self.lbl_badges.setText(" &nbsp;&nbsp; ".join(badges))
        self.lbl_badges.setToolTip(
            "\n".join([
                LANES.get(m.input_lane, ("", "", ""))[2],
                ROLES.get(m.role, ("", 0, ""))[2],
                PSF_TEXT.get(m.psf_kind, ""),
            ])
        )
        self.lbl_principle.setText(safe_text(m.principle or doc.get("physical_intuition", "")))
        self.lbl_kind.setText(KINDS.get(entry.kind, entry.kind))

        self.build_param_form(entry.default_params, getattr(entry, "params", []) or [])
        self.txt_params.setPlainText(json.dumps(entry.default_params, indent=2, default=str))

        lines = [
            f"Name: {m.name}",
            f"Algorithm #: {m.original_number or 'Extension'} | Status: {m.implementation_status}",
            f"File: {entry.module or '—'}",
            "",
            f"Physical Intuition: {doc.get('physical_intuition', '')}",
            f"Math: {doc.get('math_summary', '')}",
            f"Symbols: {doc.get('symbols', '')}",
            f"Assumptions: {doc.get('assumptions', '')}",
            f"Pros/Cons: {doc.get('pros_cons', '')}",
            f"Complexity: {doc.get('complexity', '')}",
            f"Failure Modes: {doc.get('failure_modes', '')}",
        ]
        self.txt_edu.setPlainText("\n".join(lines))

        req = [
            f"Reads: {lane_label(m.input_lane)} — {LANES.get(m.input_lane, ('', '', ''))[2]}",
            f"Needs complex phase: {'yes' if m.requires_complex_phase else 'no'}",
            f"Needs imaging domain: {'yes' if m.requires_domain else 'no'}",
            f"Needs geometry: {'yes' if m.requires_geometry else 'no'} | multistatic: {'yes' if m.requires_multistatic else 'no'}",
            f"Needs background reference: {'yes' if m.requires_background_reference else 'no'}",
            f"Needs forward model: {'yes' if m.requires_forward_model else 'no'}",
            f"Needs calibration standards: {'yes' if m.requires_calibration_standards else 'no'}",
            f"Needs training data: {'yes' if m.requires_training_data else 'no'}",
            f"Min channels / frequencies: {m.min_channels} / {m.min_frequencies}",
            f"Compute cost: {m.compute_cost}",
        ]
        how = ""
        if entry.module:
            import importlib

            try:
                how = str(getattr(importlib.import_module(entry.module), "HOW_TO_RUN", "") or "")
            except Exception:  # noqa: BLE001
                how = ""
        if entry.kind == "unavailable":
            req += ["", f"Not runnable here: {m.implementation_status}.", how]
        self.txt_req.setPlainText("\n".join(r for r in req if r is not None))

        self.lbl_psf.setText(
            f"<b>{m.psf_kind.replace('_', ' ').capitalize()}</b><br>{PSF_TEXT.get(m.psf_kind, '')}"
        )
        self.btn_psf.setEnabled(m.psf_kind != "none" and entry.kind == "image")
        self.properties_changed.emit()

    # ------------------------------------------------------------------ parameter form
    def build_param_form(self, default_params: dict[str, Any], specs: list[Any] | None = None) -> None:
        """Typed inputs from the algorithm's PARAMS (ParamSpec); falls back to the default's Python type."""
        while self.param_form.count():
            child = self.param_form.takeAt(0)
            if child.widget() is not None:
                child.widget().deleteLater()
        self._param_widgets.clear()
        self._param_types.clear()
        spec_map = {s.name: s for s in (specs or [])}

        for key, val in default_params.items():
            s = spec_map.get(key)
            ptype = s.type if s is not None else (
                "bool" if isinstance(val, bool) else "int" if isinstance(val, int) else
                "float" if isinstance(val, float) else "str"
            )
            if s is not None and ptype == "optional_float" and val is not None:
                ptype = "optional_float"
            w = self._make_param_widget(ptype, val, s)
            self._param_widgets[key] = w
            self._param_types[key] = ptype
            label = s.display_label if s is not None else key
            tip = (s.help if s is not None and s.help else key)
            if s is not None and (s.min is not None or s.max is not None):
                tip += f"\nRange: {s.min if s.min is not None else '−∞'} … {s.max if s.max is not None else '∞'}"
            row = FormRow(label, w, unit=(s.unit if s is not None and s.unit else ""), help=tip)
            self.param_form.addRow(row.label, row)

    def _make_param_widget(self, ptype: str, val: Any, s: Any) -> QWidget:
        if ptype == "bool":
            w = QCheckBox()
            w.setChecked(bool(val))
            w.stateChanged.connect(self._sync_form_to_json)
            return w
        if ptype == "choice" and s is not None and s.choices:
            w = QComboBox()
            w.addItems([str(c) for c in s.choices])
            if str(val) in s.choices:
                w.setCurrentText(str(val))
            constrain_input(w, 130, 200)
            w.currentIndexChanged.connect(self._sync_form_to_json)
            return w
        if ptype == "int":
            w = QSpinBox()
            lo = int(s.min) if s is not None and s.min is not None else -10_000
            hi = int(s.max) if s is not None and s.max is not None else 1_000_000
            w.setRange(lo, hi)
            w.setValue(int(val))
            if s is not None and s.step:
                w.setSingleStep(int(s.step))
            constrain_input(w, 110, 160)
            w.valueChanged.connect(self._sync_form_to_json)
            return w
        if ptype == "float" and not (s is not None and s.log_scale):
            w = QDoubleSpinBox()
            lo = float(s.min) if s is not None and s.min is not None else -1e6
            hi = float(s.max) if s is not None and s.max is not None else 1e6
            w.setRange(lo, hi)
            w.setDecimals(6 if abs(float(val)) < 0.01 else 4)
            w.setSingleStep(float(s.step) if s is not None and s.step else max(abs(float(val)) * 0.1, 1e-3))
            w.setValue(float(val))
            constrain_input(w, 110, 160)
            w.valueChanged.connect(self._sync_form_to_json)
            return w
        # log-scale floats, optional numbers, strings, complex: free text (validated on run)
        w = QLineEdit("" if val is None else (f"{val:.4g}" if isinstance(val, float) else str(val)))
        if ptype.startswith("optional"):
            w.setPlaceholderText("auto")
        constrain_input(w, 110, 200)
        w.textChanged.connect(self._sync_form_to_json)
        return w

    def form_params(self) -> dict[str, Any]:
        d: dict[str, Any] = {}
        for k, w in self._param_widgets.items():
            t = self._param_types.get(k, "str")
            if isinstance(w, QCheckBox):
                d[k] = w.isChecked()
            elif isinstance(w, QComboBox):
                d[k] = w.currentText()
            elif isinstance(w, (QSpinBox, QDoubleSpinBox)):
                d[k] = w.value()
            elif isinstance(w, QLineEdit):
                txt = w.text().strip()
                if txt == "" and t.startswith("optional"):
                    d[k] = None
                    continue
                try:
                    d[k] = json.loads(txt)
                except Exception:  # noqa: BLE001
                    d[k] = txt
        return d

    def _sync_form_to_json(self) -> None:
        if self._syncing_params:
            return
        self.txt_params.setPlainText(json.dumps(self.form_params(), indent=2, default=str))

    def _reset_params(self) -> None:
        entry = self._registry.get(self.current_id())
        if entry is not None:
            self.set_params_dict(dict(entry.default_params))

    def set_params_dict(self, params: dict[str, Any]) -> None:
        """Load a dict (e.g. from Optimization best-config) into both the form and the JSON."""
        self._syncing_params = True
        try:
            for k, val in params.items():
                w = self._param_widgets.get(k)
                if isinstance(w, QCheckBox):
                    w.setChecked(bool(val))
                elif isinstance(w, QComboBox):
                    w.setCurrentText(str(val))
                elif isinstance(w, QSpinBox) and isinstance(val, (int, float)):
                    w.setValue(int(val))
                elif isinstance(w, QDoubleSpinBox) and isinstance(val, (int, float)):
                    w.setValue(float(val))
                elif isinstance(w, QLineEdit):
                    w.setText("" if val is None else str(val))
            self.txt_params.setPlainText(json.dumps(params, indent=2, default=str))
        finally:
            self._syncing_params = False

    # ------------------------------------------------------------------ results
    def clear_result(self) -> None:
        """Remove the image, its title, notes and metric tiles."""
        self._last_result = None
        self._slice_result = None
        self._last_gt = []
        self.slice_bar.setVisible(False)
        self.img_view.clear_image()
        self.result_stack.setCurrentWidget(self.img_view)
        self.lbl_result_title.setText("")
        self.show_metrics({})
        self.txt_metrics.clear()
        self.set_run_notes([])

    def set_run_notes(self, notes: list[str]) -> None:
        """What was done and assumed to make the image, shown under it."""
        self.lbl_run_notes.setText(" ".join(notes))
        self.lbl_run_notes.setVisible(bool(notes))

    def show_metrics(self, metrics: dict[str, Any]) -> None:
        self.txt_metrics.setPlainText(json.dumps(metrics, indent=2, default=str))
        flat: dict[str, Any] = {}
        for k, v in (metrics or {}).items():
            if isinstance(v, dict):
                for k2, v2 in v.items():
                    flat.setdefault(k2, v2)
            else:
                flat[k] = v
        for key, title, unit, scale in METRIC_CARDS:
            v = flat.get(key)
            card = self.metric_cards[key]
            if isinstance(v, (int, float)) and np.isfinite(v):
                card.set_value(format_si(float(v) * scale, unit) if unit else f"{float(v):.4g}", key)
            else:
                card.set_value("—", f"{key}: not available for this run")

    def show_analysis(self, out: dict[str, Any]) -> None:
        """Plot an analysis dict {'x', 'curves', 'x_label', ...} and list its summary as metric text."""
        self.result_stack.setCurrentWidget(self.plot_analysis)
        p = self.plot_analysis
        p.clear_curves()
        p.setTitle(safe_text(str(out.get("title", "Analysis"))))
        p.x_unit = str(out.get("x_unit", ""))
        p.y_unit = str(out.get("y_unit", ""))
        p.setLabel("bottom", str(out.get("x_label", "")), units=p.x_unit or None)
        p.setLabel("left", str(out.get("y_label", "")), units=p.y_unit or None)
        x = np.asarray(out.get("x", []), dtype=np.float64)
        for name, y in (out.get("curves") or {}).items():
            y = np.asarray(y)
            if np.iscomplexobj(y):
                y = np.abs(y)
            xx = x if x.size == y.size else np.arange(y.size, dtype=np.float64)
            p.plot_curve(xx, y.astype(np.float64), safe_text(str(name)))
        p.autoRange()
        summary = out.get("summary") or {}
        self.lbl_result_title.setText(", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in list(summary.items())[:4]))
        self.txt_metrics.setPlainText(json.dumps(summary, indent=2, default=str))

    def set_next_step_provider(self, options: Callable[[], list[Any]], run: Callable[[str], None]) -> None:
        """Fill the "Next step" menu beside the result title each time it opens."""
        def _fill() -> None:
            menu = self.btn_next_step.menu()
            menu.clear()
            enabled = [o for o in options() if o.enabled]
            for o in enabled:
                action = menu.addAction(safe_text(f"[{o.kind}] {o.name}"))
                action.triggered.connect(lambda _checked=False, aid=o.id: run(aid))
            if not enabled:
                menu.addAction("Load a dataset first").setEnabled(False)

        self.btn_next_step.menu().aboutToShow.connect(_fill)

    def redraw_image(
        self,
        result: ReconstructionResult | None,
        ground_truth_xy: list[tuple[float, float]] | None = None,
    ) -> None:
        self._last_result = result
        if ground_truth_xy is not None:
            self._last_gt = list(ground_truth_xy)
        if result is None:
            return
        self.result_stack.setCurrentWidget(self.img_view)
        self.lbl_result_title.setText(safe_text(f"{result.algorithm_name}"))

        floor = self.sp_db_floor.value()
        cmap = self.cb_cmap.currentText()
        pk_xy: tuple[float, float] | None = None
        loc = (result.target_localization or {}).get("primary_location")
        if loc:
            pk_xy = (float(loc["x"]), float(loc["y"]))

        img_data = result.normalized_image
        if img_data is None:
            return

        is_3d = img_data.ndim == 3 and img_data.shape[2] > 1 and result.grid_z is not None
        self.slice_bar.setVisible(is_3d)
        new_volume = is_3d and result is not getattr(self, "_slice_result", None)
        self._slice_result = result
        if is_3d:
            ny, nx, nz = img_data.shape
            axis_idx = self.cb_slice_axis.currentIndex()  # 0=Z(XY), 1=Y(XZ), 2=X(YZ)
            max_i = (nz - 1) if axis_idx == 0 else ((ny - 1) if axis_idx == 1 else (nx - 1))
            if new_volume or self.sl_slice.maximum() != max_i:
                iy, ix, iz = peak_indices(img_data)
                self.sl_slice.blockSignals(True)
                self.sl_slice.setMaximum(max_i)
                self.sl_slice.setValue((iz, iy, ix)[axis_idx])
                self.sl_slice.blockSignals(False)
            idx = int(np.clip(self.sl_slice.value(), 0, max_i))
            if axis_idx == 0:
                slice_2d = img_data[:, :, idx]
                gx, gy = result.grid_x, result.grid_y
                pos_mm = float(result.grid_z[idx]) * 1e3
                self.lbl_slice_pos.setText(f"z={pos_mm:+.1f} mm [{idx+1}/{nz}]")
                gt_show = self._last_gt
            elif axis_idx == 1:
                slice_2d = img_data[idx, :, :].T
                gx, gy = result.grid_x, result.grid_z
                pos_mm = float(result.grid_y[idx]) * 1e3
                self.lbl_slice_pos.setText(f"y={pos_mm:+.1f} mm [{idx+1}/{ny}]")
                gt_show, pk_xy = [], None
            else:
                slice_2d = img_data[:, idx, :].T
                gx, gy = result.grid_y, result.grid_z
                pos_mm = float(result.grid_x[idx]) * 1e3
                self.lbl_slice_pos.setText(f"x={pos_mm:+.1f} mm [{idx+1}/{nx}]")
                gt_show, pk_xy = [], None
        else:
            slice_2d = img_data[:, :, 0] if img_data.ndim == 3 else img_data
            gx, gy = result.grid_x, result.grid_y
            gt_show = self._last_gt

        if "dB" in self.cb_scale.currentText():
            eps = 10.0 ** (floor / 10.0)
            arr = np.clip(10.0 * np.log10(np.maximum(slice_2d, eps)), floor, 0.0)
            self.img_view.set_image(
                arr, gx, gy, levels=(floor, 0.0), cmap_name=cmap,
                ground_truth_xy=gt_show, detected_peak_xy=pk_xy,
            )
        else:
            self.img_view.set_image(
                slice_2d, gx, gy, levels=(0.0, 1.0), cmap_name=cmap,
                ground_truth_xy=gt_show, detected_peak_xy=pk_xy,
            )

    def _on_slice_axis_changed(self) -> None:
        if self._last_result is None or self._last_result.normalized_image is None:
            return
        if self._last_result.normalized_image.ndim == 3:
            ny, nx, nz = self._last_result.normalized_image.shape
            axis_idx = self.cb_slice_axis.currentIndex()
            max_i = (nz - 1) if axis_idx == 0 else ((ny - 1) if axis_idx == 1 else (nx - 1))
            self.sl_slice.blockSignals(True)
            self.sl_slice.setMaximum(max_i)
            iy, ix, iz = peak_indices(self._last_result.normalized_image)
            self.sl_slice.setValue((iz, iy, ix)[axis_idx])
            self.sl_slice.blockSignals(False)
        self.redraw_image(self._last_result, self._last_gt)

    def _on_open_montage(self) -> None:
        res = self._last_result
        if res is None or res.normalized_image is None or res.normalized_image.ndim != 3:
            return
        from mwi_lab.gui.result_window import MultiSliceMontageDialog
        dlg = MultiSliceMontageDialog(
            res,
            axis_idx=self.cb_slice_axis.currentIndex(),
            use_db=("dB" in self.cb_scale.currentText()),
            db_floor=self.sp_db_floor.value(),
            cmap_name=self.cb_cmap.currentText(),
            parent=self,
        )
        dlg.exec()

    def _on_open_3d_view(self) -> None:
        res = self._last_result
        if res is None:
            return
        from mwi_lab.gui.volume_viewer import open_result_3d
        open_result_3d(res, self.sp_db_floor.value(), self.cb_cmap.currentText())
