"""Algorithms panel: choose an algorithm, adjust its settings if needed, run it, see the result.

Layout
------
Top .................... run bar: the selected algorithm, whether it can run (or why not), Run / Cancel
Left column
    1 Choose ........... task list + search + algorithm list; rarely needed filters under "More filters"
    2 Settings ......... the main parameters; "All settings" adds the rest and the raw JSON
Right column ........... result image or curves, display options on request, metrics that have a value
Properties dock ........ background reading: principle, requirements, PSF

Everything here is driven by the algorithm file's SPEC / PARAMS / KIND, so adding an algorithm file
adds it to this panel with no GUI change.
"""

from __future__ import annotations

import json
from html import escape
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
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStyledItemDelegate,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QTextBrowser,
    QTreeWidget,
    QTreeWidgetItem,
    QMenu,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from mwi_lab import HAS_TORCH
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
from mwi_lab.core.compatibility import AlgorithmManifest, check_algorithm_compatibility, is_planar_grid
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.gui.theme import color as theme_color, readable, set_icon
from mwi_lab.gui.param_form import make_param_widget, param_type, read_param_widget
from mwi_lab.gui.plotting import ImageMarkerWidget, MarkerPlotWidget, format_si
from mwi_lab.gui.bandwidth_bar import BandwidthBar
from mwi_lab.pipelines.chain import grouped_options
from mwi_lab.metrics.evaluation import PEAK_NOTE
from mwi_lab.gui.widgets import (
    FindingsList,
    WrappedLabel,
    constrain_input,
    make_card,
    make_danger_button,
    FormRow,
    make_primary_button,
    make_scroll_column,
    make_secondary_button,
    safe_text,
)

#: Entry of the task list -> roles it shows. None = the short recommended list, () = everything.
TASKS: list[tuple[str, tuple[str, ...] | None]] = [
    ("Recommended", None),
    ("Find targets (image)", ("reconstruction",)),
    ("Estimate material contrast", ("regularized_inverse", "nonlinear_inverse")),
    ("Clean the signals first", ("preprocessing",)),
    ("Correct the hardware (calibrate)", ("calibration",)),
    ("Improve or judge the last image", ("postprocessing", "detection")),
    ("Check or describe the data", ("data_quality", "feature_extraction", "experiment_design", "learned")),
    ("All algorithms", ()),
]

#: Settings shown first. An algorithm with none of these shows its first two.
MAIN_PARAMS = {
    "reg_lambda", "lambda_l1", "lambda_rule", "n_iter", "max_iter", "max_iters", "n_freqs", "mode", "method", "weighting",
    "diagonal_loading", "n_scatterers", "max_components", "sparsity_k", "n_modes", "n_components", "medium", "chi_in",
    "t_start_ns", "t_stop_ns", "t_cut_ns", "reference", "variant", "p_fa", "psf_fwhm_mm", "wavelet", "channel",
    "n_clutter_components", "electrical_length_mm", "er_est", "snr_warn_db", "distribution", "noise_to_signal",
}

#: Everyday words for settings whose names come from the equations.
PLAIN_LABELS = {
    "reg_lambda": "Smoothing (λ)", "lambda_l1": "Sparsity (λ)", "lambda_rule": "Choose λ", "n_iter": "Iterations",
    "max_iter": "Iterations", "max_iters": "Iterations", "n_freqs": "Frequencies used", "n_freqs_hop": "Frequency stages",
    "freq_index": "Frequency sample", "diagonal_loading": "Stability (loading)", "n_scatterers": "Number of targets",
    "max_components": "Points to extract", "sparsity_k": "Number of points", "n_modes": "Modes kept",
    "p_fa": "False-alarm rate", "psf_fwhm_mm": "Blur width", "chi_in": "Target contrast", "er_est": "Line εr",
    "snr_warn_db": "Minimum SNR", "noise_to_signal": "Noise / signal", "t_start_ns": "Start time", "t_stop_ns": "Stop time", "t_cut_ns": "Cut before",
}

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
    return f'<span style="color:{readable(color)}; font-weight:600;">●</span>&nbsp;{text}'


#: The "Recommended" list: id -> (short name, when to use it, what it does in plain words).
RECOMMENDED = {
    "das": ("DAS", "start here", "Adds up the echoes that belong to each point. Fast and hard to fool, but the spots are wide."),
    "dmas": ("DMAS", "cleaner background", "Like DAS, but an echo only counts when several antennas agree on it."),
    "cf_das": ("CF-DAS", "sharper spot", "DAS that dims every point where the antennas disagree. Needs the right background εr."),
    "clean": ("CLEAN", "weak near strong", "Removes the strongest target step by step, so a weaker one beside it shows up."),
    "fista": ("FISTA", "few small targets", "Looks for the smallest number of points that explain the data. Underestimates their strength."),
    "born_tikhonov": ("Born-Tikhonov", "contrast", "Estimates how much each point differs from the background. Best for weak targets."),
}


def requirement_list(m: AlgorithmManifest, ds: MWIDataset | None, context: dict[str, Any]) -> list[tuple[str, str]]:
    """What the algorithm needs, each marked as there ("good"), missing ("warn") or worth knowing ("note").

    Uses the same conditions as ``check_algorithm_compatibility``; without a scan everything is a "note".
    """
    out: list[tuple[str, str]] = []

    def need(there: bool, yes: str, no: str) -> None:
        out.append(("note", yes) if ds is None else ("good", yes) if there else ("warn", no))

    has_f = ds is not None and ds.S is not None and ds.frequencies is not None
    if m.requires_domain == "time":
        if has_f and ds is not None and ds.time_signals is None:
            out.append(("good", "Echoes over time. Run makes them from the S-parameters."))
        else:
            need(ds is not None and ds.time_signals is not None, "Echoes over time.", "Echoes over time are missing.")
    elif m.requires_domain in ("frequency", "multistatic"):
        need(has_f, "S-parameters over frequency.", "S-parameters over frequency are missing.")
    elif m.requires_domain == "image":
        out.append(("note", "An image that another algorithm made. Run that one first."))
    if m.requires_complex_phase:
        # Run converts S-parameters itself, and then the phase is there.
        phase = ds is not None and (ds.has_phase or (m.requires_domain == "time" and ds.time_signals is None and has_f))
        need(phase, "The phase of the signals, not only their size.", "The phase is missing: only the size of the signals is there.")
    if m.requires_geometry:
        need(ds is not None and ds.antenna_positions is not None, "Antenna positions.",
             "Antenna positions are missing. Set them on the Geometry page.")
    if m.requires_multistatic:
        need(ds is not None and ds.is_multistatic, "Signals between different antennas.",
             "Signals between different antennas are missing: here every antenna only hears itself.")
    if m.min_ports > 1:
        n = (1, 1) if ds is None or ds.S is None else ds.S.shape[:2]
        need(ds is None or ds.S is None or (n[0] == n[1] and n[0] >= m.min_ports),
             f"At least {m.min_ports} antennas that all send and receive.",
             f"At least {m.min_ports} antennas must all send and receive; here {n[0]} send and {n[1]} receive.")
    if m.min_channels > 1:
        n_ch = 0 if ds is None else ds.n_channels
        need(n_ch >= m.min_channels, f"At least {m.min_channels} antenna pairs.",
             f"At least {m.min_channels} antenna pairs are needed; here there are {n_ch}.")
    if m.min_frequencies > 1:
        n_f = 0 if ds is None else ds.n_freq
        need(n_f == 0 or n_f >= m.min_frequencies, f"At least {m.min_frequencies} frequencies.",
             f"At least {m.min_frequencies} frequencies are needed; here there are {n_f}.")
    if m.requires_uniform_planar_grid:
        need(ds is not None and ds.antenna_positions is not None and is_planar_grid(ds.antenna_positions),
             "Antennas on a flat, regular grid, as from a scanning table.",
             "The antennas must stand on a flat, regular grid, as from a scanning table. Here they do not.")
    if m.requires_uniform_frequency_grid:
        out.append(("note", "Evenly spaced frequencies."))
    if m.requires_forward_model:
        need(bool(context.get("has_forward_model")),
             "A model of how waves travel. It assumes the same material everywhere; set its εr in Preprocessing.",
             "A model of how waves travel is missing. It needs antenna positions and the background εr.")
    if m.requires_calibration_standards:
        out.append(("note", "Measurements of calibration standards. Run asks for the files."))
    if m.requires_training_data:
        need(bool(context.get("has_training_data") or context.get("has_pretrained_model")),
             "A trained network.", "A trained network is missing.")
    if m.requires_torch:
        need(HAS_TORCH, "The PyTorch package.", "The PyTorch package is not installed.")
    if m.requires_nonnegative_data:
        out.append(("note", "Works with the size of the echoes, so their sign is dropped."))
    return out or [("good", "Nothing special.")]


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


METRIC_HINTS: dict[str, str] = {
    "missed": "True targets without a bright spot within 10 mm.",
    "false_spots": "Bright spots (above 40 % of the brightest) that belong to no true target.",
    "peak_over_background_dB": "Brightest point against the middle value of the picture outside its spot. " + PEAK_NOTE,
}
#: (metrics key, card title, unit, scale)
METRIC_CARDS: list[tuple[str, str, str, float]] = [
    ("localization_error_m", "Position error", "m", 1.0),
    ("missed", "Targets missed", "", 1.0),
    ("false_spots", "False spots", "", 1.0),
    ("peak_over_background_dB", "Peak over background", "dB", 1.0),
    ("CNR_dB", "Contrast", "dB", 1.0),
    ("SMR_dB", "Target/background", "dB", 1.0),
    ("fwhm_x_m", "Spot width x", "m", 1.0),
    ("fwhm_y_m", "Spot width y", "m", 1.0),
    ("runtime_s", "Time taken", "s", 1.0),
    ("peak_memory_mb", "Memory", "MB", 1.0),
]


class AlgorithmsPanel(QWidget):
    """Task-oriented algorithm browser, typed parameter form, inspector and result view."""

    psf_requested = Signal(str)
    fix_requested = Signal(str)  # page id or window handler that removes what blocks the run
    details_requested = Signal()  # show the explanation in the properties dock
    image_drawn = Signal()  # `drawn_image` holds what is on screen, so the Workbench can show the same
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
        self._extra_rows: list[int] = []
        self._last_result: ReconstructionResult | None = None
        self.drawn_image: tuple[Any, Any] = (None, None)  # arguments of the last ImageMarkerWidget.set_image call
        self._last_gt: list[tuple[float, float]] = []
        self._compat: dict[str, tuple[str, str]] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 4, 8, 4)  # no page heading: the tab names the page, the picture needs the height
        root.setSpacing(4)

        # ---- run bar: always on the page, whichever docks are open ----
        run_bar = QFrame()
        run_bar.setObjectName("run_bar")
        run_bar.setFrameShape(QFrame.Shape.StyledPanel)
        rb = QVBoxLayout(run_bar)  # it stands at the top of the left column, above the list
        rb.setContentsMargins(8, 6, 8, 6)
        rb.setSpacing(4)
        self.btn_run_main = make_primary_button("  Run", "Run the selected algorithm (F5).", on_run_algorithm)
        set_icon(self.btn_run_main, "play", "accent_text")
        self.btn_run_main.setEnabled(False)  # set_run_state decides
        self.btn_run_main.setMinimumSize(130, 36)
        self.btn_cancel_main = make_danger_button("Cancel", "Stop the running algorithm.", on_cancel_algorithm)
        self.btn_cancel_main.setMinimumHeight(36)
        self.btn_cancel_main.setVisible(False)
        self.btn_run, self.btn_cancel = self.btn_run_main, self.btn_cancel_main  # names used by other pages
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
        buttons = QHBoxLayout()
        buttons.addWidget(self.btn_run_main, 1)
        buttons.addWidget(self.btn_cancel_main, 1)
        rb.addLayout(buttons)
        rb.addLayout(texts)
        rb.addWidget(self.btn_run_fix)
        self.bandwidth = BandwidthBar()

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # ===== left column =====
        left_inner = QWidget()
        left = QVBoxLayout(left_inner)
        left.setContentsMargins(0, 0, 8, 0)
        left.setSpacing(8)

        c_br, l_br = make_card("1 · Choose an algorithm")
        l_br.setSpacing(6)
        self.cb_task = QComboBox()
        for label, roles in TASKS:
            self.cb_task.addItem(label, userData=roles)
        self.cb_task.setToolTip("What do you want to do? The list below follows this choice.")
        self.cb_task.setAccessibleName("Task")
        self.cb_task.currentIndexChanged.connect(self._filter_list)
        row_task = QHBoxLayout()
        row_task.addWidget(self.cb_task, 1)
        self.btn_filters = QToolButton()
        self.btn_filters.setText("Filters")
        self.btn_filters.setCheckable(True)
        self.btn_filters.setToolTip("Filter by input data, show the ones that cannot run, or pick by number.")
        row_task.addWidget(self.btn_filters)
        l_br.addLayout(row_task)
        self.ed_search = QLineEdit()
        self.ed_search.setPlaceholderText("Search all algorithms (Ctrl+F)")
        self.ed_search.setClearButtonEnabled(True)
        self.ed_search.textChanged.connect(self._filter_list)
        self.ed_search.returnPressed.connect(self._select_first)
        l_br.addWidget(self.ed_search)

        self.tree_algos = QTreeWidget()
        self.tree_algos.setColumnCount(3)
        self.tree_algos.setItemDelegateForColumn(1, _LaneDelegate(self.tree_algos))
        self.tree_algos.setHeaderLabels(["Algorithm", "Input", "Algorithm #"])
        self.tree_algos.setHeaderHidden(True)
        self.tree_algos.setRootIsDecorated(False)
        self.tree_algos.setUniformRowHeights(True)
        self.tree_algos.setMinimumHeight(160)
        self.tree_algos.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.tree_algos.setIndentation(12)
        self.tree_algos.header().setStretchLastSection(False)
        self.tree_algos.header().setMinimumSectionSize(44)
        self.tree_algos.header().setSectionResizeMode(0, self.tree_algos.header().ResizeMode.Stretch)
        self.tree_algos.header().setSectionResizeMode(1, self.tree_algos.header().ResizeMode.ResizeToContents)
        self.tree_algos.header().setSectionResizeMode(2, self.tree_algos.header().ResizeMode.ResizeToContents)
        self.tree_algos.currentItemChanged.connect(self._on_tree_selected)
        self.tree_algos.itemDoubleClicked.connect(self._on_tree_double_clicked)
        l_br.addWidget(self.tree_algos, 1)

        self.lbl_about = QLabel("")
        self.lbl_about.setWordWrap(True)
        self.lbl_about.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_about.setToolTip("Learn more: the principle, the requirements and the PSF, in the panel on the right.")
        self.lbl_about.linkActivated.connect(lambda _link: self.details_requested.emit())
        l_br.addWidget(self.lbl_about)

        # Rarely needed, so folded away.
        self.filter_box = QWidget()
        f_flt = QFormLayout(self.filter_box)
        f_flt.setContentsMargins(0, 0, 0, 0)
        f_flt.setSpacing(6)
        self.chk_runnable = QCheckBox("Hide those that cannot run")
        self.chk_runnable.setChecked(True)
        self.chk_runnable.setToolTip("Hide algorithms that do not fit the loaded data.")
        self.chk_runnable.toggled.connect(self._filter_list)
        f_flt.addRow(self.chk_runnable)
        self.chk_show_unavailable = QCheckBox("Show unavailable")
        self.chk_show_unavailable.setChecked(False)
        self.chk_show_unavailable.setToolTip("Show placeholder algorithms that are not yet implemented.")
        self.chk_show_unavailable.toggled.connect(self._filter_list)
        f_flt.addRow(self.chk_show_unavailable)
        self.cb_category = QComboBox()  # input-lane filter
        self.cb_category.addItem("All inputs", userData="")
        for lane, (lbl, col, desc) in LANES.items():
            self.cb_category.addItem(_dot_icon(col), lbl, userData=lane)
            self.cb_category.setItemData(self.cb_category.count() - 1, desc, Qt.ItemDataRole.ToolTipRole)
        self.cb_category.setToolTip("Filter by the data the algorithm reads.")
        constrain_input(self.cb_category, 150, 240)
        self.cb_category.currentIndexChanged.connect(self._filter_list)
        f_flt.addRow("Reads:", self.cb_category)
        self.cb_algo = QComboBox()
        constrain_input(self.cb_algo, 150, 400)
        self.cb_algo.setToolTip("Every registered algorithm by number and id.")
        self.cb_algo.currentIndexChanged.connect(self._on_combo_selected)
        f_flt.addRow("By number:", self.cb_algo)
        self.lbl_runnable_count = QLabel("Runnable: —")
        self.lbl_runnable_count.setProperty("role", "muted")
        self.lbl_legend = QToolButton()
        self.lbl_legend.setText("?")
        self.lbl_legend.setAccessibleName("Input-lane and status color legend")
        self.lbl_legend.setToolTip(
            "<br>".join(_badge(v[0], v[1]) for k, v in LANES.items() if k != "any")
            + "<br><br><b>Status:</b> "
            + " &nbsp; ".join(f'<span style="color:{c}">●</span>&nbsp;{t}' for t, c in
                       [("runs", STATUS_COLORS["ok"]), ("warnings", STATUS_COLORS["warn"]),
                        ("blocked", STATUS_COLORS["blocked"]), ("needs data/model", STATUS_COLORS["unavailable"])])
        )
        row_count = QHBoxLayout()
        row_count.addWidget(self.lbl_runnable_count, 1)
        row_count.addWidget(self.lbl_legend)
        f_flt.addRow(row_count)
        self.btn_auto_ifft = QPushButton("Convert to time signals now")
        self.btn_auto_ifft.setToolTip("Not required: Run converts S(f) to s(t) by itself when an algorithm needs it.")
        if on_auto_prepare_time is not None:
            self.btn_auto_ifft.clicked.connect(on_auto_prepare_time)
        self.btn_auto_ifft.setVisible(on_auto_prepare_time is not None)
        self.dataset_buttons.append(self.btn_auto_ifft)
        f_flt.addRow(self.btn_auto_ifft)
        self.btn_filters.toggled.connect(self._show_filters)
        l_br.insertWidget(1, self.filter_box)  # right under the button that opens it
        self._show_filters(False)
        left.addWidget(c_br, 3)

        c_set, l_set = make_card("2 · Settings (optional)")
        self.lbl_no_params = QLabel("Nothing to set. Just press Run.")
        self.lbl_no_params.setProperty("role", "muted")
        l_set.addWidget(self.lbl_no_params)
        self.param_form_host = QWidget()
        self.param_form = QFormLayout(self.param_form_host)
        self.param_form.setContentsMargins(0, 4, 0, 4)
        self.param_form.setSpacing(6)
        self.param_form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        l_set.addWidget(self.param_form_host)
        row_set = QHBoxLayout()
        self.chk_all_params = QCheckBox("All settings")
        self.chk_all_params.setToolTip("Also show the settings that rarely need a change.")
        self.chk_all_params.toggled.connect(self._show_params)
        self.btn_reset = QPushButton("Reset")
        self.btn_reset.setToolTip("Restore the default settings of this algorithm.")
        self.btn_reset.clicked.connect(self._reset_params)
        row_set.addWidget(self.chk_all_params)
        row_set.addStretch(1)
        row_set.addWidget(self.btn_reset)
        l_set.addLayout(row_set)
        self.chk_advanced = QCheckBox("Edit as JSON")
        self.chk_advanced.setToolTip("The exact dictionary passed to the algorithm. Edits here override the form.")
        l_set.addWidget(self.chk_advanced)
        self.txt_params = QPlainTextEdit("{}")
        self.txt_params.setMaximumHeight(110)
        self.txt_params.setToolTip("Editable JSON dictionary passed to the selected algorithm.")
        self.txt_params.setVisible(False)
        self.txt_params.textChanged.connect(self._refresh_reset)
        self.chk_advanced.toggled.connect(self.txt_params.setVisible)
        l_set.addWidget(self.txt_params)
        left.addWidget(c_set, 0)

        # Background reading for the properties dock; nothing there is needed to run.
        c_ins, l_ins = make_card("About this algorithm")
        self.lbl_badges = QLabel("")
        self.lbl_badges.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_badges.setWordWrap(True)
        l_ins.addWidget(self.lbl_badges)
        self.lbl_compat = QLabel("Load a dataset first.")
        self.lbl_compat.setProperty("role", "status_pill")
        self.lbl_compat.setWordWrap(True)
        l_ins.addWidget(self.lbl_compat)
        self.inspector = QTabWidget()
        self.txt_edu = QTextBrowser()
        self.txt_edu.setObjectName("ReadingText")
        self.inspector.addTab(self.txt_edu, "How it works")
        self.req_list = FindingsList()
        self.inspector.addTab(self.req_list, "Needs")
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
        l_ins.addWidget(self.lbl_kind)
        self._props_card = c_ins

        # ===== right column =====
        right_w = QWidget()
        right = QVBoxLayout(right_w)
        right.setContentsMargins(8, 0, 0, 0)
        right.setSpacing(8)

        c_img, l_img = make_card("")
        head = QHBoxLayout()
        self.lbl_result_title = QLabel("")
        self.lbl_result_title.setMinimumWidth(1)  # a long name is cut, it does not widen the page
        head.addWidget(self.lbl_result_title, 1)
        self.btn_next_step = QToolButton()
        self.btn_next_step.setText("Next step ")
        self.btn_next_step.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.btn_next_step.setLayoutDirection(Qt.LayoutDirection.RightToLeft)  # the arrow comes after the text
        set_icon(self.btn_next_step, "chevron-down")
        self.btn_next_step.setToolTip("Continue from this image: algorithms that can use it.")
        self.btn_next_step.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.btn_next_step.setMenu(QMenu(self.btn_next_step))
        head.addWidget(self.btn_next_step)
        self.btn_popout_result = QPushButton("Pop out")
        self.btn_popout_result.setToolTip("Open this image in its own window, to compare several results side by side.")
        head.addWidget(self.btn_popout_result)
        self.btn_report = QPushButton("Report")
        self.btn_report.setToolTip("Write this picture, its grade, the reasons, the setup and the steps as HTML and PDF.")
        head.addWidget(self.btn_report)
        self.btn_display = QToolButton()
        self.btn_display.setText("Display")
        self.btn_display.setToolTip("Colours, scale and window options of the image.")
        self.btn_display.setCheckable(True)
        head.addWidget(self.btn_display)
        l_img.addLayout(head)
        self.lbl_stale = QLabel("Out of date: the data changed after this image was made. Press Run to update it.")
        self.lbl_stale.setProperty("role", "status_pill")
        self.lbl_stale.setProperty("severity", "Warning")
        self.lbl_stale.setWordWrap(True)
        self.lbl_stale.setVisible(False)
        l_img.addWidget(self.lbl_stale)

        self.display_bar = QWidget()
        disp = QGridLayout(self.display_bar)  # two rows: one row does not fit beside the list on a laptop screen
        disp.setContentsMargins(0, 0, 0, 0)
        disp.setSpacing(6)
        self.cb_scale = QComboBox()
        self.cb_scale.addItems(["dB", "Normalized Linear [0..1]"])
        self.cb_scale.setToolTip("Log-compressed dB or linear normalized intensity.")
        constrain_input(self.cb_scale, 90, 190)
        self.cb_scale.currentIndexChanged.connect(on_scale_changed)
        self.sp_db_floor = QDoubleSpinBox()
        self.sp_db_floor.setRange(-80.0, -5.0)
        self.sp_db_floor.setSingleStep(5.0)
        self.sp_db_floor.setSuffix(" dB")
        self.sp_db_floor.setValue(-35.0)
        self.sp_db_floor.setToolTip("Weaker signals than this are drawn as background.")
        constrain_input(self.sp_db_floor, 80, 120)
        self.sp_db_floor.valueChanged.connect(lambda *_: self.redraw_image(self._last_result, self._last_gt))
        self.cb_cmap = QComboBox()
        self.cb_cmap.addItems(["inferno", "viridis", "plasma", "cividis", "gray"])
        constrain_input(self.cb_cmap, 90, 130)
        self.cb_cmap.currentIndexChanged.connect(lambda *_: self.redraw_image(self._last_result, self._last_gt))
        self.chk_multi_window = QCheckBox("New window per run")
        self.chk_multi_window.setToolTip("Automatically open each completed algorithm run in its own independent result window.")
        self.btn_refresh_result = make_secondary_button(
            " Refresh", "Draw the image again with these settings. The algorithm does not run again.",
            lambda: self.redraw_image(self._last_result, self._last_gt))
        set_icon(self.btn_refresh_result, "refresh-cw")
        disp.addWidget(QLabel("Scale:"), 0, 0)
        disp.addWidget(self.cb_scale, 0, 1)
        disp.addWidget(QLabel("Weakest shown:"), 0, 2)
        disp.addWidget(self.sp_db_floor, 0, 3)
        disp.addWidget(QLabel("Colours:"), 1, 0)
        disp.addWidget(self.cb_cmap, 1, 1)
        disp.addWidget(self.chk_multi_window, 1, 2)
        disp.addWidget(self.btn_refresh_result, 1, 3)
        self.chk_profiles = QCheckBox("Line profiles")
        self.chk_profiles.setToolTip("Show the X and Y cuts through the marker beside the image.")
        disp.addWidget(self.chk_profiles, 2, 0, 1, 2)
        disp.setColumnStretch(4, 1)
        self.display_bar.setVisible(False)
        self.btn_display.toggled.connect(self.display_bar.setVisible)
        l_img.addWidget(self.display_bar)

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
        self.btn_montage = make_secondary_button(" All slices", "Several slices side by side, to save as a picture.", self._on_open_montage)
        set_icon(self.btn_montage, "grid")
        sb_lay.addWidget(self.btn_montage)
        self.btn_open_3d = make_secondary_button(" 3D view", "The volume in the browser, to turn and cut.", self._on_open_3d_view)
        set_icon(self.btn_open_3d, "layers")
        sb_lay.addWidget(self.btn_open_3d)
        self.slice_bar.setVisible(False)
        l_img.addWidget(self.slice_bar)

        self.result_stack = QStackedWidget()
        self.img_view = ImageMarkerWidget()
        self.img_view.show_profiles(False)  # a large image first
        self.chk_profiles.toggled.connect(self.img_view.show_profiles)
        self.plot_analysis = MarkerPlotWidget(title="Analysis")
        self.result_stack.addWidget(self.img_view)
        self.result_stack.addWidget(self.plot_analysis)
        self.empty_result = QLabel("No image yet.\n\nChoose an algorithm on the left and press Run.")
        self.empty_result.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_result.setWordWrap(True)
        self.empty_result.setProperty("role", "muted")
        self.result_stack.addWidget(self.empty_result)
        self.result_stack.setCurrentWidget(self.empty_result)
        self.result_stack.setMinimumHeight(260)
        l_img.setContentsMargins(6, 4, 6, 4)  # every pixel of height goes to the picture
        l_img.setSpacing(3)
        self.picture_row = QHBoxLayout()  # the strip of last pictures stands beside the picture: width is spare
        self.picture_row.addWidget(self.result_stack, 1)
        l_img.addLayout(self.picture_row, 1)
        self.lbl_run_notes = WrappedLabel()
        self.lbl_run_notes.setProperty("role", "muted")
        self.lbl_run_notes.setWordWrap(False)  # one line; "more" shows the rest
        self.lbl_run_notes.setMinimumWidth(1)
        self.lbl_run_notes.setVisible(False)
        self.btn_notes_more = QToolButton()
        self.btn_notes_more.setText("more")
        self.btn_notes_more.setCheckable(True)
        self.btn_notes_more.setToolTip("Show the whole note.")
        self.btn_notes_more.toggled.connect(self.lbl_run_notes.setWordWrap)
        self.btn_notes_more.setVisible(False)
        note_row = QHBoxLayout()
        note_row.addWidget(self.lbl_run_notes, 1)
        note_row.addWidget(self.btn_notes_more, 0, Qt.AlignmentFlag.AlignTop)
        l_img.addLayout(note_row)

        self.result_tabs = QTabWidget()
        self.result_tabs.addTab(c_img, "Picture")

        c_met, l_met = make_card("Numbers")
        self._metrics_box = c_met
        self._metric_grid = grid = QGridLayout()
        grid.setSpacing(6)
        self.metric_cards: dict[str, MetricCard] = {}
        for i, (key, title, _u, _s) in enumerate(METRIC_CARDS):
            card = MetricCard(title)
            self.metric_cards[key] = card
            grid.addWidget(card, i // 4, i % 4)
        l_met.addLayout(grid)
        self.chk_raw_metrics = QCheckBox("Show everything (JSON)")
        l_met.addWidget(self.chk_raw_metrics)
        self.txt_metrics = QPlainTextEdit()
        self.txt_metrics.setReadOnly(True)
        self.txt_metrics.setMaximumHeight(130)
        self.txt_metrics.setVisible(False)
        self.chk_raw_metrics.toggled.connect(self.txt_metrics.setVisible)
        l_met.addWidget(self.txt_metrics)
        self.result_tabs.addTab(make_scroll_column(c_met, 320), "Numbers")
        right.addWidget(self.result_tabs, 1)

        # Each column scrolls on its own when the page is small, and neither can be dragged out of view.
        left_side = QWidget()
        side = QVBoxLayout(left_side)
        side.setContentsMargins(0, 0, 0, 0)
        side.addWidget(run_bar)
        side.addWidget(self.bandwidth)
        side.addWidget(make_scroll_column(left_inner, 300, fit=True), 1)
        splitter.addWidget(left_side)
        splitter.addWidget(make_scroll_column(right_w, 320))
        splitter.setChildrenCollapsible(False)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([330, 720])
        root.addWidget(splitter, 1)
        self.show_metrics({})

    def _show_filters(self, on: bool) -> None:
        self.filter_box.setVisible(on)
        for column in (1, 2):
            self.tree_algos.setColumnHidden(column, not on)
        self.tree_algos.setHeaderHidden(not on)

    # ------------------------------------------------------------------ ProvidesProperties
    def properties_widget(self) -> QWidget | None:
        """What the selected algorithm does and needs, for the properties dock."""
        return self._props_card

    # ------------------------------------------------------------------ run bar
    def set_run_state(self, name: str, text: str, can_run: bool, severity: str, fix: str = "", fix_text: str = "") -> None:
        """Show what the Run button will do, or in plain words why it cannot run and how to fix that."""
        self.lbl_run_name.setText(name)
        self.lbl_run_name.setToolTip(name)
        self.lbl_run_state.setText(text)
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
            self.cb_algo.addItem(_dot_icon(lane_color(m.input_lane)), f"{qnum}{m.name}  ({aid})", userData=aid)
        self.cb_algo.setCurrentIndex(max(0, self.cb_algo.findData("das")))
        self.cb_algo.blockSignals(False)
        self._filter_list()
        self.show_algorithm(self.current_id())

    def _filter_list(self) -> None:
        q = self.ed_search.text().strip().lower()
        lane = self.cb_category.currentData() or ""
        cur = self.current_id()
        hide_blocked = self.chk_runnable.isChecked() and not q
        show_unavailable = self.chk_show_unavailable.isChecked() or bool(q)
        # A search looks everywhere; otherwise the task decides. `None` is the short recommended list.
        roles = () if q else self.cb_task.currentData()

        self.tree_algos.blockSignals(True)
        self.tree_algos.clear()
        groups: dict[str, QTreeWidgetItem] = {}
        recommended: dict[str, QTreeWidgetItem] = {}
        role_order = sorted(ROLES, key=lambda r: (ROLES[r][1], list(ROLES).index(r)))
        sel_item: QTreeWidgetItem | None = None
        hidden = 0
        for aid, entry in self._registry.items():
            m = entry.manifest
            if roles and m.role not in roles:
                continue
            if roles is None and aid not in RECOMMENDED:
                continue
            if lane and m.input_lane != lane:
                continue
            hay = f"{aid} {m.name} #{m.original_number} {m.category} {m.regularizer} {lane_label(m.input_lane)}".lower()
            if q and q not in hay:
                continue
            status, tip = self._compat.get(aid, ("unknown", "Load a dataset to evaluate compatibility."))
            if entry.kind == "unavailable":
                if not show_unavailable:
                    hidden += 1
                    continue
                status, tip = "unavailable", entry.manifest.implementation_status
            if hide_blocked and roles is not None and status in ("blocked", "unavailable"):
                hidden += 1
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
            it.setIcon(0, _dot_icon(readable(STATUS_COLORS[status])))
            it.setToolTip(0, f"{m.name} ({aid})\n{tip}")
            it.setForeground(1, QBrush(QColor(readable(lane_color(m.input_lane), 4.5))))
            it.setToolTip(1, LANES.get(m.input_lane, ("", "", ""))[2])
            if status == "blocked":
                it.setForeground(0, QBrush(QColor(theme_color("text_muted"))))
            if roles is None:
                it.setText(0, ": ".join(RECOMMENDED[aid][:2]))
                recommended[aid] = it
            else:
                groups[m.role].addChild(it)
            if aid == cur:
                sel_item = it
        for aid in RECOMMENDED:
            if aid in recommended:
                self.tree_algos.addTopLevelItem(recommended[aid])
        for r in role_order:
            if r in groups and roles is not None:
                self.tree_algos.addTopLevelItem(groups[r])
                groups[r].setText(0, f"{role_label(r)}  ({groups[r].childCount()})")
        if hidden or self.tree_algos.topLevelItemCount() == 0:
            text = f"{hidden} more cannot run with this data" if hidden else "No match"
            note = QTreeWidgetItem([text, "", ""])
            note.setFlags(Qt.ItemFlag.NoItemFlags)
            note.setToolTip(0, "Open “Filters” and untick “Hide those that cannot run” to see them and the reasons.")
            self.tree_algos.addTopLevelItem(note)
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

    def refresh_theme(self) -> None:
        """Recolour the list and the badges, whose colours are set per item."""
        self._filter_list()
        entry = self._registry.get(self.current_id())
        if entry is not None:
            self.lbl_badges.setText(self._badges_html(entry.manifest))
            self.txt_edu.setHtml(self._reading_html(entry))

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
        if it is None and aid and not self.ed_search.text():  # chosen elsewhere: show it in the full list
            self.cb_task.setCurrentIndex(self.cb_task.count() - 1)
            it = self._find_tree_item(aid)
        if it is not None:
            self.tree_algos.blockSignals(True)
            self.tree_algos.setCurrentItem(it)
            self.tree_algos.blockSignals(False)
        self.show_algorithm(aid)
        self._on_algo_changed()

    def _tree_items(self) -> list[QTreeWidgetItem]:
        """Every row that stands for an algorithm, top to bottom."""
        rows: list[QTreeWidgetItem] = []
        for i in range(self.tree_algos.topLevelItemCount()):
            top = self.tree_algos.topLevelItem(i)
            rows += [top] + [top.child(j) for j in range(top.childCount())]
        return [it for it in rows if it.data(0, Qt.ItemDataRole.UserRole)]

    def _find_tree_item(self, aid: str) -> QTreeWidgetItem | None:
        return next((it for it in self._tree_items() if it.data(0, Qt.ItemDataRole.UserRole) == aid), None)

    def _select_first(self) -> None:
        """Enter in the search box picks the first match."""
        rows = self._tree_items()
        if rows:
            self.tree_algos.setCurrentItem(rows[0])

    def _on_tree_double_clicked(self, item: QTreeWidgetItem, _column: int) -> None:
        if item.data(0, Qt.ItemDataRole.UserRole) and self.btn_run_main.isEnabled():
            self._on_run_algorithm()

    # ------------------------------------------------------------------ inspector
    @staticmethod
    def _badges_html(m: Any) -> str:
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
        return " &nbsp;&nbsp; ".join(badges)

    def show_algorithm(self, aid: str) -> None:
        """Fill header strip, parameters, principle, requirements and PSF tabs from the algorithm file."""
        entry = self._registry.get(aid)
        if entry is None:
            return
        m = entry.manifest
        doc = m.documentation or {}
        self.lbl_badges.setText(self._badges_html(m))
        self.lbl_badges.setToolTip(
            "\n".join([
                LANES.get(m.input_lane, ("", "", ""))[2],
                ROLES.get(m.role, ("", 0, ""))[2],
                PSF_TEXT.get(m.psf_kind, ""),
            ])
        )
        self.lbl_kind.setText(KINDS.get(entry.kind, entry.kind))
        _, _, watch_out = str(doc.get("pros_cons", "")).partition("Cons:")
        if aid in RECOMMENDED:
            about = escape(RECOMMENDED[aid][2])
        else:
            about = escape(str(doc.get("physical_intuition") or m.principle))
            if watch_out.strip():
                about += f"<br><i>Watch out:</i> {escape(watch_out.strip())}"
        self.lbl_about.setText(f'<b>{escape(m.name)}</b><br>{about} <a href="more">Learn more</a>')

        self.build_param_form(entry.default_params, getattr(entry, "params", []) or [])
        self.txt_params.setPlainText(json.dumps(entry.default_params, indent=2, default=str))

        self.txt_edu.setHtml(self._reading_html(entry))
        self.show_requirements(None, {})

        self.lbl_psf.setText(
            f"<b>{m.psf_kind.replace('_', ' ').capitalize()}</b><br>{PSF_TEXT.get(m.psf_kind, '')}"
        )
        self.btn_psf.setEnabled(m.psf_kind != "none" and entry.kind == "image")
        self.properties_changed.emit()

    @staticmethod
    def _reading_html(entry: RegisteredAlgorithm) -> str:
        """The documentation of the algorithm file as a short readable page."""
        m, doc = entry.manifest, entry.manifest.documentation or {}
        good, _, weak = str(doc.get("pros_cons", "")).partition("Cons:")
        muted = theme_color("text_muted")
        parts = []
        for title, text, small in (
            ("How it works", doc.get("physical_intuition"), ""),
            ("Formula", doc.get("math_summary") or m.principle, doc.get("symbols")),
            ("Good at", good.replace("Pros:", "").strip(), ""),
            ("Weak at", weak.strip(), ""),
            ("Assumes", doc.get("assumptions"), ""),
            ("Goes wrong when", doc.get("failure_modes"), ""),
            ("Work per image", doc.get("complexity"), f"Computing time: {m.compute_cost.replace('_', ' ')}"),
        ):
            if not text:
                continue
            body = escape(str(text))
            if title == "Formula":
                body = f"<span style='font-family:Consolas,monospace'>{body}</span>"
            elif body[:1].islower():
                body = body[0].upper() + body[1:]
            note = f"<br><span style='color:{muted}'>{escape(str(small))}</span>" if small else ""
            parts.append(f"<p style='margin:0 0 9px 0'><b>{title}</b><br>{body}{note}</p>")
        number = f"Algorithm {m.original_number}" if m.original_number else "Extension"
        parts.append(f"<p style='margin:0; color:{muted}'>{number}, {escape(m.implementation_status.replace('_', ' '))}<br>{escape(entry.module or '')}</p>")
        return "".join(parts)

    def show_requirements(self, ds: MWIDataset | None, context: dict[str, Any]) -> None:
        """Mark each need of the selected algorithm as there or missing in the current scan."""
        entry = self._registry.get(self.current_id())
        if entry is None:
            return
        items = requirement_list(entry.manifest, ds, context)
        if entry.kind == "unavailable":
            how = ""
            if entry.module:
                import importlib

                try:
                    how = str(getattr(importlib.import_module(entry.module), "HOW_TO_RUN", "") or "")
                except Exception:  # noqa: BLE001
                    how = ""
            items.insert(0, ("warn", f"Cannot run here: {entry.manifest.implementation_status.replace('_', ' ')}. {how}".strip()))
        self.req_list.set_items(items)

    # ------------------------------------------------------------------ parameter form
    def build_param_form(self, default_params: dict[str, Any], specs: list[Any] | None = None) -> None:
        """Typed inputs from the algorithm's PARAMS (ParamSpec); falls back to the default's Python type."""
        while self.param_form.rowCount():
            row = self.param_form.takeRow(0)
            for item in (row.labelItem, row.fieldItem):
                if item is not None and item.widget() is not None:
                    item.widget().hide()
                    item.widget().deleteLater()  # not removeRow: it deletes a widget that may still be in use
        self._param_widgets.clear()
        self._param_types.clear()
        spec_map = {s.name: s for s in (specs or [])}

        for key, val in default_params.items():
            s = spec_map.get(key)
            ptype = param_type(val, s)
            w = make_param_widget(ptype, val, s, self._sync_form_to_json)
            self._param_widgets[key] = w
            self._param_types[key] = ptype
            label = PLAIN_LABELS.get(key) or (s.display_label if s is not None else key)
            tip = (s.help if s is not None and s.help else key)
            if s is not None and (s.min is not None or s.max is not None):
                tip += f"\nRange: {s.min if s.min is not None else '−∞'} … {s.max if s.max is not None else '∞'}"
            row = FormRow(label, w, unit=(s.unit if s is not None and s.unit else ""), help=tip)
            self.param_form.addRow(row.label, row)
        main = [k for k in default_params if k in MAIN_PARAMS] or list(default_params)[:2]
        self._extra_rows = [i for i, k in enumerate(default_params) if k not in main]
        self.lbl_no_params.setVisible(not default_params)
        self.btn_reset.setVisible(bool(default_params))
        self.chk_all_params.setVisible(bool(default_params))
        self._show_params(self.chk_all_params.isChecked())

    def _show_params(self, all_of_them: bool) -> None:
        """Show the main settings only, or every setting and the JSON editor."""
        for row in self._extra_rows:
            self.param_form.setRowVisible(row, all_of_them)
        self.chk_advanced.setVisible(all_of_them and bool(self._param_widgets))
        if not all_of_them:
            self.chk_advanced.setChecked(False)

    def _refresh_reset(self) -> None:
        """Reset is only on offer when something was changed."""
        entry = self._registry.get(self.current_id())
        try:
            changed = entry is not None and json.loads(self.txt_params.toPlainText() or "{}") != json.loads(
                json.dumps(entry.default_params, default=str))
        except ValueError:
            changed = True
        self.btn_reset.setEnabled(changed)

    def form_params(self) -> dict[str, Any]:
        return {k: read_param_widget(w, self._param_types.get(k, "str")) for k, w in self._param_widgets.items()}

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
        self.drawn_image = (None, None)
        self.image_drawn.emit()
        self.result_stack.setCurrentWidget(self.empty_result)
        self.lbl_result_title.setText("")
        self.show_metrics({})
        self.txt_metrics.clear()
        self.set_run_notes([])
        self.set_stale(False)

    def set_stale(self, stale: bool) -> None:
        self.lbl_stale.setVisible(stale)

    def set_run_notes(self, notes: list[str]) -> None:
        """What was done and assumed to make the image, shown under it."""
        self.lbl_run_notes.setText(" ".join(notes))
        self.lbl_run_notes.setVisible(bool(notes))
        self.lbl_run_notes.setToolTip(" ".join(notes))
        self.btn_notes_more.setVisible(bool(notes))
        self.btn_notes_more.setChecked(False)

    best_width_m = 0.0  # set from the band of the data before the numbers are shown

    def show_metrics(self, metrics: dict[str, Any]) -> None:
        self.txt_metrics.setPlainText(json.dumps(metrics, indent=2, default=str))
        flat: dict[str, Any] = {}
        for k, v in (metrics or {}).items():
            if isinstance(v, dict):
                for k2, v2 in v.items():
                    flat.setdefault(k2, v2)
            else:
                flat[k] = v
        shown = 0
        for key, _title, unit, scale in METRIC_CARDS:
            v = flat.get(key)
            card = self.metric_cards[key]
            has_value = isinstance(v, (int, float)) and bool(np.isfinite(v))
            self._metric_grid.removeWidget(card)
            card.setVisible(has_value)
            if has_value:
                hint = METRIC_HINTS.get(key, key)
                if "fwhm" in key and self.best_width_m:
                    hint += f" The best this band can reach is about {1e3 * self.best_width_m:.0f} mm."
                card.set_value(format_si(float(v) * scale, unit) if unit else f"{float(v):.4g}", hint)
                self._metric_grid.addWidget(card, shown // 4, shown % 4)
                shown += 1
        self.result_tabs.setTabEnabled(1, bool(metrics))

    def show_analysis(self, out: dict[str, Any]) -> None:
        """Plot an analysis dict {'x', 'curves', 'x_label', ...} and list its summary as metric text."""
        self.result_stack.setCurrentWidget(self.plot_analysis)
        p = self.plot_analysis
        p.clear_curves()
        p.setTitle(str(out.get("title", "Analysis")))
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
            p.plot_curve(xx, y.astype(np.float64), str(name))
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
            for heading, group in grouped_options(enabled):
                head = menu.addAction(heading)
                head.setEnabled(False)
                for o in group:
                    action = menu.addAction(safe_text(f"    {o.name}"))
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
        self.lbl_result_title.setText(f"{result.algorithm_name}")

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

        trust = {"evidence": None if is_3d else result.metadata.get("evidence"),
                 "chance_colour": result.algorithm_id == "robust_image", "overlay": None if is_3d else result.metadata}
        if "dB" in self.cb_scale.currentText():
            eps = 10.0 ** (floor / 10.0)
            arr = np.clip(10.0 * np.log10(np.maximum(slice_2d, eps)), floor, 0.0)
            self._draw_image(
                arr, gx, gy, levels=(floor, 0.0), cmap_name=cmap,
                ground_truth_xy=gt_show, detected_peak_xy=pk_xy, **trust,
            )
        else:
            self._draw_image(
                slice_2d, gx, gy, levels=(0.0, 1.0), cmap_name=cmap,
                ground_truth_xy=gt_show, detected_peak_xy=pk_xy, **trust,
            )

    def _draw_image(self, *args: Any, **kwargs: Any) -> None:
        self.img_view.set_image(*args, **kwargs)
        self.drawn_image = (args, kwargs)
        self.image_drawn.emit()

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
