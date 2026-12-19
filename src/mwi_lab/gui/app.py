"""PySide6 Desktop Application for Microwave Imaging & Sensing Analysis Laboratory."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence
import json
import logging
import subprocess
import sys

from PySide6.QtCore import Qt, QThreadPool
from PySide6.QtGui import QAction, QDragEnterEvent, QDropEvent, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QStyle,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from mwi_lab import HAS_TORCH, HAS_XGBOOST, __version__
from mwi_lab.algorithms.registry import RegisteredAlgorithm, build_algorithm_registry
from mwi_lab.core.compatibility import check_algorithm_compatibility
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.experiments.manager import ExperimentManager, run_channel_reduction_study
from mwi_lab.export.writers import (
    export_dataset,
    export_reconstruction_bundle,
    export_reconstruction_output,
)
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.gui.dialogs import (
    CalibrationDialog,
    CommandPaletteDialog,
    MultiFilePairDialog,
    ShortcutsHelpDialog,
    WelcomeDialog,
)
from mwi_lab.gui.errors import install_global_excepthook, report_exception
from mwi_lab.gui.panels import (
    AlgorithmsPanel,
    ComparisonPanel,
    DataPanel,
    DSPToolboxPanel,
    ExportPanel,
    GeometryPanel,
    MLDLPanel,
    OptimizationPanel,
    PipelinesPanel,
    PreprocessingPanel,
    RecommenderPanel,
    SParamCurvesPanel,
    ValidationPanel,
)
from mwi_lab.gui.panels.tissue_panel import TissuePanel
from mwi_lab.gui.plotting import MarkerPlotWidget, MarkerTableWidget
from mwi_lab.gui.session import load_session, save_session
from mwi_lab.gui.state import AppState, BackgroundMedium
from mwi_lab.gui.theme import ThemeName, apply_theme, style_plot_widget
from mwi_lab.gui.widgets import SidebarTabsProxy, make_secondary_button, safe_text
from mwi_lab.gui.workers import TaskDispatcher
from mwi_lab.io.loader import CSVColumnMapping, is_touchstone_path, load_dataset
from mwi_lab.io.multi_s2p import assemble_multi_s2p, suggest_pair_from_filename
from mwi_lab.logging_config import configure_logging, get_logger
from mwi_lab.pipelines.builder import execute_pipeline, save_pipeline, validate_pipeline
from mwi_lab.preprocessing.calibration import apply_reference_plane_extension
from mwi_lab.preprocessing.frequency import (
    apply_frequency_window,
    crop_frequency_band,
    detrend_linear_phase,
    normalize_channel_amplitudes,
    remove_frequency_outliers,
    resample_uniform_frequency,
    subtract_frequency_reference,
)
from mwi_lab.preprocessing.propagation import (
    compensate_dispersion,
    set_propagation_medium,
    set_propagation_medium_from_tissue,
)
from mwi_lab.preprocessing.time_conversion import (
    check_harmonic_grid,
    compute_hilbert_envelope,
    iczt_to_time,
    sparam_to_time,
)
from mwi_lab.preprocessing.time_domain import (
    apply_time_gate,
    pulse_compression_matched_filter,
    subtract_time_background,
)
from mwi_lab.recommender.assistant import RecommenderQuery, recommend_algorithms
from mwi_lab.synthetic.forward_2d import simulate_2d_dielectric_phantom, simulate_tissue_phantom
from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers

_log = get_logger("gui.app")


def os_headless() -> bool:
    import os

    return os.environ.get("QT_QPA_PLATFORM", "").lower() in ("offscreen", "minimal")


def _state_property(attr: str) -> property:
    """Expose an AppState attribute on the main window (keeps the historical API)."""
    return property(lambda self: getattr(self.state, attr), lambda self, v: setattr(self.state, attr, v))


class _QtLogHandler(logging.Handler):
    """Stream mwi_lab log messages safely into the bottom Log Console widget."""

    def __init__(self, append_fn: Any) -> None:
        super().__init__()
        self._append = append_fn

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            self._append(msg)
        except Exception:  # noqa: BLE001
            pass


class MWILabMainWindow(QMainWindow):
    """Main desktop window coordinating sidebar navigation, dockable inspector/console, workers, and shared state."""

    raw_dataset = _state_property("raw_dataset")
    dataset = _state_property("dataset")
    dataset_undo_stack = _state_property("undo_stack")
    last_result = _state_property("last_result")
    last_metrics = _state_property("last_metrics")
    context_flags = _state_property("context_flags")

    def __init__(self, initial_theme: ThemeName = "dark") -> None:
        super().__init__()
        self.setWindowTitle(f"mwi_lab v{__version__} — Microwave Imaging & Sensing Analysis Laboratory")
        self.setMinimumSize(1280, 720)
        self.resize(1420, 880)
        self.setAcceptDrops(True)

        self.current_theme: ThemeName = initial_theme
        app = QApplication.instance()
        if isinstance(app, QApplication):
            apply_theme(app, self.current_theme)

        self.thread_pool = QThreadPool.globalInstance()
        self.state = AppState(self)
        self.tasks = TaskDispatcher(self.thread_pool, self)
        self.registry: dict[str, RegisteredAlgorithm] = build_algorithm_registry()
        self.experiment_mgr = ExperimentManager(self.registry)
        self._algo_cache: dict[tuple[str, str, str, str], Any] = {}
        self._active_algo_task_id: Optional[int] = None
        self._active_opt_task_id: Optional[int] = None

        self._dataset_dependent_buttons: list[QPushButton] = []
        self._result_dependent_buttons: list[QPushButton] = []

        self._build_menu_bar()
        self._build_top_bar()
        self._build_ui()
        self._build_docks()
        self._build_status_bar()
        self._install_shortcuts()

        self.algorithms_panel.populate_registry(self.registry)
        self.psf_panel.populate_registry(self.registry)
        self._on_algo_changed()
        self._update_dataset_buttons(False)
        self._update_result_buttons(False)

        self.state.dataset_changed.connect(lambda _ds: self._refresh_all_views())
        self.state.status_message.connect(self.lbl_status_msg.setText)
        self.tasks.task_started.connect(lambda *_: self._refresh_task_table())
        self.tasks.task_progress.connect(lambda *_: self._refresh_task_table())
        self.tasks.task_finished.connect(lambda *_: self._refresh_task_table())

        self._wire_cursor_status()
        _log.info("Main window initialised (%d panels)", self.tabs.count())

    # ---- Menu, Top Bar, Shortcuts, Docks & Status Bar ----
    def _build_menu_bar(self) -> None:
        menubar = self.menuBar()

        file_menu = menubar.addMenu("&File")
        act_open = QAction("Open File (.sXp / CSV / Array)...", self)
        act_open.setShortcut(QKeySequence("Ctrl+O"))
        act_open.triggered.connect(self._on_load_single_file)

        act_s2p = QAction("Assemble Touchstone Folder...", self)
        act_s2p.triggered.connect(self._on_assemble_s2p_folder)

        act_save_sess = QAction("Save Session (.mwisession)...", self)
        act_save_sess.setShortcut(QKeySequence("Ctrl+S"))
        act_save_sess.triggered.connect(self._on_save_session)

        act_load_sess = QAction("Load Session (.mwisession)...", self)
        act_load_sess.triggered.connect(self._on_load_session)

        act_exp_ds = QAction("Export Dataset (CSV / NPZ / MAT / HDF5)...", self)
        act_exp_ds.triggered.connect(self._on_export_dataset)
        act_exp_img = QAction("Export Image / Plot (PNG / SVG / PDF / HTML / CSV)...", self)
        act_exp_img.triggered.connect(self._on_export_image)
        act_exit = QAction("Exit", self)
        act_exit.triggered.connect(self.close)

        for a in (act_open, act_s2p):
            file_menu.addAction(a)
        file_menu.addSeparator()
        file_menu.addAction(act_save_sess)
        file_menu.addAction(act_load_sess)
        file_menu.addSeparator()
        file_menu.addAction(act_exp_ds)
        file_menu.addAction(act_exp_img)
        file_menu.addSeparator()
        file_menu.addAction(act_exit)

        edit_menu = menubar.addMenu("&Edit")
        act_undo = QAction("Undo Dataset Step", self)
        act_undo.setShortcut(QKeySequence("Ctrl+Z"))
        act_undo.triggered.connect(self._on_undo_step)
        act_redo = QAction("Redo Dataset Step", self)
        act_redo.setShortcut(QKeySequence("Ctrl+Y"))
        act_redo.triggered.connect(self._on_redo_step)
        act_reset = QAction("Reset Dataset to Raw", self)
        act_reset.triggered.connect(self._on_reset_raw)
        edit_menu.addAction(act_undo)
        edit_menu.addAction(act_redo)
        edit_menu.addAction(act_reset)

        view_menu = menubar.addMenu("&View")
        self.act_toggle_theme = QAction("Switch to Light Theme", self)
        self.act_toggle_theme.setShortcut(QKeySequence("Ctrl+T"))
        self.act_toggle_theme.triggered.connect(self._on_toggle_theme)
        act_palette = QAction("Command Palette...", self)
        act_palette.setShortcut(QKeySequence("Ctrl+K"))
        act_palette.triggered.connect(self._on_open_command_palette)
        act_sidebar = QAction("Toggle Sidebar", self)
        act_sidebar.triggered.connect(lambda: self.sidebar.setVisible(not self.sidebar.isVisible()))
        act_run = QAction("Run Selected Algorithm", self)
        act_run.setShortcut(QKeySequence("F5"))
        act_run.triggered.connect(self._on_run_algorithm)
        act_find = QAction("Find Algorithm...", self)
        act_find.setShortcut(QKeySequence("Ctrl+F"))
        act_find.triggered.connect(self._on_find_algorithm)
        self.addAction(act_run)
        self.addAction(act_find)
        view_menu.addAction(act_find)
        view_menu.addAction(act_run)
        view_menu.addAction(self.act_toggle_theme)
        view_menu.addAction(act_palette)
        view_menu.addAction(act_sidebar)
        self._view_menu = view_menu

        help_menu = menubar.addMenu("&Help")
        act_welcome = QAction("Welcome & Guided Tour", self)
        act_welcome.triggered.connect(self._on_show_welcome)
        act_keys = QAction("Keyboard Shortcuts & Conventions", self)
        act_keys.triggered.connect(lambda: ShortcutsHelpDialog(self).exec())
        act_about = QAction("About mwi_lab", self)
        act_about.triggered.connect(self._on_about)
        help_menu.addAction(act_welcome)
        help_menu.addAction(act_keys)
        help_menu.addAction(act_about)

    def _build_top_bar(self) -> None:
        tb = QToolBar("Workspace Bar", self)
        tb.setMovable(False)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb)

        self.lbl_top_dataset = QLabel("Dataset: None")
        self.lbl_top_dataset.setProperty("role", "status_pill")
        self.lbl_top_pipeline = QLabel("Pipeline: 0 steps")
        self.lbl_top_pipeline.setProperty("role", "status_pill")

        btn_palette = make_secondary_button("Command Palette (Ctrl+K)", "Quick jump & actions (Ctrl+K).", self._on_open_command_palette)
        btn_theme = make_secondary_button("Theme", "Switch Dark / Light theme (Ctrl+T).", self._on_toggle_theme)
        btn_help = make_secondary_button("Tour / Help", "Guided tour and keyboard shortcuts.", self._on_show_welcome)

        tb.addWidget(self.lbl_top_dataset)
        tb.addWidget(self.lbl_top_pipeline)
        spacer = QWidget()
        spacer.setSizePolicy(spacer.sizePolicy().Policy.Expanding, spacer.sizePolicy().Policy.Preferred)
        tb.addWidget(spacer)
        tb.addWidget(btn_palette)
        tb.addWidget(btn_theme)
        tb.addWidget(btn_help)

    def _build_status_bar(self) -> None:
        sb = self.statusBar()
        self.lbl_status_msg = QLabel("Ready")
        self.lbl_status_msg.setProperty("role", "muted")

        self.lbl_sb_cursor = QLabel("Cursor: -")
        self.lbl_sb_cursor.setProperty("role", "status_pill")

        self.lbl_sb_dataset = QLabel("Dataset: None")
        self.lbl_sb_dataset.setProperty("role", "status_pill")

        self.lbl_sb_ports = QLabel("Channels: - | Pts: -")
        self.lbl_sb_ports.setProperty("role", "status_pill")

        self.lbl_sb_freq = QLabel("Freq: -")
        self.lbl_sb_freq.setProperty("role", "status_pill")

        self.lbl_sb_compute = QLabel("Compute: CPU")
        self.lbl_sb_compute.setProperty("role", "status_pill")

        self.lbl_sb_ml = QLabel(
            f"PyTorch: {'Yes' if HAS_TORCH else 'No'} | XGBoost: {'Yes' if HAS_XGBOOST else 'No'}"
        )
        self.lbl_sb_ml.setProperty("role", "status_pill")

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(False)
        self.progress_bar.setFixedWidth(150)

        sb.addWidget(self.lbl_status_msg, 1)
        sb.addPermanentWidget(self.progress_bar)
        sb.addPermanentWidget(self.lbl_sb_cursor)
        sb.addPermanentWidget(self.lbl_sb_dataset)
        sb.addPermanentWidget(self.lbl_sb_ports)
        sb.addPermanentWidget(self.lbl_sb_freq)
        sb.addPermanentWidget(self.lbl_sb_compute)
        sb.addPermanentWidget(self.lbl_sb_ml)

    def _build_ui(self) -> None:
        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.sidebar = QListWidget()
        self.sidebar.setObjectName("SidebarNav")
        self.sidebar.setFixedWidth(218)

        self.stack = QStackedWidget()
        self.tabs = SidebarTabsProxy(self.sidebar, self.stack)

        go_data = lambda: self.tabs.setCurrentIndex(0)

        self.data_panel = DataPanel(
            on_gen_point=self._on_generate_point_scatterer,
            on_gen_2d=self._on_generate_2d_phantom,
            on_load_file=self._on_load_single_file,
            on_assemble_folder=self._on_assemble_s2p_folder,
            on_assemble_zip=self._on_assemble_s2p_zip,
            on_gen_tissue_phantom=self._on_generate_tissue_phantom,
            on_open_recent=self._open_path,
            on_select_multi_files=self._on_select_multi_touchstone,
        )
        self.sparam_panel = SParamCurvesPanel(on_go_to_data=go_data)
        self.validation_panel = ValidationPanel(on_go_to_data=go_data, on_jump_panel=self._jump_to_panel_name)
        self.tissue_panel = TissuePanel(
            self.state,
            on_use_background=self._on_use_background_medium,
            on_compensate=self._on_compensate_dispersion,
        )
        self.preprocessing_panel = PreprocessingPanel(
            on_set_medium=self._on_set_medium,
            on_apply_window=self._on_apply_window,
            on_bg_sub=self._on_bg_sub,
            on_freq_to_time=self._on_freq_to_time,
            on_time_gate=self._on_time_gate,
            on_undo=self._on_undo_step,
            on_reset=self._on_reset_raw,
            on_redo=self._on_redo_step,
            on_extra_op=self._on_extra_preproc_op,
            on_open_calibration=self._on_open_calibration_dialog,
            on_go_to_data=go_data,
        )
        self.dsp_panel = DSPToolboxPanel(on_apply_to_dataset=self._on_commit_dsp, on_go_to_data=go_data)
        self.geometry_panel = GeometryPanel(on_apply_array=self._on_apply_array)
        self.algorithms_panel = AlgorithmsPanel(
            on_algo_changed=self._on_algo_changed,
            on_run_algorithm=self._on_run_algorithm,
            on_scale_changed=self._redraw_image,
            on_cancel_algorithm=self._on_cancel_algorithm,
        )
        from mwi_lab.gui.panels.psf_panel import PSFPanel

        self.psf_panel = PSFPanel(
            get_context=lambda: (self.registry, self.dataset, self._current_domain()),
            run_async=self._run_async,
        )
        self.algorithms_panel.psf_requested.connect(self._on_open_psf)
        self.pipelines_panel = PipelinesPanel(
            on_validate=self._on_validate_pipeline,
            on_run=self._on_run_pipeline,
            on_save=self._on_save_pipeline,
        )
        self.comparison_panel = ComparisonPanel(
            on_compare=self._on_compare_runs,
            on_channel_reduction=self._on_run_channel_reduction,
        )
        self.optimization_panel = OptimizationPanel(
            on_run_opt=self._on_run_opt,
            on_stop_opt=self._on_stop_opt,
            on_apply_best=self._on_apply_best_opt,
        )
        self.mldl_panel = MLDLPanel(on_run_ml=self._on_run_ml_demo)
        self.recommender_panel = RecommenderPanel(
            on_recommend=self._on_recommend,
            on_run_recommended=self._on_run_recommended,
        )
        self.export_panel = ExportPanel(
            on_export=self._on_export_bundle,
            on_export_dataset=self._on_export_dataset,
            on_export_image=self._on_export_image,
            on_pytest=self._on_run_pytest,
            on_batch_run=self._on_batch_run_folder,
            on_build_report=self._on_build_report,
        )

        # Compatibility aliases for existing tests & direct callers
        self.tbl_validation = self.validation_panel.tbl_validation
        self.txt_edu = self.algorithms_panel.txt_edu
        self.txt_pipeline_log = self.pipelines_panel.txt_pipeline_log
        self.txt_rec = self.recommender_panel.txt_rec

        style = self.style()
        pages: list[tuple[str, QStyle.StandardPixmap, QWidget]] = [
            ("Data & Multi-S2P", QStyle.StandardPixmap.SP_DirOpenIcon, self.data_panel),
            ("S11 / S21 Curves", QStyle.StandardPixmap.SP_FileDialogInfoView, self.sparam_panel),
            ("Validation", QStyle.StandardPixmap.SP_DialogApplyButton, self.validation_panel),
            ("Tissue & Physics", QStyle.StandardPixmap.SP_DriveNetIcon, self.tissue_panel),
            ("Preprocessing", QStyle.StandardPixmap.SP_BrowserReload, self.preprocessing_panel),
            ("DSP Toolbox", QStyle.StandardPixmap.SP_MediaPlay, self.dsp_panel),
            ("Geometry", QStyle.StandardPixmap.SP_FileDialogDetailedView, self.geometry_panel),
            ("Algorithms", QStyle.StandardPixmap.SP_ComputerIcon, self.algorithms_panel),
            ("PSF Explorer", QStyle.StandardPixmap.SP_FileDialogContentsView, self.psf_panel),
            ("Hybrid Pipelines", QStyle.StandardPixmap.SP_ArrowForward, self.pipelines_panel),
            ("Comparison", QStyle.StandardPixmap.SP_FileDialogListView, self.comparison_panel),
            ("Optimization", QStyle.StandardPixmap.SP_FileDialogContentsView, self.optimization_panel),
            ("ML / DL Lab", QStyle.StandardPixmap.SP_DesktopIcon, self.mldl_panel),
            ("Recommender", QStyle.StandardPixmap.SP_MessageBoxQuestion, self.recommender_panel),
            ("Export & Tests", QStyle.StandardPixmap.SP_DialogSaveButton, self.export_panel),
        ]

        for label, icon_enum, widget in pages:
            item = QListWidgetItem(style.standardIcon(icon_enum), label)
            self.sidebar.addItem(item)
            self.stack.addWidget(widget)
            if hasattr(widget, "dataset_buttons"):
                self._dataset_dependent_buttons.extend(getattr(widget, "dataset_buttons"))
            if hasattr(widget, "result_buttons"):
                self._result_dependent_buttons.extend(getattr(widget, "result_buttons"))

        self.sidebar.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.sidebar.setCurrentRow(0)

        root.addWidget(self.sidebar)
        root.addWidget(self.stack, 1)
        self.setCentralWidget(central)

    def _build_docks(self) -> None:
        # Right Dock: Marker Table + History
        self.dock_inspector = QDockWidget(safe_text("Markers & Inspector"), self)
        self.dock_inspector.setMinimumWidth(330)
        self.dock_inspector.setAllowedAreas(Qt.DockWidgetArea.RightDockWidgetArea | Qt.DockWidgetArea.LeftDockWidgetArea)
        insp_w = QWidget()
        insp_l = QVBoxLayout(insp_w)
        insp_l.setContentsMargins(6, 6, 6, 6)

        self.marker_table = MarkerTableWidget()
        for name, plt in self._all_marker_plots().items():
            self.marker_table.track(plt, name)

        btn_row = QHBoxLayout()
        btn_cp = make_secondary_button("Copy CSV", "Copy marker table to clipboard.", self.marker_table.copy_to_clipboard)
        btn_sv = make_secondary_button("Export CSV...", "Save marker table as CSV.", self.marker_table.export_csv)
        btn_row.addStretch(1)
        btn_row.addWidget(btn_cp)
        btn_row.addWidget(btn_sv)

        insp_l.addWidget(QLabel("Active Plot Markers (Cross-Plot Readout):"))
        insp_l.addWidget(self.marker_table, 1)
        insp_l.addLayout(btn_row)
        self.dock_inspector.setWidget(insp_w)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock_inspector)
        self.dock_inspector.hide()  # clean default workspace; toggle via View menu

        # Bottom Dock: Log Console + Task Manager
        self.dock_console = QDockWidget(safe_text("Log Console & Task Manager"), self)
        self.dock_console.setAllowedAreas(Qt.DockWidgetArea.BottomDockWidgetArea)
        con_tabs = QTabWidget()

        self.txt_console_log = QPlainTextEdit()
        self.txt_console_log.setReadOnly(True)
        self.txt_console_log.setMaximumBlockCount(500)

        task_w = QWidget()
        task_l = QVBoxLayout(task_w)
        task_l.setContentsMargins(4, 4, 4, 4)
        self.tbl_tasks = QTableWidget(0, 4)
        self.tbl_tasks.setHorizontalHeaderLabels(["ID", "Task", "Status", "Progress"])
        self.tbl_tasks.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        btn_cancel_all = make_secondary_button("Cancel All Active Tasks", slot=self.tasks.cancel_all)
        task_l.addWidget(self.tbl_tasks)
        task_l.addWidget(btn_cancel_all, 0, Qt.AlignmentFlag.AlignRight)

        con_tabs.addTab(self.txt_console_log, "Log Console")
        con_tabs.addTab(task_w, "Task Manager")
        self.dock_console.setWidget(con_tabs)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.dock_console)
        self.dock_console.hide()

        self._view_menu.addSeparator()
        self._view_menu.addAction(self.dock_inspector.toggleViewAction())
        self._view_menu.addAction(self.dock_console.toggleViewAction())

        self._qt_log_handler = _QtLogHandler(self._append_console_log)
        self._qt_log_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S"))
        logging.getLogger("mwi_lab").addHandler(self._qt_log_handler)

    def _append_console_log(self, msg: str) -> None:
        if hasattr(self, "txt_console_log") and not self.txt_console_log.isHidden():
            self.txt_console_log.appendPlainText(msg)

    def _refresh_task_table(self) -> None:
        if not hasattr(self, "tbl_tasks"):
            return
        recs = list(self.tasks.records.values())[-20:]
        self.tbl_tasks.setRowCount(len(recs))
        for i, r in enumerate(reversed(recs)):
            self.tbl_tasks.setItem(i, 0, QTableWidgetItem(str(r.task_id)))
            self.tbl_tasks.setItem(i, 1, QTableWidgetItem(r.label))
            self.tbl_tasks.setItem(i, 2, QTableWidgetItem(r.status))
            self.tbl_tasks.setItem(i, 3, QTableWidgetItem(f"{r.progress}%"))

    def _all_marker_plots(self) -> dict[str, MarkerPlotWidget]:
        return {
            "S11": self.sparam_panel.plot_s11,
            "S21": self.sparam_panel.plot_s21,
            "Validation": self.validation_panel.plot_diag,
            "Preproc": self.preprocessing_panel.plot_preview,
            "DSP_Freq": self.dsp_panel.plot_freq,
            "DSP_Time": self.dsp_panel.plot_time,
            "DSP_TF1D": self.dsp_panel.plot_tf_1d,
            "Tissue_Eps": self.tissue_panel.plot_eps,
            "Tissue_Sigma": self.tissue_panel.plot_sigma,
            "Tissue_Gamma": self.tissue_panel.plot_gamma,
            "Tissue_Echo": self.tissue_panel.plot_echo,
            "Optimization": self.optimization_panel.plot_conv,
            "Comparison_CR": self.comparison_panel.plot_cr,
            "MLDL": self.mldl_panel.plot_ml,
        }

    def _wire_cursor_status(self) -> None:
        for plt in self._all_marker_plots().values():
            plt.cursor_readout.connect(lambda txt: self.lbl_sb_cursor.setText(f"Cursor: {txt}"))

    def _install_shortcuts(self) -> None:
        pass  # Menu QActions already bind Ctrl+K, Ctrl+O, Ctrl+S, Ctrl+Z, Ctrl+Y, Ctrl+T

    def _jump_to_panel_name(self, name: str) -> None:
        mapping = {
            "data": self.data_panel,
            "sparam": self.sparam_panel,
            "validation": self.validation_panel,
            "tissue": self.tissue_panel,
            "preprocessing": self.preprocessing_panel,
            "dsp": self.dsp_panel,
            "geometry": self.geometry_panel,
            "algorithms": self.algorithms_panel,
            "pipelines": self.pipelines_panel,
            "comparison": self.comparison_panel,
            "optimization": self.optimization_panel,
            "mldl": self.mldl_panel,
            "recommender": self.recommender_panel,
            "export": self.export_panel,
        }
        w = mapping.get(name.lower())
        if w is not None:
            self.tabs.setCurrentIndex(self.stack.indexOf(w))

    # ---- Drag & Drop ----
    def dragEnterEvent(self, ev: QDragEnterEvent) -> None:  # noqa: N802
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dropEvent(self, ev: QDropEvent) -> None:  # noqa: N802
        urls = ev.mimeData().urls()
        if not urls:
            return
        local_paths = [u.toLocalFile() for u in urls if u.toLocalFile()]
        if len(local_paths) > 1:
            self._load_multiple_touchstone_files(local_paths)
        elif local_paths:
            self._open_path(local_paths[0])

    def _open_path(self, path_str: str) -> None:
        p = Path(path_str)
        if not p.exists():
            QMessageBox.warning(self, "File Not Found", f"Path does not exist:\n{path_str}")
            return
        try:
            if p.suffix.lower() == ".mwisession":
                load_session(p, self.state, self._all_marker_plots())
                self.data_panel.set_recent_files(self.state.recent_files)
                self.state.status_message.emit(f"Restored session {p.name}")
                return
            if p.is_dir() or p.suffix.lower() == ".zip":
                ds, rep = assemble_multi_s2p(p, allow_frequency_interpolation=True)
                self._set_dataset(ds, is_new_raw=True)
                self.state.add_recent_file(str(p))
                self.data_panel.set_recent_files(self.state.recent_files)
                self.data_panel.txt_data_info.setPlainText(
                    f"Assembled {len(rep.records)} Touchstone files from {p}\nAntennas: {rep.n_antennas}\nWarnings: {rep.warnings}"
                )
                return
            mapping = None
            if p.suffix.lower() in (".csv", ".txt"):
                mapping = self._prompt_csv_mapping(str(p))
                if mapping is None:
                    return
            ds = load_dataset(p, csv_mapping=mapping)
            self._set_dataset(ds, is_new_raw=True)
            self.state.add_recent_file(str(p))
            self.data_panel.set_recent_files(self.state.recent_files)
            self.data_panel.txt_data_info.setPlainText(
                f"Loaded {p}\nMode: {ds.measurement_mode} | Channels: {ds.n_channels} | Freqs: {ds.n_freq}"
            )
        except Exception as exc:  # noqa: BLE001
            report_exception("Open File Error", exc)

    # ---- Command Palette, Theme, Welcome, About ----
    def _on_open_command_palette(self) -> None:
        cmds: list[tuple[str, Any]] = []
        for idx in range(self.sidebar.count()):
            lbl = self.sidebar.item(idx).text()
            cmds.append((f"Go to: {lbl}", lambda i=idx: self.tabs.setCurrentIndex(i)))
        cmds.extend([
            ("Action: Generate Synthetic Point Scatterer", self._on_generate_point_scatterer),
            ("Action: Generate 2D MoM Phantom", self._on_generate_2d_phantom),
            ("Action: Run Selected Algorithm", self._on_run_algorithm),
            ("Action: Toggle Dark / Light Theme", self._on_toggle_theme),
            ("Action: Save Session (.mwisession)", self._on_save_session),
            ("Action: Open Marker Table Dock", lambda: self.dock_inspector.show()),
            ("Action: Open Log & Task Dock", lambda: self.dock_console.show()),
        ])
        CommandPaletteDialog(cmds, self).exec()

    def _on_show_welcome(self) -> None:
        WelcomeDialog(
            on_open_file=self._on_load_single_file,
            on_gen_demo=self._on_generate_point_scatterer,
            recent_files=self.state.recent_files,
            on_open_recent=self._open_path,
            parent=self,
        ).exec()

    def _on_toggle_theme(self) -> None:
        self.current_theme = "light" if self.current_theme == "dark" else "dark"
        app = QApplication.instance()
        if isinstance(app, QApplication):
            apply_theme(app, self.current_theme)
        self.act_toggle_theme.setText(
            "Switch to Dark Theme" if self.current_theme == "light" else "Switch to Light Theme"
        )
        import pyqtgraph as pg

        for plt_w in self.findChildren(pg.PlotWidget):
            style_plot_widget(plt_w, self.current_theme)
        for glw in self.findChildren(pg.GraphicsLayoutWidget):
            style_plot_widget(glw, self.current_theme)
        self.sparam_panel.refresh(self.dataset)
        self.validation_panel.refresh(self.dataset)
        self.preprocessing_panel.refresh(
            self.dataset, self.raw_dataset, bool(self.dataset_undo_stack), bool(self.state.redo_stack)
        )
        self.dsp_panel.refresh(self.dataset)
        self.geometry_panel.refresh(self.dataset)
        self._redraw_image()

    def _on_about(self) -> None:
        QMessageBox.information(
            self,
            "About mwi_lab",
            f"Microwave Imaging & Sensing Analysis Laboratory (mwi_lab v{__version__})\n\n"
            "Modular scientific engine + PySide6 desktop laboratory.",
        )

    # ---- Session Save / Load ----
    def _on_save_session(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save Session", "session.mwisession", "MWI Session (*.mwisession)")
        if not path:
            return
        try:
            out = save_session(path, self.state, self._all_marker_plots())
            self.state.status_message.emit(f"Saved session to {out.name}")
        except Exception as exc:  # noqa: BLE001
            report_exception("Save Session Error", exc)

    def _on_load_session(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load Session", "", "MWI Session (*.mwisession)")
        if not path:
            return
        self._open_path(path)

    # ---- Background Worker Runner ----
    def _run_async(
        self,
        fn: Any,
        on_done: Any,
        label: str = "Running...",
        trigger_widgets: Optional[Sequence[QWidget]] = None,
        guard_dataset: bool = True,
    ) -> int:
        """Run ``fn`` in the pool; ``on_done`` / error handling run on the GUI thread."""
        self.progress_bar.setVisible(True)
        self.lbl_status_msg.setText(label)

        def _ok(res: Any) -> None:
            self.progress_bar.setVisible(self.tasks.active_count() > 0)
            self.lbl_status_msg.setText("Ready")
            on_done(res)

        def _err(msg: str) -> None:
            self.progress_bar.setVisible(self.tasks.active_count() > 0)
            self.lbl_status_msg.setText("Cancelled" if "Cancelled" in msg else "Error")
            if "Cancelled" not in msg:
                self._show_error("Execution Error", msg)

        return self.tasks.submit(
            fn,
            on_done=_ok,
            on_error=_err,
            label=label,
            trigger_widgets=trigger_widgets,
            generation_fn=(lambda: self.state.generation) if guard_dataset else None,
            expected_generation=self.state.generation if guard_dataset else None,
        )

    def _show_error(self, title: str, msg: str) -> None:
        """Log and (when visible) show an error. Offscreen runs never block on a modal dialog."""
        _log.error("%s: %s", title, msg)
        if os_headless():
            return
        QMessageBox.critical(self, title, msg)

    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        from mwi_lab.gui.plotting import FloatingPlotWindow

        for fwin in self.findChildren(FloatingPlotWindow):
            fwin.close()
        logging.getLogger("mwi_lab").removeHandler(self._qt_log_handler)
        self.tasks.cancel_all()
        self.tasks.wait_all(timeout_s=5.0)
        super().closeEvent(event)
        self.deleteLater()

    # ---- Dataset State & History Management ----
    def _update_dataset_buttons(self, enabled: bool) -> None:
        for btn in self._dataset_dependent_buttons:
            btn.setEnabled(enabled)
        if enabled:
            self.preprocessing_panel.btn_undo.setEnabled(bool(self.dataset_undo_stack))
            self.preprocessing_panel.btn_redo.setEnabled(bool(self.state.redo_stack))
            can_reset = (
                self.raw_dataset is not None
                and self.dataset is not None
                and len(self.dataset.processing_history) > len(self.raw_dataset.processing_history)
            )
            self.preprocessing_panel.btn_reset.setEnabled(can_reset)

    def _update_result_buttons(self, enabled: bool) -> None:
        for btn in self._result_dependent_buttons:
            btn.setEnabled(enabled)

    def _set_dataset(self, ds: MWIDataset, forward_available: bool = False, is_new_raw: bool = True) -> None:
        self.state.set_dataset(ds, forward_available=forward_available, is_new_raw=is_new_raw)

    def _push_dataset_step(self, next_ds: MWIDataset) -> None:
        self.state.push_step(next_ds)

    def _refresh_all_views(self) -> None:
        ds = self.dataset
        self._update_dataset_buttons(ds is not None)
        if ds is not None:
            self.lbl_sb_dataset.setText(f"Dataset: {ds.name} ({ds.measurement_mode})")
            self.lbl_top_dataset.setText(f"Dataset: {ds.name} | {ds.n_tx}x{ds.n_rx} | {ds.n_freq} pts")
            self.lbl_top_pipeline.setText(f"Pipeline: {len(ds.processing_history)} steps")
            n_pts = ds.time.size if ds.time is not None else ds.n_freq
            self.lbl_sb_ports.setText(f"Channels: {ds.n_channels} | Pts: {n_pts}")
            if ds.frequencies is not None and ds.frequencies.size > 0:
                self.lbl_sb_freq.setText(
                    f"Freq: {ds.frequencies[0]/1e9:.2f}–{ds.frequencies[-1]/1e9:.2f} GHz"
                )
            else:
                self.lbl_sb_freq.setText("Freq: Time-only")
        else:
            self.lbl_sb_dataset.setText("Dataset: None")
            self.lbl_top_dataset.setText("Dataset: None")
            self.lbl_top_pipeline.setText("Pipeline: 0 steps")
            self.lbl_sb_ports.setText("Channels: - | Pts: -")
            self.lbl_sb_freq.setText("Freq: -")

        self.data_panel.refresh_summary(ds)
        self.sparam_panel.refresh(ds)
        self.validation_panel.refresh(ds)
        self.preprocessing_panel.refresh(
            ds, self.raw_dataset, bool(self.dataset_undo_stack), bool(self.state.redo_stack)
        )
        self.dsp_panel.refresh(ds)
        self.geometry_panel.refresh(ds)
        self.comparison_panel.refresh_dataset_comparison(self.raw_dataset, ds)
        self.algorithms_panel.update_compatibility(ds, self.context_flags)
        self._refresh_compatibility_badge()

    # ---- Data Actions ----
    def _on_generate_point_scatterer(self) -> None:
        tx = self.data_panel.sp_tx.value()
        ty = self.data_panel.sp_ty.value()
        nant = self.data_panel.sp_nant.value()
        mode = self.data_panel.cb_synth_mode.currentText()
        snr = self.data_panel.sp_snr.value()

        def _task() -> MWIDataset:
            return simulate_point_scatterers(
                [PointScatterer(x=tx, y=ty)],
                n_antennas=nant,
                measurement_mode=mode,  # type: ignore[arg-type]
                snr_db=snr,
            )

        def _done(ds: MWIDataset) -> None:
            self._set_dataset(ds, forward_available=False, is_new_raw=True)
            self.data_panel.txt_data_info.setPlainText(
                f"Generated synthetic point-scatterer dataset:\n"
                f"  Target: ({tx:.3f}, {ty:.3f}) m | Antennas: {nant} | Mode: {mode} | SNR: {snr:.1f} dB\n"
                f"  S shape: {ds.S.shape if ds.S is not None else None}\n"
                f"  Assumptions: {ds.metadata.get('physical_assumptions')}"
            )

        self._run_async(
            _task,
            _done,
            "Simulating point scatterers...",
            trigger_widgets=[self.data_panel.btn_gen_pt],
            guard_dataset=False,
        )

    def _on_generate_2d_phantom(self) -> None:
        def _task() -> MWIDataset:
            ds, _, _ = simulate_2d_dielectric_phantom()
            return ds

        def _done(ds: MWIDataset) -> None:
            self._set_dataset(ds, forward_available=True, is_new_raw=True)
            self.data_panel.txt_data_info.setPlainText(
                f"Generated 2D TM MoM dielectric phantom:\n"
                f"  S shape: {ds.S.shape if ds.S is not None else None}\n"
                f"  Forward Model: Configured (CSI / MR-GNI / Born / TSVD unlocked)\n"
                f"  Assumptions: {ds.metadata.get('physical_assumptions')}"
            )

        self._run_async(
            _task,
            _done,
            "Solving 2D TM forward MoM phantom...",
            trigger_widgets=[self.data_panel.btn_gen_2d],
            guard_dataset=False,
        )

    def _on_generate_tissue_phantom(self) -> None:
        def _task() -> MWIDataset:
            ds, _, _ = simulate_tissue_phantom()
            return ds

        def _done(ds: MWIDataset) -> None:
            self._set_dataset(ds, forward_available=True, is_new_raw=True)
            self.data_panel.txt_data_info.setPlainText(
                f"Generated Dispersive 2D Cole-Cole Tissue Phantom:\n"
                f"  S shape: {ds.S.shape if ds.S is not None else None}\n"
                f"  Background eps_r={ds.permittivity_bg:.2f}, Forward Model: Configured"
            )

        self._run_async(
            _task,
            _done,
            "Simulating dispersive tissue phantom...",
            trigger_widgets=[self.data_panel.btn_gen_tissue],
            guard_dataset=False,
        )

    def _prompt_csv_mapping(self, path: str) -> Optional[CSVColumnMapping]:
        """Interactive CSV/TXT column mapping dialog for tabular simulation/VNA files."""
        import pandas as pd

        df_head = pd.read_csv(path, sep=None, engine="python", comment="#", nrows=5)
        cols = list(df_head.columns)
        if len(cols) < 3:
            raise ValueError(f"CSV file must have at least 3 columns (freq, a, b), found: {cols}")

        dlg = QDialog(self)
        dlg.setWindowTitle("Configure CSV / TXT Columns")
        form = QFormLayout(dlg)
        cb_freq = QComboBox(); cb_freq.addItems(cols)
        cb_funit = QComboBox(); cb_funit.addItems(["hz", "khz", "mhz", "ghz"])
        cb_rep = QComboBox(); cb_rep.addItems(["re_im", "mag_phase"])
        cb_a = QComboBox(); cb_a.addItems(cols); cb_a.setCurrentIndex(min(1, len(cols) - 1))
        cb_b = QComboBox(); cb_b.addItems(cols); cb_b.setCurrentIndex(min(2, len(cols) - 1))
        cb_mag = QComboBox(); cb_mag.addItems(["linear", "db"])
        cb_ph = QComboBox(); cb_ph.addItems(["rad", "deg"])
        cb_tx = QComboBox(); cb_tx.addItems(["(none)"] + cols)
        cb_rx = QComboBox(); cb_rx.addItems(["(none)"] + cols)
        cb_ch = QComboBox(); cb_ch.addItems(["(none)"] + cols)

        for idx, c in enumerate(cols):
            cl = c.lower()
            if "freq" in cl:
                cb_freq.setCurrentIndex(idx)
                if "ghz" in cl:
                    cb_funit.setCurrentText("ghz")
                elif "mhz" in cl:
                    cb_funit.setCurrentText("mhz")
            elif cl in ("tx", "tx_idx"):
                cb_tx.setCurrentIndex(idx + 1)
            elif cl in ("rx", "rx_idx"):
                cb_rx.setCurrentIndex(idx + 1)
            elif cl in ("ch", "channel"):
                cb_ch.setCurrentIndex(idx + 1)
            elif cl in ("re", "real", "s_real"):
                cb_a.setCurrentIndex(idx)
            elif cl in ("im", "imag", "s_imag"):
                cb_b.setCurrentIndex(idx)
            elif "mag" in cl:
                cb_rep.setCurrentText("mag_phase")
                cb_a.setCurrentIndex(idx)
                if "db" in cl:
                    cb_mag.setCurrentText("db")
            elif "phase" in cl or "ang" in cl:
                cb_rep.setCurrentText("mag_phase")
                cb_b.setCurrentIndex(idx)
                if "deg" in cl:
                    cb_ph.setCurrentText("deg")

        form.addRow("Frequency Column:", cb_freq)
        form.addRow("Frequency Unit:", cb_funit)
        form.addRow("Representation:", cb_rep)
        form.addRow("Real / Mag Column:", cb_a)
        form.addRow("Imag / Phase Column:", cb_b)
        form.addRow("Mag Unit (if mag_phase):", cb_mag)
        form.addRow("Phase Unit (if mag_phase):", cb_ph)
        form.addRow("Tx Index Column (opt):", cb_tx)
        form.addRow("Rx Index Column (opt):", cb_rx)
        form.addRow("Channel Column (opt):", cb_ch)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        form.addRow(btns)

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return None
        return CSVColumnMapping(
            freq_col=cb_freq.currentText(),
            freq_unit=cb_funit.currentText(),  # type: ignore[arg-type]
            representation=cb_rep.currentText(),  # type: ignore[arg-type]
            col_a=cb_a.currentText(),
            col_b=cb_b.currentText(),
            mag_unit=cb_mag.currentText(),  # type: ignore[arg-type]
            phase_unit=cb_ph.currentText(),  # type: ignore[arg-type]
            tx_col=None if cb_tx.currentText() == "(none)" else cb_tx.currentText(),
            rx_col=None if cb_rx.currentText() == "(none)" else cb_rx.currentText(),
            channel_col=None if cb_ch.currentText() == "(none)" else cb_ch.currentText(),
        )

    def _on_load_single_file(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Open Simulation or Measurement File(s)",
            "",
            "Touchstone Simulation & VNA (*.s*p *.sxp *.s1p *.s2p *.s3p *.s4p *.s6p *.s8p *.s12p *.s16p *.s24p *.s36p);;"
            "CSV / Text (*.csv *.txt);;Scientific Arrays (*.npz *.npy *.mat *.h5 *.hdf5);;All Files (*)",
        )
        if not paths:
            return
        if len(paths) > 1:
            self._load_multiple_touchstone_files(paths)
            return
        path = paths[0]
        try:
            p = Path(path)
            mapping = None
            if p.suffix.lower() in (".csv", ".txt"):
                mapping = self._prompt_csv_mapping(path)
                if mapping is None:
                    return
            coord, _ = QFileDialog.getOpenFileName(
                self, "Optional Antenna Coordinates (Cancel to Skip)", "", "Coords (*.csv *.json *.npy)"
            )
            ds = load_dataset(path, csv_mapping=mapping, coord_path=coord or None)
            self._set_dataset(ds, is_new_raw=True)
            self.state.add_recent_file(path)
            self.data_panel.set_recent_files(self.state.recent_files)
            self.data_panel.txt_data_info.setPlainText(
                f"Loaded {path}\nMode: {ds.measurement_mode} | Channels: {ds.n_channels} | Freqs: {ds.n_freq}\n"
                f"Antenna Positions: {'Attached' if ds.antenna_positions is not None else 'None'}\n"
                f"History: {ds.processing_history}"
            )
        except Exception as exc:  # noqa: BLE001
            _log.warning("Load failed for %s: %s", path, exc)
            if not os_headless():
                QMessageBox.critical(self, "Load Error", str(exc))

    def _on_select_multi_touchstone(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Multiple Touchstone Files (.s1p / .s2p / .sNp / .sxp)",
            "",
            "Touchstone (*.s1p *.s2p *.s*p *.sxp);;All Files (*)",
        )
        if not paths:
            return
        if len(paths) == 1:
            try:
                coord, _ = QFileDialog.getOpenFileName(
                    self, "Optional Antenna Coordinates (Cancel to Skip)", "", "Coords (*.csv *.json *.npy)"
                )
                ds = load_dataset(paths[0], coord_path=coord or None)
                self._set_dataset(ds, is_new_raw=True)
                self.state.add_recent_file(paths[0])
                self.data_panel.set_recent_files(self.state.recent_files)
                self.data_panel.txt_data_info.setPlainText(
                    f"Loaded {paths[0]}\nMode: {ds.measurement_mode} | Channels: {ds.n_channels} | Freqs: {ds.n_freq}"
                )
            except Exception as exc:  # noqa: BLE001
                _log.warning("Load failed for %s: %s", paths[0], exc)
                if not os_headless():
                    QMessageBox.critical(self, "Load Error", str(exc))
            return
        self._load_multiple_touchstone_files(paths)

    def _load_multiple_touchstone_files(
        self,
        paths: list[str],
        coord_path: Optional[str] = None,
        pair_overrides: Optional[dict[str, tuple[int, int]]] = None,
    ) -> None:
        touch_paths = [p for p in paths if is_touchstone_path(p)]
        if not touch_paths:
            if not os_headless():
                QMessageBox.warning(
                    self,
                    "Unsupported Multi-File Selection",
                    "Multi-file selection expects Touchstone (.s1p / .s2p / .sNp / .sxp) files.",
                )
            return

        overrides = pair_overrides
        if overrides is None:
            needs_mapping = any(
                tx is None or rx is None
                for p in touch_paths
                for tx, rx, _ in [suggest_pair_from_filename(Path(p).name)]
            )
            if needs_mapping:
                dlg = MultiFilePairDialog(touch_paths, self)
                if dlg.exec() != QDialog.DialogCode.Accepted:
                    return
                overrides = dlg.pair_overrides()

        if coord_path is None:
            coord, _ = QFileDialog.getOpenFileName(
                self, "Optional Antenna Coordinates (Cancel to Skip)", "", "Coords (*.csv *.json *.npy)"
            )
            coord_path = coord or None

        def _task() -> Any:
            return assemble_multi_s2p(
                touch_paths,
                pair_overrides=overrides,
                coord_path=coord_path,
                allow_frequency_interpolation=True,
                name=f"multi_select_{len(touch_paths)}_files",
            )

        def _done(res: Any) -> None:
            ds, rep = res
            self._set_dataset(ds, is_new_raw=True)
            self.state.add_recent_file(touch_paths[0])
            self.data_panel.set_recent_files(self.state.recent_files)
            self.data_panel.txt_data_info.setPlainText(
                f"Assembled {len(rep.records)} multi-selected Touchstone files\n"
                f"Antennas: {rep.n_antennas}\n"
                f"Missing pairs: {rep.missing_pairs}\n"
                f"Duplicate pairs: {rep.duplicate_pairs}\n"
                f"Max reciprocity error: {rep.reciprocity_max_rel_error*100:.2f}%\n"
                f"Warnings: {rep.warnings}"
            )

        self._run_async(
            _task,
            _done,
            f"Assembling {len(touch_paths)} selected Touchstone files...",
            trigger_widgets=[self.data_panel.btn_load_file, self.data_panel.btn_load_multi_s2p],
            guard_dataset=False,
        )

    def _on_assemble_s2p_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Multi-S2P Folder")
        if not folder:
            return
        coord, _ = QFileDialog.getOpenFileName(
            self, "Optional Antenna Coordinates (Cancel to Skip)", "", "Coords (*.csv *.json *.npy)"
        )

        def _task() -> Any:
            return assemble_multi_s2p(folder, coord_path=coord or None, allow_frequency_interpolation=True)

        def _done(res: Any) -> None:
            ds, rep = res
            self._set_dataset(ds, is_new_raw=True)
            self.state.add_recent_file(folder)
            self.data_panel.set_recent_files(self.state.recent_files)
            self.data_panel.txt_data_info.setPlainText(
                f"Assembled {len(rep.records)} Touchstone files from {folder}\n"
                f"Antennas: {rep.n_antennas}\n"
                f"Missing pairs: {rep.missing_pairs}\n"
                f"Duplicate pairs: {rep.duplicate_pairs}\n"
                f"Max reciprocity error: {rep.reciprocity_max_rel_error*100:.2f}%\n"
                f"Warnings: {rep.warnings}"
            )

        self._run_async(
            _task,
            _done,
            "Assembling Multi-S2P session...",
            trigger_widgets=[self.data_panel.btn_load_s2p_dir],
            guard_dataset=False,
        )

    def _on_assemble_s2p_zip(self) -> None:
        zpath, _ = QFileDialog.getOpenFileName(self, "Select Multi-S2P ZIP", "", "ZIP (*.zip)")
        if not zpath:
            return

        def _task() -> Any:
            return assemble_multi_s2p(zpath, allow_frequency_interpolation=True)

        def _done(res: Any) -> None:
            ds, rep = res
            self._set_dataset(ds, is_new_raw=True)
            self.state.add_recent_file(zpath)
            self.data_panel.set_recent_files(self.state.recent_files)
            self.data_panel.txt_data_info.setPlainText(
                f"Assembled {len(rep.records)} Touchstone files from {zpath}\n"
                f"Missing pairs: {rep.missing_pairs}"
            )

        self._run_async(
            _task,
            _done,
            "Assembling Multi-S2P ZIP...",
            trigger_widgets=[self.data_panel.btn_load_s2p_zip],
            guard_dataset=False,
        )

    # ---- Preprocessing & Geometry Actions ----
    def _on_apply_array(self, pos: Any) -> None:
        if self.dataset is None:
            return
        out = self.dataset.copy()
        out.antenna_positions = pos
        if out.tx_rx_pairs is not None and pos.shape[0] <= int(out.tx_rx_pairs.max()):
            QMessageBox.warning(
                self,
                "Array Size Mismatch",
                f"Built array has {pos.shape[0]} antennas, but dataset tx_rx_pairs references index {int(out.tx_rx_pairs.max())}.",
            )
            return
        out.processing_history.append(f"attach_antenna_array(n={pos.shape[0]})")
        self._push_dataset_step(out)

    def _on_set_medium(self) -> None:
        if self.dataset is None:
            return
        self._push_dataset_step(set_propagation_medium(self.dataset, self.preprocessing_panel.sp_er_bg.value()))

    def _on_use_background_medium(self, tissue: str, f_ref_hz: float) -> None:
        from mwi_lab.physics.tissue import get_tissue, tissue_properties

        ds = self.dataset
        if ds is not None and ds.frequencies is not None and ds.frequencies.size:
            f_ref_hz = float(0.5 * (ds.frequencies[0] + ds.frequencies[-1]))
        p = tissue_properties(tissue, f_ref_hz)
        medium = BackgroundMedium(
            name=tissue,
            eps_r=float(p.eps_real[0]),
            sigma_s_m=float(p.sigma_s_m[0]),
            f_ref_hz=f_ref_hz,
            velocity_m_s=float(p.phase_velocity_m_s[0]),
            details={"citation": getattr(get_tissue(tissue), "citation", ""), "warnings": p.warnings},
        )
        self.state.set_background_medium(medium)
        self.preprocessing_panel.sp_er_bg.setValue(medium.eps_r)
        if ds is not None:
            self._push_dataset_step(set_propagation_medium_from_tissue(ds, tissue, f_ref_hz))
        self.state.status_message.emit(
            f"Background medium: {tissue} (eps' {medium.eps_r:.2f}, v {medium.velocity_m_s/1e8:.3f}e8 m/s)"
        )
        _log.info("Background medium set to %s at %.3f GHz", tissue, f_ref_hz / 1e9)

    def _on_compensate_dispersion(self, max_gain_db: float = 40.0) -> None:
        if self.dataset is None:
            return
        medium = self.state.background_medium.name if self.state.background_medium else None
        try:
            self._push_dataset_step(compensate_dispersion(self.dataset, medium=medium, max_gain_db=max_gain_db))
        except Exception as exc:  # noqa: BLE001
            _log.warning("Dispersion compensation refused: %s", exc)
            if not os_headless():
                QMessageBox.warning(self, "Dispersion Compensation", str(exc))

    def _on_apply_window(self) -> None:
        if self.dataset is None:
            return
        try:
            win_name = self.preprocessing_panel.cb_win.currentText()
            self._push_dataset_step(apply_frequency_window(self.dataset, window=win_name))  # type: ignore[arg-type]
        except Exception as exc:  # noqa: BLE001
            if not os_headless():
                QMessageBox.warning(self, "Preprocessing Guard", str(exc))

    def _on_bg_sub(self) -> None:
        if self.dataset is None:
            return
        try:
            mode = self.preprocessing_panel.cb_bg_mode.currentText()
            if self.dataset.time_signals is not None:
                ds = subtract_time_background(self.dataset, mode=mode)  # type: ignore[arg-type]
            else:
                ds = subtract_frequency_reference(self.dataset, mode=mode)  # type: ignore[arg-type]
            self._push_dataset_step(ds)
        except Exception as exc:  # noqa: BLE001
            if not os_headless():
                QMessageBox.warning(self, "Background Subtraction", str(exc))

    def _on_freq_to_time(self) -> None:
        if self.dataset is None:
            return
        try:
            p = self.preprocessing_panel
            tmode = p.cb_tmode.currentText()
            if tmode == "iczt":
                ds = iczt_to_time(self.dataset, 0.0, 5e-9, n_time=512, window=p.cb_win.currentText())  # type: ignore[arg-type]
            else:
                ds = sparam_to_time(
                    self.dataset,
                    mode=tmode,  # type: ignore[arg-type]
                    pad_factor=p.sp_pad.value(),
                    window=p.cb_win.currentText(),  # type: ignore[arg-type]
                    keep_complex=p.chk_complex.isChecked(),
                )
            self._push_dataset_step(ds)
        except Exception as exc:  # noqa: BLE001
            if not os_headless():
                QMessageBox.warning(self, "Frequency-to-Time Error", str(exc))

    def _on_time_gate(self) -> None:
        if self.dataset is None:
            return
        try:
            p = self.preprocessing_panel
            ds = apply_time_gate(self.dataset, p.sp_gate0.value() * 1e-9, p.sp_gate1.value() * 1e-9)
            self._push_dataset_step(ds)
        except Exception as exc:  # noqa: BLE001
            if not os_headless():
                QMessageBox.warning(self, "Time Gate Error", str(exc))

    def _on_extra_preproc_op(self, op_name: str) -> None:
        if self.dataset is None:
            return
        try:
            ds = self.dataset
            if op_name == "remove_frequency_outliers":
                out = remove_frequency_outliers(ds)
            elif op_name == "resample_uniform_frequency":
                out, _ = resample_uniform_frequency(ds)
            elif op_name == "detrend_linear_phase":
                out = detrend_linear_phase(ds)
            elif op_name == "normalize_channel_amplitudes":
                out = normalize_channel_amplitudes(ds)
            elif op_name == "compute_hilbert_envelope":
                out = compute_hilbert_envelope(ds)
            elif op_name == "pulse_compression_matched_filter":
                out = pulse_compression_matched_filter(ds)
            elif op_name == "wavelet_denoise_dataset":
                from mwi_lab.algorithms.signal.features import wavelet_denoise_dataset

                out = wavelet_denoise_dataset(ds)
            else:
                return
            self._push_dataset_step(out)
        except Exception as exc:  # noqa: BLE001
            if not os_headless():
                QMessageBox.warning(self, "Conditioning Operator Guard", str(exc))

    def _on_open_calibration_dialog(self) -> None:
        if self.dataset is None:
            return
        CalibrationDialog(self.dataset, self._push_dataset_step, self).exec()

    def _on_undo_step(self) -> None:
        self.state.undo()

    def _on_redo_step(self) -> None:
        self.state.redo()

    def _on_reset_raw(self) -> None:
        self.state.reset_to_raw()

    def _on_commit_dsp(self, params: dict[str, Any]) -> None:
        """Apply the configured DSP Toolbox conditioning/window/IFFT/gate/filter chain to the active dataset."""
        if self.dataset is None:
            return
        try:
            ds = self.dataset.copy()
            if params.get("fmin_hz") is not None or params.get("fmax_hz") is not None:
                ds = crop_frequency_band(ds, f_min_hz=params.get("fmin_hz"), f_max_hz=params.get("fmax_hz"))
            if params.get("remove_rfi"):
                ds = remove_frequency_outliers(ds)
            if params.get("detrend_phase"):
                ds = detrend_linear_phase(ds)
            delay_ps = float(params.get("delay_ps", 0.0) or 0.0)
            if abs(delay_ps) > 1e-6:
                ds = apply_reference_plane_extension(ds, delay_ps * 1e-12)

            mode = params.get("mode", "bandpass")
            if mode == "iczt":
                t0 = params["gate_start_s"]
                t1 = max(t0 + 0.5e-9, params["gate_stop_s"])
                ds = iczt_to_time(ds, t0, t1, n_time=512, window=params["window"], beta=params["beta"])
            elif mode in ("tdr_impulse", "tdr_step"):
                is_harm, _ = check_harmonic_grid(ds.frequencies) if ds.frequencies is not None else (False, 0.0)
                tmode = "lowpass_step" if mode == "tdr_step" else ("lowpass_impulse" if is_harm else "bandpass")
                ds = sparam_to_time(
                    ds,
                    mode=tmode,  # type: ignore[arg-type]
                    pad_factor=params["pad_factor"],
                    window=params["window"],
                    beta=params["beta"],
                    keep_complex=True,
                )
            elif mode != "time_only":
                ds = sparam_to_time(
                    ds,
                    mode=mode,
                    pad_factor=params["pad_factor"],
                    window=params["window"],
                    beta=params["beta"],
                    keep_complex=True,
                )

            if params.get("apply_gate"):
                ds = apply_time_gate(
                    ds,
                    t_start_s=params["gate_start_s"],
                    t_stop_s=params["gate_stop_s"],
                    gate_type=params["gate_type"],
                    shape=params.get("gate_shape", "tukey"),
                )

            post_op = str(params.get("post_dsp", "none"))
            if post_op == "DWT Wavelet Denoise (#27)":
                from mwi_lab.algorithms.signal.features import wavelet_denoise_dataset

                ds = wavelet_denoise_dataset(ds)
            elif post_op == "Pulse Compression Matched Filter (#19)":
                ds = pulse_compression_matched_filter(ds)
            elif post_op == "SVD Clutter Removal (Rank-1)":
                from mwi_lab.algorithms.preprocessing.svd_clutter import svd_clutter_projection

                ds = svd_clutter_projection(ds, n_clutter_components=1)

            self._push_dataset_step(ds)
        except Exception as exc:  # noqa: BLE001
            if not os_headless():
                QMessageBox.warning(self, "DSP Apply Error", str(exc))

    # ---- Algorithms Actions ----
    def _selected_algo_id(self) -> str:
        data = self.algorithms_panel.cb_algo.currentData()
        return str(data) if data else "das"

    def _on_algo_changed(self) -> None:
        aid = self._selected_algo_id()
        if aid not in self.registry:
            return
        # Header strip, typed parameter form, principle / requirements / PSF tabs come from the algorithm file.
        self.algorithms_panel.show_algorithm(aid)
        self._refresh_compatibility_badge()

    def _on_find_algorithm(self) -> None:
        idx = self.stack.indexOf(self.algorithms_panel)
        if idx >= 0:
            self.sidebar.setCurrentRow(idx)
        self.algorithms_panel.ed_search.setFocus()
        self.algorithms_panel.ed_search.selectAll()

    def _on_open_psf(self, aid: str) -> None:
        self.psf_panel.select(aid)
        idx = self.stack.indexOf(self.psf_panel)
        if idx >= 0:
            self.sidebar.setCurrentRow(idx)

    def _refresh_compatibility_badge(self) -> None:
        aid = self._selected_algo_id()
        lbl = self.algorithms_panel.lbl_compat
        if self.dataset is None or aid not in self.registry:
            lbl.setText("Compatibility: Load a dataset first")
            lbl.setToolTip("Load or generate a dataset to inspect compatibility rules.")
            return
        comp = check_algorithm_compatibility(self.registry[aid].manifest, self.dataset, context=self.context_flags)
        txt = f"Compatibility: {comp.status}"
        if comp.reasons:
            txt += f" ({'; '.join(comp.reasons)})"
            lbl.setProperty("severity", "Critical")
        elif comp.warnings:
            txt += f" (Warnings: {'; '.join(comp.warnings)})"
            lbl.setProperty("severity", "Warning")
        else:
            lbl.setProperty("severity", "Valid")
        lbl.style().unpolish(lbl)
        lbl.style().polish(lbl)
        lbl.setText(txt)
        lbl.setToolTip("\n".join(comp.reasons or comp.warnings or ["Compatible"]))

    def _current_domain(self) -> ImagingDomain:
        return self.geometry_panel.current_domain()

    def _on_run_algorithm(self) -> None:
        if self.dataset is None:
            if not os_headless():
                QMessageBox.information(self, "No Dataset", "Load or generate a dataset first.")
            return
        aid = self._selected_algo_id()
        try:
            params = json.loads(self.algorithms_panel.txt_params.toPlainText() or "{}")
        except Exception as exc:  # noqa: BLE001
            if not os_headless():
                QMessageBox.warning(self, "Invalid Parameters JSON", str(exc))
            return

        entry = self.registry.get(aid)
        if entry is not None and entry.kind != "image":
            self._run_non_image_algorithm(aid, params)
            return

        ds = self.dataset
        domain = self._current_domain()
        ctx = dict(self.context_flags)
        cache_key = (
            self.state.dataset_hash(),
            aid,
            json.dumps(params, sort_keys=True, default=str),
            f"{domain.x_range}:{domain.y_range}:{domain.nx}:{domain.ny}:{domain.phantom_radius_m}",
        )
        if cache_key in self._algo_cache:
            rec = self._algo_cache[cache_key]
            self._apply_algo_record(rec, ds)
            self.state.status_message.emit(f"Loaded cached result for {aid}")
            return

        self.algorithms_panel.btn_cancel.setEnabled(True)

        def _task() -> Any:
            return self.experiment_mgr.run_and_record(ds, domain, aid, params=params, context=ctx)

        def _done(rec: Any) -> None:
            self.algorithms_panel.btn_cancel.setEnabled(False)
            self._algo_cache[cache_key] = rec
            self._apply_algo_record(rec, ds)

        self._active_algo_task_id = self._run_async(
            _task,
            _done,
            f"Running {aid}...",
            trigger_widgets=[self.algorithms_panel.btn_run],
            guard_dataset=True,
        )

    def _run_non_image_algorithm(self, aid: str, params: dict[str, Any]) -> None:
        """transform -> new dataset step, analysis -> curves, postprocess -> applied to the last image."""
        from mwi_lab.algorithms.registry import run_entry

        entry = self.registry[aid]
        if entry.kind == "unavailable":
            msg = f"{entry.manifest.name}: {entry.manifest.implementation_status}"
            self.state.status_message.emit(msg)
            self._show_error("Not runnable here", msg + "\n\n" + self.algorithms_panel.txt_req.toPlainText())
            return
        ds = self.dataset
        assert ds is not None
        comp = check_algorithm_compatibility(entry.manifest, ds, context=self.context_flags)
        if not comp.can_run:
            self._show_error("Incompatible", f"{comp.status}: " + "; ".join(comp.reasons))
            return
        if entry.kind == "postprocess" and self.last_result is None:
            self._show_error("No image yet", f"'{aid}' post-processes an image: run an imaging algorithm first.")
            return
        domain = self._current_domain()
        last = self.last_result

        def _task() -> Any:
            return run_entry(self.registry, aid, ds, domain, params, last_result=last)

        def _done(out: Any) -> None:
            self.algorithms_panel.btn_cancel.setEnabled(False)
            if entry.kind == "transform" and isinstance(out, MWIDataset):
                self._push_dataset_step(out)
                self.state.status_message.emit(f"Applied {aid}: dataset updated ({len(out.processing_history)} steps)")
            elif entry.kind == "analysis" and isinstance(out, dict):
                self.algorithms_panel.show_analysis(out)
                self.state.status_message.emit(f"{aid}: analysis ready")
            elif isinstance(out, ReconstructionResult):
                self.last_result = out
                self._update_result_buttons(True)
                self._redraw_image()
                self.algorithms_panel.show_metrics({"algorithm_id": out.algorithm_id, "runtime_s": out.runtime_s})
                self.state.status_message.emit(f"{aid}: applied to the last image")

        self.algorithms_panel.btn_cancel.setEnabled(True)
        self._active_algo_task_id = self._run_async(
            _task, _done, f"Running {aid}...", trigger_widgets=[self.algorithms_panel.btn_run], guard_dataset=True
        )

    def _apply_algo_record(self, rec: Any, ds: MWIDataset) -> None:
        self.last_result = rec.result
        self.last_metrics = rec.metrics
        self._update_result_buttons(True)
        gt_xy: list[tuple[float, float]] = []
        if ds.ground_truth and isinstance(ds.ground_truth.get("targets"), list):
            gt_xy = [(float(t["x"]), float(t["y"])) for t in ds.ground_truth["targets"] if "x" in t and "y" in t]
        self.algorithms_panel.redraw_image(self.last_result, ground_truth_xy=gt_xy)
        self.algorithms_panel.show_metrics(rec.metrics)
        self.comparison_panel.refresh_history(self.experiment_mgr.records)

    def _on_cancel_algorithm(self) -> None:
        if self._active_algo_task_id is not None:
            self.tasks.cancel(self._active_algo_task_id)
            self.algorithms_panel.btn_cancel.setEnabled(False)

    def _redraw_image(self) -> None:
        gt_xy: list[tuple[float, float]] = []
        if self.dataset and self.dataset.ground_truth and isinstance(self.dataset.ground_truth.get("targets"), list):
            gt_xy = [(float(t["x"]), float(t["y"])) for t in self.dataset.ground_truth["targets"] if "x" in t and "y" in t]
        self.algorithms_panel.redraw_image(self.last_result, ground_truth_xy=gt_xy)

    # ---- Hybrid Pipeline Actions ----
    def _on_validate_pipeline(self) -> None:
        if self.dataset is None:
            return
        p = self.pipelines_panel.current_pipeline()
        rep = validate_pipeline(p, self.dataset, self.registry, context=self.context_flags)
        self.pipelines_panel.txt_pipeline_log.setPlainText(
            f"Valid: {rep.is_valid}\nTrace: {rep.stage_trace}\nErrors: {rep.errors}\nWarnings: {rep.warnings}"
        )

    def _on_run_pipeline(self) -> None:
        if self.dataset is None:
            return
        p = self.pipelines_panel.current_pipeline()
        ds = self.dataset
        domain = self._current_domain()
        ctx = dict(self.context_flags)

        def _task() -> Any:
            return execute_pipeline(p, ds, domain, self.registry, context=ctx)

        def _done(out: Any) -> None:
            fused, branches, rep = out
            self.last_result = fused
            self._update_result_buttons(True)
            self._redraw_image()
            self.pipelines_panel.txt_pipeline_log.setPlainText(
                f"Executed {p.name} (branches={[b.algorithm_id for b in branches]})\n"
                f"Runtime: {fused.runtime_s:.4f}s\n"
                f"Trace: {rep.stage_trace}\nWarnings: {rep.warnings}"
            )
            self.tabs.setCurrentIndex(self.stack.indexOf(self.algorithms_panel))

        self._run_async(
            _task,
            _done,
            f"Running pipeline {p.name}...",
            trigger_widgets=[self.pipelines_panel.btn_run_p],
            guard_dataset=True,
        )

    def _on_save_pipeline(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save Pipeline", "pipeline.yaml", "YAML/JSON (*.yaml *.yml *.json)")
        if not path:
            return
        p = self.pipelines_panel.current_pipeline()
        save_pipeline(p, path)
        QMessageBox.information(self, "Saved", f"Pipeline saved to {path}")

    # ---- Comparison & Channel Reduction Actions ----
    def _on_compare_runs(self) -> None:
        df, warns = self.experiment_mgr.compare_records(self.experiment_mgr.records)
        self.comparison_panel.txt_comp_out.setPlainText(df.to_string(index=False) + "\n\nWarnings:\n" + "\n".join(warns))

    def _on_run_channel_reduction(self) -> None:
        if self.dataset is None or self.dataset.n_channels < 4:
            if not os_headless():
                QMessageBox.information(self, "Dataset Needed", "Load/generate a multi-channel dataset (>=4 channels) first.")
            return
        ds = self.dataset
        if ds.time_signals is None:
            ds = sparam_to_time(ds, mode="bandpass", pad_factor=8, keep_complex=True)
        domain = self._current_domain()
        n = ds.n_channels
        counts = sorted({n, max(4, n // 2), max(4, n // 4)}, reverse=True)

        def _task() -> Any:
            return run_channel_reduction_study(ds, domain, self.registry, ["das", "cf_das"], counts)

        def _done(df: Any) -> None:
            self.comparison_panel.txt_comp_out.setPlainText(df.to_string(index=False))
            self.comparison_panel.plot_channel_reduction(df)

        self._run_async(
            _task,
            _done,
            "Running Channel Reduction Study...",
            trigger_widgets=[self.comparison_panel.btn_cr],
            guard_dataset=True,
        )

    # ---- Parameter Optimization Actions ----
    def _on_run_opt(self) -> None:
        if self.dataset is None:
            if not os_headless():
                QMessageBox.information(self, "No Dataset", "Load or generate a dataset first.")
            return
        try:
            grid = json.loads(self.optimization_panel.ed_opt_grid.text())
        except Exception as exc:  # noqa: BLE001
            if not os_headless():
                QMessageBox.warning(self, "Invalid JSON", str(exc))
            return
        from mwi_lab.optimization.sweeps import run_parameter_sweep

        ds = self.dataset
        aid = self.optimization_panel.cb_opt_algo.currentText()
        if self.registry[aid].manifest.requires_domain == "time" and ds.time_signals is None:
            ds = sparam_to_time(ds, mode="bandpass", pad_factor=8, keep_complex=True)
        domain = self._current_domain()
        strat = self.optimization_panel.cb_opt_strat.currentText()
        self.optimization_panel.btn_stop.setEnabled(True)

        def _task() -> Any:
            return run_parameter_sweep(ds, domain, self.registry, aid, grid, strategy=strat)  # type: ignore[arg-type]

        def _done(out: Any) -> None:
            self.optimization_panel.btn_stop.setEnabled(False)
            df, best = out
            self.optimization_panel.show_results(aid, df, best, list(grid.keys()))

        self._active_opt_task_id = self._run_async(
            _task,
            _done,
            f"Optimizing {aid} ({strat})...",
            trigger_widgets=[self.optimization_panel.btn_opt],
            guard_dataset=True,
        )

    def _on_stop_opt(self) -> None:
        if self._active_opt_task_id is not None:
            self.tasks.cancel(self._active_opt_task_id)
            self.optimization_panel.btn_stop.setEnabled(False)

    def _on_apply_best_opt(self, algo_id: str, best_params: dict[str, Any]) -> None:
        idx = self.algorithms_panel.cb_algo.findData(algo_id)
        if idx >= 0:
            self.algorithms_panel.cb_algo.setCurrentIndex(idx)
            self._on_algo_changed()
            self.algorithms_panel.set_params_dict(best_params)
            self._jump_to_panel_name("algorithms")

    # ---- ML / DL Lab Actions ----
    def _on_run_ml_demo(self) -> None:
        if self.dataset is None:
            if not os_headless():
                QMessageBox.information(self, "No Dataset", "Load or generate a dataset first.")
            return
        import numpy as np
        from mwi_lab.algorithms.ml.lab import run_supervised_classifier, run_unsupervised_learning
        from mwi_lab.algorithms.signal.features import (
            extract_kpca_features,
            extract_pca_features,
            extract_statistical_features,
            wavelet_scattering_1d,
        )

        ds = self.dataset
        sig = ds.time_signals if ds.time_signals is not None else ds.get_channel_S()
        if sig is None:
            return
        feats = extract_statistical_features(sig)
        mode = self.mldl_panel.cb_ml_mode.currentText()

        if "IsolationForest" in mode:
            res = run_unsupervised_learning(feats, method="isolation_forest")
            _, pca = extract_pca_features(feats, n_components=min(3, feats.shape[0], feats.shape[1]))
            self.mldl_panel.txt_ml_out.setPlainText(
                f"Unsupervised Isolation Forest + PCA (leakage-free):\n"
                f"  Channel feature matrix: {feats.shape}\n"
                f"  Anomaly flags (-1 outlier, +1 normal): {res['labels'].tolist()}\n"
                f"  PCA explained variance ratio: {pca.explained_variance_ratio_.tolist()}"
            )
            evr = pca.explained_variance_ratio_
            self.mldl_panel.plot_series(np.arange(1, evr.size + 1), evr * 100.0, "PCA Variance %", "PCA Explained Variance", "Component", "% Variance")
        elif "KMeans" in mode:
            k_res = run_unsupervised_learning(feats, method="kmeans", n_clusters=min(2, feats.shape[0]))
            g_res = run_unsupervised_learning(feats, method="gmm", n_clusters=min(2, feats.shape[0]))
            self.mldl_panel.txt_ml_out.setPlainText(
                f"Unsupervised Clustering on Channel Features {feats.shape}:\n"
                f"  KMeans labels: {k_res['labels'].tolist()}\n"
                f"  GMM labels:    {g_res['labels'].tolist()}"
            )
            lbls = k_res["labels"].astype(float)
            self.mldl_panel.plot_series(np.arange(lbls.size), lbls, "KMeans Cluster", "Channel Cluster Assignment", "Channel", "Cluster")
        elif "Feature Spectrum" in mode:
            z_pca, pca = extract_pca_features(feats, n_components=min(4, feats.shape[0], feats.shape[1]))
            z_kpca, _ = extract_kpca_features(feats, n_components=min(4, feats.shape[0], feats.shape[1]))
            ws = wavelet_scattering_1d(np.abs(sig[0]))
            self.mldl_panel.txt_ml_out.setPlainText(
                f"Feature Extraction Summary:\n"
                f"  PCA shape: {z_pca.shape}, KPCA shape: {z_kpca.shape}\n"
                f"  1D Wavelet Scattering vector length (Ch 0): {ws.size}"
            )
            self.mldl_panel.plot_series(np.arange(ws.size), ws, "Wavelet Scattering", "1D Wavelet Scattering Coeffs (Ch 0)", "Index", "log(1+|S|)")
        elif "GroupShuffleSplit" in mode:
            if feats.shape[0] < 4:
                self.mldl_panel.txt_ml_out.setPlainText("Need at least 4 channels to demonstrate GroupShuffleSplit CV.")
                return
            y = np.array([1 if i % 2 == 0 else 0 for i in range(feats.shape[0])])
            groups = np.repeat(np.arange(max(2, feats.shape[0] // 2)), 2)[: feats.shape[0]]
            out = run_supervised_classifier(feats, y, groups, model_type="random_forest")
            self.mldl_panel.txt_ml_out.setPlainText(
                f"Leakage-Free Supervised Demo ({out.split_mode}, 0 shared groups):\n"
                f"  Train samples: {out.n_train} | Test samples: {out.n_test}\n"
                f"  Accuracy: {out.accuracy:.3f} | F1: {out.f1:.3f} | ROC AUC: {out.roc_auc}\n\n"
                f"{out.classification_report_text}"
            )
            self.mldl_panel.plot_series(
                np.arange(4),
                np.array([out.accuracy, out.precision, out.recall, out.f1], dtype=np.float64),
                "Metrics",
                "Supervised Group-Split Metrics",
                "Metric Index (Acc/Prec/Rec/F1)",
                "Score",
            )
        else:
            self.mldl_panel.txt_ml_out.setPlainText(
                "Optional extra dependency not installed in this CPU environment.\n"
                "Install with `pip install -e .[dl]` or use `notebooks/Colab_Engine_Bridge.ipynb`."
            )

    # ---- Recommender Actions ----
    def _on_recommend(self) -> None:
        q = RecommenderQuery(
            objective=self.recommender_panel.cb_obj.currentText(),  # type: ignore[arg-type]
            speed_priority=self.recommender_panel.cb_speed.currentText(),  # type: ignore[arg-type]
        )
        recs = recommend_algorithms(self.registry, self.dataset, q, context=self.context_flags)
        self.recommender_panel.set_recommendations(recs)
        if not recs:
            self.recommender_panel.txt_rec.setPlainText("No compatible algorithms for current dataset and objective.")
            return
        lines = [
            f"[{r.fit_score}] {r.name} ({r.algorithm_id}) — {r.compatibility_status}\n"
            f"  Why: {r.why_it_fits}\n  Needs: {r.requirements}\n  Limits: {r.limitations}"
            for r in recs
        ]
        self.recommender_panel.txt_rec.setPlainText("\n\n".join(lines))

    def _on_run_recommended(self, algo_id: str) -> None:
        idx = self.algorithms_panel.cb_algo.findData(algo_id)
        if idx >= 0:
            self.algorithms_panel.cb_algo.setCurrentIndex(idx)
            self._on_algo_changed()
            self._jump_to_panel_name("algorithms")
            if self.dataset is not None:
                self._on_run_algorithm()

    # ---- Export, Report Builder, Batch-Run & Pytest Actions ----
    def _on_export_dataset(self) -> None:
        if self.dataset is None:
            if not os_headless():
                QMessageBox.information(self, "No Dataset", "Load or generate a dataset first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Dataset",
            f"{self.dataset.name}.csv",
            "CSV Signals (*.csv);;NumPy Archive (*.npz);;MATLAB (*.mat);;HDF5 (*.h5 *.hdf5)",
        )
        if not path:
            return
        try:
            out = export_dataset(self.dataset, path)
            self.export_panel.record_export_path(out, f"Exported dataset to:\n{out}")
        except Exception as exc:  # noqa: BLE001
            if not os_headless():
                QMessageBox.critical(self, "Export Error", str(exc))

    def _on_export_image(self) -> None:
        if self.last_result is None:
            if not os_headless():
                QMessageBox.information(self, "Nothing to Export", "Run an algorithm or hybrid pipeline first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Reconstruction Image / Plot",
            f"{self.last_result.algorithm_id}_image.png",
            "PNG Image (*.png);;SVG Vector (*.svg);;PDF Document (*.pdf);;Interactive Plotly HTML (*.html);;Image Grid CSV (*.csv);;NumPy (*.npz);;MATLAB (*.mat);;HDF5 (*.h5)",
        )
        if not path:
            return
        try:
            scale = self.export_panel.cb_export_scale.currentText()
            dpi = int(self.export_panel.cb_export_dpi.currentText())
            out = export_reconstruction_output(self.last_result, path, scale=scale, dpi=dpi)
            self.export_panel.record_export_path(out, f"Exported reconstruction output ({scale}, {dpi} DPI) to:\n{out}")
        except Exception as exc:  # noqa: BLE001
            if not os_headless():
                QMessageBox.critical(self, "Export Error", str(exc))

    def _on_export_bundle(self) -> None:
        if self.last_result is None or self.dataset is None:
            if not os_headless():
                QMessageBox.information(self, "Nothing to Export", "Run an algorithm first.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Select Export Directory")
        if not folder:
            return
        out = export_reconstruction_bundle(self.last_result, self.last_metrics, self.dataset, folder)
        # Also save current marker table into the bundle
        df_m = self.marker_table.to_dataframe()
        if not df_m.empty:
            df_m.to_csv(Path(out) / "markers.csv", index=False)
        self.export_panel.record_export_path(out, f"Exported complete experiment bundle to:\n{out}")

    def _on_build_report(self) -> None:
        if self.last_result is None or self.dataset is None:
            if not os_headless():
                QMessageBox.information(self, "Nothing to Report", "Run an algorithm first.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Select Report Output Directory")
        if not folder:
            return
        out = export_reconstruction_bundle(self.last_result, self.last_metrics, self.dataset, folder)
        df_m = self.marker_table.to_dataframe()
        if not df_m.empty:
            df_m.to_csv(Path(out) / "markers.csv", index=False)
            md_p = Path(out) / "REPORT.md"
            md_txt = md_p.read_text(encoding="utf-8")
            cols = [str(c) for c in df_m.columns]
            header = "| " + " | ".join(cols) + " |"
            sep = "|" + "|".join("---" for _ in cols) + "|"
            rows_md = [
                "| " + " | ".join(str(v) for v in row) + " |"
                for row in df_m.itertuples(index=False, name=None)
            ]
            md_txt += "\n\n## Curve Markers\n\n" + "\n".join([header, sep, *rows_md])
            md_p.write_text(md_txt, encoding="utf-8")
        # Generate consolidated PDF report figure
        pdf_path = Path(out) / "REPORT.pdf"
        export_reconstruction_output(
            self.last_result,
            pdf_path,
            scale=self.export_panel.cb_export_scale.currentText(),
            dpi=int(self.export_panel.cb_export_dpi.currentText()),
        )
        self.export_panel.record_export_path(out, f"Built REPORT.md + REPORT.pdf + bundle in:\n{out}")

    def _on_batch_run_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Folder of Measurement Files for Batch Run")
        if not folder:
            return
        in_dir = Path(folder)
        files = sorted(
            p for p in in_dir.iterdir()
            if p.is_file() and (is_touchstone_path(p) or p.suffix.lower() in (".npz", ".mat", ".h5", ".hdf5"))
        )
        if not files:
            if not os_headless():
                QMessageBox.information(self, "No Files", "No Touchstone/NPZ/MAT/HDF5 files found in that folder.")
            return
        aid = self._selected_algo_id()
        domain = self._current_domain()
        ctx = dict(self.context_flags)

        def _task() -> str:
            import pandas as pd

            rows: list[dict[str, Any]] = []
            for p in files:
                ds = load_dataset(p)
                if ds.antenna_positions is None:
                    from mwi_lab.geometry.arrays import make_circular_array

                    ds.antenna_positions = make_circular_array(max(1, ds.n_channels), 0.08)
                if self.registry[aid].manifest.requires_domain == "time" and ds.time_signals is None and ds.n_freq >= 2:
                    ds = sparam_to_time(ds, mode="bandpass", pad_factor=8, keep_complex=True)
                rec = self.experiment_mgr.run_and_record(ds, domain, aid, context=ctx)
                rows.append({"file": p.name, "algorithm": aid, "runtime_s": rec.result.runtime_s, **rec.metrics})
            out_csv = in_dir / f"batch_{aid}_summary.csv"
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            return str(out_csv)

        def _done(out_csv: str) -> None:
            self.export_panel.record_export_path(out_csv, f"Batch run completed ({len(files)} files).\nSummary: {out_csv}")

        self._run_async(
            _task,
            _done,
            f"Batch-running {aid} over {len(files)} files...",
            trigger_widgets=[self.export_panel.btn_batch],
            guard_dataset=False,
        )

    def _on_run_pytest(self) -> None:
        def _task() -> str:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-v"],
                capture_output=True,
                text=True,
                cwd=str(Path(__file__).resolve().parents[3]),
            )
            return f"Exit Code: {proc.returncode}\n\n{proc.stdout}\n{proc.stderr}"

        self._run_async(
            _task,
            lambda txt: self.export_panel.txt_export_log.setPlainText(txt),
            "Running pytest validation suite...",
            trigger_widgets=[self.export_panel.btn_pytest],
            guard_dataset=False,
        )


def launch_gui(argv: Optional[list[str]] = None) -> int:
    log_path = configure_logging()
    install_global_excepthook()
    _log.info("Launching mwi_lab GUI v%s (log: %s)", __version__, log_path)
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(argv or sys.argv)
    win = MWILabMainWindow(initial_theme="dark")
    win.show()
    return app.exec()
