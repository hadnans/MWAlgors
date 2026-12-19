"""PySide6 Desktop Application for Microwave Imaging & Sensing Analysis Laboratory."""

from __future__ import annotations

from typing import Any, Optional, Sequence
import logging
import sys

from PySide6.QtCore import Qt, QThreadPool
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QDockWidget,
    QFileDialog,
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
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.experiments.manager import ExperimentManager
from mwi_lab.gui.dialogs import CommandPaletteDialog, ShortcutsHelpDialog, WelcomeDialog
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
from mwi_lab.gui.session import save_session
from mwi_lab.gui.state import AppState
from mwi_lab.gui.theme import ThemeName, apply_theme, style_plot_widget
from mwi_lab.gui.widgets import SidebarTabsProxy, make_secondary_button, safe_text
from mwi_lab.gui.workers import TaskDispatcher
from mwi_lab.logging_config import configure_logging, get_logger
from mwi_lab.gui.controllers import (
    DataController,
    PreprocessingController,
    AlgorithmsController,
    StudiesController,
    ExportController,
)
from mwi_lab.gui.controllers._common import _log, os_headless  # noqa: F401 - re-exported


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


class MWILabMainWindow(
    DataController, PreprocessingController, AlgorithmsController, StudiesController, ExportController,
    QMainWindow,
):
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

def launch_gui(argv: Optional[list[str]] = None) -> int:
    log_path = configure_logging()
    install_global_excepthook()
    _log.info("Launching mwi_lab GUI v%s (log: %s)", __version__, log_path)
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(argv or sys.argv)
    win = MWILabMainWindow(initial_theme="dark")
    win.show()
    return app.exec()
