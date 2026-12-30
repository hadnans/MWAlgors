"""PySide6 Desktop Application for Microwave Imaging & Sensing Analysis Laboratory."""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence
import html
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QObject, QPoint, QSize, Qt, QThreadPool
from PySide6.QtWidgets import (
    QApplication,
    QToolBar,
    QDockWidget,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from mwi_lab import HAS_TORCH, HAS_XGBOOST, __version__
from mwi_lab.gui import motion
from mwi_lab.gui.paths import remember_dir, start_dir, start_path
from mwi_lab.pipelines.recipe import RecipeRunner, Step
from mwi_lab.preprocessing.reference import has_subtraction
from mwi_lab.algorithms.registry import RegisteredAlgorithm, build_algorithm_registry
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.core.scan_check import check_scan
from mwi_lab.core.validation import validate_dataset
from mwi_lab.experiments.manager import ExperimentManager
from mwi_lab.gui.command_palette import Command, CommandPaletteDialog
from mwi_lab.gui.dialogs import AboutDialog, ShortcutsHelpDialog, WelcomeDialog
from mwi_lab.gui.shell.next_step import NextStepBar, next_step
from mwi_lab.pipelines.guidance import diagnose
from mwi_lab.gui.shell import (
    WORKSPACES,
    ActionRegistry,
    CATEGORY_ORDER,
    CommandBar,
    DEFAULT_ACTIONS,
    HomePage,
    LayoutStore,
    PropertyInspector,
    SuiteStatusBar,
    Toast,
    WorkflowStepper,
    all_pages,
    workspace_of_page,
    compute_steps,
    build_central_widget,
    build_shell,
    workspace_goto_handlers,
)
from mwi_lab.gui.errors import action_text, explain_error, install_global_excepthook, report_exception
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
from mwi_lab.gui.panels.algorithms_panel import METRIC_CARDS
from mwi_lab.gui.plotting import MarkerPlotWidget, MarkerTableWidget, format_si
from mwi_lab.gui.project import HistoryView, ProblemsView, ProjectExplorer, ProjectModel
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.gui.autosave import Autosave
from mwi_lab.gui.session import save_session, session_payload
from mwi_lab.gui.panels.workbench_panel import WorkbenchPanel
from mwi_lab.gui.picture_strip import PictureStrip
from mwi_lab.gui.spot_views import FocusView, PathsView, SpotsView
from mwi_lab.gui.state import AppState
from mwi_lab.gui.shell.plot_toolbar import PlotToolbar
from mwi_lab.gui.theme import ThemeName, apply_plot_theme_everywhere, apply_theme, color, set_icon, style_window
from mwi_lab.gui.keys import enter_runs, note_run_time
from mwi_lab.gui.widgets import FindingsList, make_secondary_button, safe_text
from mwi_lab.gui.workers import TaskDispatcher
from mwi_lab.logging_config import configure_logging, get_logger
from mwi_lab.gui.controllers import (
    DataController,
    PreprocessingController,
    AlgorithmsController,
    StudiesController,
    ExportController,
    WorkbenchController,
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
    WorkbenchController, QMainWindow,
):
    """Main desktop window coordinating sidebar navigation, dockable inspector/console, workers, and shared state."""

    raw_dataset = _state_property("raw_dataset")
    dataset = _state_property("dataset")
    dataset_undo_stack = _state_property("undo_stack")
    last_result = _state_property("last_result")
    last_metrics = _state_property("last_metrics")
    context_flags = _state_property("context_flags")

    def __init__(
        self, initial_theme: ThemeName = "dark", on_progress: Optional[Callable[[str, float], None]] = None
    ) -> None:
        super().__init__()
        step = on_progress or (lambda _message, _fraction: None)  # the loading screen, see startup.py
        step("Applying theme", 0.0)
        self.setWindowTitle(f"mwi_lab v{__version__} — Microwave Imaging & Sensing Analysis Laboratory")
        self.setMinimumSize(960, 540)  # must fit a 1920x1080 display at 150 % scaling (1280x672 usable)
        self._resize_to_default()
        self.setAcceptDrops(True)

        self.current_theme: ThemeName = initial_theme
        app = QApplication.instance()
        if isinstance(app, QApplication):
            apply_theme(app, self.current_theme)
        style_window(self)

        self.thread_pool = QThreadPool.globalInstance()
        self.state = AppState(self)
        self.tasks = TaskDispatcher(self.thread_pool, self)
        step("Finding algorithms", 0.1)
        self.registry: dict[str, RegisteredAlgorithm] = build_algorithm_registry()
        self.experiment_mgr = ExperimentManager(self.registry)
        self.recipe_runner = RecipeRunner(self.registry)
        self.state.rebuild = lambda steps: self.recipe_runner.run(self.state.raw_dataset, steps, self.state.step_data)
        self._algo_cache: dict[tuple[str, str, str, str], Any] = {}
        self._active_algo_task_id: Optional[int] = None
        self._active_opt_task_id: Optional[int] = None
        self._validation_cache: tuple[int, str] = (-1, "")
        self._findings_cache: tuple[int, list[tuple[str, str]]] = (-1, [])
        self._stale_pages: set[Any] = set()  # pages that still show the data from before the last change

        self._dataset_dependent_buttons: list[QPushButton] = []
        self._result_dependent_buttons: list[QPushButton] = []

        step(f"Building panels for {len(self.registry)} algorithms", 0.2)
        self._build_panels()
        step("Arranging the workspace", 0.6)
        self._build_shell()
        self._bind_workspace_handlers()
        self._build_menu_bar()
        self._build_command_bar()
        self._build_docks()
        self._build_status_bar()
        # Every dock open leaves a laptop screen about 340 px for the page itself.
        self.apply_layout_preset("standard")
        self._restore_layout()
        if self.dataset is None:
            self.shell.activity_bar.workspace_requested.emit("home")

        step("Preparing algorithm settings", 0.8)
        self.algorithms_panel.populate_registry(self.registry)
        self.psf_panel.populate_registry(self.registry)
        self._on_algo_changed()
        self._update_dataset_buttons(False)
        self._update_result_buttons(False)
        self.action_registry.refresh_enabled(self._capability_flags())

        self.state.dataset_changed.connect(lambda _ds: self._refresh_all_views())
        self.state.dataset_changed.connect(lambda *_: self.action_registry.refresh_enabled(self._capability_flags()))
        self.state.result_changed.connect(lambda *_: self.action_registry.refresh_enabled(self._capability_flags()))
        self.state.status_message.connect(self.lbl_status_msg.setText)
        self.state.result_changed.connect(self._on_result_changed)
        self.tasks.task_progress.connect(lambda _tid, pct, _msg: self.status_bar.set_progress(pct))
        self.state.dataset_changed.connect(lambda *_: self._update_window_title())
        for sig in (self.state.dataset_changed, self.state.result_changed):
            sig.connect(lambda *_: self.setWindowModified(True))
        self._update_window_title()
        self.setWindowModified(False)
        self.tasks.task_started.connect(lambda *_: self._refresh_task_table())
        self.tasks.task_progress.connect(lambda *_: self._refresh_task_table())
        self.tasks.task_finished.connect(lambda *_: self._refresh_task_table())
        self.tasks.task_finished.connect(lambda *_: self.action_registry.refresh_enabled(self._capability_flags()))

        self.state.dataset_changed.connect(lambda *_: self._run_if_live())
        self.tasks.task_finished.connect(lambda *_: self._release_workbench())
        for sig in (self.tasks.task_started, self.tasks.task_finished, self.state.result_changed):
            sig.connect(lambda *_: self._refresh_run_bar())
        self.state.dataset_changed.connect(lambda *_: self._refresh_stepper())
        self.state.result_changed.connect(lambda *_: self._refresh_stepper())
        self.state.history_changed.connect(self._refresh_stepper)
        self.tasks.task_finished.connect(lambda *_: self._refresh_stepper())
        self.state.dataset_changed.connect(lambda *_: self.home_page.refresh_recent(self.state.recent_files))
        self.shell.activity_bar.workspace_requested.connect(
            lambda *_: self.home_page.refresh_recent(self.state.recent_files)
        )
        self.state.recent_changed.connect(lambda: self.home_page.refresh_recent(self.state.recent_files))
        self.state.recent_changed.connect(lambda: self.data_panel.set_recent_files(self.state.recent_files))
        self.home_page.refresh_recent(self.state.recent_files)
        self.data_panel.set_recent_files(self.state.recent_files)
        self._refresh_stepper()
        self._page_plots = {page: page.findChildren(pg.PlotWidget) for page in self._page_jobs()}
        for page in self._page_plots:
            page.installEventFilter(self)

        step("Almost ready", 1.0)
        apply_plot_theme_everywhere(self, self.current_theme)
        self._wire_cursor_status()
        self._setup_autosave()
        _log.info("Main window initialised (%d panels)", self.tabs.count())

    # ---- Shell, Menu, Command Bar, Shortcuts, Docks & Status Bar ----
    def _build_panels(self) -> None:
        """Construct the Workbench and the 15 older panels. `_build_shell` re-hosts them into workspace document tabs."""
        go_data = lambda: self.tabs.setCurrentIndex(0)

        self.home_page = HomePage(
            on_open_file=self._on_load_single_file,
            on_open_folder=self._on_assemble_s2p_folder,
            on_open_session=self._on_load_session,
            on_demo_point=self._on_generate_point_scatterer,
            on_demo_2d=self._on_generate_2d_phantom,
            on_demo_tissue=self._on_generate_tissue_phantom,
            on_open_recent=self._open_path,
            on_show_step=self._goto_page,
            on_tutorial=self._on_open_tutorial,
            on_quick_image=self._on_quick_image,
        )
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
        self.sparam_panel.analysis.compare_requested.connect(self._on_compare_antennas)
        self.validation_panel = ValidationPanel(on_go_to_data=go_data, on_jump_panel=self._jump_to_panel_name)
        self.tissue_panel = TissuePanel(
            self.state,
            on_use_background=self._on_use_background_medium,
            on_compensate=self._on_compensate_dispersion,
            on_apply_setup=self._on_apply_measurement_setup,
            on_measure_medium=self._on_measure_medium,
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
            on_load_empty_ref=self._on_load_empty_reference_s2p,
            on_go_to_data=go_data,
            on_conditioning_update=self._on_conditioning_update,
            on_conditioning_apply=self._on_conditioning_apply,
        )
        self.dsp_panel = DSPToolboxPanel(on_apply_to_dataset=self._on_commit_dsp, on_go_to_data=go_data)
        self.geometry_panel = GeometryPanel(
            on_apply_array=self._on_apply_array,
            on_apply_antenna_subset=self._on_apply_antenna_subset,
            on_remap_file_pairs=self._on_remap_file_pairs,
            on_expand_channels=self._on_expand_channels,
            on_apply_preset=self._on_apply_setup_preset,
        )
        self.algorithms_panel = AlgorithmsPanel(
            on_algo_changed=self._on_algo_changed,
            on_run_algorithm=self._on_run_algorithm,
            on_scale_changed=self._redraw_image,
            on_cancel_algorithm=self._on_cancel_algorithm,
            on_auto_prepare_time=self._on_auto_prepare_time_domain,
        )
        self.algorithms_panel.bandwidth.band_changed.connect(self._on_band_changed)
        self.tissue_panel.sp_maxgain.valueChanged.connect(lambda *_: self._refresh_dispersion())
        from mwi_lab.gui.panels.psf_panel import PSFPanel

        self.psf_panel = PSFPanel(
            get_context=lambda: (self.registry, self.dataset, self._current_domain()),
            run_async=self._run_async,
            get_last_result=lambda: self.last_result,
        )
        for button in (self.psf_panel.btn_compute, self.dsp_panel.btn_tf_run, self.dsp_panel.btn_fid_run,
                       self.tissue_panel.btn_calc_layers, self.tissue_panel.btn_depth):
            enter_runs(button)
        self.state.dataset_changed.connect(self.psf_panel.clear_old_results)
        self.algorithms_panel.psf_requested.connect(self._on_open_psf)
        self.algorithms_panel.fix_requested.connect(self._on_next_step)
        self.algorithms_panel.details_requested.connect(self._on_show_algorithm_details)
        self.algorithms_panel.set_next_step_provider(self._next_step_options, self._on_run_next_algorithm)
        self.algorithms_panel.btn_popout_result.clicked.connect(lambda: self._on_popout_result_window())
        self.pipelines_panel = PipelinesPanel(
            on_validate=self._on_validate_pipeline,
            on_run=self._on_run_pipeline,
            on_save=self._on_save_pipeline,
            registry=self.registry,
            on_check=self._check_pipeline,
            on_chain_run=self._on_chain_run,
            on_chain_undo=self._on_chain_undo,
            on_chain_reset=self._on_chain_reset,
            on_chain_to_editor=self._on_chain_to_editor,
        )
        self.comparison_panel = ComparisonPanel(
            on_compare=self._on_compare_runs,
            on_channel_reduction=self._on_run_channel_reduction,
            on_multi_compare=self._on_run_multi_compare,
            on_open_run=self._on_open_run_window,
            registry=self.registry,
            on_multi_cancel=self._on_cancel_multi_compare,
        )
        self.algorithms_panel.strip = PictureStrip(
            on_show=lambda rec: self.algorithms_panel.redraw_image(rec.result),
            on_pins=lambda recs: self.comparison_panel.show_multi_comparison(
                recs, db_floor=self.algorithms_panel.sp_db_floor.value()),
        )
        self.algorithms_panel.picture_row.addWidget(self.algorithms_panel.strip)
        self.algorithms_panel.btn_report.clicked.connect(lambda *_: self._on_picture_report())
        picture = self.algorithms_panel.img_view
        self.paths_view = PathsView(picture)
        self.spots_view = SpotsView(self._on_pick_spot)
        self.focus_view = FocusView(self._on_use_focus)
        tabs = self.algorithms_panel.result_tabs
        for view, title in ((self.spots_view, "Spots"), (self.paths_view, "Paths at a spot"), (self.focus_view, "Focus")):
            tabs.addTab(view, title)
        tabs.currentChanged.connect(lambda i: tabs.widget(i) is self.focus_view and self._refresh_focus())
        picture.glw.scene().sigMouseClicked.connect(self._on_picture_click)
        self.comparison_panel.benchmark_view.run_requested.connect(self._on_run_quick_benchmark)
        self.comparison_panel.benchmark_view.stop_requested.connect(self._on_stop_benchmark)
        self.optimization_panel = OptimizationPanel(
            on_run_opt=self._on_run_opt,
            on_stop_opt=self._on_stop_opt,
            on_apply_best=self._on_apply_best_opt,
        )
        self.optimization_panel.run_best = self._on_run_algorithm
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
            on_lab_report=self._on_export_lab_report,
        )

        self.workbench_panel = WorkbenchPanel(
            on_edit=self._on_recipe_edit,
            on_run=self._on_run_algorithm,
            on_cancel=self._on_cancel_algorithm,
            on_algorithm=self._on_workbench_algorithm,
            on_params=self._on_workbench_params,
            on_preview=self._on_workbench_preview,
            on_load_empty=self._on_load_empty_reference_s2p,
            on_fix=self._on_next_step,
            on_go_to_data=go_data,
            on_live=self._on_live_run,
        )
        self.workbench_panel.set_ops(self.recipe_runner.ops)
        self.workbench_panel.set_algorithms(
            [(aid, e.manifest.name) for aid, e in self.registry.items() if e.kind == "image"]
        )
        self.workbench_panel.sp_floor.valueChanged.connect(self.algorithms_panel.sp_db_floor.setValue)
        self.workbench_panel.sl_slice.valueChanged.connect(self.algorithms_panel.sl_slice.setValue)
        self.algorithms_panel.image_drawn.connect(self._on_image_drawn)

        # Compatibility aliases for existing tests & direct callers
        self.tbl_validation = self.validation_panel.tbl_validation
        self.txt_edu = self.algorithms_panel.txt_edu
        self.txt_pipeline_log = self.pipelines_panel.txt_pipeline_log
        self.txt_rec = self.recommender_panel.txt_rec

        for widget in (
            self.data_panel, self.sparam_panel, self.validation_panel, self.tissue_panel,
            self.preprocessing_panel, self.dsp_panel, self.geometry_panel, self.algorithms_panel,
            self.psf_panel, self.pipelines_panel, self.comparison_panel, self.optimization_panel,
            self.mldl_panel, self.recommender_panel, self.export_panel,
        ):
            if hasattr(widget, "dataset_buttons"):
                self._dataset_dependent_buttons.extend(getattr(widget, "dataset_buttons"))
            if hasattr(widget, "result_buttons"):
                self._result_dependent_buttons.extend(getattr(widget, "result_buttons"))

    def _build_shell(self) -> None:
        """Activity bar + per-workspace document tabs (Phase 3), replacing the
        old flat `QListWidget` sidebar + `QStackedWidget`."""
        self.shell = build_shell(self, WORKSPACES)
        self.tabs = self.shell.tabs_proxy
        self.stack = self.shell.legacy_stack
        self.setCentralWidget(build_central_widget(self.shell))
        self.shell.activity_bar.workspace_requested.connect(self._on_workspace_activated)

    def _on_all_tools(self, all_tools: bool) -> None:
        """Simple / All tools, remembered. Every page stays reachable from the command palette."""
        LayoutStore().set_simple_mode(not all_tools)
        self.shell.activity_bar.set_simple(not all_tools, self.shell.current_workspace)

    def _on_workspace_activated(self, workspace_id: str) -> None:
        self._sync_page_bars(workspace_id)
        if hasattr(self, "command_bar"):
            self.command_bar.set_workspace(workspace_id)

    def _bind_workspace_handlers(self) -> None:
        """Give every `window.workspace.<id>` action a window method to call,
        before `_build_menu_bar` builds the `ActionRegistry` that needs it."""
        for method_name, workspace_id in workspace_goto_handlers().items():
            setattr(
                self,
                method_name,
                lambda _checked=False, wid=workspace_id: self.shell.activity_bar.workspace_requested.emit(wid),
            )

    def _build_menu_bar(self) -> None:
        self.action_registry = ActionRegistry(self, DEFAULT_ACTIONS)
        menubar = self.menuBar()

        for category in CATEGORY_ORDER:
            menu = menubar.addMenu(f"&{category}")
            for action in self.action_registry.by_category(category):
                menu.addAction(action)
                self.addAction(action)  # keep shortcuts active window-wide
            if category == "View":
                self._view_menu = menu

            elif category == "Help":
                self._help_menu = menu

        self.act_toggle_theme = self.action_registry.qaction("view.toggle_theme")
        rail = self.shell.activity_bar
        for button, menu in ((rail.btn_settings, self._view_menu), (rail.btn_help, self._help_menu)):
            button.clicked.connect(
                lambda _checked=False, b=button, m=menu: m.popup(
                    b.mapToGlobal(b.rect().topRight()) - QPoint(-6, m.sizeHint().height() - b.height())
                )
            )

    def _build_command_bar(self) -> None:
        self.command_bar = CommandBar(
            self.action_registry, self._on_open_command_palette, self._on_toggle_theme, self,
            on_toggle_inspector=self._on_toggle_inspector,
            on_undo=self._on_undo_step,
            on_redo=self._on_redo_step,
            on_reset_raw=self._on_reset_raw,
            on_unload_file=self._on_clear_uploaded_file,
            on_tutorial=self._on_open_tutorial,
        )
        self._sync_theme_controls()
        self.state.history_changed.connect(self._sync_history_buttons)
        self.state.dataset_changed.connect(lambda *_: self._sync_history_buttons())
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, self.command_bar)
        # Compatibility aliases: these used to be the top bar's own labels.
        self.lbl_top_dataset = self.command_bar.lbl_dataset
        self.lbl_top_pipeline = self.command_bar.lbl_pipeline
        self.shell.activity_bar.workspace_requested.emit("data")
        self.command_bar.btn_all_tools.toggled.connect(self._on_all_tools)
        self.command_bar.btn_all_tools.setChecked(not LayoutStore().simple_mode())

        # Workflow stepper: second toolbar row under the command bar (View > Workflow Stepper).
        self.addToolBarBreak(Qt.ToolBarArea.TopToolBarArea)
        self.stepper = WorkflowStepper()
        self.stepper.step_requested.connect(self._goto_page)
        self.stepper_toolbar = QToolBar("Workflow Stepper", self)
        self.stepper_toolbar.setObjectName("WorkflowStepperToolbar")
        self.stepper_toolbar.setMovable(False)
        self.stepper_toolbar.addWidget(self.stepper)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, self.stepper_toolbar)
        self._view_menu.addAction(self.stepper_toolbar.toggleViewAction())

        # One row: the steps on the left, the sentence and its button on the right.
        self.next_step_bar = NextStepBar(self._on_next_step)
        self.next_step_toolbar = QToolBar("Next Step", self)
        self.next_step_toolbar.setObjectName("NextStepToolbar")
        self.next_step_toolbar.setMovable(False)
        # A widget inside a toolbar is shown or hidden through the action that holds it.
        self.next_step_bar.holder = self.next_step_toolbar.addWidget(self.next_step_bar)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, self.next_step_toolbar)
        self._view_menu.addAction(self.next_step_toolbar.toggleViewAction())

    def _on_picture_click(self, ev: Any) -> None:
        view = self.algorithms_panel.img_view
        box = view.plot_img.vb
        if self.dataset is None or view._data is None or not box.sceneBoundingRect().contains(ev.scenePos()):
            return
        at = box.mapSceneToView(ev.scenePos())
        self.paths_view.show_spot(self.dataset, at.x(), at.y())

    def _on_pick_spot(self, x_m: float, y_m: float) -> None:
        if self.dataset is not None:
            self.paths_view.show_spot(self.dataset, x_m, y_m)
            self.algorithms_panel.result_tabs.setCurrentWidget(self.paths_view)

    def _refresh_focus(self) -> None:
        self.focus_view.set_scan(self.dataset, self._current_domain())

    def _on_show_focus(self) -> None:
        self._goto_page("imaging.algorithms")
        self.algorithms_panel.result_tabs.setCurrentWidget(self.focus_view)
        self._refresh_focus()

    def _on_use_focus(self, eps_r: float) -> None:
        self._apply_steps(Step("medium", {"er": float(eps_r)}))
        self.dataset.metadata["eps_confirmed"] = True
        self.state.status_message.emit(f"Medium set to εr = {eps_r:.2f}. Run the algorithm again.")
        self._refresh_stepper()

    def _on_next_step(self, target: str) -> None:
        if "." in target:
            self._goto_page(target)
        elif target:
            getattr(self, target)()

    def _on_result_changed(self, result: Any) -> None:
        """Drop the image of the previous data when the result is cleared."""
        if result is not None:
            return
        self.algorithms_panel.clear_result()
        self._update_result_buttons(False)

    def _goto_page(self, page_id: str) -> None:
        """Jump to a page by its `PageSpec.id` (stepper chips, Home guide)."""
        for page in all_pages():
            if page.id == page_id:
                if page.legacy_index < 0:  # not one of the 15 numbered pages
                    self.shell.activity_bar.workspace_requested.emit(workspace_of_page(page_id))
                else:
                    self.tabs.setCurrentIndex(page.legacy_index)
                return

    def _validation_worst(self) -> str:
        ds = self.state.dataset
        if ds is None:
            return ""
        gen = self.state.generation
        if self._validation_cache[0] != gen:
            self._validation_cache = (gen, str(validate_dataset(ds).overall_status))
        return self._validation_cache[1]

    def _scan_findings(self) -> list[tuple[str, str]]:
        """What the scan check found about the active data, worked out once per change."""
        ds, gen = self.state.dataset, self.state.generation
        if self._findings_cache[0] != gen:
            self._findings_cache = (gen, check_scan(ds) if ds is not None else [])
        return self._findings_cache[1]

    def _refresh_stepper(self) -> None:
        ds = self.state.dataset
        has_array = ds is not None and ds.antenna_positions is not None
        stale = self.state.result_is_stale()
        self.algorithms_panel.set_stale(stale)
        self.workbench_panel.set_stale(stale or (self._settings_dirty and self.last_result is not None))
        steps = compute_steps(
            self.state, has_array, len(self.experiment_mgr.records), self._validation_worst(), stale
        )
        self.stepper.set_steps(steps)
        records = ((ds.metadata or {}).get("file_records") or []) if ds is not None else []
        bad = [str(r.get("filename", "")) for r in records if str(r.get("cable_status") or "OK") != "OK"]
        content = next_step(self.state, has_array, self._validation_worst(), bad, stale, self._scan_findings())
        # "Why?" beside the grade and the next-step bar read the same list, so the two never disagree.
        result = self.state.last_result
        grade = ((result.metadata or {}).get("evidence") or {}).get("grade") if result is not None else None
        reasons = diagnose(ds, result) if result is not None else []
        for view in (self.algorithms_panel.img_view, self.workbench_panel.img_view):
            view.set_reasons(reasons, self._on_next_step)
        if reasons and grade in ("weak", "not supported") and not stale and not bad:
            content = reasons[0][1:]
        self.next_step_bar.set_content(content)
        self.spots_view.show_result(result)

    def _build_status_bar(self) -> None:
        self.status_bar = SuiteStatusBar(self)
        self.setStatusBar(self.status_bar)
        # Compatibility aliases (Section 3 / existing callers).
        self.lbl_status_msg = self.status_bar.lbl_status_msg
        self.lbl_sb_cursor = self.status_bar.lbl_sb_cursor
        self.lbl_sb_dataset = self.status_bar.lbl_sb_dataset
        self.lbl_sb_ports = self.status_bar.lbl_sb_ports
        self.lbl_sb_freq = self.status_bar.lbl_sb_freq
        self.lbl_sb_compute = self.status_bar.lbl_sb_compute
        self.lbl_sb_ml = self.status_bar.lbl_sb_ml
        self.progress_bar = self.status_bar.progress_bar

    def _sync_history_buttons(self) -> None:
        cb = getattr(self, "command_bar", None)
        if cb is None:
            return
        if getattr(cb, "btn_undo", None) is not None:
            cb.btn_undo.setEnabled(bool(self.state.undo_stack))
        if getattr(cb, "btn_redo", None) is not None:
            cb.btn_redo.setEnabled(bool(self.state.redo_stack))
        if getattr(cb, "btn_reset_raw", None) is not None:
            cb.btn_reset_raw.setEnabled(self.state.raw_dataset is not None)
        if getattr(cb, "btn_unload_file", None) is not None:
            cb.btn_unload_file.setEnabled(self.state.dataset is not None)

    def _on_clear_uploaded_file(self) -> None:
        if self.state.clear_dataset():
            self.state.status_message.emit("Unloaded active dataset (press Undo / Ctrl+Z to restore).")

    def _on_show_algorithm_details(self) -> None:
        """Open the right-hand panel on what the selected algorithm does and needs."""
        self.dock_properties.show()
        self.dock_properties.raise_()
        self.right_tabs.setCurrentWidget(self.property_inspector)
        self._sync_properties()

    def _on_toggle_inspector(self) -> None:
        if getattr(self, "dock_properties", None) is not None:
            self.dock_properties.setVisible(not self.dock_properties.isVisible())

    def apply_layout_preset(self, preset: str) -> None:
        """Apply a dock layout preset: 'focus' | 'standard' | 'full'."""
        if preset == "focus":
            self.dock_project.hide()
            self.dock_properties.hide()
            self.dock_console.hide()
            self.stepper_toolbar.hide()
        elif preset == "standard":
            self.dock_project.hide()
            self.dock_properties.show()
            self.dock_console.hide()
            self.stepper_toolbar.show()
            self.resizeDocks([self.dock_properties], [320], Qt.Orientation.Horizontal)
        else:
            self.dock_project.show()
            self.dock_properties.show()
            self.dock_console.show()
            self.stepper_toolbar.show()
            self.resizeDocks([self.dock_project], [220], Qt.Orientation.Horizontal)
            self.resizeDocks([self.dock_properties], [320], Qt.Orientation.Horizontal)
            self.resizeDocks([self.dock_console], [150], Qt.Orientation.Vertical)

    def _update_window_title(self) -> None:
        ds = self.state.dataset
        name = ds.name if ds is not None else "no dataset"
        self.setWindowTitle(f"mwi_lab \u2014 {name}[*]")

    def _build_docks(self) -> None:
        # Left Dock: Project Explorer (Phase 4)
        self.dock_project = QDockWidget(safe_text("Project"), self)
        self.dock_project.setObjectName("dock_project")
        self.dock_project.setMinimumWidth(200)
        self.dock_project.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea)
        self.project_model = ProjectModel(
            self.state, lambda: self.experiment_mgr.records, self._all_marker_plots, self
        )
        self.project_explorer = ProjectExplorer(
            self.state,
            self.project_model,
            on_open_result=self._on_open_project_result,
            on_export=self._on_project_export,
            on_delete_result=self._on_delete_project_result,
            confirm=lambda text: os_headless() or self._confirm_dialog("Project", text),
        )
        self.dock_project.setWidget(self.project_explorer)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.dock_project)

        # Right Dock: Properties (Phase 5) + Markers (alias: dock_inspector)
        self.dock_properties = QDockWidget(safe_text("Properties & Markers"), self)
        self.dock_properties.setObjectName("dock_properties")
        self.dock_properties.setMinimumWidth(240)
        self.dock_properties.setAllowedAreas(Qt.DockWidgetArea.RightDockWidgetArea | Qt.DockWidgetArea.LeftDockWidgetArea)
        self.dock_inspector = self.dock_properties  # compatibility alias (Section 3 / pre-Phase-3 name)

        right_tabs = QTabWidget()

        self.property_inspector = PropertyInspector(self._properties_summary)
        self.state.dataset_changed.connect(lambda *_: self.property_inspector.refresh_summary())
        self.state.result_changed.connect(lambda *_: self.property_inspector.refresh_summary())
        self.shell.activity_bar.workspace_requested.connect(lambda *_: self._sync_properties())
        for tabs in self.shell.tab_widgets.values():
            tabs.currentChanged.connect(lambda *_: self._sync_properties())
            tabs.currentChanged.connect(lambda *_: self._sync_page_bars(self.shell.current_workspace))

        markers_w = QWidget()
        markers_l = QVBoxLayout(markers_w)
        markers_l.setContentsMargins(6, 6, 6, 6)

        self.marker_table = MarkerTableWidget()
        for name, plt in self._all_marker_plots().items():
            self.marker_table.track(plt, name)

        btn_row = QHBoxLayout()
        btn_cp = make_secondary_button("Copy CSV", "Copy marker table to clipboard.", self.marker_table.copy_to_clipboard)
        btn_sv = make_secondary_button("Export CSV...", "Save marker table as CSV.", self.marker_table.export_csv)
        btn_row.addStretch(1)
        btn_row.addWidget(btn_cp)
        btn_row.addWidget(btn_sv)

        markers_l.addWidget(QLabel("Active Plot Markers (Cross-Plot Readout):"))
        markers_l.addWidget(self.marker_table, 1)
        markers_l.addLayout(btn_row)

        right_tabs.addTab(self.property_inspector, "Properties")
        self.right_tabs = right_tabs
        right_tabs.addTab(markers_w, "Markers")
        self.dock_properties.setWidget(right_tabs)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock_properties)

        # Bottom Dock: Console, Tasks, Problems (Phase 4), History (Phase 4)
        self.dock_console = QDockWidget(safe_text("Console, Tasks & History"), self)
        self.dock_console.setObjectName("dock_console")
        self.dock_console.setAllowedAreas(Qt.DockWidgetArea.BottomDockWidgetArea)
        con_tabs = QTabWidget()

        self.txt_console_log = QPlainTextEdit()
        self.txt_console_log.setReadOnly(True)
        self.txt_console_log.setMaximumBlockCount(500)

        task_w = QWidget()
        task_l = QVBoxLayout(task_w)
        task_l.setContentsMargins(4, 4, 4, 4)
        self.tbl_tasks = QTableWidget(0, 6)
        self.tbl_tasks.setHorizontalHeaderLabels(["ID", "Task", "Status", "Progress", "Duration", ""])
        self.tbl_tasks.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        btn_cancel_all = make_secondary_button("Cancel All Active Tasks", slot=self.tasks.cancel_all)
        task_l.addWidget(self.tbl_tasks)
        task_l.addWidget(btn_cancel_all, 0, Qt.AlignmentFlag.AlignRight)

        self.problems_view = ProblemsView(self.state, self.validation_panel._on_row_clicked)
        self.history_view = HistoryView(self.state)

        con_tabs.addTab(self.txt_console_log, "Console")
        con_tabs.addTab(task_w, "Tasks")
        con_tabs.addTab(self.problems_view, "Problems")
        con_tabs.addTab(self.history_view, "History")
        self.dock_console.setWidget(con_tabs)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.dock_console)

        # All docks visible by default (Phase 3 target layout, Section 4.1).
        self.resizeDocks([self.dock_project], [220], Qt.Orientation.Horizontal)
        self.resizeDocks([self.dock_properties], [340], Qt.Orientation.Horizontal)
        self.resizeDocks([self.dock_console], [160], Qt.Orientation.Vertical)

        self.setCorner(Qt.Corner.BottomLeftCorner, Qt.DockWidgetArea.LeftDockWidgetArea)
        self.setCorner(Qt.Corner.BottomRightCorner, Qt.DockWidgetArea.RightDockWidgetArea)
        self._view_menu.addSeparator()
        self._view_menu.addAction(self.dock_project.toggleViewAction())
        self._view_menu.addAction(self.dock_properties.toggleViewAction())
        self._view_menu.addAction(self.dock_console.toggleViewAction())
        layout_menu = self._view_menu.addMenu("Layout Presets")
        act_focus = layout_menu.addAction("Focus / Zen (Hide / Show Docks)", self._on_toggle_focus_layout)
        act_focus.setShortcut("Ctrl+Shift+F")
        self.addAction(act_focus)
        layout_menu.addAction("Standard (Properties Only)", lambda: self.apply_layout_preset("standard"))
        layout_menu.addAction("Full Lab (All Docks)", lambda: self.apply_layout_preset("full"))
        if getattr(self.command_bar, "btn_inspector", None) is not None:
            self.dock_properties.visibilityChanged.connect(self.command_bar.btn_inspector.setChecked)

        self._qt_log_handler = _QtLogHandler(self._append_console_log)
        self._qt_log_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S"))
        logging.getLogger("mwi_lab").addHandler(self._qt_log_handler)
        self._sync_properties()

    def _sync_properties(self) -> None:
        """Show the active page's parameter form (or the project summary) in the properties dock."""
        tabs = self.shell.tab_widgets.get(self.shell.current_workspace)
        self.property_inspector.show_page(tabs.currentWidget() if tabs is not None else None)

    def _properties_summary(self) -> str:
        """What is loaded and the last image with its figures, for pages without settings of their own."""
        ds = self.state.dataset
        if ds is None:
            return "Nothing is loaded yet. Open a scan or make a simulated one on the Data page."
        scan = [("Name", ds.name)]
        if ds.S is not None:
            scan.append(("Antennas", f"{ds.S.shape[0]} send, {ds.S.shape[1]} receive"))
            scan.append(("Antenna pairs", str(ds.n_channels)))
        if ds.frequencies is not None and ds.frequencies.size:
            scan.append(("Band", f"{ds.frequencies[0] / 1e9:.4g} to {ds.frequencies[-1] / 1e9:.4g} GHz"))
            scan.append(("Frequencies", str(ds.frequencies.size)))
        if ds.time is not None and ds.time.size:
            scan.append(("Time signals", f"{ds.time[0] * 1e9:.3g} to {ds.time[-1] * 1e9:.3g} ns"))
        scan.append(("Background εr", f"{ds.permittivity_bg:.3g}"))
        groups = [("Scan", scan)]
        if self.state.last_result is not None:
            image = [("Algorithm", self.state.last_result.algorithm_name)]
            known: dict[str, Any] = {}
            for key, value in (self.state.last_metrics or {}).items():
                known.update(value if isinstance(value, dict) else {key: value})
            for key, name, unit, scale in METRIC_CARDS:
                value = known.get(key)
                if isinstance(value, (int, float)) and np.isfinite(value):
                    image.append((name, format_si(float(value) * scale, unit)))
            groups.append(("Last image", image))
        muted = color("text_muted")
        rows = []
        for title, pairs in groups:
            rows.append(f"<tr><td colspan='2' style='padding:10px 0 4px 0'><b>{title}</b></td></tr>")
            rows += [f"<tr><td style='color:{muted}; padding:2px 14px 2px 0'>{html.escape(name)}</td><td style='padding:2px 0'>"
                     f"{html.escape(str(value))}</td></tr>" for name, value in pairs]
        return f"<table cellspacing='0'>{''.join(rows)}</table>"

    def _confirm_dialog(self, title: str, text: str) -> bool:
        return QMessageBox.question(self, title, text) == QMessageBox.StandardButton.Yes

    def _on_open_project_result(self, rec: Any) -> None:
        """Project explorer: show a stored result in Imaging > Algorithms."""
        if self.dataset is not None:
            self._apply_algo_record(rec, self.dataset)
        self.tabs.setCurrentIndex(self.stack.indexOf(self.algorithms_panel))

    def _on_project_export(self, kind: str) -> None:
        if kind == "result":
            self._on_export_image()
        else:
            self._on_export_dataset()

    def _on_delete_project_result(self, rec: Any) -> None:
        if rec in self.experiment_mgr.records:
            self.experiment_mgr.records.remove(rec)
        for key in [k for k, v in self._algo_cache.items() if v is rec]:
            del self._algo_cache[key]
        self.comparison_panel.refresh_history(self.experiment_mgr.records)

    def _on_reset_layout(self) -> None:
        """`view.reset_layout`: restore default dock areas, sizes and visibility."""
        for dock, area in (
            (self.dock_project, Qt.DockWidgetArea.LeftDockWidgetArea),
            (self.dock_properties, Qt.DockWidgetArea.RightDockWidgetArea),
            (self.dock_console, Qt.DockWidgetArea.BottomDockWidgetArea),
        ):
            dock.setFloating(False)
            self.addDockWidget(area, dock)
            dock.setVisible(True)
        self.resizeDocks([self.dock_project], [220], Qt.Orientation.Horizontal)
        self.resizeDocks([self.dock_properties], [340], Qt.Orientation.Horizontal)
        self.resizeDocks([self.dock_console], [160], Qt.Orientation.Vertical)
        self._resize_to_default()

    def _resize_to_default(self) -> None:
        """Default window size, limited to the usable screen so the title bar stays reachable."""
        size = QSize(1420, 880)
        screen = self.screen()
        if screen is not None and not os_headless():
            size = size.boundedTo(screen.availableSize() - QSize(16, 48))  # window frame
        self.resize(size)

    def _on_toggle_focus_layout(self) -> None:
        """Hide all docks, or bring the standard layout back when they are already hidden."""
        docks = (self.dock_project, self.dock_properties, self.dock_console)
        self.apply_layout_preset("standard" if all(d.isHidden() for d in docks) else "focus")

    def _restore_layout(self) -> None:
        self.layout_store = LayoutStore()
        restored = self.layout_store.restore(self)
        workspace_id = restored.get("workspace_id") if restored else None
        if workspace_id and workspace_id in self.shell.workspace_index:
            self.shell.activity_bar.workspace_requested.emit(workspace_id)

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
            dur = (r.finished_at or time.time()) - r.started_at
            self.tbl_tasks.setItem(i, 4, QTableWidgetItem(f"{dur:.1f} s"))
            btn = make_secondary_button("Cancel", "Cancel this task.", lambda _=False, t=r.task_id: self.tasks.cancel(t))
            btn.setEnabled(r.status == "running")
            self.tbl_tasks.setCellWidget(i, 5, btn)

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
            "Workbench": self.workbench_panel.plot,
        }

    def _wire_cursor_status(self) -> None:
        for plt in self._all_marker_plots().values():
            plt.cursor_readout.connect(lambda txt: self.lbl_sb_cursor.setText(f"Cursor: {txt}"))
        # Wire ↻ Refresh callbacks on PlotToolbars so graphs re-read latest values without re-running
        refresh_map = [
            (self.sparam_panel.plot_s11, lambda: self.sparam_panel.refresh(self.dataset)),
            (self.sparam_panel.plot_s21, lambda: self.sparam_panel.refresh(self.dataset)),
            (self.dsp_panel.plot_freq, lambda: self.dsp_panel.refresh(self.dataset)),
            (self.dsp_panel.plot_time, lambda: self.dsp_panel.refresh(self.dataset)),
            (self.dsp_panel.plot_tf_1d, lambda: self.dsp_panel.refresh(self.dataset)),
            (self.geometry_panel.plot_geom, lambda: self.geometry_panel.refresh(self.dataset)),
            (self.algorithms_panel.img_view, self._redraw_image),
        ]
        for w, cb in refresh_map:
            tb = getattr(w, "plot_toolbar", None)
            if tb is not None and hasattr(tb, "set_refresh_callback"):
                tb.set_refresh_callback(cb)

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
        CommandPaletteDialog(self._palette_commands(), self).exec()

    def _palette_commands(self) -> list[Command]:
        """Every menu command, page, algorithm and recent scan, with the reason when one cannot run now."""
        flags = self._capability_flags()
        reasons = {
            "dataset": "needs data", "result": "needs an image", "time_domain": "needs time signals",
            "array": "needs antenna positions", "idle": "wait for the running task",
        }
        idle = {
            "edit.undo": "" if self.dataset_undo_stack else "nothing to undo",
            "edit.redo": "" if self.state.redo_stack else "nothing to redo",
            "imaging.cancel": "nothing is running" if "idle" in flags else "",
        }
        out = [
            Command(
                action.text(), action.trigger, spec.category, spec.shortcut or "", spec.icon or "",
                why_not=next((reasons[n] for n in sorted(spec.needs - flags)), "") or idle.get(spec.id, ""),
            )
            for spec, action in self.action_registry.all()
            if spec.id != "view.command_palette"
        ]
        out += [
            Command(page.title, lambda pid=page.id: self._goto_page(pid), "Page", icon=page.icon, keywords="go to open tab")
            for page in all_pages()
        ]
        out += [
            Command("Load the demo scan", self._on_load_demo_scan, "Demo", icon="database", keywords="example vna"),
            Command("Simulate a point target", self._on_generate_point_scatterer, "Demo", icon="crosshair", keywords="synthetic scatterer"),
            Command("Simulate a 2-D phantom", self._on_generate_2d_phantom, "Demo", icon="layers", keywords="synthetic mom"),
            Command("Show Properties and markers", self.dock_properties.show, "View", icon="panel-right", keywords="dock table"),
            Command("Show Console and tasks", self.dock_console.show, "View", icon="panel-bottom", keywords="dock log"),
        ]
        out += [
            Command(entry.manifest.name, lambda a=aid: self._on_pick_algorithm(a), "Algorithm", icon="cpu", keywords=aid, only_when_typed=True)
            for aid, entry in self.registry.items()
        ]
        out += [
            Command(Path(path).name, lambda p=path: self._open_path(p), "Recent scan", icon="folder-open", keywords=path, only_when_typed=True)
            for path in self.state.recent_files
        ]
        return out

    def _on_pick_algorithm(self, aid: str) -> None:
        self._jump_to_panel_name("algorithms")
        self.algorithms_panel.cb_algo.setCurrentIndex(self.algorithms_panel.cb_algo.findData(aid))

    def _on_open_tutorial(self) -> None:
        from mwi_lab.gui.tutorial_dialog import InteractiveTutorialDialog
        if getattr(self, "_tutorial_dlg", None) is None:
            self._tutorial_dlg = InteractiveTutorialDialog(
                on_jump_to_tab=self._jump_to_panel_name,
                parent=self,
                on_load_demo=self._on_load_demo_scan,
                progress=self._tutorial_progress,
            )
            for sig in (self.state.dataset_changed, self.state.result_changed):
                sig.connect(lambda *_: self._tutorial_dlg.refresh_marks())
        self._tutorial_dlg.show()
        self._tutorial_dlg.raise_()

    def _tutorial_progress(self) -> dict[str, bool]:
        """Which tutorial steps are really done, keyed by the step's tab."""
        ds = self.dataset
        return {
            "data": ds is not None,
            "geometry": ds is not None and ds.antenna_positions is not None,
            "preprocessing": ds is not None
            and (has_subtraction(ds) or any("calibrat" in h or "apply_" in h for h in ds.processing_history)),
            "dsp": ds is not None and ds.time_signals is not None,
            "algorithms": self.last_result is not None,
            "pipelines": getattr(self, "_pipeline_done", False),
            "comparison": getattr(self, "_comparison_done", False),
        }

    def _on_show_shortcuts(self) -> None:
        ShortcutsHelpDialog(self.action_registry, self).exec()

    def _on_toggle_sidebar(self) -> None:
        self.dock_project.setVisible(not self.dock_project.isVisible())

    def _capability_flags(self) -> set[str]:
        """Flags consumed by `ActionRegistry.refresh_enabled`: see `ActionSpec.needs`."""
        flags: set[str] = set()
        if self.tasks.active_count() == 0:
            flags.add("idle")
        ds = self.dataset
        if ds is not None:
            flags.add("dataset")
            if getattr(ds, "time_signals", None) is not None:
                flags.add("time_domain")
            if getattr(ds, "antenna_positions", None) is not None:
                flags.add("array")
        if self.last_result is not None:
            flags.add("result")
        return flags

    def _on_show_welcome(self) -> None:
        WelcomeDialog(
            on_open_file=self._on_load_single_file,
            on_gen_demo=self._on_generate_point_scatterer,
            recent_files=self.state.recent_files,
            on_open_recent=self._open_path,
            parent=self,
            on_open_folder=self._on_assemble_s2p_folder,
            on_tutorial=self._on_open_tutorial,
        ).exec()

    def _on_toggle_theme(self) -> None:
        motion.cross_fade(self, lambda: self._apply_theme("light" if self.current_theme == "dark" else "dark"))

    def _sync_theme_controls(self) -> None:
        light = self.current_theme == "light"
        self.act_toggle_theme.setText("Switch to Dark Theme" if light else "Switch to Light Theme")
        set_icon(self.act_toggle_theme, "moon" if light else "sun")
        self.command_bar.set_theme(self.current_theme)

    def _apply_theme(self, theme: ThemeName) -> None:
        """Restyle everything, including the item colours that no stylesheet reaches."""
        self.current_theme = theme
        app = QApplication.instance()
        if isinstance(app, QApplication):
            apply_theme(app, self.current_theme)
        self._sync_theme_controls()
        for label in self.findChildren(QLabel):
            if "<a " in label.text():  # a link keeps the colour it was laid out with
                text = label.text()
                label.clear()
                label.setText(text)
        for window in (self, *getattr(self, "_result_windows", [])):
            apply_plot_theme_everywhere(window, self.current_theme)
        for tb in self.findChildren(PlotToolbar):
            tb.sync_state()
        for findings in self.findChildren(FindingsList):
            findings.set_items(findings.items)
        self.property_inspector.refresh_summary()
        self.sparam_panel.refresh(self.dataset)
        self.validation_panel.refresh(self.dataset)
        self.preprocessing_panel.refresh(
            self.dataset, self.raw_dataset, bool(self.dataset_undo_stack), bool(self.state.redo_stack)
        )
        self.dsp_panel.refresh(self.dataset)
        self.geometry_panel.refresh(self.dataset)
        self.data_panel.refresh_summary(self.dataset)
        self.algorithms_panel.refresh_theme()
        self.mldl_panel.refresh_theme()
        self.psf_panel.refresh_theme()
        self._refresh_workbench()
        self._redraw_image()

    def _on_about(self) -> None:
        AboutDialog(self).exec()

    # ---- Session Save / Load ----
    def _on_save_session(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save Session", start_path("save", "session.mwisession"), "MWI Session (*.mwisession)")
        remember_dir("save", path)
        if not path:
            return
        try:
            out = save_session(path, self.state, self._all_marker_plots(), extra=self._session_extra(),
                               records=self.experiment_mgr.records)
            self.setWindowModified(False)
            self.state.status_message.emit(f"Saved session to {out.name}. The undo history is not saved.")
        except Exception as exc:  # noqa: BLE001
            report_exception("Save Session Error", exc)

    def _on_load_session(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load Session", start_dir("open"), "MWI Session (*.mwisession)")
        remember_dir("open", path)
        if not path:
            return
        self._open_path(path)

    def _session_extra(self) -> dict[str, Any]:
        """The grid and algorithm choice, which live in widgets rather than in AppState."""
        d = self.geometry_panel.current_domain()
        return {
            "domain": {
                "x_range": list(d.x_range),
                "y_range": list(d.y_range),
                "z_range": list(d.z_range) if d.z_range is not None else None,
                "nx": d.nx,
                "ny": d.ny,
                "nz": d.nz,
                "phantom_radius_m": d.phantom_radius_m,
                "phantom_center": list(d.phantom_center),
            },
            "algorithm": self._selected_algo_id(),
            "params": self.algorithms_panel.txt_params.toPlainText(),
        }

    def _apply_session_extra(self, extra: dict[str, Any]) -> None:
        domain = extra.get("domain")
        if not domain:
            self.geometry_panel.auto_fit(self.dataset)
        else:
            z_range = domain.pop("z_range", None)
            nz = domain.pop("nz", 1)
            for key in ("x_range", "y_range", "phantom_center"):
                domain[key] = tuple(domain[key])
            g = self.geometry_panel
            g.apply_domain(ImagingDomain(**domain))
            g.sp_nz.setValue(nz)
            if z_range:
                g.sp_zmin.setValue(z_range[0])
                g.sp_zmax.setValue(z_range[1])
            g.domain_user_edited = True
        aid = extra.get("algorithm")
        if aid:
            idx = self.algorithms_panel.cb_algo.findData(aid)
            if idx >= 0:
                self.algorithms_panel.cb_algo.setCurrentIndex(idx)
                self._on_algo_changed()
                if extra.get("params"):
                    self.algorithms_panel.txt_params.setPlainText(extra["params"])

    def _autosave_payload(self) -> Any:
        if self.state.dataset is None:
            return None
        return session_payload(self.state, self._all_marker_plots(), self._session_extra(), self.experiment_mgr.records)

    def _setup_autosave(self) -> None:
        self.autosave = Autosave(self._autosave_payload, enabled=not os_headless(), parent=self)
        self.state.history_changed.connect(self.autosave.touch)
        self.state.result_changed.connect(lambda *_: self.autosave.touch())
        if self.autosave.has_recovery():
            self.home_page.show_restore(self._on_restore_autosave)

    def _on_restore_autosave(self) -> None:
        try:
            self._open_session_file(self.autosave.recovered)
        except Exception as exc:  # noqa: BLE001
            self._show_error("Restore Error", f"Could not read the autosaved work: {exc}")
            return
        self.autosave.recovered.unlink(missing_ok=True)
        self.home_page.hide_restore()
        self.setWindowModified(True)

    def _confirm_close(self) -> bool:
        """False when the user wants to stay. Only asks when there are unsaved steps or results."""
        unsaved = self.isWindowModified() and (bool(self.state.undo_stack) or self.state.last_result is not None)
        if os_headless() or not unsaved:
            return True
        box = QMessageBox(QMessageBox.Icon.Question, "Unsaved work", "Save this session before closing?", parent=self)
        box.setInformativeText("The undo history is not saved.")
        save = box.addButton("Save session", QMessageBox.ButtonRole.AcceptRole)
        discard = box.addButton("Don't save", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        if box.clickedButton() is save:
            self._on_save_session()
            return not self.isWindowModified()
        return box.clickedButton() is discard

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
        self.status_bar.set_progress(0)
        self.status_bar.set_state("busy")
        self.lbl_status_msg.setText(label)
        t0 = time.time()

        def _idle() -> bool:
            busy = self.tasks.active_count() > 0
            self.progress_bar.setVisible(busy)
            if not busy:
                self.status_bar.set_progress(0)
            return not busy

        def _ok(res: Any) -> None:
            note_run_time(trigger_widgets, time.time() - t0)
            if _idle():
                self.status_bar.set_state("ready")
            self.lbl_status_msg.setText("Ready")
            on_done(res)
            elapsed = time.time() - t0
            if elapsed > 2.0 and not self.isHidden():
                Toast.show_toast(
                    self, f"{label.rstrip('. ')} finished in {elapsed:.1f} s", "Show log", self.dock_console.show
                )

        def _err(msg: str) -> None:
            self._assembling = self._picture_after_import = False
            _idle()
            cancelled = "Cancelled" in msg
            self.status_bar.set_state("ready" if cancelled and not self.tasks.active_count() else "error")
            self.lbl_status_msg.setText("Cancelled" if cancelled else "Error")
            if not cancelled:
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
        heading, plain, action = explain_error(msg)
        box = QMessageBox(QMessageBox.Icon.Critical, title, heading, parent=self)
        box.setInformativeText(plain)
        if heading == "Something went wrong":
            box.setInformativeText(f"{plain}\nTry again. If it happens again, open Show Details and keep the text.")
        if msg.strip() != plain:
            box.setDetailedText(msg)  # Qt puts this behind "Show Details..."
        go = box.addButton(action_text(action), QMessageBox.ButtonRole.ActionRole) if action else None
        box.addButton(QMessageBox.StandardButton.Close)
        box.exec()
        if go is not None and box.clickedButton() is go:
            self._on_next_step(action)

    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        from mwi_lab.gui.plotting import FloatingPlotWindow

        if not self._confirm_close():
            event.ignore()
            return
        self.autosave.discard()
        for fwin in self.findChildren(FloatingPlotWindow):
            fwin.close()
        self._close_result_windows()
        page = self.shell.current_workspace
        self._sync_page_bars("")  # save the bars as they are on the other pages
        self.layout_store.save(self, self.current_theme, "comfortable", page)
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
        had_positions = self.dataset is not None and self.dataset.antenna_positions is not None
        if is_new_raw or not had_positions:
            self.geometry_panel.auto_fit(ds)
        self.state.set_dataset(ds, forward_available=forward_available, is_new_raw=is_new_raw)

    def _push_dataset_step(self, next_ds: MWIDataset, steps: Any = None, data: Any = None) -> None:
        """One undo step. `steps` (recipe steps) keeps the change editable in the Workbench."""
        if self.dataset is None or self.dataset.antenna_positions is None:
            self.geometry_panel.auto_fit(next_ds)
        self.state.push_step(next_ds, steps, data)

    def _apply_steps(self, *steps: Step, data: Any = None) -> MWIDataset:
        """Run recipe steps on the active data and commit them as one undo step. Raises on a step that cannot run."""
        ds = self.dataset
        assert ds is not None
        for step in steps:
            ds = self.recipe_runner.apply(ds, step, data)
        self._push_dataset_step(ds, list(steps), data)
        return ds

    def _page_jobs(self) -> dict[QWidget, Callable[[Optional[MWIDataset]], Any]]:
        """What each page has to do after a data change: at once if it is visible, otherwise when it is shown."""
        return {
            self.data_panel: self.data_panel.refresh_summary,
            self.sparam_panel: self.sparam_panel.refresh,
            self.validation_panel: self.validation_panel.refresh,
            self.preprocessing_panel: lambda ds: self.preprocessing_panel.refresh(
                ds, self.raw_dataset, bool(self.dataset_undo_stack), bool(self.state.redo_stack)
            ),
            self.dsp_panel: self.dsp_panel.refresh,
            self.geometry_panel: self.geometry_panel.refresh,
            self.comparison_panel: lambda ds: (
                self.comparison_panel.refresh_dataset_comparison(self.raw_dataset, ds),
                self.comparison_panel.refresh_compatibility(ds, self.context_flags),
            ),
            self.pipelines_panel: lambda ds: (self.pipelines_panel.refresh(ds), self._refresh_chain()),
            self.workbench_panel: lambda _ds: self._refresh_workbench(),
        }

    def _refresh_page(self, page: QWidget) -> None:
        if page in self._stale_pages:
            self._stale_pages.discard(page)
            self._page_jobs()[page](self.dataset)

    def _read_while_hidden(self, page: QWidget) -> bool:
        """Handlers read the inputs of Preprocessing, the side panel lists markers, and a plot can float in its own window."""
        return page is self.preprocessing_panel or any(
            getattr(plot, "markers", None) or plot.isVisible() for plot in self._page_plots[page]
        )

    def _refresh_hidden_pages(self) -> None:
        """Before something reads the plots of pages that may not have been open since the last change."""
        for page in list(self._stale_pages):
            self._refresh_page(page)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API
        if event.type() == QEvent.Type.Show and obj in self._stale_pages:
            self._refresh_page(obj)  # type: ignore[arg-type]
        return super().eventFilter(obj, event)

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

        if ds is None or ds.S is None:
            self.algorithms_panel.bandwidth.set_data(None)
        else:
            self.algorithms_panel.bandwidth.set_data(ds.frequencies, ds.propagation_velocity)
        self._refresh_dispersion()
        self.algorithms_panel.update_compatibility(ds, self.context_flags)
        self._refresh_compatibility_badge()
        self.geometry_panel.adopt(ds)
        self._stale_pages = set(self._page_jobs())
        for page in list(self._stale_pages):
            if page.isVisible() or not self.isVisible() or self._read_while_hidden(page):  # a hidden window has no "shown later"
                self._refresh_page(page)
        self.marker_table.refresh()  # its values belong to the curves, which have just changed
        current = self.state.dataset_hash()
        for win in getattr(self, "_result_windows", []):
            win.set_current_hash(current)


def launch_gui(argv: Optional[list[str]] = None) -> int:
    """Start the app with its loading screen (kept here for existing callers)."""
    from mwi_lab.gui import startup

    return startup.launch_gui(argv)
