"""Context toolbar for the active workspace (Phase 3). Replaces the old
`MWILabMainWindow._build_top_bar`: toolbar-flagged `ActionSpec`s from the
registry plus the dataset/pipeline pills and the Search / Theme buttons.
"""

from __future__ import annotations

from PySide6.QtCore import QSize
from PySide6.QtWidgets import QLabel, QSizePolicy, QToolBar, QWidget

from mwi_lab.gui.shell.actions import ActionRegistry
from mwi_lab.gui.theme import set_icon
from mwi_lab.gui.widgets import make_ghost_button


class CommandBar(QToolBar):
    """`#CommandBar`. `set_workspace` shows/hides per-workspace toolbar actions."""

    def __init__(
        self,
        registry: ActionRegistry,
        on_open_palette,
        on_toggle_theme,
        parent: QWidget | None = None,
        on_toggle_inspector=None,
        on_undo=None,
        on_redo=None,
        on_reset_raw=None,
        on_unload_file=None,
        on_tutorial=None,
    ) -> None:
        super().__init__("Command Bar", parent)
        self.setObjectName("CommandBar")
        self.setMovable(False)
        self.setIconSize(QSize(18, 18))

        self._toolbar_actions = [
            (spec, registry.qaction(spec.id)) for spec, _ in registry.all() if spec.toolbar
        ]

        self.lbl_dataset = QLabel("Dataset: None")
        self.lbl_dataset.setProperty("role", "status_pill")
        self.lbl_pipeline = QLabel("Pipeline: 0 steps")
        self.lbl_pipeline.setProperty("role", "status_pill")
        self.addWidget(self.lbl_dataset)
        self.addWidget(self.lbl_pipeline)
        self.addSeparator()

        self.btn_undo = None
        self.btn_redo = None
        self.btn_reset_raw = None
        self.btn_unload_file = None
        if on_undo is not None:
            self.btn_undo = make_ghost_button("", "Undo last operation (Ctrl+Z).", on_undo, "undo-2")
            self.btn_undo.setEnabled(False)
            self.addWidget(self.btn_undo)
        if on_redo is not None:
            self.btn_redo = make_ghost_button("", "Redo undone operation (Ctrl+Y).", on_redo, "redo-2")
            self.btn_redo.setEnabled(False)
            self.addWidget(self.btn_redo)
        if on_reset_raw is not None:
            self.btn_reset_raw = make_ghost_button("Reset", "Reset dataset back to originally uploaded raw data (undoable).", on_reset_raw, "refresh-cw")
            self.btn_reset_raw.setEnabled(False)
            self.addWidget(self.btn_reset_raw)
        if on_unload_file is not None:
            self.btn_unload_file = make_ghost_button("Clear File", "Unload the uploaded dataset (undoable via Ctrl+Z).", on_unload_file, "x-circle")
            self.btn_unload_file.setEnabled(False)
            self.addWidget(self.btn_unload_file)
        if any(b is not None for b in (self.btn_undo, self.btn_redo, self.btn_reset_raw, self.btn_unload_file)):
            self.addSeparator()

        for _spec, action in self._toolbar_actions:
            self.addAction(action)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.addWidget(spacer)

        btn_palette = make_ghost_button("Search", "Quick jump & actions (Ctrl+K).", on_open_palette, "search")
        self.btn_theme = make_ghost_button("", "Switch Dark / Light theme (Ctrl+T).", on_toggle_theme, "sun")
        self.btn_all_tools = make_ghost_button(
            "All tools", "On: every page. Off (simple): only Home, Data, Picture and Report.", lambda *_: None, "grid"
        )
        self.btn_all_tools.setCheckable(True)
        self.btn_all_tools.setChecked(True)
        self.addWidget(self.btn_all_tools)
        self.btn_inspector = None
        if on_toggle_inspector is not None:
            self.btn_inspector = make_ghost_button(
                "Inspector", "Show / hide the right-hand Properties & Markers panel.", on_toggle_inspector, "panel-right"
            )
            self.btn_inspector.setCheckable(True)
            self.btn_inspector.setChecked(True)
            self.addWidget(self.btn_inspector)
        self.btn_tutorial = None
        if on_tutorial is not None:
            self.btn_tutorial = make_ghost_button("Tutorial", "Open the interactive 7-step MWI Lab walkthrough.", on_tutorial, "help-circle")
            self.addWidget(self.btn_tutorial)
        self.addWidget(btn_palette)
        self.addWidget(self.btn_theme)

        self.set_workspace(None)

    def set_theme(self, theme: str) -> None:
        """Show the icon of the theme a click switches to."""
        set_icon(self.btn_theme, "moon" if theme == "light" else "sun")

    def set_workspace(self, workspace_id: str | None) -> None:
        for spec, action in self._toolbar_actions:
            action.setVisible(spec.workspace in (None, workspace_id))
