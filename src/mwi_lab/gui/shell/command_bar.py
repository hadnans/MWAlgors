"""Context toolbar for the active workspace (Phase 3). Replaces the old
`MWILabMainWindow._build_top_bar`: toolbar-flagged `ActionSpec`s from the
registry plus the dataset/pipeline pills and the Search / Theme buttons.
"""

from __future__ import annotations

from PySide6.QtWidgets import QLabel, QSizePolicy, QToolBar, QWidget

from mwi_lab.gui.shell.actions import ActionRegistry
from mwi_lab.gui.widgets import make_secondary_button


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
            self.btn_undo = make_secondary_button("Undo", "Undo last operation (Ctrl+Z).", on_undo)
            self.btn_undo.setEnabled(False)
            self.addWidget(self.btn_undo)
        if on_redo is not None:
            self.btn_redo = make_secondary_button("Redo", "Redo undone operation (Ctrl+Y).", on_redo)
            self.btn_redo.setEnabled(False)
            self.addWidget(self.btn_redo)
        if on_reset_raw is not None:
            self.btn_reset_raw = make_secondary_button("Reset", "Reset dataset back to originally uploaded raw data (undoable).", on_reset_raw)
            self.btn_reset_raw.setEnabled(False)
            self.addWidget(self.btn_reset_raw)
        if on_unload_file is not None:
            self.btn_unload_file = make_secondary_button("Clear File", "Unload the uploaded dataset (undoable via Ctrl+Z).", on_unload_file)
            self.btn_unload_file.setEnabled(False)
            self.addWidget(self.btn_unload_file)
        if any(b is not None for b in (self.btn_undo, self.btn_redo, self.btn_reset_raw, self.btn_unload_file)):
            self.addSeparator()

        for _spec, action in self._toolbar_actions:
            self.addAction(action)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.addWidget(spacer)

        btn_palette = make_secondary_button(
            "Search (Ctrl+K)", "Quick jump & actions.", on_open_palette
        )
        btn_theme = make_secondary_button(
            "Theme", "Switch Dark / Light theme (Ctrl+T).", on_toggle_theme
        )
        self.btn_inspector = None
        if on_toggle_inspector is not None:
            self.btn_inspector = make_secondary_button(
                "Inspector", "Show / hide the right-hand Properties & Markers panel.", on_toggle_inspector
            )
            self.btn_inspector.setCheckable(True)
            self.btn_inspector.setChecked(True)
            self.addWidget(self.btn_inspector)
        self.btn_tutorial = None
        if on_tutorial is not None:
            self.btn_tutorial = make_secondary_button("? Tutorial", "Open the interactive 7-step MWI Lab walkthrough.", on_tutorial)
            self.addWidget(self.btn_tutorial)
        self.addWidget(btn_palette)
        self.addWidget(btn_theme)

        self.set_workspace(None)

    def set_workspace(self, workspace_id: str | None) -> None:
        for spec, action in self._toolbar_actions:
            action.setVisible(spec.workspace in (None, workspace_id))
