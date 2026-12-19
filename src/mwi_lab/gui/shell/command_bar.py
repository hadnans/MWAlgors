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
        self.addWidget(btn_palette)
        self.addWidget(btn_theme)

        self.set_workspace(None)

    def set_workspace(self, workspace_id: str | None) -> None:
        for spec, action in self._toolbar_actions:
            action.setVisible(spec.workspace in (None, workspace_id))
