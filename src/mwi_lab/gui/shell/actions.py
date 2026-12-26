"""Single source of commands: menus, the command palette and the shortcuts
dialog are all generated from `DEFAULT_ACTIONS` through `ActionRegistry`.

An `ActionSpec` names a handler by its method name on the main window rather
than holding a bound callable, so the registry can be built once in
`MWILabMainWindow.__init__` before every handler exists as an attribute, and
so `ActionRegistry.qaction` stays a pure lookup.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from PySide6.QtCore import QObject
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QMainWindow

from mwi_lab.gui.theme import set_icon
from mwi_lab.gui.shell.workspace import WORKSPACES, WorkspaceSpec

# Fixed menu order for `_build_menu_bar`.
CATEGORY_ORDER: tuple[str, ...] = ("File", "Edit", "View", "Help")


@dataclass(frozen=True)
class ActionSpec:
    """Declarative description of one command."""

    id: str
    text: str
    category: str  # menu name: "File", "Edit", "View", "Help", ...
    handler: str  # name of a method on the main window, e.g. "_on_load_single_file"
    shortcut: str | None = None
    icon: str | None = None
    tooltip: str = ""
    needs: frozenset[str] = frozenset()  # subset of {"dataset", "result", "time_domain", "array", "idle"}
    toolbar: bool = False  # show in the command bar of its workspace
    workspace: str | None = None  # restrict toolbar placement to one workspace


DEFAULT_ACTIONS: tuple[ActionSpec, ...] = (
    # ---- File ----
    ActionSpec(
        "file.open", "Open File (.sXp / CSV / Array)...", "File", "_on_load_single_file",
        shortcut="Ctrl+O", icon="folder-open",
    ),
    ActionSpec(
        "file.assemble_folder", "Assemble Touchstone Folder...", "File", "_on_assemble_s2p_folder",
        icon="folder-open",
    ),
    ActionSpec(
        "file.save_session", "Save Session (.mwisession)...", "File", "_on_save_session",
        shortcut="Ctrl+S", icon="save",
    ),
    ActionSpec(
        "file.load_session", "Load Session (.mwisession)...", "File", "_on_load_session",
        icon="folder-open",
    ),
    ActionSpec(
        "file.export_dataset", "Export Dataset (CSV / NPZ / MAT / HDF5)...", "File", "_on_export_dataset",
        icon="download",
    ),
    ActionSpec(
        "file.export_image", "Export Image / Plot (PNG / SVG / PDF / HTML / CSV)...", "File", "_on_export_image",
        icon="download",
    ),
    ActionSpec("file.exit", "Exit", "File", "close", icon="x"),
    # ---- Edit ----
    ActionSpec(
        "edit.undo", "Undo Dataset Step", "Edit", "_on_undo_step",
        shortcut="Ctrl+Z", icon="undo-2", needs=frozenset({"dataset"}),
    ),
    ActionSpec(
        "edit.redo", "Redo Dataset Step", "Edit", "_on_redo_step",
        shortcut="Ctrl+Y", icon="redo-2", needs=frozenset({"dataset"}),
    ),
    ActionSpec(
        "edit.reset_raw", "Reset Dataset to Raw", "Edit", "_on_reset_raw",
        icon="refresh-cw", needs=frozenset({"dataset"}),
    ),
    # ---- View ----
    ActionSpec(
        "view.find_algorithm", "Find Algorithm...", "View", "_on_find_algorithm",
        shortcut="Ctrl+F", icon="search",
    ),
    ActionSpec(
        "imaging.run", "Run Selected Algorithm", "View", "_on_run_algorithm",
        shortcut="F5", icon="play", needs=frozenset({"dataset", "idle"}), toolbar=True,
    ),
    ActionSpec(
        "imaging.quick", "Quick Image", "View", "_on_quick_image",
        shortcut="F6", icon="zap", needs=frozenset({"idle"}), toolbar=True,
    ),
    ActionSpec(
        "imaging.cancel", "Cancel Running Task", "View", "_on_cancel_algorithm",
        shortcut="Esc", icon="square", toolbar=True,
    ),
    ActionSpec(
        "view.toggle_theme", "Switch to Light Theme", "View", "_on_toggle_theme",
        shortcut="Ctrl+T", icon="sun",
    ),
    ActionSpec(
        "view.command_palette", "Command Palette...", "View", "_on_open_command_palette",
        shortcut="Ctrl+K", icon="search",
    ),
    ActionSpec(
        "view.compare_antennas", "Compare Antennas...", "View", "_on_compare_antennas",
        icon="search",
    ),
    ActionSpec("view.toggle_sidebar", "Toggle Project Explorer", "View", "_on_toggle_sidebar", icon="panel-left"),
    ActionSpec(
        "view.reset_layout", "Reset Layout", "View", "_on_reset_layout",
        icon="refresh-cw",
    ),
    # ---- Help ----
    ActionSpec("help.welcome", "Welcome & Guided Tour", "Help", "_on_show_welcome", icon="help-circle"),
    ActionSpec(
        "help.shortcuts", "Keyboard Shortcuts & Conventions", "Help", "_on_show_shortcuts",
        icon="help-circle",
    ),
    ActionSpec("help.tutorial", "Step-by-Step Tutorial", "Help", "_on_open_tutorial", icon="help-circle"),
    ActionSpec("help.about", "About mwi_lab", "Help", "_on_about", icon="info"),
) + tuple(
    ActionSpec(
        f"window.workspace.{ws.id}", f"Go to {ws.title}", "View", f"_goto_workspace_{ws.id}",
        shortcut=ws.shortcut, icon=ws.icon,
    )
    for ws in WORKSPACES
)


def workspace_goto_handlers(workspaces: Sequence[WorkspaceSpec] = WORKSPACES) -> dict[str, str]:
    """Maps the method name each `window.workspace.<id>` action expects to
    exist on the window, to the workspace id it should activate."""
    return {f"_goto_workspace_{ws.id}": ws.id for ws in workspaces}


class ActionRegistry(QObject):
    """Builds one `QAction` per `ActionSpec` and is the single place menus, the
    command palette and the shortcuts dialog read commands from."""

    def __init__(self, window: QMainWindow, specs: Sequence[ActionSpec]) -> None:
        super().__init__(window)
        self._window = window
        self._specs: dict[str, ActionSpec] = {}
        self._actions: dict[str, QAction] = {}
        for spec in specs:
            if spec.id in self._specs:
                raise ValueError(f"Duplicate action id: {spec.id}")
            action = QAction(spec.text, window)
            if spec.shortcut:
                action.setShortcut(QKeySequence(spec.shortcut))
            if spec.tooltip:
                action.setToolTip(spec.tooltip)
            if spec.icon:
                set_icon(action, spec.icon)
            handler = getattr(window, spec.handler)
            action.triggered.connect(handler)
            self._specs[spec.id] = spec
            self._actions[spec.id] = action

    def qaction(self, action_id: str) -> QAction:
        return self._actions[action_id]

    def spec(self, action_id: str) -> ActionSpec:
        return self._specs[action_id]

    def by_category(self, category: str) -> list[QAction]:
        return [self._actions[sid] for sid, spec in self._specs.items() if spec.category == category]

    def all(self) -> list[tuple[ActionSpec, QAction]]:
        return [(spec, self._actions[sid]) for sid, spec in self._specs.items()]

    def refresh_enabled(self, flags: set[str]) -> None:
        """Enable/disable every action whose `needs` is not satisfied by `flags`."""
        for sid, spec in self._specs.items():
            if spec.needs:
                self._actions[sid].setEnabled(spec.needs.issubset(flags))
