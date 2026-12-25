"""Builds the activity bar, per-workspace document tabs and the legacy
navigation proxies (Phase 3). `MWILabMainWindow` calls `build_shell` once,
after constructing the 15 panel instances, and re-hosts them here instead of
in a flat `QStackedWidget`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from PySide6.QtWidgets import QHBoxLayout, QStackedWidget, QTabWidget, QWidget

from mwi_lab.gui import motion
from mwi_lab.gui.shell.activity_bar import ActivityBar
from mwi_lab.gui.shell.workspace import WorkspaceSpec
from mwi_lab.gui.widgets import EmptyStateWidget, make_page_scrollable, safe_text


class LegacyStackView:
    """`win.stack` replacement: `indexOf`/`widget` addressed by `legacy_index`,
    independent of which workspace `QTabWidget` actually parents each panel."""

    def __init__(self, pages_by_index: dict[int, QWidget]) -> None:
        self._pages = pages_by_index

    def indexOf(self, widget: QWidget) -> int:
        for idx, w in self._pages.items():
            if w is widget:
                return idx
        return -1

    def widget(self, index: int) -> QWidget | None:
        return self._pages.get(index)


class WorkspaceTabsProxy:
    """`win.tabs` replacement: `count()` is the legacy page count (15, fixed
    by `Shell.pages_by_legacy_index`). `setCurrentIndex(i)` switches to the
    workspace owning legacy index `i` and selects that page's tab there."""

    def __init__(self, shell: "Shell") -> None:
        self._shell = shell
        self._current = 0

    def count(self) -> int:
        return len(self._shell.pages_by_legacy_index)

    def currentIndex(self) -> int:
        return self._current

    def setCurrentIndex(self, index: int) -> None:
        location = self._shell.tab_location_by_legacy_index.get(index)
        if location is None:
            return
        workspace_id, tab_index = location
        # Route through the activity bar's signal so every listener (the
        # command bar, layout store, future stepper) sees the switch too.
        self._shell.activity_bar.workspace_requested.emit(workspace_id)
        self._shell.tab_widgets[workspace_id].setCurrentIndex(tab_index)
        self._current = index


@dataclass
class Shell:
    """Everything `build_shell` produced, kept on `win.shell`."""

    activity_bar: ActivityBar
    workspace_stack: QStackedWidget
    tab_widgets: dict[str, QTabWidget]
    pages_by_legacy_index: dict[int, QWidget]
    tab_location_by_legacy_index: dict[int, tuple[str, int]]
    workspace_index: dict[str, int]
    legacy_stack: LegacyStackView = field(init=False)
    tabs_proxy: WorkspaceTabsProxy = field(init=False)
    current_workspace: str = ""

    def __post_init__(self) -> None:
        self.legacy_stack = LegacyStackView(self.pages_by_legacy_index)
        self.tabs_proxy = WorkspaceTabsProxy(self)

    def activate_workspace(self, workspace_id: str) -> None:
        if workspace_id not in self.workspace_index:
            return
        changed = workspace_id != self.current_workspace
        self.workspace_stack.setCurrentIndex(self.workspace_index[workspace_id])
        self.current_workspace = workspace_id
        self.activity_bar.set_active(workspace_id)
        if changed:
            self.fade_page()

    def current_page(self) -> QWidget | None:
        tabs = self.tab_widgets.get(self.current_workspace)
        return tabs.currentWidget() if tabs is not None else None

    def fade_page(self) -> None:
        motion.fade_in(self.workspace_stack, self.current_page())


def build_shell(win: QWidget, workspaces: tuple[WorkspaceSpec, ...]) -> Shell:
    """Build the activity bar and one `QTabWidget` per workspace, re-hosting
    the panel instances already constructed as `win.<PageSpec.attr>`."""
    activity_bar = ActivityBar(workspaces)

    workspace_stack = QStackedWidget()
    workspace_stack.setObjectName("WorkspaceStack")

    tab_widgets: dict[str, QTabWidget] = {}
    pages_by_legacy_index: dict[int, QWidget] = {}
    tab_location_by_legacy_index: dict[int, tuple[str, int]] = {}
    workspace_index: dict[str, int] = {}

    for ws in workspaces:
        tabs = QTabWidget()
        tabs.setObjectName("DocumentTabs")
        tabs.setDocumentMode(True)
        tabs.setTabsClosable(False)

        if ws.pages:
            for page in ws.pages:
                panel = getattr(win, page.attr)
                make_page_scrollable(panel)
                tab_index = tabs.addTab(panel, safe_text(page.title))
                if page.legacy_index >= 0:
                    pages_by_legacy_index[page.legacy_index] = panel
                    tab_location_by_legacy_index[page.legacy_index] = (ws.id, tab_index)
        elif getattr(win, "home_page", None) is not None:
            tabs.addTab(win.home_page, ws.title)
        else:
            placeholder = EmptyStateWidget(
                title="Welcome to mwi_lab",
                subtitle="Open a Touchstone file or generate a demo dataset from the Data workspace to begin.",
                button_text="Go to Data",
                on_action=lambda: activity_bar.workspace_requested.emit("data"),
            )
            tabs.addTab(placeholder, ws.title)

        tab_widgets[ws.id] = tabs
        workspace_index[ws.id] = workspace_stack.addWidget(tabs)

    shell = Shell(
        activity_bar=activity_bar,
        workspace_stack=workspace_stack,
        tab_widgets=tab_widgets,
        pages_by_legacy_index=pages_by_legacy_index,
        tab_location_by_legacy_index=tab_location_by_legacy_index,
        workspace_index=workspace_index,
    )
    activity_bar.workspace_requested.connect(shell.activate_workspace)
    for ws_id, tabs in tab_widgets.items():
        tabs.currentChanged.connect(
            lambda _index, wid=ws_id: shell.fade_page() if wid == shell.current_workspace else None
        )
    return shell


def build_central_widget(shell: Shell) -> QWidget:
    """Activity bar + workspace stack, side by side, with no outer margins."""
    central = QWidget()
    lay = QHBoxLayout(central)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(0)
    lay.addWidget(shell.activity_bar)
    lay.addWidget(shell.workspace_stack, 1)
    return central
