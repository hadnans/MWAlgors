"""Shell infrastructure: the action registry (Phase 2), and from Phase 3 on
the activity bar, workspaces, document area, docks and layout persistence."""

from __future__ import annotations

from .actions import ActionRegistry, ActionSpec, CATEGORY_ORDER, DEFAULT_ACTIONS, workspace_goto_handlers
from .activity_bar import ActivityBar
from .command_bar import CommandBar
from .home_page import HomePage
from .inspector import PropertyInspector, ProvidesProperties
from .layout_store import LayoutStore
from .main_shell import LegacyStackView, Shell, WorkspaceTabsProxy, build_central_widget, build_shell
from .status_bar import SuiteStatusBar
from .stepper import StepState, WorkflowStepper, compute_steps
from .toasts import Toast
from .workspace import PageSpec, WorkspaceSpec, WORKSPACES, all_pages, workspace_of_page

__all__ = [
    "ActionRegistry",
    "ActionSpec",
    "CATEGORY_ORDER",
    "DEFAULT_ACTIONS",
    "ActivityBar",
    "CommandBar",
    "LayoutStore",
    "PropertyInspector",
    "ProvidesProperties",
    "LegacyStackView",
    "Shell",
    "WorkspaceTabsProxy",
    "build_central_widget",
    "build_shell",
    "PageSpec",
    "WorkspaceSpec",
    "WORKSPACES",
    "all_pages",
    "workspace_of_page",
    "workspace_goto_handlers",
    "HomePage",
    "StepState",
    "WorkflowStepper",
    "compute_steps",
    "SuiteStatusBar",
    "Toast",
]
