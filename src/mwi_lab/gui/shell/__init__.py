"""Shell infrastructure: the action registry (Phase 2), and from Phase 3 on the
activity bar, workspaces, document area and docks."""

from __future__ import annotations

from .actions import ActionRegistry, ActionSpec, CATEGORY_ORDER, DEFAULT_ACTIONS

__all__ = ["ActionRegistry", "ActionSpec", "CATEGORY_ORDER", "DEFAULT_ACTIONS"]
