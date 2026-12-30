"""Declarative description of workspaces and their pages (Phase 3).

`WORKSPACES` is the single source for the activity bar, the per-workspace
document-tab areas, and the legacy `win.tabs` / `win.stack` compatibility
proxies in `main_shell.py`. `PageSpec.legacy_index` is the position the page
held in the old 15-page flat sidebar; tests and callers still address pages
by that index, so it must stay stable (Section 3 of the redesign plan).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PageSpec:
    """One document-tab page, hosting an existing panel instance."""

    id: str  # "data.import", "imaging.algorithms", ...
    title: str
    icon: str
    attr: str  # main-window attribute holding the panel, e.g. "algorithms_panel"
    legacy_index: int  # position in the old sidebar (0..14); -1 if it has none


@dataclass(frozen=True)
class WorkspaceSpec:
    """One activity-bar entry, grouping a set of pages."""

    id: str  # "home", "data", "signal", "imaging", "studies", "ml", "report"
    title: str
    icon: str
    pages: tuple[PageSpec, ...]
    shortcut: str  # "Ctrl+1" ...


WORKSPACES: tuple[WorkspaceSpec, ...] = (
    WorkspaceSpec(id="home", title="Home", icon="home", pages=(), shortcut="Ctrl+1"),
    WorkspaceSpec(
        id="workbench",
        title="Workbench",
        icon="list",
        pages=(PageSpec("workbench.recipe", "Workbench", "list", "workbench_panel", -1),),
        shortcut="Ctrl+8",
    ),
    WorkspaceSpec(
        id="data",
        title="Data",
        icon="database",
        pages=(
            PageSpec("data.import", "Data & Multi-S2P", "folder-open", "data_panel", 0),
            PageSpec("data.sparams", "S11 / S21 Curves", "activity", "sparam_panel", 1),
            PageSpec("data.validation", "Validation", "check-circle", "validation_panel", 2),
        ),
        shortcut="Ctrl+2",
    ),
    WorkspaceSpec(
        id="signal",
        title="Signal",
        icon="activity",
        pages=(
            PageSpec("signal.preprocessing", "Preprocessing", "sliders", "preprocessing_panel", 4),
            PageSpec("signal.dsp", "DSP Toolbox", "zap", "dsp_panel", 5),
            PageSpec("signal.tissue", "Tissue & Physics", "layers", "tissue_panel", 3),
        ),
        shortcut="Ctrl+3",
    ),
    WorkspaceSpec(
        id="imaging",
        title="Imaging",
        icon="scan",
        pages=(
            PageSpec("imaging.geometry", "Geometry", "grid", "geometry_panel", 6),
            PageSpec("imaging.algorithms", "Algorithms", "cpu", "algorithms_panel", 7),
            PageSpec("imaging.psf", "PSF Explorer", "crosshair", "psf_panel", 8),
            PageSpec("imaging.pipelines", "Hybrid Pipelines", "git-branch", "pipelines_panel", 9),
        ),
        shortcut="Ctrl+4",
    ),
    WorkspaceSpec(
        id="studies",
        title="Studies",
        icon="bar-chart-2",
        pages=(
            PageSpec("studies.comparison", "Comparison", "bar-chart-2", "comparison_panel", 10),
            PageSpec("studies.optimization", "Optimization", "sliders", "optimization_panel", 11),
            PageSpec("studies.recommender", "Recommender", "help-circle", "recommender_panel", 13),
        ),
        shortcut="Ctrl+5",
    ),
    WorkspaceSpec(
        id="ml",
        title="ML Lab",
        icon="cpu",
        pages=(PageSpec("ml.mldl", "Machine Learning", "cpu", "mldl_panel", 12),),
        shortcut="Ctrl+6",
    ),
    WorkspaceSpec(
        id="report",
        title="Report",
        icon="file-text",
        pages=(PageSpec("report.export", "Export & Tests", "file-text", "export_panel", 14),),
        shortcut="Ctrl+7",
    ),
)


def all_pages(workspaces: tuple[WorkspaceSpec, ...] = WORKSPACES) -> list[PageSpec]:
    """Every page across every workspace, ordered by `legacy_index`."""
    pages = [page for ws in workspaces for page in ws.pages]
    pages.sort(key=lambda p: p.legacy_index)
    return pages


def workspace_of_page(page_id: str, workspaces: tuple[WorkspaceSpec, ...] = WORKSPACES) -> str | None:
    for ws in workspaces:
        for page in ws.pages:
            if page.id == page_id:
                return ws.id
    return None
