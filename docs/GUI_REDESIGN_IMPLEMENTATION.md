# mwi_lab GUI Redesign: Implementation Plan

> **Who this is for:** an AI coding agent (Google Antigravity) working in this repository.
> **What it does:** replaces the current 15-page sidebar app with a professional, workspace-based
> scientific suite (similar in layout to VNA, EM-simulation and MATLAB-style tools). The scientific
> engine and the tests keep working the whole time.
>
> **How to use it:** give the agent this file and say *"Do Phase N of docs/GUI_REDESIGN_IMPLEMENTATION.md"*.
> Run one phase per agent task. Don't start a phase until the previous phase's **Done when** checks pass.

---

## 0. Rules for the agent (read before every phase)

1. **Never change the engine.** Only files under `src/mwi_lab/gui/`, `tests/`, `docs/`, `run_app.py`
   and `packaging/` may change. `algorithms/`, `core/`, `io/`, `geometry/`, `experiments/`, `export/`
   and `cli/` are read-only.
2. **No math in the GUI.** Widgets call library functions through the controllers (`gui/controllers/*.py`).
3. **Long work goes through `MWILabMainWindow._run_async(...)`.** Never block the GUI thread, and never
   touch widgets inside a worker function.
4. **Styling lives only in `gui/theme/`.** No `setStyleSheet(...)` with literal colours anywhere else.
   Widgets use `setProperty("role", "...")` / `setObjectName(...)` and the theme styles them.
5. **Keep the compatibility surface** (Section 3) until Phase 9 says otherwise. The existing tests must keep passing.
6. **Small commits.** Make one commit per numbered step, with a message like `gui(phaseN.M): <what>`.
   Run the tests before each commit.
7. **Verify visually.** Each phase ends with offscreen screenshots in `docs/screenshots/redesign/`
   (see Section 2). Look at them before you declare the phase done.
8. **If a step is unclear, stop and ask.** Don't invent features that aren't in this plan.

---

## 1. Where we start (current state)

| Item | Today |
|---|---|
| Toolkit | PySide6 ≥ 6.5 + pyqtgraph ≥ 0.13 (`pyproject.toml`) |
| Window | `gui/app.py` → `MWILabMainWindow` (QMainWindow + 5 controller mixins in `gui/controllers/`) |
| Navigation | `QListWidget` sidebar + `QStackedWidget`, 15 pages, wrapped by `SidebarTabsProxy` (`win.tabs`) |
| Pages | `gui/panels/*_panel.py`, one class per page, constructed with callbacks |
| State | `gui/state.py::AppState` (signals: `dataset_changed`, `result_changed`, `background_medium_changed`, `status_message`, `history_changed`) |
| Workers | `gui/workers.py::TaskDispatcher` (cancel, progress, stale-generation guard) |
| Plots | `gui/plotting.py`: `MarkerPlotWidget`, `ImageMarkerWidget`, `MarkerTableWidget`, `FloatingPlotWindow` |
| Theme | `gui/theme.py`: `PALETTES`, `TOKENS`, `build_qss`, `apply_theme`, `style_plot_widget` |
| Docks | Markers/Inspector (right, hidden), Log/Tasks (bottom, hidden) |
| Tests | `tests/test_gui_smoke.py`, `test_gui_algorithms_psf.py`, `test_feature1_tissue_gui.py`, `test_phase2_gui_pipelines.py` (offscreen) |

**Problems the redesign fixes**

- 15 flat pages with no grouping. The user has to know the order (data → preprocess → image → compare).
- The menus, top bar and command palette each build their own action lists (duplicated in `app.py`).
- There's no project concept: datasets, processing steps and results are invisible except as "Pipeline: N steps".
- Inspector and console are hidden by default, and the layout isn't remembered between runs.
- Standard Qt pixmap icons (`QStyle.SP_*`) look generic and some repeat (two pages use `SP_FileDialogContentsView`).
- Every page is a long scrolling form. Plots and parameters compete for space.

---

## 2. Commands the agent uses

Set up once per terminal (PowerShell):

```powershell
$env:QT_QPA_PLATFORM='offscreen'; $env:QT_QPA_FONTDIR='C:\Windows\Fonts'
```

Run the GUI tests:

```powershell
python -m pytest tests/test_gui_smoke.py tests/test_gui_algorithms_psf.py tests/test_feature1_tissue_gui.py tests/test_phase2_gui_pipelines.py -q
```

Run the full suite (end of every phase):

```powershell
python -m pytest -q
```

Take screenshots (the script is created in Phase 0.3):

```powershell
python tools/gui_screens.py --out docs/screenshots/redesign --theme dark
```

Launch the app for a manual look:

```powershell
python run_app.py
```

---

## 3. Compatibility surface (must keep working until Phase 9)

Tests and callers use these names on the main window. Keep them as attributes or aliases:

- `win.tabs` (`count()`, `currentIndex()`, `setCurrentIndex(i)`) and `win.stack` (`indexOf`, `widget`)
- Panel attributes: `data_panel`, `sparam_panel`, `validation_panel`, `tissue_panel`, `preprocessing_panel`,
  `dsp_panel`, `geometry_panel`, `algorithms_panel`, `psf_panel`, `pipelines_panel`, `comparison_panel`,
  `optimization_panel`, `mldl_panel`, `recommender_panel`, `export_panel`, and every child widget the
  tests read (for example `algorithms_panel.cb_algo`, `algorithms_panel.btn_run`, `dsp_panel.chk_gate`,
  `geometry_panel.sp_nx`)
- `win.state`, `win.dataset`, `win.raw_dataset`, `win.last_result`, `win.tasks`, `win.current_theme`
- Handlers: `_on_run_algorithm`, `_on_algo_changed`, `_on_undo_step`, `_on_toggle_theme`,
  `_on_freq_to_time`, `_on_apply_window`, `_on_generate_point_scatterer`, `_on_validate_pipeline`,
  `_on_recommend`, `_set_dataset`, `_all_marker_plots`
- `win.tbl_validation`, `win.txt_edu`, `win.txt_pipeline_log`, `win.txt_rec`

**Rule:** the 15 panel classes survive. The redesign *re-hosts* them; it doesn't rewrite them all.
Index `i` in `win.tabs` keeps meaning the same panel as today (order in `_build_ui`).

---

## 4. Target design

### 4.1 Window anatomy

```
┌──────────────────────────────────────────────────────────────────────────────────────┐
│ Title bar: mwi_lab — <project name> [*]                                              │
├──────────────────────────────────────────────────────────────────────────────────────┤
│ Menu: File  Edit  View  Data  Process  Imaging  Analysis  Tools  Window  Help        │
├──────────────────────────────────────────────────────────────────────────────────────┤
│ Command bar (context toolbar for the active workspace)   [Search ⌘K]  [Run ▶ F5] [■] │
├────┬─────────────────┬─────────────────────────────────────────────┬─────────────────┤
│ A  │ PROJECT         │  Document tabs:  S-Params × │ Image: DAS × │ │ PROPERTIES      │
│ c  │ ▸ Datasets      │ ┌─────────────────────────────────────────┐ │ (parameters of  │
│ t  │   ▸ raw         │ │                                         │ │  the selected   │
│ i  │   ▸ +window     │ │            central plot / page          │ │  step, algorithm│
│ v  │   ▸ +gate       │ │                                         │ │  or plot)       │
│ i  │ ▸ Results       │ │                                         │ │                 │
│ t  │   ▸ DAS #1      │ └─────────────────────────────────────────┘ │ MARKERS         │
│ y  │ ▸ Pipelines     │                                             │                 │
├────┴─────────────────┴─────────────────────────────────────────────┴─────────────────┤
│ Bottom: Console │ Tasks │ Problems (validation) │ History                            │
├──────────────────────────────────────────────────────────────────────────────────────┤
│ Status: ● Ready │ dataset 24×24 · 201 pts · 1–6 GHz │ cursor │ CPU │ Torch ✗ │ ▓▓ 40% │
└──────────────────────────────────────────────────────────────────────────────────────┘
```

- **Activity bar** (far left, 48 px icon strip): switches **workspaces**.
- **Project explorer** (left dock): a tree of everything in the session. Clicking an item opens it or selects it.
- **Document area** (centre): tabbed. Each workspace shows its pages here. Plots can be split side by side.
- **Properties** (right dock): the parameters of whatever is selected, so forms leave the central area.
- **Bottom dock**: Console, Tasks, Problems, History. It's visible by default and collapsed to about 160 px.
- **Status bar**: state LED, dataset summary, cursor readout, compute backend, optional libraries, progress.

### 4.2 Workspaces (replace the 15 flat pages)

| Workspace | Icon | Pages it hosts (existing panel classes) | Primary action |
|---|---|---|---|
| **Home** | `home` | new `HomePage` (recent projects, quick start, sample data, checklist) | Open / Generate demo |
| **Data** | `database` | `DataPanel`, `SParamCurvesPanel`, `ValidationPanel` | Open file (Ctrl+O) |
| **Signal** | `activity` | `PreprocessingPanel`, `DSPToolboxPanel`, `TissuePanel` | Apply step |
| **Imaging** | `scan` | `GeometryPanel`, `AlgorithmsPanel`, `PSFPanel`, `PipelinesPanel` | Run (F5) |
| **Studies** | `bar-chart-2` | `ComparisonPanel`, `OptimizationPanel`, `RecommenderPanel` | Compare / Sweep |
| **ML Lab** | `cpu` | `MLDLPanel` | Run ML |
| **Report** | `file-text` | `ExportPanel` | Export bundle |

Inside a workspace, pages appear as **document tabs**, not a nested sidebar. The user sees at most 4 tabs at a time.

### 4.3 Workflow stepper (ease of use)

A thin strip under the command bar: `① Load → ② Check → ③ Condition → ④ Geometry → ⑤ Reconstruct → ⑥ Compare → ⑦ Export`.
Each step shows a state: done ✓, current ●, blocked ✗ (with a tooltip saying why), or optional ○.
Clicking a step opens the matching workspace and page. The state comes from `AppState` (a dataset is
loaded, validation has no critical issues, the time domain exists, an array is attached, a result exists, ≥ 2 runs exist).

### 4.4 Visual language

- **Icons:** bundled SVG set (Lucide, ISC licence) in `gui/resources/icons/*.svg`, recoloured at runtime
  from the theme's `text` / `accent` tokens. No `QStyle.SP_*` icons anywhere.
- **Type scale:** 9 / 10 / 11 / 13 / 16 pt. Page title 13 pt semibold, section 11 pt semibold, body 10 pt,
  caption 9 pt muted. Numbers use the mono family with tabular figures.
- **Spacing:** 4 px base grid (4, 8, 12, 16, 24). Radii 4 px (inputs) and 6 px (cards).
- **Density:** a "Compact / Comfortable" toggle (View menu) that scales paddings and is stored in settings.
- **Colour:** keep the current teal accent and Okabe-Ito curve palette. Add a third theme, `"high_contrast"`.
- **Empty states:** every page with no data shows `EmptyStateWidget` with one primary button, never a blank plot.

### 4.5 Central architecture pieces (new)

| Piece | File | Responsibility |
|---|---|---|
| `ActionRegistry` | `gui/shell/actions.py` | One place that defines every command: `id`, `text`, `icon`, `shortcut`, `category`, `handler`, `enabled_when`. Menus, toolbars, the command palette and the shortcuts dialog are **generated** from it. |
| `Workspace` / `PageSpec` | `gui/shell/workspace.py` | Declarative description of workspaces and their pages (id, title, icon, factory, actions). |
| `ShellWindow` behaviour | `gui/shell/main_shell.py` | Builds the activity bar, docks, document area and stepper from the specs. `MWILabMainWindow` uses it. |
| `ProjectModel` | `gui/project/model.py` | A Qt item model over `AppState`: datasets (raw + each processing step), results, pipelines, markers. |
| `PropertyInspector` | `gui/shell/inspector.py` | Shows a page-provided properties widget, or a read-only summary of the selected project item. |
| `LayoutStore` | `gui/shell/layout_store.py` | `QSettings` save/restore of geometry, dock state, theme, density, last workspace; "Reset Layout". |
| Theme package | `gui/theme/` (`tokens.py`, `qss.py`, `icons.py`, `plots.py`) | Replaces `gui/theme.py`. Re-export the old names from `gui/theme/__init__.py`. |

---

## 5. Phases

Every phase lists **Steps**, **Files**, and **Done when**. Do them in order.

### Phase 0: Baseline and safety net

**Steps**
0.1 Commit the in-progress controller split that's already in the tree (`gui/app.py` modified,
    `gui/controllers/` untracked), after the GUI tests pass. Message: `gui(phase0.1): split main window into controllers`.
0.2 Add `__pycache__/` to `.gitignore` if it's missing, and make sure no `.pyc` is tracked.
0.3 Create `tools/gui_screens.py`. It sets the offscreen env vars, builds `MWILabMainWindow`,
    generates the point-scatterer demo, runs DAS on it, then for each workspace/page calls
    `win.resize(1600, 950)`, processes events, and saves `win.grab()` to `<out>/<theme>_<page>.png`.
    Arguments: `--out`, `--theme dark|light|high_contrast`, `--pages all|<id,id>`.
0.4 Save baseline screenshots to `docs/screenshots/redesign/before/`.
0.5 Add `tests/test_gui_compat_surface.py`. It asserts every name in Section 3 exists on the window,
    and that `win.tabs.count() == 15`.

**Done when:** the full test suite is green, there are 15 baseline PNGs, and the compat test passes.

---

### Phase 1: Theme package and icons

**Files:** `gui/theme/__init__.py`, `gui/theme/tokens.py`, `gui/theme/qss.py`, `gui/theme/icons.py`,
`gui/theme/plots.py`, `gui/resources/icons/*.svg`, `gui/resources/icons/LICENSE-lucide.txt`. Delete `gui/theme.py`.

**Steps**
1.1 Move `PALETTES`, `TOKENS` and `COLORBLIND_CURVE_PALETTE` to `tokens.py`. Add spacing (`space_1..space_6`),
    a type scale (`font_xs..font_xl`), `radius_sm/md`, and a `high_contrast` palette with the same keys.
    `ThemeName = Literal["dark", "light", "high_contrast"]`.
1.2 Move `build_qss` into `qss.py`. Split it into functions per widget family (`_qss_base`, `_qss_inputs`,
    `_qss_buttons`, `_qss_tabs`, `_qss_docks`, `_qss_tree`, `_qss_activity_bar`, `_qss_status`, `_qss_stepper`).
    Add selectors for the new object names: `#ActivityBar`, `#ActivityButton[active="true"]`, `#ProjectTree`,
    `#DocumentTabs`, `#CommandBar`, `#WorkflowStepper`, `#StepChip[state="done|current|blocked|optional"]`,
    `QLabel[role="title|section|caption|metric_value|metric_label|status_pill"]`.
1.3 Add a density factor: `build_qss(theme, density: Literal["compact", "comfortable"] = "comfortable")`.
1.4 `icons.py`: `icon(name: str, role: str = "text", size: int = 18) -> QIcon`. It loads the SVG,
    replaces `currentColor` with the palette colour, renders it through `QSvgRenderer` and caches by
    `(name, role, size, theme)`. Call `icons.set_theme(theme)` inside `apply_theme`.
1.5 Copy only the Lucide SVGs you need (about 40): `home, database, activity, scan, bar-chart-2, cpu,
    file-text, folder-open, save, undo-2, redo-2, play, square, search, settings, sun, moon, contrast,
    panel-left, panel-right, panel-bottom, maximize-2, external-link, crosshair, map-pin, layers, sliders,
    git-branch, check-circle, alert-triangle, x-circle, info, help-circle, download, upload, trash-2,
    plus, minus, refresh-cw, filter, list, grid, zap`. Include the ISC licence file.
1.6 `plots.py`: move `style_plot_widget` here and add `apply_plot_theme_everywhere(root_widget, theme)`.
1.7 `gui/theme/__init__.py` re-exports `ThemeName, apply_theme, style_plot_widget, build_qss, PALETTES,
    TOKENS, COLORBLIND_CURVE_PALETTE`, so the existing imports `from mwi_lab.gui.theme import ...` still work.
1.8 Add the `.svg` files to package data (`pyproject.toml` `[tool.setuptools.package-data]` and
    `packaging/mwi_lab.spec` `datas`).
1.9 Test `tests/test_gui_theme.py`: every palette has the same keys; `build_qss` returns non-empty text
    for 3 themes × 2 densities; `icon("play")` is non-null for every theme; a grep check finds no
    `setStyleSheet("` with a `#` colour literal outside `gui/theme/`.

**Done when:** the tests pass, the app looks the same as before (no visual regressions yet), and icons render.

---

### Phase 2: Action registry (single source of commands)

**Files:** `gui/shell/__init__.py`, `gui/shell/actions.py`; edit `gui/app.py` and `gui/dialogs.py`.

**Steps**
2.1 Define the data type and the registry:

```python
@dataclass(frozen=True)
class ActionSpec:
    id: str                      # "file.open", "imaging.run", "view.toggle_theme"
    text: str
    category: str                # menu name: "File", "Edit", "View", "Data", "Process", "Imaging", "Analysis", "Tools", "Window", "Help"
    handler: str                 # name of a method on the main window, e.g. "_on_load_single_file"
    shortcut: str | None = None
    icon: str | None = None
    tooltip: str = ""
    needs: frozenset[str] = frozenset()   # subset of {"dataset", "result", "time_domain", "array", "idle"}
    toolbar: bool = False        # show in the command bar of its workspace
    workspace: str | None = None # restrict toolbar placement to one workspace

class ActionRegistry(QObject):
    def __init__(self, window: QMainWindow, specs: Sequence[ActionSpec]) -> None: ...
    def qaction(self, action_id: str) -> QAction: ...
    def by_category(self, category: str) -> list[QAction]: ...
    def all(self) -> list[tuple[ActionSpec, QAction]]: ...
    def refresh_enabled(self, flags: set[str]) -> None: ...   # called on dataset/result/task changes
```

2.2 Write `DEFAULT_ACTIONS: tuple[ActionSpec, ...]` in `actions.py`, covering **every** action that's
    built by hand in `_build_menu_bar`, `_build_top_bar` and `_on_open_command_palette` today, with the
    same shortcuts (Ctrl+O, Ctrl+S, Ctrl+Z, Ctrl+Y, Ctrl+T, Ctrl+K, Ctrl+F, F5, F11). Add `imaging.cancel`
    (Esc while a task is running), `view.reset_layout`, `view.density`, `window.workspace.<id>` (Ctrl+1…Ctrl+7).
2.3 Replace `_build_menu_bar` with a loop over categories in a fixed order. Keep `self.act_toggle_theme`
    as an alias to `registry.qaction("view.toggle_theme")`.
2.4 `CommandPaletteDialog` gets its list from `registry.all()`, plus "Go to: <workspace / page>"
    entries, with fuzzy match on text and category and the shortcut shown on the right.
2.5 `ShortcutsHelpDialog` builds its table from the registry. No hand-written list.
2.6 `flags` comes from one function, `MWILabMainWindow._capability_flags() -> set[str]`, which is called
    from `state.dataset_changed`, `state.result_changed` and `tasks.task_finished`. It replaces the
    scattered `setEnabled` calls in `_update_dataset_buttons` / `_update_result_buttons` for actions
    (panel buttons keep their lists for now).
2.7 Test `tests/test_gui_actions.py`: action ids are unique, every `handler` exists on the window, there
    are no duplicate shortcuts, and `imaging.run` is disabled with no dataset and enabled after the demo dataset loads.

**Done when:** the menus and palette look and behave as before but come from the registry, and the tests pass.

---

### Phase 3: Shell (activity bar, workspaces, document area, docks)

**Files:** `gui/shell/workspace.py`, `gui/shell/activity_bar.py`, `gui/shell/main_shell.py`,
`gui/shell/command_bar.py`, `gui/shell/layout_store.py`; edit `gui/app.py`; adapt `gui/widgets.py::SidebarTabsProxy`.

**Steps**
3.1 `workspace.py`:

```python
@dataclass(frozen=True)
class PageSpec:
    id: str            # "data.import", "data.sparams", "imaging.algorithms", ...
    title: str
    icon: str
    attr: str          # main-window attribute holding the panel, e.g. "algorithms_panel"
    legacy_index: int  # position in today's sidebar (0..14), keeps win.tabs stable

@dataclass(frozen=True)
class WorkspaceSpec:
    id: str            # "home", "data", "signal", "imaging", "studies", "ml", "report"
    title: str
    icon: str
    pages: tuple[PageSpec, ...]
    shortcut: str      # "Ctrl+1" ...
```

`WORKSPACES` lists the table in 4.2. `legacy_index` values: data 0, sparam 1, validation 2, tissue 3,
preprocessing 4, dsp 5, geometry 6, algorithms 7, psf 8, pipelines 9, comparison 10, optimization 11,
mldl 12, recommender 13, export 14. Home has no legacy index (use `-1`).

3.2 `activity_bar.py`: `ActivityBar(QWidget)` with `#ActivityBar`, a vertical stack of checkable
    `QToolButton`s (icon only, tooltip = title + shortcut), Settings and Help at the bottom.
    It emits `workspace_requested(str)`.
3.3 `main_shell.py`: `build_shell(win, workspaces) -> Shell` builds:
    - a `QStackedWidget` with one `QTabWidget` (`#DocumentTabs`, `documentMode=True`, not closable)
      per workspace, holding that workspace's panels. Wrap each panel in a `QScrollArea` only if it already scrolled.
    - `win.stack`: replace the flat `QStackedWidget` with `LegacyStackView`, a small object that
      exposes `indexOf(widget)` and `widget(i)` by `legacy_index`, so tests that use `win.stack` keep working.
    - `win.tabs`: a new `WorkspaceTabsProxy` (replaces `SidebarTabsProxy`). `count()` returns 15,
      `currentIndex()` returns the active page's `legacy_index`, and `setCurrentIndex(i)` switches to the
      owning workspace and selects that tab.
    - `_jump_to_panel_name(name)` goes through the same proxy.
3.4 `command_bar.py`: `CommandBar(QToolBar)` (`#CommandBar`, not movable). On workspace change it shows
    `ActionSpec`s with `toolbar=True` and `workspace in (None, current)`, a search box on the right that
    opens the palette, and the Run ▶ / Cancel ■ pair (shown only in Imaging and Studies).
    It replaces `_build_top_bar`. The dataset and pipeline pills move to the status bar.
3.5 Docks: create `dock_project` (left), `dock_properties` (right, tabs "Properties" and "Markers"; the
    current `marker_table` moves into the Markers tab), and `dock_console` (bottom, tabs Console, Tasks,
    Problems, History). Keep `win.dock_inspector` as an alias for `dock_properties`. Default: all visible.
    Bottom height is 160 px. Right width is 340 px.
3.6 `layout_store.py`: `QSettings("mwi_lab", "mwi_lab")`. Save `saveGeometry()`, `saveState(version=2)`,
    theme, density and last workspace on `closeEvent`, and restore after the shell is built. Add a
    `view.reset_layout` handler that restores the defaults. **Skip restore when `os_headless()`**, so tests are deterministic.
3.7 Remove the old `QListWidget` sidebar. `act_sidebar` becomes "Toggle Project Explorer".
3.8 Tests: update `tests/test_gui_compat_surface.py` to check that `win.tabs.setCurrentIndex(7)` shows
    `algorithms_panel` and that the active workspace is `"imaging"`. Add `tests/test_gui_shell.py`:
    Ctrl+1..7 switch workspaces, every page is reachable, and reset layout restores visible docks.

**Done when:** all old tests pass unchanged, screenshots show the activity bar + document tabs + 3 docks,
and resizing to 1280×720 doesn't clip any panel.

---

### Phase 4: Project explorer and history

**Files:** `gui/project/__init__.py`, `gui/project/model.py`, `gui/project/explorer.py`; small edits to `gui/state.py`.

**Steps**
4.1 `ProjectModel(QStandardItemModel)` rebuilds on `dataset_changed`, `result_changed` and `history_changed`. Tree:
    - **Datasets** → raw dataset name → one child per `processing_history` entry (the label is the step
      name; the tooltip is its parameters). The active step is bold.
    - **Results** → one child per `ExperimentManager` record (algorithm name, runtime, key metric).
    - **Pipelines** → saved pipeline files from the session.
    - **Markers** → count per plot.
4.2 `ProjectExplorer(QWidget)`: `QTreeView#ProjectTree` + a filter box. Double-clicking a result opens
    Imaging › Algorithms showing that result. Double-clicking a dataset step asks *"Revert to this step?"*
    and calls `state.undo()` the right number of times. The context menu has Rename (results only),
    Export…, Copy summary, and Delete result.
4.3 Add `AppState.revert_to(step_index: int) -> bool`, built on the existing undo stack. It's the only state change in this phase.
4.4 Bottom dock **History** tab: a read-only list of steps with time and parameters, the same data as the tree.
4.5 Bottom dock **Problems** tab: `validate_dataset` output (the same rows as `ValidationPanel`), with a
    severity icon. Clicking a row calls the existing `validation_panel._on_row_clicked` logic.
4.6 Tests: after the demo dataset + window + IFFT, the tree has 1 raw + 2 steps; `revert_to(1)` leaves 1
    step; after DAS, Results has 1 child.

**Done when:** the explorer reflects every state change live, and the tests pass.

---

### Phase 5: Properties inspector (forms out of the canvas)

**Files:** `gui/shell/inspector.py`; edits to `gui/panels/algorithms_panel.py`, `preprocessing_panel.py`,
`dsp_panel.py`, `psf_panel.py`, `geometry_panel.py`.

**Steps**
5.1 Define an optional panel protocol. Panels that don't implement it keep their current layout:

```python
class ProvidesProperties(Protocol):
    def properties_widget(self) -> QWidget | None: ...   # parameter form for the current selection
    properties_changed: Signal                            # emitted when the form must be re-fetched
```

5.2 `PropertyInspector` shows `active_page.properties_widget()` when the page changes. Otherwise it shows
    a read-only summary of the selected project item (dataset shape, band, mode; result metrics).
5.3 `AlgorithmsPanel`: move the ParamSpec form, the "Advanced JSON" toggle and the Run/Cancel buttons into
    `properties_widget()`. The central area keeps the browser on the left (about 35 %) and the result image +
    metrics on the right. **Re-parent the existing widgets.** Keep `cb_algo` and `btn_run` as the same objects.
5.4 Do the same for `PreprocessingPanel` (step parameters), `DSPToolboxPanel` (operator parameters),
    `PSFPanel` (window/target) and `GeometryPanel` (array builder fields). The central area becomes plot-first.
5.5 Every form row uses a shared `FormRow(label, widget, unit, help)` builder in `gui/widgets.py`: right-aligned
    label, fixed-width input, unit suffix label, and an ⓘ help tooltip. Replace ad-hoc `QHBoxLayout` rows in
    the five panels above.
5.6 Tests: switching to Imaging › Algorithms puts `algorithms_panel.btn_run` inside `dock_properties`;
    F5 still runs; existing algorithm/PSF tests pass unchanged.

**Done when:** at 1600×950 the Algorithms page shows browser + image + metrics without a vertical
scrollbar, and the parameters sit in the right dock.

---

### Phase 6: Home page and workflow stepper

**Files:** `gui/shell/home_page.py`, `gui/shell/stepper.py`; remove the welcome dialog auto-show (keep `WelcomeDialog` under Help).

**Steps**
6.1 `HomePage`: a 3-column grid of cards:
    - **Start**: Open file…, Open folder of Touchstone…, Open session…, and three demo buttons (point scatterer, 2-D MoM phantom, tissue phantom). Each one calls the existing handler.
    - **Recent**: `state.recent_files` with path and date. Clicking one calls `_open_path`.
    - **Guide**: the 7 workflow steps with one-line explanations and a "Show me" link that jumps to the page.
    The app opens on Home when no dataset is loaded.
6.2 `WorkflowStepper(QWidget#WorkflowStepper)`: 7 `StepChip`s. Their state comes from a pure function in `stepper.py`:

```python
def compute_steps(state: AppState, has_array: bool, n_runs: int, validation_worst: str) -> list[StepState]: ...
```

    Unit-test `compute_steps` without Qt widgets. Tooltips on blocked steps say exactly what's missing
    (re-use the text from `check_algorithm_compatibility` where it applies).
6.3 Put the stepper between the command bar and the document area (`addToolBarBreak` + a second toolbar, or a
    widget above the central stack). It can be hidden from View › Workflow Stepper.
6.4 Tests: `compute_steps` for no dataset / dataset only / dataset + time / + result / + 2 runs.

**Done when:** a first-time user can go from Home to a reconstructed image by following only the stepper, which you check in the screenshot sequence.

---

### Phase 7: Plot workbench polish

**Files:** `gui/plotting.py` (additive changes only), `gui/shell/plot_toolbar.py`.

**Steps**
7.1 `PlotToolbar`: a small icon strip attached to the top-right corner of every `MarkerPlotWidget` /
    `ImageMarkerWidget`: Auto-range, Crosshair (C), Add marker (M), Peak search, Region, Link X, Copy image,
    Export (PNG/SVG/CSV), Pop out, Fullscreen (F11). It uses the existing methods on the widgets and
    `PlotDetachController`. Don't re-implement them.
7.2 Split view: in Data › S-Params and Studies › Comparison, add a "Split ⧉" toggle that shows two plots side
    by side in a `QSplitter` (re-use the existing synced-image code in `ComparisonPanel`).
7.3 Cursor readouts show in the status bar (already wired via `cursor_readout`) and in the Markers tab of the right dock.
7.4 Theme switch re-styles all plots through `theme.plots.apply_plot_theme_everywhere(win, theme)`. Remove
    the per-panel refresh list in `_on_toggle_theme` if replotting isn't needed, and keep it if a test depends on it.

**Done when:** every plot has the same toolbar, the toolbar works in all 3 themes, and the marker tests pass.

---

### Phase 8: Status bar, notifications, long-task UX

**Files:** `gui/shell/status_bar.py`, `gui/shell/toasts.py`; edit `_run_async` in `gui/app.py`.

**Steps**
8.1 `SuiteStatusBar`: a state LED (Ready = green, Busy = amber, Error = red), the dataset summary pill
    (moved from the old top bar), cursor, backend (CPU / CUDA if torch sees it), optional libraries, and a task
    progress bar that shows the **real** percentage from `task_progress` (not the indeterminate `setRange(0, 0)`).
    Keep the attributes `lbl_status_msg`, `lbl_sb_cursor`, `lbl_sb_dataset`, `progress_bar`.
8.2 `Toast`: a non-modal notification at the bottom-right of the window, closing itself after 4 s, with an
    optional action button ("Open result", "Show log"). `_run_async` shows a toast on success when a task took
    over 2 s. Errors use the existing `report_exception` / `ErrorDialog`, unchanged.
8.3 The Tasks tab gets a per-row Cancel button and a duration column.
8.4 Window title: `mwi_lab — <dataset or project name>`, with `[*]` modified marker set when there are unsaved session changes.

**Done when:** running DAS shows progress %, a toast on completion, and a task row with duration.

---

### Phase 9: Cleanup, docs, packaging

**Steps**
9.1 Delete dead code: `SidebarTabsProxy`, `_build_top_bar`, `_install_shortcuts`, the old hand-made
    command list, and any `QStyle.SP_*` use.
9.2 Update `src/mwi_lab/gui/README.md` and `src/mwi_lab/gui/panels/README.md` with the new layout,
    the `PageSpec` / `ActionSpec` recipe, and "how to add a page in 3 steps" (Section 6 below).
9.3 Update `docs/GUI_FEATURE_MATRIX.md` locations (sidebar page → workspace › page).
9.4 Rebuild the Windows exe (`packaging/build_windows_exe.ps1`) and confirm icons load from the frozen app.
9.5 Final screenshots to `docs/screenshots/redesign/after/` in dark, light and high_contrast.

**Done when:** `python -m pytest -q` is green, the exe launches and shows icons, and the docs match the app.

---

## 6. Recipes (for future work)

**Add a new page**
1. Write `gui/panels/<name>_panel.py` (a QWidget; optional `properties_widget()`; `dataset_buttons` / `result_buttons` lists if needed).
2. Construct it in `MWILabMainWindow._build_panels()` as `self.<name>_panel`.
3. Add a `PageSpec(id="<workspace>.<name>", title=..., icon=..., attr="<name>_panel", legacy_index=-1)` to the right `WorkspaceSpec`.

**Add a new command**
1. Write the handler method on the matching controller (`gui/controllers/*.py`).
2. Add an `ActionSpec` to `DEFAULT_ACTIONS`. The menu, palette, shortcut help and (if `toolbar=True`) command bar update themselves.

**Add a new colour or style**
Add a token to every palette in `gui/theme/tokens.py`, then a selector in `gui/theme/qss.py`. Never style inline.

---

## 7. Acceptance checklist (whole redesign)

- [ ] 7 workspaces in the activity bar, Ctrl+1..7, and every one of the 15 original pages is reachable.
- [ ] Menus, command bar, palette and shortcut help are generated from `ActionRegistry`. There are no duplicate shortcuts.
- [ ] The project explorer shows datasets, steps and results live, and revert-to-step works.
- [ ] Parameters for Algorithms / Preprocessing / DSP / PSF / Geometry live in the Properties dock.
- [ ] The Home page and workflow stepper guide a new user from no data to an image.
- [ ] Every plot has the shared plot toolbar. Pop-out and fullscreen still work.
- [ ] 3 themes × 2 densities. There are no inline colour styles outside `gui/theme/`. Only SVG icons are used.
- [ ] The layout persists across restarts, Reset Layout works, and tests are unaffected by saved settings.
- [ ] The status bar shows real progress, toasts show on completion, and tasks can be cancelled per row.
- [ ] Full `pytest` is green, the compat surface test passes, and the exe build launches.
- [ ] Before/after screenshots are committed under `docs/screenshots/redesign/`.

---

## 8. Out of scope (don't do these)

- Rewriting the panels' internal logic or any algorithm/engine code.
- Switching toolkit (QML, web UI, Electron) or adding a new runtime dependency beyond what PySide6 ships (`QtSvg` is part of PySide6).
- Multi-window / multi-project support, cloud sync, plugins marketplace.
- Changing file formats (`.mwisession` stays as is; a project file is a later, separate task).
