# `gui/`: desktop app (PySide6 + pyqtgraph)

```
app.py        MWILabMainWindow: builds pages, menus, docks, status bar; theme, sessions, _run_async,
              dataset state. Inherits its handlers from controllers/.
controllers/  Handler mixins by task: data · preprocessing · algorithms (Run per KIND) · studies ·
              export · workbench (see controllers/README.md).
state.py      AppState: the current dataset, raw dataset, undo / redo, generation counter
              (stale background results are dropped).
workers.py    TaskManager: QThreadPool jobs with cooperative cancel; use MWILabMainWindow._run_async.
plotting.py   MarkerPlotWidget (curves, legend, markers, crosshair, region, linking), ImageMarkerWidget,
              MarkerTableWidget, pop-out / fullscreen controller, format_si().
markers.py    `Marker` on 1-D plots (line, dots, draggable value chip), `ImageCursor` on images.
theme/        Dark / light / high-contrast palettes, QSS, and icons and plots that follow a theme switch.
motion.py     Page fades and theme cross-fade; off when Windows animations are off.
tutorial_dialog.py  See-through guide card with an arrow to each control (`TUTORIAL_STOPS`).
param_form.py Typed inputs for ParamSpec parameters (Algorithms page and Workbench).
widgets.py    Small builders: make_card, make_page_header, buttons, constrain_input, scroll columns, `TileRow`
              (key figures), `FindingsList` (conclusions with a mark), `WrapRow` (buttons that wrap),
              `ReflowGrid` (equal columns that follow the width), `ElidedLabel` (one line that ends in "…"),
              `PageTabs` (tabs that never make a page taller than it needs to be).
dialog_kit.py What all dialogs share: heading with icon, `Notice` (one line of advice), button row, key caps, cards.
dialogs.py    Calibration, welcome, shortcuts, about, antennas of each file, columns of a CSV file.
import_dialog.py    One window for a scan folder: files and antennas, positions with a map, empty scan, medium.
command_palette.py  Ctrl+K: commands, pages, algorithms and recent scans. `rank()` decides the order.
result_window.py    An image in its own window with its key figures; all slices of a volume on one page.
errors.py     Global exception hook, Qt message routing (timer noise filtered), crash log. `explain_error`
              turns a message into plain words.
session.py    Save / restore .mwisession (dataset, markers, results).
panels/       One file per page (see panels/README.md).
shell/        Activity bar, workspaces (`PageSpec` / `WorkspaceSpec`), `ActionRegistry` (`ActionSpec`),
              command bar, workflow stepper, Home page, properties inspector, status bar, toasts, layout store.
project/      Project explorer, History and Problems views.
```

## Layout

Activity bar (left) selects a workspace; each workspace holds document tabs (pages). Docks: Project
(left), Properties & Markers (right), Console / Tasks / Problems / History (bottom). A command bar and the
workflow stepper sit on top; the status bar shows progress, task state and cursor readout.

Workspaces: Home · Workbench (Ctrl+8) · Data · Signal · Imaging · Studies · ML Lab · Report (Ctrl+1 to Ctrl+7).
`win.tabs` / `win.stack` keep the flat 15-page index for compatibility.

## Changing the dataset

The steps from the raw scan to the active data are the *processing recipe* (`pipelines/recipe.py`), stored
with the dataset and shown on the Workbench. Change data with `self._apply_steps(Step("medium", {"er": 4}))`:
the step stays editable. `self._push_dataset_step(ds)` without steps still works, but the change is kept as one
fixed step that cannot be edited and locks the steps before it. A new operation is one `OpSpec` in `OPS`;
transform algorithms are added from the registry by themselves.

## Recipes

**Add a page**
1. Write `panels/<name>_panel.py` (a `QWidget`; optional `properties_widget()`; `dataset_buttons` /
   `result_buttons` lists if needed).
2. Construct it in `MWILabMainWindow._build_panels()` as `self.<name>_panel`.
3. Add a `PageSpec(id="<workspace>.<name>", title=..., icon=..., attr="<name>_panel", legacy_index=-1)`
   to the right `WorkspaceSpec` in `shell/workspace.py`.

**Add a command**: write the handler on the matching controller, then add an `ActionSpec` to
`DEFAULT_ACTIONS` in `shell/actions.py`. Menu, palette, shortcut help and (with `toolbar=True`) the
command bar update themselves.

**Add a colour or style**: add a token to every palette in `theme/tokens.py`, then a selector in
`theme/qss.py`. Never call `setStyleSheet` with literal colours elsewhere.
Windows without a parent need `style_window(window)`; set icons with `set_icon` so they recolour. Buttons use
the icons in `resources/icons` (Lucide style), not symbols from a font. `icon_url()` gives a stylesheet a coloured copy.

**Add a dialog**: build it from `dialog_kit.py`. Say what is missing in the `Notice` while the user types, and
keep the accept button off until it is right, instead of a message box afterwards.

**Properties panel**: a page returns its form from `properties_widget()`. `shell/inspector.py::fit_narrow` makes
it fit: labels move above long fields, and menus get room for their longest entry.
The stylesheet is set per window, not on the QApplication: that made a theme switch take seconds.

**Escape `&`** with `safe_text` only in buttons, tabs, menus and group titles. Labels, lists and combo boxes
draw a single `&` correctly and would show `&&`.

## Conventions

- **Plots**: use `MarkerPlotWidget.plot_curve(x, y, name, color, style)`. It decimates large arrays, keeps
  the legend (auto columns, click a swatch to hide a curve; the part all names share is left out) and feeds the
  marker table. Give `x_unit` and `y_unit` in SI or prefixed form (`"GHz"`, `"ns"`, `"dB"`). Readouts use
  `format_si`. Inside a card with a heading pass `name=` instead of `title=`, so it is not written twice.
- **Markers**: double-click a curve (or M) to add, drag the line or the chip, arrow keys to nudge, Δ reference. The chips lay themselves out so
  they never overlap each other or the legend.
- **Long work**: always go through `_run_async(fn, on_done, label, trigger_widgets=...)`. Never block the
  GUI thread and never touch widgets inside `fn`.
- **Algorithms**: panels never hard-code algorithm parameters. The Algorithms page builds its form from
  the plugin's `PARAMS`, its badges from `SPEC`, and its Run behaviour from `KIND`.

Shortcuts: F5 runs the selected algorithm · Ctrl+F finds an algorithm · Ctrl+K opens the command palette ·
Ctrl+T toggles the theme · Ctrl+Z / Ctrl+Y undo / redo a dataset step.
