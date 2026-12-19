# `gui/`: desktop app (PySide6 + pyqtgraph)

```
app.py        MWILabMainWindow: builds pages, menus, docks, status bar; theme, sessions, _run_async,
              dataset state. Inherits its handlers from controllers/.
controllers/  Handler mixins by task: data · preprocessing · algorithms (Run per KIND) · studies ·
              export (see controllers/README.md).
state.py      AppState: the current dataset, raw dataset, undo / redo, generation counter
              (stale background results are dropped).
workers.py    TaskManager: QThreadPool jobs with cooperative cancel; use MWILabMainWindow._run_async.
plotting.py   MarkerPlotWidget (curves, legend, markers, crosshair, region, linking), ImageMarkerWidget,
              MarkerTableWidget, pop-out / fullscreen controller, format_si().
theme.py      Dark / light palettes, design tokens and the QSS stylesheet.
widgets.py    Small builders: make_card, make_page_header, buttons, constrain_input, scroll columns.
dialogs.py    Calibration dialog, command palette (Ctrl+K), welcome tour, shortcuts help.
errors.py     Global exception hook, Qt message routing (timer noise filtered), crash log.
session.py    Save / restore .mwisession (dataset, markers, results).
panels/       One file per sidebar page (see panels/README.md).
```

## Conventions

- **Plots**: use `MarkerPlotWidget.plot_curve(x, y, name, color, style)`. It decimates large arrays, keeps
  the legend (auto columns, click a swatch to hide a curve) and feeds the marker table. Give `x_unit` and
  `y_unit` in SI or prefixed form (`"GHz"`, `"ns"`, `"dB"`). Readouts use `format_si`.
- **Markers**: click to add, drag, arrow keys to nudge, set a Δ reference. The chips lay themselves out so
  they never overlap each other or the legend.
- **Long work**: always go through `_run_async(fn, on_done, label, trigger_widgets=...)`. Never block the
  GUI thread and never touch widgets inside `fn`.
- **Algorithms**: panels never hard-code algorithm parameters. The Algorithms page builds its form from
  the plugin's `PARAMS`, its badges from `SPEC`, and its Run behaviour from `KIND`.

Shortcuts: F5 runs the selected algorithm · Ctrl+F finds an algorithm · Ctrl+K opens the command palette ·
Ctrl+T toggles the theme · Ctrl+Z / Ctrl+Y undo / redo a dataset step.
