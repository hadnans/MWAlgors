# `gui/controllers/`: what the main window does

The main window's handlers, grouped by task and moved out of `app.py`. Each file holds one mixin
class, and `MWILabMainWindow` inherits from all of them:

```python
class MWILabMainWindow(DataController, PreprocessingController, AlgorithmsController,
                       StudiesController, ExportController, WorkbenchController, QMainWindow): ...
```

So `self` inside a handler is the main window. Handlers use its panels (`self.algorithms_panel`),
its state (`self.state`, `self.dataset`, `self.last_result`) and `self._run_async(...)` directly. Every
handler keeps its old name (`win._on_run_algorithm()` still works), and the signal wiring stays in
`app.py`.

| File | Handlers |
|---|---|
| `data.py` | drag and drop, `_open_path`, file / multi-Touchstone / folder / ZIP loading, CSV column mapping, synthetic point targets, 2D and tissue phantoms |
| `preprocessing.py` | antenna array, medium and tissue background, dispersion, window, background subtraction, frequency → time, gating, extra operations, calibration dialog, undo / redo / reset, DSP commit |
| `algorithms.py` | selection, compatibility badge, Run for every algorithm KIND, cancel, image redraw, jump to the PSF tab, hybrid pipelines |
| `studies.py` | comparison, channel-reduction study, parameter optimization, ML / DL lab, recommender |
| `export.py` | dataset / image / bundle export, report builder, batch run of a folder, pytest runner |
| `workbench.py` | recipe edits, signal previews, "Update by itself", the algorithm choice shared with the Algorithms page |
| `_common.py` | `os_headless()` (never open modal dialogs offscreen) and the shared `gui.app` logger |

`app.py` keeps the window's own work: building pages, menus, docks and the status bar, the theme,
the command palette, sessions, `_run_async`, and dataset state and history.

## Adding a handler

1. Put it in the controller for its task. Use a new file only for a new area, and add that class to
   `__init__.py` and to the class list of `MWILabMainWindow`.
2. Connect it in `app.py` where the panel is built, for example `on_run=self._on_my_action`.
3. Keep math out of it: call a library function, run anything slow through `self._run_async`, and
   update widgets only in the `on_done` callback.
