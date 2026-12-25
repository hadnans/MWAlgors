# GUI test & fix tasks (state file: tick `[x]` when done)

Scope: the 9-phase redesign in `docs/GUI_REDESIGN_IMPLEMENTATION.md`. Its anatomy is in §4.1 and its acceptance list in §7. Do NOT read the whole doc.
No screenshots, ever. All checks are text output from `tools/gui_audit.py` (offscreen Qt) and pytest.
Python: `.venv/Scripts/python.exe`. Pytest: `rtk pytest <files> -q --tb=short -x --no-header -W ignore`.
Never edit `algorithms/ core/ io/ geometry/ experiments/ export/ cli/`. Styling only in `gui/theme/`, with no inline hex colours. Keep the `tests/test_gui_compat_surface.py` aliases.

## G0 Build the text-only auditor (once)
- [x] (25 Dec 2026) Write `tools/gui_audit.py` (target ≤150 lines). Set `QT_QPA_PLATFORM=offscreen` and `QT_QPA_FONTDIR=C:\Windows\Fonts`, then build `MWILabMainWindow` from `mwi_lab.gui.app` the same way `tests/test_gui_smoke.py` does (`grep -n "MWILabMainWindow(" tests/test_gui_smoke.py`). Clear saved settings first (`LayoutStore().clear()`).
  It runs the audit in each **scenario** and prints one line per problem, `SCENARIO | CHECK | objectName/class(text) | detail`, then a final `TOTAL n`:
  - Scenarios: `default` (1420x880), `min` (1280x720), `console_toggled` (hide then show `dock_console`, exactly as the View menu does), `console_action` (run the "Open Console & Tasks Dock" palette lambda), `every workspace` (emit `shell.activity_bar.workspace_requested` for each id), plus `theme x density` (3x2, via the theme API; `grep -n "def apply_theme\|density" src/mwi_lab/gui/theme/*.py`).
  - Checks per visible widget (walk `win.findChildren(QWidget)`, skip hidden ones and those with zero size):
    1. `CENTRAL_SQUEEZED`: `win.centralWidget()` width < 560 or height < 300.
    2. `DOCK_OVERSIZE`: bottom dock height > 35% of the window, or a side dock wider than 30%.
    3. `CLIPPED`: the widget's rect is not inside its parent's rect (tolerance 2 px).
    4. `SQUASHED`: `size() < minimumSizeHint()` in either dimension.
    5. `TEXT_CUT`: for `QAbstractButton`/`QLabel` without word-wrap, `fontMetrics().horizontalAdvance(text) + 16 > width()`.
    6. `OVERLAP`: two visible sibling widgets in the same layout whose geometries intersect.
    7. `BTN_ODD`: inside one `QHBoxLayout`, buttons with differing heights (> 4 px), or a lone button stretched over 60% of its row's width.
    8. Global (once): `DUP_SHORTCUT` from `ActionRegistry` (`grep -n "class ActionRegistry" -A30 src/mwi_lab/gui/shell/actions.py`), `WORKSPACES != 8` (the seven and the Workbench), and `INLINE_HEX` = `grep -rnE "setStyleSheet\(.*#[0-9a-fA-F]{3,6}" src/mwi_lab/gui --include=*.py | grep -v gui/theme/`.
  - Flags: `--scenario NAME` and `--check NAME` filters, and `--max 40` to cap the lines printed. Exit code 1 if TOTAL > 0.

## G1 Baseline
- [ ] Run the auditor once and save its output to `docs/gui_test/audit_baseline.txt`. Run the GUI tests once: `tests/test_gui_*.py tests/test_phase2_gui_pipelines.py tests/test_feature1_tissue_gui.py`. Record failures below as F-rows, one line each.

## G2 Known issue: main window crowded when the console opens (start here)
Pointers (`src/mwi_lab/gui/app.py`):
- Lines ~461-493 create `dock_console`: a bottom dock with a 4-tab `QTabWidget`. There is no `setCorner`, so the bottom area spans the full width and squeezes both side docks as well as the centre. Its size is set only once, with `resizeDocks(..., [160])`.
- Line ~498 is the View-menu `toggleViewAction()`. Line ~647 (palette "Open Console & Tasks Dock") and line ~759 (toast "Show log") call `dock_console.show()` with **no resize**, so Qt restores whatever size the dock had before. A saved `windowState` (`shell/layout_store.py` `restore`) can also bring back an oversized dock.
- Lines ~346-356: the stepper toolbar is a second top toolbar row (`addToolBarBreak`), which costs vertical space at 1280x720.
- `_on_reset_layout` (~553-566) is the reference for default sizes (220 / 340 / 160).
Fix ideas, smallest first; stop as soon as the auditor is clean:
- [ ] a) `setCorner(BottomLeft, LeftDockWidgetArea)` and `setCorner(BottomRight, RightDockWidgetArea)`, so the console takes only the centre column.
- [ ] b) One helper, `_show_console(tab=None)`: show the dock, then `resizeDocks([dock_console], [min(160, 25% of height)])` and optionally select a tab. Route lines ~647 and ~759, and the toggle action's `toggled(True)`, through it.
- [ ] c) Console contents: `setMinimumHeight(90)` on the tab widget and no large minimum on the children (the tasks table and the cancel button row).
- [ ] d) Give the central widget a minimum size (560x300). At heights below 760, hide the stepper toolbar or merge it into the command bar row.
- [ ] e) Bump `STATE_VERSION` in `layout_store.py` so stale oversized saved layouts are dropped.

## G3 Misplaced buttons and other audit findings
- [ ] Fix the `TEXT_CUT`, `BTN_ODD`, `CLIPPED`, `OVERLAP` and `SQUASHED` lines in the order of the auditor's output, grouped by file. Typical fixes: `addStretch` before right-aligned button rows; consistent `make_secondary_button`/`make_primary_button` use; `setSizePolicy(Maximum, Fixed)` on buttons; shorter labels with the long text moved to the tooltip; `setWordWrap(True)` on long labels. Known candidates: the Tasks tab's "Cancel All Active Tasks" button (app.py ~477), the Markers copy/export row (~440), and the panels in `gui/panels/*.py` (find their button rows with `grep -n "QHBoxLayout\|addWidget(btn" <file>`).

## G4 Phase acceptance (from §7; map each item to a test)
- [ ] For §7 items with no test yet, add ONE test file, `tests/test_gui_acceptance.py`, holding small offscreen tests: 7 workspaces and Ctrl+1..7; all 15 legacy pages reachable through `win.tabs.setCurrentIndex`; no duplicate shortcuts; Reset Layout restores sizes; the console opens at ≤ 25% height (a regression test for G2); and `gui_audit` returns 0 problems in the `default` and `console_toggled` scenarios (import its `run_audit()` function, don't shell out).
Phase → existing test: P3 `test_gui_shell.py`; P2 `test_gui_actions.py`; P1 `test_gui_theme.py`; P4 `test_gui_project_explorer.py`; P5 `test_gui_inspector.py`, `test_gui_algorithms_psf.py`; P6 `test_gui_stepper.py`; P7/P8 `test_gui_smoke.py`, `test_gui_status_toasts.py`; P9 `test_gui_compat_surface.py`.

## Findings log (Sonnet appends here: `F<n> | test/check | file:line | status`)
