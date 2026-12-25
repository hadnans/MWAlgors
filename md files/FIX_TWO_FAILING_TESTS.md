# How to fix the two failing tests

**Done on 25 December 2026.** Both tests now open the page first, with `win._goto_page("signal.dsp")` and
`win._goto_page("imaging.geometry")`. That does the same as the lines suggested below, so nothing is left to apply.

| Test file | Failing test | Error |
|---|---|---|
| `tests/test_gui_smoke.py` | `test_main_window_exhaustive_smoke_and_edge_datasets` | `assert None is not None` (line 344) |
| `tests/test_feature1_tissue_gui.py` | `test_tissue_panel_end_to_end` | `JSONDecodeError: Expecting value` (line 112) |

## Cause

`src/mwi_lab/gui/app.py` now refreshes only the visible page after a data change. The other pages are
listed in `_stale_pages` and refresh when they are opened.

Both tests read a page without opening it:

- The smoke test presses "apply" on the DSP page, which does not have the new data yet, so nothing is applied.
- The tissue test reads the checks text on the Geometry page, which is still empty.

A user always opens a page before using it, so the tests need the change and the program does not.

## Fix

Open the page first. Add one line to each test.

### 1. `tests/test_gui_smoke.py`

Under the comment `# DSP Toolbox: Apply to Active Dataset + Time-Frequency tabs`, add the first line:

```python
    win.tabs.setCurrentIndex(win.stack.indexOf(win.dsp_panel))  # hidden pages refresh when opened
    win.dsp_panel.chk_gate.setChecked(True)
    win.dsp_panel.recompute()
```

### 2. `tests/test_feature1_tissue_gui.py`

After `import json`, add the first line:

```python
    win.tabs.setCurrentIndex(win.stack.indexOf(win.geometry_panel))  # hidden pages refresh when opened
    geo = json.loads(win.geometry_panel.txt_geom_checks.toPlainText())
```

Both lines were tried on copies of the tests: 8 of 8 and 1 of 1 passed. The unchanged originals still failed.

## Check

Wait until no other work is changing files in this folder. Then run the two files (about 1.5 minutes):

```powershell
.venv\Scripts\python.exe tools\run_tests.py tests/test_gui_smoke.py tests/test_feature1_tissue_gui.py
```

Then run everything (about 4 to 6 minutes):

```powershell
.venv\Scripts\python.exe tools\run_tests.py
```

- The tissue test rewrites `docs/screenshots/feature1_*.png` on every run. That is normal.
- "TIMEOUT after 300 s" can mean the computer was busy. Run that file alone before looking for a fault.
- If another test finds an empty or old page, check first whether it opens the page before reading it.
