---
description: Fix specific GUI audit lines with minimal diffs
argument-hint: <CHECK or objectName, e.g. TEXT_CUT or dock_console>
---

1. `.venv/Scripts/python.exe tools/gui_audit.py --max 20 | grep -i "$ARGUMENTS"`
2. For each line, `Grep` for the widget's text/objectName in `src/mwi_lab/gui`, read ±15 lines, and apply the smallest fix (layout stretch, size policy, word-wrap, shorter label with a tooltip). Styling goes only in `gui/theme/`.
3. Re-run step 1 and `rtk pytest tests/test_gui_compat_surface.py tests/test_gui_smoke.py -q --tb=short -x --no-header -W ignore`.
4. Log each fix in the Findings log of `docs/gui_test/GUI_TASKS.md`, then make one commit `gui(fix): $ARGUMENTS`, staging only touched files.
Reply: `before -> after` count, and the files changed. No screenshots.
