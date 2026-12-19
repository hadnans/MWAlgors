---
name: gui-test
description: Test and fix the redesigned mwi_lab GUI with minimal tokens and no screenshots. Args "G0" | "G1" | "G2" | "G3" | "G4" | "check".
disable-model-invocation: true
---

Task: **$ARGUMENTS**. The state file is `docs/gui_test/GUI_TASKS.md`.

## Token rules
- NEVER take or read screenshots, never run `tools/gui_screens.py`, and never launch the GUI with a window. Offscreen only.
- Read only: (1) this task's section, `sed -n '/^## $ARGUMENTS /,/^## /p' docs/gui_test/GUI_TASKS.md` (for `check`, the G1 section); (2) the lines a pointer names, `sed -n 'A,Bp' file`, with ±15 lines of context. Never read whole GUI files, `app.py` (865 lines) in particular, and never read `GUI_REDESIGN_IMPLEMENTATION.md` beyond §4.1/§7.
- Find code with `Grep`, not by reading. Don't re-read files after an edit.
- Run the auditor with filters (`--scenario`/`--check`/`--max 40`) after each fix group, not the full suite.
- pytest: `rtk pytest <files> -q --tb=short -x --no-header -W ignore`, targeted files only (the map is in G4).
- No prose between steps. Give each fix the smallest diff that clears its audit line.

## Flow per task
1. Print the section. Skip rows already `[x]`.
2. Do the rows (G0 writes `tools/gui_audit.py` in ONE `Write`; G2/G3 fix code; G4 writes `tests/test_gui_acceptance.py`).
3. Verify: `.venv/Scripts/python.exe tools/gui_audit.py --max 40`, then the targeted tests for the files you touched plus `tests/test_gui_compat_surface.py`.
4. If you can't clear an audit line in 2 attempts, mark it as a false positive in the auditor (allow-list with a reason) or log it in the Findings log. Move on.
5. Tick the rows, add a Findings log line for each fix (`F<n> | check | file:line | fixed`), then make ONE commit: `gui(test-$ARGUMENTS): <summary>`. Stage only the files you touched (another session may be editing `src/mwi_lab/algorithms/`).
6. Reply ONLY with: `TOTAL before -> after`, one line per fixed item, and the failing tests, if any.

## `check` (quick regression run any time)
Run the auditor (`--max 25`) and the GUI test files listed in G1. Report counts only. No edits.
