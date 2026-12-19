---
name: gui-phase
description: Execute one phase of the mwi_lab GUI redesign with minimal token usage.
disable-model-invocation: true
---

Execute **Phase $ARGUMENTS** of `docs/GUI_REDESIGN_IMPLEMENTATION.md`.

### Hard Rules
1. Read ONLY Section 0, Section 3, and Phase $ARGUMENTS of `docs/GUI_REDESIGN_IMPLEMENTATION.md` (do not read other phases).
2. Never edit `algorithms/`, `core/`, `io/`, `geometry/`, `experiments/`, `export/`, or `cli/`.
3. No inline hex colors in `setStyleSheet(...)`; styling lives only in `gui/theme/`.
4. Keep every Section 3 compatibility attribute/alias intact.

### Token-Saving Overrides
- Do NOT run the full `pytest` suite.
- Do NOT run `tools/gui_screens.py` or inspect any screenshots.
- Do NOT make per-substep commits. Implement the full phase first, run targeted tests ONCE, fix any failures, then make ONE commit: `gui(phase$ARGUMENTS): <short summary>`.
- Always run pytest with:
  `rtk pytest <targeted_tests> -q --tb=short -x --no-header -W ignore`
- Keep explanations under 5 bullets. No filler.

### Targeted Test Map
- Phase 4: new project explorer test + `tests/test_gui_compat_surface.py`
- Phase 5: new inspector test + `tests/test_gui_compat_surface.py` + `tests/test_gui_algorithms_psf.py`
- Phase 6: pure-Python `compute_steps` unit test + `tests/test_gui_compat_surface.py`
- Phase 7: `tests/test_gui_smoke.py` + `tests/test_gui_compat_surface.py`
- Phase 8: new status/toast test + `tests/test_gui_smoke.py` + `tests/test_gui_compat_surface.py`
- Phase 9: code cleanup + docs only (user will run full pytest, screenshots, and exe build manually)