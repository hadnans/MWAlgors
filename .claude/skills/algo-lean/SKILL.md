---
name: algo-lean
description: Implement one batch of mwi_lab algorithms from docs/algo_cards/TASKS.md using minimal tokens (args "<NN>"), or write and run its tests later (args "test <NN>").
disable-model-invocation: true
---

Args: **$ARGUMENTS**. They are `NN` (implement batch NN) or `test NN` (test batch NN).

Python: always `.venv/Scripts/python.exe` (system python lacks numpy/mwi_lab). Registry count before batch 00: 54.

## Token budget rules (apply to every step)
- NEVER open `docs/Algorithms Improvements and Study guide/*` or `_TEMPLATE.py`/`spec.py`/`registry.py` (unless the batch row says to patch them). Everything you need is in the card + `CONTRACT.md`.
- Read only: (1) this batch's section of TASKS.md, (2) `docs/algo_cards/CONTRACT.md`, once, (3) the batch's `<id>.yaml` cards, (4) files the row marks PATCH/PROMOTE, or a file the row names "read X". Nothing else unless an import fails.
- Find things with `Grep`/`sed -n`; don't read whole files to find them. Don't re-read a file after editing it.
- No planning prose, no summaries between steps, no exploring. Write each new file in ONE `Write` call.
- Code style: compact, vectorized, docstring max 3 lines, `documentation` values one sentence each.

## Mode `NN` (implement)
1. `sed -n '/^## NN /,/^## /p' docs/algo_cards/TASKS.md`: this is your whole task list. Skip rows already `[x]`.
2. Read `docs/algo_cards/CONTRACT.md` and the cards for the batch ids (one `cat` with all of them).
3. For each row: NEW → write the file from the card (SPEC fields + PARAMS verbatim + math_summary). PATCH/PROMOTE → `Edit` only the needed lines; defaults must reproduce the old behaviour.
4. Sanity check, once for the whole batch:
   `.venv/Scripts/python.exe -c "from mwi_lab.algorithms.registry import build_algorithm_registry as b, DISCOVERY_ERRORS as E; r=b(); print(len(r), E or 'ok')"`
   Fix only the errors it reports.
5. Tick the rows `[x]` in TASKS.md (one `Edit`).
6. One commit: `git add <touched files> docs/algo_cards/TASKS.md && git commit -m "algos(batch NN): <ids>"` (append the Co-Authored-By trailer if the session asks for it).
7. Reply ONLY with: `id | NEW/PATCH/PROMOTE | file | lines` plus one line `deps missing: ...` if any optional dep was lazy-guarded.

## Mode `test NN` (run later, when usage refills)
1. Same step 1. For each id, `grep -A2 "validation_test" docs/algo_cards/<id>.yaml` (X rows: test that the default output is unchanged and the new option runs).
2. Write ONE file `tests/algorithms/test_batch_NN.py`. Use small synthetic data (reuse `_core.psf.point_target_dataset` / `born_point_dataset` and fixtures from `tests/algorithms/test_algorithm_principles.py`; `grep -n "def \|fixture" ` it first, don't read it all). Use `pytest.importorskip` for optional deps. Grids at most 32x32 so tests run in under 5 s each.
3. `.venv/Scripts/python.exe -m pytest tests/algorithms/test_batch_NN.py -x -q`. Fix the code or the test, max 3 rounds, then report what still fails.
4. Commit `tests(batch NN): validation tests`. Reply: `id | pass/fail | note`.
