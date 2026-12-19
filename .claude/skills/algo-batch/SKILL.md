---
name: algo-batch
description: Audit existing mwi_lab algorithms, add missing features/variants, or create missing standalone plugins with minimal tokens.
disable-model-invocation: true
---

Review and implement ONLY these `proposed_algorithm_id` cards from `docs/Algorithms Improvements and Study guide/mwi_lab_deep_research_report.md` (prefer the slim per-card files `docs/algo_cards/<id>.yaml`; superseded by `/algo-lean`):
**$ARGUMENTS**

### Step 1: Low-Token Audit (DO NOT read all ~40 algorithm files)
1. Read ONLY the YAML cards in `docs/Algorithms Improvements and Study guide/mwi_lab_deep_research_report.md` (prefer the slim per-card files `docs/algo_cards/<id>.yaml`; superseded by `/algo-lean`) matching `$ARGUMENTS` (note both `proposed_algorithm_id` and `improves`).
2. Run a single `Grep` for `algorithm_id` (and `def run|def apply|def analyze|def process`) across `src/mwi_lab/algorithms/` to map existing files.
3. For each requested card, read ONLY its matching existing file (if any) and classify it:
   - **SKIP**: Already implemented with the card's method, math, and `PARAMS`. Make no edits.
   - **UPDATE**: Existing file found (via `improves` or matching ID), but missing modes, `PARAMS`, or upgraded math. Add ONLY what is missing—preserve the existing `algorithm_id` and default behavior (expose upgrades via `choice` params or add a sibling file only if the math diverges substantially).
   - **CREATE**: Not present in the repo. Create a new standalone file in the folder matching `input_lane`, following `src/mwi_lab/algorithms/_TEMPLATE.py` (`KIND`, `SPEC = AlgorithmManifest(...)`, `PARAMS = [...]`, and lane entry function).

### Hard Rules
1. Never rewrite working code in existing algorithms—extend or patch cleanly.
2. Optional deps (`torch`, `finufft`, `xgboost`) MUST be lazy-imported inside the entry function with a clean fallback or informative `ImportError`.
3. Keep code compact and vectorized (`numpy`/`scipy`). No long docstrings or filler comments.

### Token-Saving Overrides
- **DO NOT run `pytest` yet** (implement/update first, test all at once later).
- Run only a 1-second import sanity check: `python -c "import mwi_lab.algorithms; print('ok')"`
- Make ONE git commit at the end (only if files changed): `algos: audit and update <comma-separated ids>`
- Reply ONLY with a compact status table: `ID | SKIP / UPDATE / CREATE | File | What was added`.