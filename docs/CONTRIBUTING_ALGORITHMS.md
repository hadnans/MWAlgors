# Adding or editing an algorithm

## Edit an existing one

1. Find its file: `mwi-lab list-algorithms`, the folder READMEs, or the *File:* line on the
   Algorithms page → Principle tab.
2. Change the math in its kernel function. Keep the entry function's signature.
3. To add a knob, append a `ParamSpec(...)` to `PARAMS` and add a keyword argument with the same name.
   The GUI form, validation and docs pick it up.
4. Check it:
   ```powershell
   .venv\Scripts\python.exe -m pytest tests\algorithms -q
   ```
   ```powershell
   .venv\Scripts\python.exe tools\gen_algorithm_docs.py
   ```

## Add a new one

1. Copy `src/mwi_lab/algorithms/_TEMPLATE.py` into the folder of its **input lane**
   (`time_domain/`, `frequency_domain/`, `multistatic/`, `regularized_inverse/`, …) and rename it.
2. Fill in `SPEC`:
   - `algorithm_id` must be unique (snake_case). Pipelines, sessions and the CLI use it.
   - Set `input_lane`, `role` and `output_kind` from the vocabularies in `_core/spec.py`. The registry
     rejects unknown values.
   - A regularized method sets `regularizer` and `regularization_param` (the name of its λ knob).
   - `psf_kind`: `linear` (true PSF), `effective` (nonlinear or adaptive), `resolution_kernel`
     (regularized linear inverse) or `none`.
   - Requirement flags (`requires_complex_phase`, `requires_multistatic`, `min_channels` …) drive the
     compatibility check that greys the algorithm out in the GUI.
3. Pick `KIND` and implement the matching entry function:

   | KIND | Entry | Returns |
   |---|---|---|
   | `image` | `run(ds, domain, **p)` | `ReconstructionResult` (use `make_result` / `finalize_chi_result`) |
   | `transform` | `apply(ds, **p)` | a new `MWIDataset` (copy it; append to `processing_history`) |
   | `analysis` | `analyze(ds, **p)` | `{"title", "x", "x_label", "x_unit", "curves": {name: array}, "y_label", "y_unit", "summary": {}}` |
   | `postprocess` | `process(result, domain, **p)` | `ReconstructionResult` |
   | `unavailable` | — | set `HOW_TO_RUN = "Needs …"`; never mark it "implemented" |

4. Add a **principle test** in `tests/algorithms/test_algorithm_principles.py`: a small synthetic case
   whose answer you know (for example, it localizes a point target within 12 mm, or a larger λ gives a
   smoother image).
5. Run the tests and the docs generator (step 4 of the edit list above). The registry test fails if
   discovery reports an error, and the docs test fails if a README is stale.

## Rules of thumb

- Keep kernels plain numpy on `MWIDataset` fields: no GUI imports, no global state.
- Raise `ValueError` with a sentence that tells the user what to do ("needs time traces: run
  Frequency → Time first"). The GUI shows it as is.
- Put math that two files share into `_core/`.
- Move parameters into `PARAMS` rather than hard-coding them. The optimizer and the GUI can only
  reach knobs that are listed there.
