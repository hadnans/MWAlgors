# Plugin contract cheat-sheet (read this INSTEAD of _TEMPLATE.py / spec.py / registry.py)

Discovery: any `.py` in a package listed in `registry.PLUGIN_PACKAGES` is a plugin (auto). No registry edits except adding a package in batch 00.

## File skeleton
```python
"""<Name>. Lane: <lane> | Role: <role> | Output: <output_kind>. Principle: <one line>."""
from __future__ import annotations
from typing import Any
import numpy as np
from mwi_lab.algorithms._core.results import make_result, finalize_chi_result
from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain

KIND = "image"  # image->run(ds,domain) | transform->apply(ds)->MWIDataset | analysis->analyze(ds)->dict | postprocess->process(result,domain)->ReconstructionResult
SPEC = AlgorithmManifest(
    algorithm_id="<card proposed_algorithm_id>", name="<card name>", original_number=None,
    category="<A->Beamforming | B->Inverse Scattering | C->Machine Learning | D->Calibration | NEW:X -> X>",
    implementation_status="implemented",
    requires_domain="time|frequency|multistatic|image|feature|any", input_lane="<lane>", role="<role>",
    output_kind="<output_kind>", regularizer="none", regularization_param=None,
    psf_kind="linear|effective|resolution_kernel|none", principle="<card principle>",
    requires_complex_phase=False, compute_cost="low|medium|high",
    documentation={"physical_intuition": "...", "math_summary": "...", "symbols": "...", "assumptions": "...",
                   "pros_cons": "...", "complexity": "<card complexity>", "failure_modes": "<card failure_modes>"},
)
PARAMS = [ParamSpec("name", "float|int|bool|choice|str|complex|optional_int|optional_float", default,
                    min=..., max=..., step=..., choices=("a","b"), unit="", help="...", log_scale=False)]

def run(ds: MWIDataset, domain: ImagingDomain, **params: Any) -> ReconstructionResult:
    ...  # entry name depends on KIND (see above); kwargs == PARAMS names
```
Card params `{name,type,default,min,max,unit,help}` map 1:1 to `ParamSpec`. `choice` defaults: put options from `help` ("a | b | c") into `choices=`.

## Data (MWIDataset)
`ds.S [n_tx,n_rx,n_freq] complex` · `ds.frequencies [F] Hz` · `ds.time_signals [n_ch,n_t]` · `ds.time [n_t]` ·
`ds.antenna_positions [n_ant,3]` · `ds.tx_rx_pairs [n_ch,2]` · `ds.propagation_velocity` · `ds.permittivity_bg` ·
`ds.reference_time_signals` · `ds.metadata dict` · `ds.copy()` · `ds.get_tx_rx_positions()` · `ds.n_freq/n_tx/n_rx/n_channels` · `ds.processing_history.append(str)`
Domain: `domain.points [P,2|3]`, `domain.grid_shape`.
ReconstructionResult: `.intensity` `.complex_image` `.magnitude` `.normalized_image` `.log_image_db` `.permittivity_map` `.image_shape` `.algorithm_name` `.processing_history`.
Postprocess pattern (from `postprocessing/adaptive_otsu.py`): `out = copy.deepcopy(result)`; edit `out.intensity`; `out.finalize_representations()`; `out.processing_history.append(...)`; return `out`.

## Reusable helpers (import, don't reimplement)
- `_core.delays.compute_bistatic_delays(ds, domain) -> (tau[P,M], ..)` ; `interpolate_traces_at_delays(traces, t, tau) -> [P,M]`
- `_core.operators.build_linear_system(ds, domain, freq_index=0, n_freqs=1) -> (A, d)` ; `extract_data_and_operator(ds, domain, freq_index) -> (op: Forward2DTMOperator, data, ...)` ; `select_frequency_indices(ds, freq_index, n_freqs)`
- `_core.regularization.choose_lambda(A, d, rule="gcv"|"l_curve"|"discrepancy"[|"upre" after batch 02], noise_level=None) -> LambdaChoice(.lam_abs,.lam_rel)` ; `svd_path(s, beta, d_perp2, lams)` ; `LAMBDA_RULES`
- `_core.results.make_result(algo_id, name, domain, ds, intensity[P], config, complex_image=None, warnings=None)` ; `finalize_chi_result(algo_id, name, chi_vec, ds, domain, config, history=None, metadata=None)` (quantitative contrast)
- `mwi_lab.preprocessing.calibration`: `apply_solt_calibration`, `apply_trl_calibration`, `apply_2x_thru_deembedding`, `apply_afr_deembedding`, `apply_reference_plane_extension`
- `mwi_lab.ml.lab`: `run_supervised_classifier`, `require_torch()`, `build_cnn_classifier`, `build_ann_direct_inversion`
- Torch/finufft/xgboost/pyriemann/skrf: import INSIDE the entry fn; on ImportError raise `ImportError("<pkg> needed: pip install <pkg>")` or fall back to numpy.

## Rules
1. Keep `algorithm_id` of existing files stable; extend with a `choice` param whose default = old behaviour, or add a sibling file.
2. numpy/scipy vectorized, compact; no long docstrings; no tests now.
3. Raise `ValueError` with a one-line fix hint when required data is missing (e.g. `ds.S is None`).
