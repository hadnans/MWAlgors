"""#24 Automatic Fixture Removal (AFR).

Lane: Complex spectrum S(f) | Role: Calibration & metrology | Output: Processed dataset (signals)

Principle: TDR-assisted fixture bisection

Combines a 2x-Thru (or 1x reflect) measurement with time-domain gating to characterize and
remove the fixture automatically.

Assumptions: Symmetric fixture; measured thru.
Failure modes: Overlapping fixture/DUT reflections.

Entry point: ``apply(ds)``; standards are read from ``ds.calibration_info`` (skrf Network, .sNp path or (f, s)).
How to edit: change the function below; add or change a knob in ``PARAMS`` (the GUI form updates
itself). Principle test: ``tests/algorithms/test_algorithm_principles.py``.
"""

from __future__ import annotations

from typing import Any

from mwi_lab.algorithms._core.cal_standards import get_network
from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain

KIND = "transform"

SPEC = AlgorithmManifest(
    algorithm_id="afr",
    name="Automatic Fixture Removal (AFR)",
    original_number=24,
    category="Metrology & Calibration",
    implementation_status="implemented",
    requires_domain="frequency",
    input_lane="freq_complex",
    role="calibration",
    output_kind="processed_signal",
    regularizer="none",
    principle="TDR-assisted fixture bisection",
    requires_geometry=False,
    requires_calibration_standards=True,
    compute_cost="low",
    documentation={
        "physical_intuition": "Combines a 2x-Thru (or 1x reflect) measurement with time-domain gating to characterize and remove the fixture automatically.",
        "math_summary": "Fixture from gated 2x-Thru / reflect -> de-embed",
        "symbols": "—",
        "assumptions": "Symmetric fixture; measured thru.",
        "pros_cons": "Pros: automatic. Cons: symmetry and gating assumptions.",
        "complexity": "O(Nf log Nf)",
        "failure_modes": "Overlapping fixture/DUT reflections.",
    },
)

PARAMS: list[ParamSpec] = [ParamSpec("t_gate_start_s", "optional_float", None, min=0.0, unit="s", help="TDR gate start (used when no 2x-Thru)"), ParamSpec("t_gate_stop_s", "optional_float", None, min=0.0, unit="s", help="TDR gate stop")]



def apply(ds: MWIDataset, **params: Any) -> MWIDataset:
    """AFR: 2x-Thru bisection if ds.calibration_info['measured_2x_thru'] exists, else TDR gate from params."""
    from mwi_lab.preprocessing.calibration import apply_afr_deembedding
    thru = get_network(ds, "measured_2x_thru", required=False)
    t0, t1 = params.get("t_gate_start_s"), params.get("t_gate_stop_s")
    if thru is None and (t0 is None or t1 is None):
        raise ValueError("missing 'measured_2x_thru' in ds.calibration_info, or set t_gate_start_s and t_gate_stop_s.")
    return apply_afr_deembedding(ds, thru, t0, t1)
