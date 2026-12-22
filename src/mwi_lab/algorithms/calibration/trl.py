"""#21 TRL Calibration.

Lane: Complex spectrum S(f) | Role: Calibration & metrology | Output: Processed dataset (signals)

Principle: Error boxes from Thru, Reflect, Line (eigenvalue problem)

Uses a Thru, an unknown-but-symmetric Reflect and one or more Lines to solve the error boxes
without fully known standards.

Assumptions: Line lengths differ by 20-160 deg of phase; same line impedance.
Failure modes: Line phase near 0 or 180 deg makes the problem singular.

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
    algorithm_id="trl",
    name="TRL Calibration",
    original_number=21,
    category="Metrology & Calibration",
    implementation_status="implemented",
    requires_domain="frequency",
    input_lane="freq_complex",
    role="calibration",
    output_kind="processed_signal",
    regularizer="none",
    principle="Error boxes from Thru, Reflect, Line (eigenvalue problem)",
    requires_geometry=False,
    requires_calibration_standards=True,
    compute_cost="low",
    documentation={
        "physical_intuition": "Uses a Thru, an unknown-but-symmetric Reflect and one or more Lines to solve the error boxes without fully known standards.",
        "math_summary": "T_line T_thru^-1 eigen-decomposition -> error boxes; multiline-TRL for broadband",
        "symbols": "T: cascade (T-) matrices",
        "assumptions": "Line lengths differ by 20-160 deg of phase; same line impedance.",
        "pros_cons": "Pros: very accurate, self-calibrating standards. Cons: band-limited per line.",
        "complexity": "O(Nf)",
        "failure_modes": "Line phase near 0 or 180 deg makes the problem singular.",
    },
)

PARAMS: list[ParamSpec] = [ParamSpec("er_est", "float", 1.0, min=1.0, max=100.0, help="Estimated line effective permittivity (multiline TRL)")]



def apply(ds: MWIDataset, **params: Any) -> MWIDataset:
    """TRL via preprocessing.calibration; needs measured_thru, measured_reflect, measured_lines (+line_lengths_m)."""
    from mwi_lab.preprocessing.calibration import apply_trl_calibration
    info = ds.calibration_info or {}
    lines = info.get("measured_lines") or (info.get("trl") or {}).get("measured_lines")
    if not lines:
        raise ValueError("missing calibration standard 'measured_lines': set ds.calibration_info['measured_lines'] = [Network, ...].")
    import skrf as rf
    lines = [l if isinstance(l, rf.Network) else rf.Network(l) for l in lines]
    lens = info.get("line_lengths_m") or (info.get("trl") or {}).get("line_lengths_m")
    return apply_trl_calibration(ds, get_network(ds, "measured_thru", section="trl"), get_network(ds, "measured_reflect", section="trl"),
                                 lines, lens, float(params.get("er_est", 1.0)))
