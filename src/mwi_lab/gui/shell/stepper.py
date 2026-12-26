"""Workflow stepper (Phase 6): seven chips showing where the user is in the
Load -> Validate -> Preprocess -> Geometry -> Reconstruct -> Compare -> Export flow.

`compute_steps` is a pure function (no Qt widgets) so it is unit-testable; the
`WorkflowStepper` widget only renders its output. Styling is in `gui/theme/qss.py`
(`QWidget#WorkflowStepper`, `QLabel#StepChip[state=...]`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QWidget

from mwi_lab.preprocessing.reference import has_subtraction

if TYPE_CHECKING:  # pragma: no cover
    from mwi_lab.gui.state import AppState

# Values of `StepState.state`; the QSS styles done / current / blocked / optional.
STEP_DONE = "done"
STEP_CURRENT = "current"
STEP_BLOCKED = "blocked"
STEP_OPTIONAL = "optional"
STEP_TODO = "todo"
STEP_WEAK = "weak"


def _grade(state: object) -> str:
    """The evidence grade of the last picture, "" when it was not graded."""
    result = getattr(state, "last_result", None)
    return ((getattr(result, "metadata", None) or {}).get("evidence") or {}).get("grade", "")

# (step id, title, page id the chip jumps to, one-line explanation for the Home guide)
STEP_DEFS: tuple[tuple[str, str, str, str], ...] = (
    ("load", "1 Load", "data.import", "Open a Touchstone / CSV / NPZ file, assemble a folder, or generate a demo dataset."),
    ("validate", "2 Validate", "data.validation", "Check the dataset for missing data, bad frequency axes and noisy channels."),
    ("preprocess", "3 Preprocess", "signal.preprocessing", "Window, background-subtract, convert to time domain and gate (optional)."),
    ("geometry", "4 Geometry", "imaging.geometry", "Define the antenna array and the imaging region."),
    ("reconstruct", "5 Reconstruct", "imaging.algorithms", "Pick an algorithm, check compatibility and run it to form an image."),
    ("compare", "6 Compare", "studies.comparison", "Compare two or more runs side by side with metrics (optional)."),
    ("export", "7 Export", "report.export", "Export the dataset, images and a report bundle."),
)


@dataclass(frozen=True)
class StepState:
    id: str
    title: str
    state: str  # done | current | blocked | optional | todo
    tooltip: str
    page_id: str


def compute_steps(
    state: "AppState", has_array: bool, n_runs: int, validation_worst: str, stale: bool = False
) -> list[StepState]:
    """Derive the seven stepper states from application state.

    `state` only needs `.dataset`, `.last_result` and `.undo_stack` (duck-typed).
    `validation_worst` is "Valid" | "Warning" | "Critical" (empty/unknown = not validated).
    The first remaining `todo` step is promoted to `current`.
    """
    ds = state.dataset
    has_ds = ds is not None
    has_result = state.last_result is not None
    critical = validation_worst == "Critical"
    has_time = has_ds and getattr(ds, "time_signals", None) is not None
    preprocessed = bool(getattr(state, "undo_stack", None))

    need_data = "Load a dataset first (Data workspace)."

    raw: dict[str, tuple[str, str]] = {}
    raw["load"] = (
        (STEP_DONE, f"Dataset loaded: {ds.name}") if has_ds else (STEP_TODO, "Open a file or generate a demo dataset.")
    )

    if not has_ds:
        raw["validate"] = (STEP_BLOCKED, need_data)
    elif critical:
        raw["validate"] = (STEP_BLOCKED, "Dataset has critical validation failures; open Validation and fix them.")
    elif validation_worst == "Warning":
        raw["validate"] = (STEP_DONE, "Validated with warnings; see the Validation page.")
    else:
        raw["validate"] = (STEP_DONE, "Dataset passed validation.")

    if not has_ds:
        raw["preprocess"] = (STEP_BLOCKED, need_data)
    elif getattr(ds, "reference_S", None) is not None and not has_subtraction(ds):
        raw["preprocess"] = (STEP_OPTIONAL, "An empty scan is attached but not subtracted yet.")
    elif preprocessed:
        raw["preprocess"] = (STEP_DONE, "Preprocessing steps applied.")
    elif has_time:
        raw["preprocess"] = (STEP_OPTIONAL, "Optional: window, background subtraction or gating.")
    else:
        raw["preprocess"] = (
            STEP_OPTIONAL,
            "Optional. Time-domain algorithms need Frequency-to-Time conversion (Preprocessing IFFT).",
        )

    if not has_ds:
        raw["geometry"] = (STEP_BLOCKED, need_data)
    elif has_array:
        raw["geometry"] = (STEP_DONE, "Antenna positions read from a file or entered by you.")  # never guessed
    else:
        raw["geometry"] = (STEP_TODO, "Dataset has no antenna_positions; define the array in Geometry.")

    if not has_ds:
        raw["reconstruct"] = (STEP_BLOCKED, need_data)
    elif critical:
        raw["reconstruct"] = (STEP_BLOCKED, "Fix the critical validation failures before reconstructing.")
    elif has_result and stale:
        raw["reconstruct"] = (STEP_TODO, "The data changed after the image was made. Run the algorithm again.")
    elif has_result and _grade(state) == "weak":
        raw["reconstruct"] = (STEP_WEAK, "There is a picture, but its spot is only weakly supported.")
    elif has_result and _grade(state) == "not supported":
        raw["reconstruct"] = (STEP_OPTIONAL, "There is a picture, but the paths do not agree on a spot.")
    elif has_result:
        raw["reconstruct"] = (STEP_DONE, "A reconstruction result is available.")
    elif not has_array:
        raw["reconstruct"] = (STEP_TODO, "Most imaging algorithms require antenna_positions geometry (step 4).")
    else:
        raw["reconstruct"] = (STEP_TODO, "Pick an algorithm in Imaging > Algorithms and press Run (F5).")

    if not has_result:
        raw["compare"] = (STEP_BLOCKED, "Run an algorithm first.")
    elif n_runs >= 2:
        raw["compare"] = (STEP_OPTIONAL, f"{n_runs} runs available to compare.")
    else:
        raw["compare"] = (STEP_OPTIONAL, "Run a second algorithm to compare (1 run so far).")

    if has_result:
        raw["export"] = (STEP_TODO, "Export the result, dataset or a report bundle.")
    else:
        raw["export"] = (STEP_BLOCKED, "Run an algorithm to produce a result to export.")

    steps: list[StepState] = []
    promoted = False
    for sid, title, page_id, _desc in STEP_DEFS:
        st, tip = raw[sid]
        if st == STEP_TODO and not promoted:
            st, promoted = STEP_CURRENT, True
        steps.append(StepState(sid, title, st, tip, page_id))
    return steps


class StepChip(QLabel):
    """One clickable chip (`QLabel#StepChip[state=...]`)."""

    clicked = Signal(str)

    def __init__(self, step: StepState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("StepChip")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._page_id = step.page_id
        self.apply(step)

    def apply(self, step: StepState) -> None:
        self._page_id = step.page_id
        self.setText(step.title)
        self.setToolTip(step.tooltip)
        self.setProperty("state", step.state)
        self.style().unpolish(self)
        self.style().polish(self)

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self._page_id)
        super().mousePressEvent(event)


class WorkflowStepper(QWidget):
    """`#WorkflowStepper`: seven `StepChip`s. Emits `step_requested(page_id)` on click."""

    step_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("WorkflowStepper")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(4, 3, 4, 3)
        lay.setSpacing(6)
        self.chips: list[StepChip] = []
        for i, (sid, title, page_id, _desc) in enumerate(STEP_DEFS):
            chip = StepChip(StepState(sid, title, STEP_BLOCKED, "", page_id))
            chip.clicked.connect(self.step_requested)
            self.chips.append(chip)
            lay.addWidget(chip)
            if i < len(STEP_DEFS) - 1:
                sep = QLabel("›")
                sep.setProperty("role", "muted")
                lay.addWidget(sep)
        lay.addStretch(1)

    def set_steps(self, steps: Sequence[StepState]) -> None:
        for chip, step in zip(self.chips, steps):
            chip.apply(step)
