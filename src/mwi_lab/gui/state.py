"""Single source of truth for GUI-wide state (dataset, history, results, background medium).

Panels read from AppState and listen to its signals; they never hold private copies of
the active dataset. All mutation goes through AppState methods so that every panel is
notified exactly once per change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
import hashlib

from PySide6.QtCore import QObject, Signal

from mwi_lab.core.dataset import MWIDataset, ReconstructionResult


@dataclass
class BackgroundMedium:
    """Background / coupling medium chosen by the user (Tissue & Physics panel)."""

    name: str
    eps_r: float  # real relative permittivity at f_ref
    sigma_s_m: float  # effective conductivity at f_ref
    f_ref_hz: float
    velocity_m_s: float  # phase velocity at f_ref
    dispersive: bool = True
    details: dict[str, Any] = field(default_factory=dict)


class AppState(QObject):
    """Observable application state. Lives on the GUI thread only."""

    dataset_changed = Signal(object)  # Optional[MWIDataset]
    result_changed = Signal(object)  # Optional[ReconstructionResult]
    background_medium_changed = Signal(object)  # Optional[BackgroundMedium]
    status_message = Signal(str)
    history_changed = Signal()

    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self.raw_dataset: Optional[MWIDataset] = None
        self.dataset: Optional[MWIDataset] = None
        self.undo_stack: list[MWIDataset] = []
        self.redo_stack: list[MWIDataset] = []
        self.generation: int = 0
        self.last_result: Optional[ReconstructionResult] = None
        self.last_metrics: dict[str, Any] = {}
        self.context_flags: dict[str, Any] = {
            "has_forward_model": False,
            "has_calibration_standards": False,
            "has_training_data": False,
        }
        self.background_medium: Optional[BackgroundMedium] = None
        self.recent_files: list[str] = []
        self.markers_by_plot: dict[str, list[dict[str, Any]]] = {}
        self.saved_pipelines: list[str] = []

    def dataset_hash(self) -> str:
        """Compact fingerprint of the active dataset for result caching."""
        ds = self.dataset
        if ds is None:
            return "none"
        h = hashlib.blake2b(digest_size=12)
        h.update(ds.name.encode("utf-8", errors="ignore"))
        h.update(f"{ds.permittivity_bg:.6g}|{ds.propagation_velocity:.6g}".encode("ascii"))
        if ds.frequencies is not None:
            h.update(ds.frequencies.tobytes())
        if ds.S is not None:
            # Sample corners/strided slice so >1e6 arrays hash in <1 ms
            flat = ds.S.ravel()
            step = max(1, flat.size // 4096)
            h.update(flat[::step].tobytes())
            h.update(str(ds.S.shape).encode("ascii"))
        if ds.time_signals is not None:
            flat_t = ds.time_signals.ravel()
            step_t = max(1, flat_t.size // 4096)
            h.update(flat_t[::step_t].tobytes())
            h.update(str(ds.time_signals.shape).encode("ascii"))
        h.update("|".join(ds.processing_history).encode("utf-8", errors="ignore"))
        return h.hexdigest()

    # ---- dataset ----
    def set_dataset(self, ds: Optional[MWIDataset], forward_available: bool = False, is_new_raw: bool = True) -> None:
        self.generation += 1
        if is_new_raw:
            self.raw_dataset = ds.copy() if ds is not None else None
            self.undo_stack.clear()
            self.redo_stack.clear()
        self.dataset = ds
        if is_new_raw or forward_available:
            self.context_flags["has_forward_model"] = forward_available
        self.dataset_changed.emit(ds)
        self.history_changed.emit()

    def push_step(self, next_ds: MWIDataset) -> None:
        self.generation += 1
        if self.dataset is not None:
            self.undo_stack.append(self.dataset.copy())
        self.redo_stack.clear()
        self.dataset = next_ds
        self.dataset_changed.emit(next_ds)
        self.history_changed.emit()

    def undo(self) -> bool:
        if not self.undo_stack:
            return False
        self.generation += 1
        if self.dataset is not None:
            self.redo_stack.append(self.dataset.copy())
        self.dataset = self.undo_stack.pop()
        self.dataset_changed.emit(self.dataset)
        self.history_changed.emit()
        return True

    def redo(self) -> bool:
        if not self.redo_stack:
            return False
        self.generation += 1
        if self.dataset is not None:
            self.undo_stack.append(self.dataset.copy())
        self.dataset = self.redo_stack.pop()
        self.dataset_changed.emit(self.dataset)
        self.history_changed.emit()
        return True

    def revert_to(self, step_index: int) -> bool:
        """Revert to the state after `step_index` applied steps (0 = right after loading).

        Built on the undo stack; the skipped states land on the redo stack so the
        revert itself can be redone. Emits once. False if nothing would change.
        """
        if step_index < 0 or step_index >= len(self.undo_stack):
            return False
        self.generation += 1
        while len(self.undo_stack) > step_index:
            if self.dataset is not None:
                self.redo_stack.append(self.dataset.copy())
            self.dataset = self.undo_stack.pop()
        self.dataset_changed.emit(self.dataset)
        self.history_changed.emit()
        return True

    def reset_to_raw(self) -> bool:
        if self.raw_dataset is None:
            return False
        self.generation += 1
        if self.dataset is not None:
            self.undo_stack.append(self.dataset.copy())
        self.redo_stack.clear()
        self.dataset = self.raw_dataset.copy()
        self.dataset_changed.emit(self.dataset)
        self.history_changed.emit()
        return True

    def clear_dataset(self) -> bool:
        """Unload the current dataset cleanly (pushing it onto undo_stack so Ctrl+Z restores it)."""
        if self.dataset is None and self.raw_dataset is None:
            return False
        self.generation += 1
        if self.dataset is not None:
            self.undo_stack.append(self.dataset.copy())
        self.redo_stack.clear()
        self.dataset = None
        self.last_result = None
        self.last_metrics = {}
        self.dataset_changed.emit(None)
        self.result_changed.emit(None)
        self.history_changed.emit()
        return True

    # ---- results ----
    def set_result(self, res: Optional[ReconstructionResult], metrics: Optional[dict[str, Any]] = None) -> None:
        self.last_result = res
        if metrics is not None:
            self.last_metrics = metrics
        self.result_changed.emit(res)

    # ---- background medium ----
    def set_background_medium(self, medium: Optional[BackgroundMedium]) -> None:
        self.background_medium = medium
        self.background_medium_changed.emit(medium)

    # ---- saved pipelines ----
    def add_saved_pipeline(self, path: str) -> None:
        p = str(path)
        if p not in self.saved_pipelines:
            self.saved_pipelines.append(p)
        self.history_changed.emit()

    # ---- recent files ----
    def add_recent_file(self, path: str, max_items: int = 12) -> None:
        p = str(path)
        if p in self.recent_files:
            self.recent_files.remove(p)
        self.recent_files.insert(0, p)
        if len(self.recent_files) > max_items:
            del self.recent_files[max_items:]
