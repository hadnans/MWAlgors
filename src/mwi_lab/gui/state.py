"""Single source of truth for GUI-wide state (dataset, history, results, background medium).

Panels read from AppState and listen to its signals; they never hold private copies of
the active dataset. All mutation goes through AppState methods so that every panel is
notified exactly once per change.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Optional

from PySide6.QtCore import QObject, Signal

from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.core.fingerprint import dataset_fingerprint
from mwi_lab.gui.paths import app_settings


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
    recent_changed = Signal()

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
        self._forward_available = False
        self.background_medium: Optional[BackgroundMedium] = None
        self.recent_files: list[str] = []
        # recent entry -> {"paths": [...], "preset": {...}} for scans made of several files
        self.recent_sets: dict[str, dict[str, Any]] = {}
        self.last_layout: Optional[dict[str, Any]] = None
        self.markers_by_plot: dict[str, list[dict[str, Any]]] = {}
        self.saved_pipelines: list[str] = []
        self._load_recent()

    def dataset_hash(self, dataset: Optional[MWIDataset] = None) -> str:
        """Compact fingerprint of a dataset (default: the active one) for result caching."""
        return dataset_fingerprint(dataset if dataset is not None else self.dataset)

    # ---- forward model ----
    def _update_forward_model(self) -> None:
        """One rule for every page: the inverse solvers use an analytic homogeneous Green's function."""
        ds = self.dataset
        available = self._forward_available or (
            ds is not None and ds.S is not None and ds.frequencies is not None and ds.antenna_positions is not None
        )
        self.context_flags["has_forward_model"] = bool(available)
        self.context_flags["forward_model_kind"] = "homogeneous"

    # ---- dataset ----
    def set_dataset(self, ds: Optional[MWIDataset], forward_available: bool = False, is_new_raw: bool = True) -> None:
        self.generation += 1
        if is_new_raw:
            self.raw_dataset = ds.copy() if ds is not None else None
            self.undo_stack.clear()
            self.redo_stack.clear()
        self.dataset = ds
        if is_new_raw or forward_available:
            self._forward_available = forward_available
        self._update_forward_model()
        if is_new_raw:  # an image of the previous data must not stay on screen
            self.last_result = None
            self.last_metrics = {}
        self.dataset_changed.emit(ds)
        if is_new_raw:
            self.result_changed.emit(None)
        self.history_changed.emit()

    def restore_dataset(self, raw: MWIDataset, current: MWIDataset, forward_available: bool = False) -> None:
        """Adopt a saved scan: `raw` is what Reset to Raw returns to, `current` is shown."""
        self.set_dataset(raw, forward_available=forward_available, is_new_raw=True)
        self.set_dataset(current, forward_available=forward_available, is_new_raw=False)

    def push_step(self, next_ds: MWIDataset) -> None:
        self.generation += 1
        if self.dataset is not None:
            self.undo_stack.append(self.dataset.copy())
        self.redo_stack.clear()
        self.dataset = next_ds
        self._update_forward_model()
        self.dataset_changed.emit(next_ds)
        self.history_changed.emit()

    def undo(self) -> bool:
        if not self.undo_stack:
            return False
        self.generation += 1
        if self.dataset is not None:
            self.redo_stack.append(self.dataset.copy())
        self.dataset = self.undo_stack.pop()
        self._update_forward_model()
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
        self._update_forward_model()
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
        self._update_forward_model()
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
        self._update_forward_model()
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
        for key in [k for k in self.recent_sets if k not in self.recent_files]:
            del self.recent_sets[key]
        self._save_recent()
        self.recent_changed.emit()

    def _save_recent(self) -> None:
        settings = app_settings()
        if settings is not None:
            settings.setValue("recent", json.dumps({"files": self.recent_files, "sets": self.recent_sets}))

    def _load_recent(self) -> None:
        settings = app_settings()
        if settings is None:
            return
        try:
            data = json.loads(str(settings.value("recent", "") or "{}"))
            self.recent_files = [str(v) for v in data.get("files", [])]
            self.recent_sets = dict(data.get("sets", {}))
        except (ValueError, TypeError, AttributeError):
            self.recent_files, self.recent_sets = [], {}
        layouts = [self.recent_sets[k].get("preset") for k in self.recent_files if k in self.recent_sets]
        self.last_layout = layouts[0] if layouts else None
