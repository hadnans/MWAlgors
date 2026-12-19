"""`ProjectModel`: a read-only tree mirroring AppState, the experiment records and plot markers."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QStandardItem, QStandardItemModel

from mwi_lab.gui.state import AppState

KIND_ROLE = Qt.ItemDataRole.UserRole + 1
PAYLOAD_ROLE = Qt.ItemDataRole.UserRole + 2

_STEP_RE = re.compile(r"^\s*([^(]+?)\s*(?:\((.*)\))?\s*$", re.DOTALL)


def split_step(entry: str) -> tuple[str, str]:
    """Split a history entry like ``window(kaiser, beta=6)`` into (name, params)."""
    m = _STEP_RE.match(entry)
    if not m:
        return entry, ""
    return m.group(1), m.group(2) or ""


def _key_metric(metrics: Mapping[str, Any]) -> str:
    for k, v in metrics.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return f"{k}={v:.3g}"
    return ""


def _group(title: str) -> QStandardItem:
    it = QStandardItem(title)
    it.setEditable(False)
    it.setData("group", KIND_ROLE)
    f = QFont()
    f.setBold(True)
    it.setFont(f)
    return it


class ProjectModel(QStandardItemModel):
    """Rebuilds on dataset / result / history changes (and marker changes)."""

    def __init__(
        self,
        state: AppState,
        get_records: Callable[[], list[Any]],
        marker_plots: Optional[Callable[[], Mapping[str, Any]]] = None,
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self._state = state
        self._get_records = get_records
        self._marker_plots = marker_plots
        self.result_names: dict[str, str] = {}
        self.setHorizontalHeaderLabels(["Project"])
        state.dataset_changed.connect(lambda *_: self.rebuild())
        state.result_changed.connect(lambda *_: self.rebuild())
        state.history_changed.connect(self.rebuild)
        if marker_plots is not None:
            for plt in marker_plots().values():
                sig = getattr(plt, "markers_changed", None)
                if sig is not None:
                    sig.connect(self.rebuild)
        self.rebuild()

    # ---- helpers for views ----
    def step_depth_for_row(self, row: int) -> int:
        """Undo depth (applied steps) of the earliest state whose history includes entry `row`."""
        st = self._state
        for depth, ds in enumerate([*st.undo_stack, *([st.dataset] if st.dataset is not None else [])]):
            if len(ds.processing_history) > row:
                return depth
        return len(st.undo_stack)

    def record_label(self, rec: Any) -> str:
        name = self.result_names.get(rec.run_id) or rec.algorithm_id
        parts = [name, f"{getattr(rec.result, 'runtime_s', 0.0):.2f}s"]
        km = _key_metric(rec.metrics)
        if km:
            parts.append(km)
        return " · ".join(parts)

    # ---- build ----
    def rebuild(self) -> None:
        self.removeRows(0, self.rowCount())
        root = self.invisibleRootItem()
        st = self._state

        g_ds = _group("Datasets")
        if st.dataset is not None:
            raw_name = st.raw_dataset.name if st.raw_dataset is not None else st.dataset.name
            raw = QStandardItem(raw_name)
            raw.setEditable(False)
            raw.setData("dataset", KIND_ROLE)
            hist = list(st.dataset.processing_history)
            for i, entry in enumerate(hist):
                name, params = split_step(entry)
                step = QStandardItem(name)
                step.setEditable(False)
                step.setToolTip(params or entry)
                step.setData("step", KIND_ROLE)
                step.setData(i, PAYLOAD_ROLE)
                if i == len(hist) - 1:
                    f = QFont()
                    f.setBold(True)
                    step.setFont(f)
                raw.appendRow(step)
            if not hist:
                f = QFont()
                f.setBold(True)
                raw.setFont(f)
            g_ds.appendRow(raw)
        root.appendRow(g_ds)

        g_res = _group("Results")
        for rec in self._get_records():
            it = QStandardItem(self.record_label(rec))
            it.setEditable(False)
            it.setData("result", KIND_ROLE)
            it.setData(rec.run_id, PAYLOAD_ROLE)
            it.setToolTip(f"{rec.algorithm_id} on {rec.dataset_name}\n{rec.timestamp}")
            g_res.appendRow(it)
        root.appendRow(g_res)

        g_pipe = _group("Pipelines")
        for path in st.saved_pipelines:
            it = QStandardItem(Path(path).name)
            it.setEditable(False)
            it.setData("pipeline", KIND_ROLE)
            it.setData(path, PAYLOAD_ROLE)
            it.setToolTip(path)
            g_pipe.appendRow(it)
        root.appendRow(g_pipe)

        g_mk = _group("Markers")
        if self._marker_plots is not None:
            for name, plt in self._marker_plots().items():
                n = len(getattr(plt, "markers", []))
                if n:
                    it = QStandardItem(f"{name}: {n}")
                    it.setEditable(False)
                    it.setData("marker", KIND_ROLE)
                    g_mk.appendRow(it)
        root.appendRow(g_mk)

    def find_record(self, run_id: str) -> Any:
        for rec in self._get_records():
            if rec.run_id == run_id:
                return rec
        return None
