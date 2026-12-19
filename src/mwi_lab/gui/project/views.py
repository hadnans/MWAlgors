"""Bottom-dock History and Problems views."""

from __future__ import annotations

from typing import Any, Callable, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget

from mwi_lab.core.dataset import MWIDataset
from mwi_lab.core.validation import validate_dataset
from mwi_lab.gui.project.model import split_step
from mwi_lab.gui.state import AppState
from mwi_lab.gui.theme.icons import icon

_SEV_ICON = {"Valid": ("check-circle", "success"), "Warning": ("alert-triangle", "warning"), "Critical": ("x-circle", "error")}


def _table(headers: list[str]) -> QTableWidget:
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    t.setAlternatingRowColors(True)
    t.verticalHeader().setVisible(False)
    t.horizontalHeader().setSectionResizeMode(len(headers) - 1, QHeaderView.ResizeMode.Stretch)
    return t


class HistoryView(QWidget):
    """Read-only list of processing steps (same data as the project tree)."""

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._state = state
        self.table = _table(["#", "Step", "Parameters"])
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(self.table)
        state.history_changed.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        ds = self._state.dataset
        hist = list(ds.processing_history) if ds is not None else []
        self.table.setRowCount(len(hist))
        for i, entry in enumerate(hist):
            name, params = split_step(entry)
            for c, text in enumerate((str(i + 1), name, params)):
                self.table.setItem(i, c, QTableWidgetItem(text))


class ProblemsView(QWidget):
    """`validate_dataset` rows with a severity icon; clicking re-uses the validation panel's jump logic."""

    def __init__(
        self,
        state: AppState,
        on_row_clicked: Optional[Callable[[Any], None]] = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._state = state
        self._on_row_clicked = on_row_clicked
        self.table = _table(["Check", "Severity", "Details"])
        self.table.itemClicked.connect(self._clicked)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(self.table)
        state.dataset_changed.connect(lambda ds: self.refresh(ds))
        self.refresh(state.dataset)

    def refresh(self, ds: Optional[MWIDataset]) -> None:
        if ds is None:
            self.table.setRowCount(0)
            return
        checks = validate_dataset(ds).checks
        self.table.setRowCount(len(checks))
        for i, chk in enumerate(checks):
            sev = QTableWidgetItem(chk.severity)
            name, role = _SEV_ICON.get(chk.severity, ("info", "text"))
            sev.setIcon(icon(name, role))
            self.table.setItem(i, 0, QTableWidgetItem(chk.name))
            self.table.setItem(i, 1, sev)
            self.table.setItem(i, 2, QTableWidgetItem(chk.message))

    def _clicked(self, item: Any) -> None:
        # Row order matches ValidationPanel's table, so its handler can index `_checks` by row.
        if self._on_row_clicked is not None and item is not None:
            self._on_row_clicked(item)
