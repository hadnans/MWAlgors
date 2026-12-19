"""`ProjectExplorer`: tree + filter box with double-click and context-menu actions."""

from __future__ import annotations

from typing import Any, Callable, Optional

from PySide6.QtCore import QModelIndex, QSortFilterProxyModel, Qt
from PySide6.QtWidgets import (
    QApplication,
    QInputDialog,
    QLineEdit,
    QMenu,
    QMessageBox,
    QTreeView,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.gui.project.model import KIND_ROLE, PAYLOAD_ROLE, ProjectModel
from mwi_lab.gui.state import AppState


class _RecursiveFilter(QSortFilterProxyModel):
    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setRecursiveFilteringEnabled(True)
        self.setFilterCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)


class ProjectExplorer(QWidget):
    def __init__(
        self,
        state: AppState,
        model: ProjectModel,
        on_open_result: Callable[[Any], None],
        on_export: Optional[Callable[[str], None]] = None,
        on_delete_result: Optional[Callable[[Any], None]] = None,
        confirm: Optional[Callable[[str], bool]] = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._state = state
        self.model = model
        self._on_open_result = on_open_result
        self._on_export = on_export
        self._on_delete_result = on_delete_result
        self._confirm = confirm or self._ask

        self.filter_box = QLineEdit()
        self.filter_box.setPlaceholderText("Filter...")
        self.filter_box.setClearButtonEnabled(True)

        self._proxy = _RecursiveFilter(self)
        self._proxy.setSourceModel(model)
        self.filter_box.textChanged.connect(self._proxy.setFilterFixedString)

        self.tree = QTreeView()
        self.tree.setObjectName("ProjectTree")
        self.tree.setModel(self._proxy)
        self.tree.setHeaderHidden(True)
        self.tree.setEditTriggers(QTreeView.EditTrigger.NoEditTriggers)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._context_menu)
        self.tree.doubleClicked.connect(self._on_double_clicked)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.addWidget(self.filter_box)
        lay.addWidget(self.tree, 1)

        model.modelReset.connect(self.tree.expandAll)
        model.rowsInserted.connect(lambda *_: self.tree.expandAll())
        self.tree.expandAll()

    def _ask(self, text: str) -> bool:
        return QMessageBox.question(self, "Project", text) == QMessageBox.StandardButton.Yes

    def _src(self, index: QModelIndex) -> QModelIndex:
        return self._proxy.mapToSource(index)

    def _on_double_clicked(self, index: QModelIndex) -> None:
        src = self._src(index)
        kind = src.data(KIND_ROLE)
        if kind == "result":
            rec = self.model.find_record(src.data(PAYLOAD_ROLE))
            if rec is not None:
                self._on_open_result(rec)
        elif kind == "step":
            self.revert_to_row(int(src.data(PAYLOAD_ROLE)))

    def revert_to_row(self, row: int, ask: bool = True) -> bool:
        depth = self.model.step_depth_for_row(row)
        if depth >= len(self._state.undo_stack):
            return False  # already at (or past) this step
        if ask and not self._confirm("Revert to this step?"):
            return False
        return self._state.revert_to(depth)

    def _context_menu(self, pos: Any) -> None:
        index = self.tree.indexAt(pos)
        if not index.isValid():
            return
        src = self._src(index)
        kind = src.data(KIND_ROLE)
        menu = QMenu(self)
        if kind == "result":
            menu.addAction("Rename...", lambda: self.rename_result(src))
        if kind in ("result", "dataset", "step") and self._on_export is not None:
            menu.addAction("Export...", lambda: self._on_export(kind))
        menu.addAction("Copy summary", lambda: self.copy_summary(src))
        if kind == "result" and self._on_delete_result is not None:
            menu.addAction("Delete result", lambda: self.delete_result(src))
        menu.exec(self.tree.viewport().mapToGlobal(pos))

    def rename_result(self, src: QModelIndex, new_name: Optional[str] = None) -> None:
        run_id = src.data(PAYLOAD_ROLE)
        if new_name is None:
            new_name, ok = QInputDialog.getText(self, "Rename result", "Name:", text=src.data() or "")
            if not ok:
                return
        if new_name.strip():
            self.model.result_names[run_id] = new_name.strip()
            self.model.rebuild()

    def delete_result(self, src: QModelIndex) -> None:
        rec = self.model.find_record(src.data(PAYLOAD_ROLE))
        if rec is not None and self._on_delete_result is not None:
            self._on_delete_result(rec)
            self.model.result_names.pop(rec.run_id, None)
            self.model.rebuild()

    def copy_summary(self, src: QModelIndex) -> None:
        text = src.data() or ""
        tip = src.data(Qt.ItemDataRole.ToolTipRole)
        if tip and tip != text:
            text = f"{text}\n{tip}"
        QApplication.clipboard().setText(text)
