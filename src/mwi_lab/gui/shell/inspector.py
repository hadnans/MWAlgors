"""Property inspector (Phase 5): hosts the active page's parameter form in the right dock."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QScrollArea, QStackedWidget, QVBoxLayout, QWidget

from mwi_lab.gui.widgets import make_scroll_column


@runtime_checkable
class ProvidesProperties(Protocol):
    """Optional panel protocol. Panels without it keep their current layout.

    ``properties_changed`` is a Qt ``Signal`` emitted when the form must be re-fetched.
    """

    def properties_widget(self) -> QWidget | None: ...


class PropertyInspector(QWidget):
    """Shows ``page.properties_widget()`` for the active page, else a read-only summary."""

    def __init__(self, summary_provider: Callable[[], str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._summary_provider = summary_provider
        self._page: Any = None
        self._hosts: dict[QWidget, QWidget] = {}  # form -> what the stack shows for it

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self._stack = QStackedWidget()
        lay.addWidget(self._stack)

        summary = QWidget()
        sl = QVBoxLayout(summary)
        sl.setContentsMargins(12, 12, 12, 12)
        self._lbl_title = QLabel("Properties")
        self._lbl_title.setProperty("role", "section_header")
        self._lbl_summary = QLabel("")
        self._lbl_summary.setProperty("role", "muted")
        self._lbl_summary.setWordWrap(True)
        self._lbl_summary.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        sl.addWidget(self._lbl_title)
        sl.addWidget(self._lbl_summary, 1)
        self._summary_page = summary
        self._stack.addWidget(summary)

    # ------------------------------------------------------------------ public
    def current_widget(self) -> QWidget:
        shown = self._stack.currentWidget()
        return next((form for form, host in self._hosts.items() if host is shown), shown)

    def refresh_summary(self) -> None:
        self._lbl_summary.setText(self._summary_provider())

    def show_page(self, page: Any) -> None:
        """Switch to ``page``'s property form, or to the project-item summary."""
        if page is not self._page:
            self._disconnect()
            self._page = page
            changed = getattr(page, "properties_changed", None)
            if changed is not None:
                changed.connect(self._refetch)
        self._refetch()

    # ------------------------------------------------------------------ internals
    def _disconnect(self) -> None:
        changed = getattr(self._page, "properties_changed", None)
        if changed is not None:
            try:
                changed.disconnect(self._refetch)
            except (RuntimeError, TypeError):
                pass

    def _refetch(self) -> None:
        w = self._page.properties_widget() if isinstance(self._page, ProvidesProperties) else None
        if w is None:
            self.refresh_summary()
            self._stack.setCurrentWidget(self._summary_page)
            return
        if w not in self._hosts:
            # Re-parents the panel's own widget; objects are unchanged. A long form scrolls
            # instead of widening the dock, unless it already is a scroll area.
            self._hosts[w] = w if isinstance(w, QScrollArea) else make_scroll_column(w, 240)
            self._stack.addWidget(self._hosts[w])
        self._stack.setCurrentWidget(self._hosts[w])
