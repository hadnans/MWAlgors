"""Shared UI helper builders, mnemonic-safe text, constrained inputs, cards, and empty states."""

from __future__ import annotations

import re
from typing import Any, Callable, Optional
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)


_SINGLE_AMP_RE = re.compile(r"(?<!&)&(?!&)")


def safe_text(text: str) -> str:
    """Escape single ``&`` as ``&&`` so Qt does not eat '&' as a mnemonic accelerator.

    Use this on all non-menu labels, button texts, tab titles, group titles, and checkboxes.
    """
    if not text:
        return text
    return _SINGLE_AMP_RE.sub("&&", text)


def make_primary_button(text: str, tooltip: str = "", slot: Optional[Callable] = None) -> QPushButton:
    """Create a compact accent-filled primary action button."""
    btn = QPushButton(safe_text(text))
    btn.setProperty("variant", "primary")
    if tooltip:
        btn.setToolTip(tooltip)
    if slot is not None:
        btn.clicked.connect(slot)
    return btn


def make_secondary_button(text: str, tooltip: str = "", slot: Optional[Callable] = None) -> QPushButton:
    """Create an outlined secondary action button."""
    btn = QPushButton(safe_text(text))
    btn.setProperty("variant", "secondary")
    if tooltip:
        btn.setToolTip(tooltip)
    if slot is not None:
        btn.clicked.connect(slot)
    return btn


def make_split_toggle(
    splitter: Any, tooltip: str = "Show the two plots side by side.", side_by_side: bool = False
) -> QPushButton:
    """Checkable "Split" button: flips `splitter` between stacked (vertical) and side-by-side (horizontal)."""
    btn = make_secondary_button("Split ⧉", tooltip)
    btn.setCheckable(True)

    def _apply(on: bool) -> None:
        splitter.setOrientation(Qt.Orientation.Horizontal if on else Qt.Orientation.Vertical)

    btn.toggled.connect(_apply)
    btn.setChecked(side_by_side)
    return btn


def make_danger_button(text: str, tooltip: str = "", slot: Optional[Callable] = None) -> QPushButton:
    """Create a red-outlined destructive/stop action button."""
    btn = QPushButton(safe_text(text))
    btn.setProperty("variant", "danger")
    if tooltip:
        btn.setToolTip(tooltip)
    if slot is not None:
        btn.clicked.connect(slot)
    return btn


def constrain_input(widget: QWidget, min_w: int = 140, max_w: int = 220) -> QWidget:
    """Constrain input widget width cleanly so controls never stretch full window."""
    widget.setMinimumWidth(min_w)
    widget.setMaximumWidth(max_w)
    return widget


def make_card(title: str) -> tuple[QGroupBox, QVBoxLayout]:
    """Create a clean, compact card QGroupBox with a 6 px vertical layout."""
    box = QGroupBox(safe_text(title))
    lay = QVBoxLayout(box)
    lay.setSpacing(6)
    lay.setContentsMargins(8, 10, 8, 8)
    return box, lay


class FormRow(QWidget):
    """Input side of a form row: the input widget, an optional unit label and an ⓘ help tooltip.

    ``FormRow(label, widget, unit, help)`` also builds the right-aligned ``label`` (a QLabel);
    add both to a QFormLayout with ``add_form_row``.
    """

    def __init__(self, label: str, widget: QWidget, unit: str = "", help: str = "") -> None:  # noqa: A002
        super().__init__()
        help_text = help or widget.toolTip()
        self.widget = widget
        self.label = QLabel(safe_text(label) + ":")
        self.label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        if help_text:
            self.label.setToolTip(help_text)
            widget.setToolTip(help_text)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lay.addWidget(widget)
        if unit:
            lbl_u = QLabel(unit)
            lbl_u.setProperty("role", "muted")
            lay.addWidget(lbl_u)
        if help_text:
            lbl_i = QLabel("ⓘ")
            lbl_i.setProperty("role", "muted")
            lbl_i.setToolTip(help_text)
            lay.addWidget(lbl_i)
        lay.addStretch(1)


def add_form_row(form: QFormLayout, label: str, widget: QWidget, unit: str = "", help: str = "") -> FormRow:  # noqa: A002
    """Append a ``FormRow`` to ``form`` and return it."""
    row = FormRow(label, widget, unit, help)
    form.addRow(row.label, row)
    return row


def right_aligned_row(*widgets: QWidget) -> QHBoxLayout:
    """Place action button(s) cleanly right-aligned at the bottom of a card."""
    row = QHBoxLayout()
    row.setSpacing(8)
    row.addStretch(1)
    for w in widgets:
        row.addWidget(w)
    return row


def make_scroll_column(inner: QWidget, min_width: int = 360) -> QScrollArea:
    """Wrap a card stack in a borderless vertical scroll area for 1280x720 responsiveness."""
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setMinimumWidth(min_width)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
    scroll.setWidget(inner)
    return scroll


def make_page_scrollable(page: QWidget) -> None:
    """Move ``page``'s content into a scroll area inside it, so a small window scrolls instead of squashing it.

    ``page`` itself stays the tab widget; only its layout moves one level down.
    """
    content = page.layout()
    if content is None:
        return
    inner = QWidget()
    inner.setLayout(content)  # Qt re-parents the layout and every widget in it
    outer = QVBoxLayout(page)
    outer.setContentsMargins(0, 0, 0, 0)
    outer.addWidget(make_scroll_column(inner, 0))


def make_page_header(title: str, subtitle: str) -> QWidget:
    """Compact single-row header block for each workspace page (preserves vertical space for plots)."""
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 2)
    lay.setSpacing(10)
    lbl_t = QLabel(title)
    lbl_t.setProperty("role", "section_header")
    lbl_s = QLabel(subtitle)
    lbl_s.setProperty("role", "muted")
    lbl_s.setWordWrap(False)
    lbl_s.setToolTip(subtitle)
    lbl_s.setMinimumWidth(1)  # 0 means "unset": the full text width would become the page minimum
    lay.addWidget(lbl_t, 0, Qt.AlignmentFlag.AlignVCenter)
    lay.addWidget(lbl_s, 1, Qt.AlignmentFlag.AlignVCenter)
    return w


class EmptyStateWidget(QWidget):
    """Centered empty-state placeholder shown before a dataset or result exists."""

    def __init__(
        self,
        title: str = "Load a dataset to begin",
        subtitle: str = "Open a Touchstone (.sXp), CSV, NPZ/MAT/HDF5 file or generate synthetic data.",
        button_text: str = "Go to Data & Import",
        on_action: Optional[Callable[[], None]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 24, 24, 24)
        lay.setSpacing(8)
        lay.addStretch(1)

        lbl_t = QLabel(title)
        lbl_t.setProperty("role", "section_header")
        lbl_t.setAlignment(Qt.AlignmentFlag.AlignCenter)

        lbl_s = QLabel(subtitle)
        lbl_s.setProperty("role", "muted")
        lbl_s.setWordWrap(True)
        lbl_s.setAlignment(Qt.AlignmentFlag.AlignCenter)

        lay.addWidget(lbl_t)
        lay.addWidget(lbl_s)

        if on_action is not None:
            btn = make_primary_button(button_text, slot=on_action)
            row = QHBoxLayout()
            row.addStretch(1)
            row.addWidget(btn)
            row.addStretch(1)
            lay.addLayout(row)

        lay.addStretch(1)
