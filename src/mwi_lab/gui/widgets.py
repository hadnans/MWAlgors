"""Shared UI helper builders, mnemonic-safe text, constrained inputs, cards, and empty states."""

from __future__ import annotations

import html
import re
from typing import Any, Callable, Optional

from PySide6.QtCore import QEvent, QPoint, QRect, QSize, Qt
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLayoutItem,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.gui.theme import color as theme_color
from mwi_lab.gui.theme import set_icon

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
    btn.setAutoDefault(False)  # in a dialog, Enter in a field must not press it
    if tooltip:
        btn.setToolTip(tooltip)
    if slot is not None:
        btn.clicked.connect(slot)
    return btn


def make_ghost_button(text: str, tooltip: str = "", slot: Optional[Callable] = None, icon: str = "") -> QPushButton:
    """Create a borderless toolbar button, with a theme-following icon. `text` may be empty."""
    # Qt leaves almost no gap between icon and text; the leading space is that gap.
    btn = make_secondary_button(f" {text}" if text else "", tooltip, slot)
    btn.setProperty("variant", "ghost")
    btn.setAccessibleName(text or tooltip)
    if icon:
        set_icon(btn, icon)
    return btn


def make_split_toggle(
    splitter: Any, tooltip: str = "Show the two plots side by side.", side_by_side: bool = False
) -> QPushButton:
    """Checkable "Split" button: flips `splitter` between stacked (vertical) and side-by-side (horizontal)."""
    btn = make_secondary_button(" Split", tooltip)
    btn.setCheckable(True)
    set_icon(btn, "columns", "text", "accent_fg")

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
        self.setObjectName("FormRow")
        help_text = help or widget.toolTip()
        self.widget = widget
        self.label = QLabel(safe_text(label) + ":")
        self.label.setBuddy(widget)  # without a buddy Qt would draw the escaped && as two characters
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


class WrapRow(QLayout):
    """Right-aligned row that continues on the next line where the width runs out (narrow side panels)."""

    def __init__(self, spacing: int = 8) -> None:
        super().__init__()
        self._items: list[QLayoutItem] = []
        self.setContentsMargins(0, 0, 0, 0)
        self.setSpacing(spacing)

    def addItem(self, item: QLayoutItem) -> None:  # noqa: N802 - Qt API
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> Optional[QLayoutItem]:  # noqa: N802 - Qt API
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int) -> Optional[QLayoutItem]:  # noqa: N802 - Qt API
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self) -> Qt.Orientation:  # noqa: N802 - Qt API
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt API
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt API
        return self._place(QRect(0, 0, width, 0), move=False)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802 - Qt API
        super().setGeometry(rect)
        self._place(rect, move=True)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        sizes = [i.sizeHint() for i in self._items if not i.isEmpty()]
        return QSize(sum(s.width() for s in sizes) + self.spacing() * max(0, len(sizes) - 1), max((s.height() for s in sizes), default=0))

    def minimumSize(self) -> QSize:  # noqa: N802 - Qt API
        sizes = [i.minimumSize() for i in self._items if not i.isEmpty()]
        return QSize(max((s.width() for s in sizes), default=0), max((s.height() for s in sizes), default=0))

    def _place(self, rect: QRect, move: bool) -> int:
        """Lay out in lines and return the height."""
        gap = self.spacing()
        lines: list[list[tuple[QLayoutItem, QSize]]] = [[]]
        used = 0
        for item in self._items:
            if item.isEmpty():
                continue
            size = item.sizeHint()
            size.setWidth(max(item.minimumSize().width(), min(size.width(), rect.width())))
            if lines[-1] and used + gap + size.width() > rect.width():
                lines.append([])
                used = 0
            used += size.width() + (gap if lines[-1] else 0)
            lines[-1].append((item, size))
        y = rect.y()
        for line in lines:
            tall = max((s.height() for _i, s in line), default=0)
            x = rect.right() + 1 - sum(s.width() for _i, s in line) - gap * max(0, len(line) - 1)
            for item, size in line:
                if move:
                    item.setGeometry(QRect(QPoint(x, y + (tall - size.height()) // 2), size))
                x += size.width() + gap
            y += tall + gap
        return y - gap - rect.y()


def right_aligned_row(*widgets: QWidget) -> WrapRow:
    """Action buttons, right-aligned at the bottom of a card; they wrap when the card is narrow."""
    row = WrapRow()
    for w in widgets:
        row.addWidget(w)
    return row


class _FittedScrollArea(QScrollArea):
    """Never narrower than its content plus the scrollbar, so the column does not also scroll sideways."""

    _WIDEST = 480

    def eventFilter(self, obj: Any, event: QEvent) -> bool:  # noqa: N802 - Qt API
        if event.type() == QEvent.Type.LayoutRequest and obj is self.widget():
            need = self.widget().minimumSizeHint().width() + self.verticalScrollBar().sizeHint().width()
            if self.minimumWidth() < need <= self._WIDEST:
                self.setMinimumWidth(need)
        return super().eventFilter(obj, event)


def make_scroll_column(inner: QWidget, min_width: int = 360, fit: bool = False) -> QScrollArea:
    """Wrap a card stack in a borderless vertical scroll area for 1280x720 responsiveness."""
    scroll = _FittedScrollArea() if fit else QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setMinimumWidth(min_width)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
    scroll.setWidget(inner)
    return scroll


class WrappedLabel(QLabel):
    """Asks for the height its wrapped text needs. A plain label in a splitter gets one line and is drawn over its neighbour."""

    def __init__(self, text: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(text, parent)
        self.setWordWrap(True)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API
        hint = super().minimumSizeHint()
        return QSize(hint.width(), max(hint.height(), self.heightForWidth(self.width())))

    def resizeEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width():
            self.updateGeometry()


class _PageContent(QWidget):
    """Scrolls only below its minimum height. With a wrapped label inside, Qt would ask for the preferred height."""

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt API
        lay = self.layout()
        return lay.minimumHeightForWidth(width) if lay is not None else super().heightForWidth(width)


def make_page_scrollable(page: QWidget) -> None:
    """Move ``page``'s content into a scroll area inside it, so a small window scrolls instead of squashing it.

    ``page`` itself stays the tab widget; only its layout moves one level down.
    """
    content = page.layout()
    if content is None:
        return
    inner = _PageContent()
    inner.setLayout(content)  # Qt re-parents the layout and every widget in it
    outer = QVBoxLayout(page)
    outer.setContentsMargins(0, 0, 0, 0)
    outer.addWidget(make_scroll_column(inner, 0))


class PageTabs(QTabWidget):
    """Tabs that need their least height only. With a wrapping row inside, Qt asks for the preferred height of every tab."""

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt API
        return False


class ReflowGrid(QWidget):
    """Equal columns, as many as fit side by side; the other cells go on in the next row."""

    def __init__(self, cells: list[QWidget], cell_px: int, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._cells, self._cell_px, self._columns = cells, cell_px, 0
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(8)
        self._arrange(self._fitting(3 * cell_px))

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(self._cell_px, super().minimumSizeHint().height())

    def _fitting(self, width: int) -> int:
        return max(1, (width + 8) // (self._cell_px + 8))

    def _arrange(self, columns: int) -> None:
        if columns == self._columns:
            return
        for c in range(self._columns):
            self._grid.setColumnStretch(c, 0)
        self._columns = columns
        for i, cell in enumerate(self._cells):
            self._grid.addWidget(cell, i // columns, i % columns)
        for c in range(columns):
            self._grid.setColumnStretch(c, 1)

    def resizeEvent(self, ev: Any) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(ev)
        self._arrange(self._fitting(self.width()))


class TileRow(ReflowGrid):
    """Key figures side by side; they wrap into more rows when the page is narrow."""

    _TILE_PX = 128

    def __init__(self, names: list[str], parent: Optional[QWidget] = None) -> None:
        self.tiles: list[QFrame] = []
        self.names: list[QLabel] = []
        self.values: list[QLabel] = []
        self.notes: list[QLabel] = []
        for name in names:
            tile = QFrame()
            tile.setObjectName("MetricTile")
            lay = QVBoxLayout(tile)
            lay.setContentsMargins(12, 8, 12, 8)
            lay.setSpacing(1)
            head, value, note = QLabel(name), QLabel("—"), QLabel("")
            head.setProperty("role", "metric_label")
            value.setProperty("role", "metric_value")
            note.setProperty("role", "caption")
            for label in (head, value, note):
                label.setMinimumWidth(1)
                lay.addWidget(label)
            self.tiles.append(tile)
            self.names.append(head)
            self.values.append(value)
            self.notes.append(note)
        super().__init__(list(self.tiles), self._TILE_PX, parent)

    def _fitting(self, width: int) -> int:
        n = max(1, len(self.tiles))
        rows = -(-n // min(super()._fitting(width), n))
        return -(-n // rows)  # full rows rather than one tile alone in the last

    def set_names(self, names: list[str]) -> None:
        for label, name in zip(self.names, names):
            label.setText(name)

    def set_values(self, values: list[tuple[str, str]]) -> None:
        for value, note, (text, small) in zip(self.values, self.notes, values):
            value.setText(text)
            note.setText(small)
            value.setToolTip(f"{text} ({small})" if small else text)

    def clear(self) -> None:
        self.set_values([("—", "")] * len(self.tiles))


class FindingsList(QScrollArea):
    """Short conclusions, each with a coloured mark: good, note or warn."""

    _MARKS = {"good": ("✓", "success"), "note": ("•", "accent_fg"), "warn": ("!", "warning")}

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.label = QLabel("")
        self.label.setWordWrap(True)
        self.label.setTextFormat(Qt.TextFormat.RichText)
        self.label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.setWidget(self.label)
        self.items: list[tuple[str, str]] = []

    def set_items(self, items: list[tuple[str, str]]) -> None:
        self.items = list(items)
        rows = []
        for kind, text in items:
            mark, role = self._MARKS[kind]
            rows.append(
                f'<tr><td style="color:{theme_color(role)}; font-weight:700; padding:3px 8px 3px 0">{mark}</td>'
                f'<td style="padding:3px 0">{html.escape(text)}</td></tr>'
            )
        self.label.setText(f"<table cellspacing='0'>{''.join(rows)}</table>")

    def text(self) -> str:
        return "\n".join(text for _kind, text in self.items)


class ElidedLabel(QLabel):
    """One line that ends in "…" where the width runs out; the tooltip has all of it."""

    def __init__(self, text: str = "") -> None:
        super().__init__(text)
        self.setToolTip(text)
        self.setMinimumWidth(1)  # 0 means "unset": the full text width would become the page minimum

    def paintEvent(self, _ev: Any) -> None:  # noqa: N802 - Qt API
        painter, area = QPainter(self), self.contentsRect()
        text = self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, area.width())
        self.style().drawItemText(
            painter, area, self.alignment().value, self.palette(), self.isEnabled(), text, self.foregroundRole()
        )
        painter.end()


def make_page_header(title: str, subtitle: str) -> QWidget:
    """Compact single-row header block for each workspace page (preserves vertical space for plots)."""
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 2)
    lay.setSpacing(10)
    lbl_t = QLabel(title)
    lbl_t.setProperty("role", "section_header")
    lbl_s = WrappedLabel(subtitle)  # a long description takes a second line
    lbl_s.setProperty("role", "muted")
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
