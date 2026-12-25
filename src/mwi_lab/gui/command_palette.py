"""The command palette (Ctrl+K): type a few letters, choose with the arrow keys, run with Enter."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

from PySide6.QtCore import QEvent, QModelIndex, QPointF, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen, QTextCharFormat, QTextLayout
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.gui.dialog_kit import IconLabel, key_caps, split_keys
from mwi_lab.gui.theme import color, icon


@dataclass(frozen=True)
class Command:
    """One line of the palette."""

    text: str
    run: Callable[[], Any]
    group: str = ""
    shortcut: str = ""
    icon: str = ""
    keywords: str = ""  # also found by these words, but not shown
    only_when_typed: bool = False  # long lists stay out of the way until something is typed
    why_not: str = ""  # the reason a command cannot run now


#: Texts of the commands run since the app started, newest first.
_used: list[str] = []


def rank(cmd: Command, query: str) -> Optional[tuple[int, ...]]:
    """Sort key of a command that fits the query, smaller is better; None when it does not fit."""
    tokens = query.lower().split()
    if not tokens:
        if cmd.only_when_typed:
            return None
        return (0, _used.index(cmd.text)) if cmd.text in _used else (1, 0)
    text = cmd.text.lower()
    words = re.findall(r"\w+", text)
    known = re.findall(r"[\w./-]+", cmd.keywords.lower())
    everything = f"{cmd.group} {cmd.text} {cmd.keywords}".lower()
    initials = "".join(w[0] for w in words)
    if not all(t in everything or (len(t) > 1 and initials.startswith(t)) for t in tokens):
        return None
    first = tokens[0]
    if first in known:  # the exact short name of an algorithm, such as "das"
        place = 0
    elif text.startswith(first):
        place = 1
    elif any(w.startswith(first) for w in words):
        place = 2
    elif first in text:
        place = 3
    else:
        place = 4
    missing = sum(t not in text for t in tokens)
    return (bool(cmd.why_not), place, missing, _used.index(cmd.text) if cmd.text in _used else len(_used), len(text))


def _hits(text: str, query: str) -> list[tuple[int, int]]:
    """Start and length of the typed letters in the text."""
    low = text.lower()
    return [(at, len(t)) for t in query.lower().split() if (at := low.find(t)) >= 0]


class _Row(QStyledItemDelegate):
    """Icon, name with the typed letters marked, group, keys."""

    HEIGHT = 36
    query = ""

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:  # noqa: N802 - Qt API
        return QSize(100, self.HEIGHT)

    def paint(self, p: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        cmd: Command = index.data(Qt.ItemDataRole.UserRole)
        chosen = bool(option.state & QStyle.StateFlag.State_Selected)
        area = option.rect.adjusted(6, 1, -6, -1)
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if chosen or option.state & QStyle.StateFlag.State_MouseOver:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(color("selection_bg" if chosen else "bg_hover")))
            p.drawRoundedRect(QRectF(area), 7, 7)
        ink = color("text_disabled" if cmd.why_not else "text")
        if cmd.icon:
            role = "text_disabled" if cmd.why_not else "accent_fg" if chosen else "text_muted"
            icon(cmd.icon, role).paint(p, QRect(area.left() + 10, area.center().y() - 8, 17, 17))

        right = self._paint_keys(p, option.font, cmd.shortcut, area) if cmd.shortcut else area.right() - 12
        small = QFont(option.font)
        small.setPointSizeF(max(7.0, option.font.pointSizeF() - 1))
        note = cmd.why_not or cmd.group
        wide = QFontMetrics(small).horizontalAdvance(note)
        p.setFont(small)
        p.setPen(QColor(color("text_disabled" if cmd.why_not else "text_muted")))
        p.drawText(QRect(right - wide, area.top(), wide, area.height()), Qt.AlignmentFlag.AlignVCenter, note)

        left = area.left() + 38
        text = QFontMetrics(option.font).elidedText(cmd.text, Qt.TextElideMode.ElideRight, right - wide - 16 - left)
        layout = QTextLayout(text, option.font)
        marks = []
        for start, length in [] if cmd.why_not else _hits(text, self.query):
            part = QTextLayout.FormatRange()
            part.start, part.length = start, length
            fmt = QTextCharFormat()
            fmt.setFontWeight(QFont.Weight.Bold)
            fmt.setForeground(QColor(color("accent_fg")))
            part.format = fmt
            marks.append(part)
        layout.setFormats(marks)
        layout.beginLayout()
        line = layout.createLine()
        line.setLineWidth(10_000)
        layout.endLayout()
        p.setPen(QColor(ink))
        layout.draw(p, QPointF(left, area.center().y() - line.height() / 2 + 1))
        p.restore()

    @staticmethod
    def _paint_keys(p: QPainter, font: QFont, shortcut: str, area: QRect) -> int:
        """Draw the keys at the right end and return where they begin."""
        small = QFont(font)
        small.setPointSizeF(max(7.0, font.pointSizeF() - 1.5))
        small.setWeight(QFont.Weight.DemiBold)
        fm = QFontMetrics(small)
        x = area.right() - 10
        p.setFont(small)
        for part in reversed(split_keys(shortcut)):
            wide = max(20, fm.horizontalAdvance(part) + 12)
            x -= wide
            box = QRectF(x + 0.5, area.center().y() - 9.5, wide - 1, 20)
            p.setPen(QPen(QColor(color("border_input")), 1))
            p.setBrush(QColor(color("header_bg")))
            p.drawRoundedRect(box, 4, 4)
            p.setPen(QColor(color("text")))
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, part)
            x -= 4
        return x - 8


class CommandPaletteDialog(QDialog):
    """Every command, page, algorithm and recent scan in one searchable list."""

    def __init__(self, commands: Sequence[Command], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setObjectName("CommandPalette")
        self.setWindowTitle("Command Palette")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)  # for the round corners
        self.commands = list(commands)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        frame = QFrame()
        frame.setObjectName("PaletteFrame")
        outer.addWidget(frame)
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(1, 6, 1, 6)
        lay.setSpacing(6)

        top = QHBoxLayout()
        top.setContentsMargins(16, 0, 14, 0)
        top.setSpacing(8)
        top.addWidget(IconLabel("search", "text_muted", 18))
        self.ed_query = QLineEdit()
        self.ed_query.setPlaceholderText("Search commands, pages, algorithms and recent scans")
        self.ed_query.textChanged.connect(self._filter)
        self.ed_query.returnPressed.connect(self._run_chosen)
        self.ed_query.installEventFilter(self)
        top.addWidget(self.ed_query, 1)
        lay.addLayout(top)

        self.lst = QListWidget()
        self.lst.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # typing always goes to the search field
        self.lst.setMouseTracking(True)
        self.lst.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.lst.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.row = _Row(self.lst)
        self.lst.setItemDelegate(self.row)
        self.lst.itemClicked.connect(self._execute)
        self.lst.currentItemChanged.connect(lambda *_: self._say())
        lay.addWidget(self.lst, 1)

        foot = QHBoxLayout()
        foot.setContentsMargins(16, 0, 14, 0)
        foot.setSpacing(6)
        for keys, what in (("↑+↓", "choose"), ("Enter", "run"), ("Esc", "close")):
            foot.addWidget(key_caps(keys))
            hint = QLabel(what)
            hint.setProperty("role", "caption")
            foot.addWidget(hint)
            foot.addSpacing(6)
        foot.addStretch(1)
        self.lbl_count = QLabel()
        self.lbl_count.setProperty("role", "caption")
        foot.addWidget(self.lbl_count)
        lay.addLayout(foot)

        self.resize(660, 440)
        if parent is not None:
            window = parent.window()
            self.setFixedWidth(min(660, window.width() - 40))
            self.move(window.mapToGlobal(window.rect().topLeft()).x() + (window.width() - self.width()) // 2,
                      window.mapToGlobal(window.rect().topLeft()).y() + max(40, window.height() // 9))
        self._filter("")
        self.ed_query.setFocus()

    def _filter(self, query: str) -> None:
        found = [(key, i, cmd) for i, cmd in enumerate(self.commands) if (key := rank(cmd, query)) is not None]
        found.sort(key=lambda hit: hit[:2])
        self.row.query = query
        self.lst.clear()
        for _key, _i, cmd in found:
            item = QListWidgetItem(cmd.text)
            item.setData(Qt.ItemDataRole.UserRole, cmd)
            self.lst.addItem(item)
        if found:
            self.lst.setCurrentRow(0)
        self._say()

    def _say(self) -> None:
        item = self.lst.currentItem()
        cmd = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        if cmd is None:
            self.lbl_count.setText("Nothing found" if self.ed_query.text().strip() else "")
        else:
            self.lbl_count.setText(cmd.why_not or f"{self.lst.count()} found")

    def eventFilter(self, obj: Any, ev: QEvent) -> bool:  # noqa: N802 - Qt API
        """The arrow keys move through the list while the search field keeps the keyboard."""
        if obj is self.ed_query and ev.type() == QEvent.Type.KeyPress and self.lst.count():
            page = max(1, self.lst.height() // _Row.HEIGHT - 1)
            step = {
                Qt.Key.Key_Down: 1, Qt.Key.Key_Up: -1, Qt.Key.Key_PageDown: page, Qt.Key.Key_PageUp: -page,
            }.get(ev.key())
            if step is not None:
                row, last = self.lst.currentRow() + step, self.lst.count() - 1
                if abs(step) == 1:
                    row %= last + 1  # round from the last to the first
                self.lst.setCurrentRow(max(0, min(last, row)))
                return True
        return super().eventFilter(obj, ev)

    def _run_chosen(self) -> None:
        if self.lst.currentItem() is not None:
            self._execute(self.lst.currentItem())

    def _execute(self, item: QListWidgetItem) -> None:
        cmd: Command = item.data(Qt.ItemDataRole.UserRole)
        if cmd.why_not:
            return  # the line at the bottom says why
        if cmd.text in _used:
            _used.remove(cmd.text)
        _used.insert(0, cmd.text)
        self.accept()
        cmd.run()
