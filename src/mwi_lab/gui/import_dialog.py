"""One dialog for importing a Touchstone set: Tx/Rx per file, antenna layout, empty scan, background."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.geometry.lengths import array_positions, parse_length_mm, parse_number, parse_places
from mwi_lab.gui.dialog_kit import Notice, dialog_buttons, dialog_card, dialog_head
from mwi_lab.gui.paths import remember_dir, start_dir
from mwi_lab.gui.theme import color
from mwi_lab.gui.widgets import WrapRow, make_secondary_button
from mwi_lab.io.loader import load_coordinates
from mwi_lab.io.scan_folder import needs_pairs, suggested_antennas, touchstone_files

_LAYOUTS = (("ring", "Ring"), ("line", "Line"), ("csv", "From a CSV file"), ("keep", "Same as last time"), ("none", "Set later"))
#: What is around the object: key, text, permittivity (typical at room temperature between 1 and 6 GHz).
_MEDIA: tuple[tuple[str, str, Optional[float]], ...] = (
    ("air", "Air (1)", 1.0),
    ("water", "Water (about 77)", 77.0),
    ("oil", "Vegetable oil (about 2.6)", 2.6),
    ("own", "Gel or other: enter the value", None),
    ("search", "Not sure: search for it", None),
)


def coverage(pairs: list[tuple[int, int]]) -> tuple[str, str]:
    """What the (Tx, Rx) antenna pairs of a scan cover: ("info" or "warning", text)."""
    if not pairs:
        return "info", ""
    n = max(max(p) for p in pairs)
    seen = set(pairs)
    antennas = f"{n} antenna{'' if n == 1 else 's'}"
    if len(seen) < len(pairs):
        return "warning", "Two files have the same Tx/Rx pair; only one of them will be kept."
    if all(t == r for t, r in seen):
        absent = [str(k) for k in range(1, n + 1) if (k, k) not in seen]
        tail = f"; no file for {', '.join(absent[:6])}" if absent else ", each to itself"
        return ("warning" if absent else "info"), antennas + tail
    # A two-port file holds both directions, so 1-2 also covers 2-1.
    absent = [f"{a}–{b}" for a in range(1, n + 1) for b in range(a + 1, n + 1) if not {(a, b), (b, a)} & seen]
    if not absent:
        return "info", f"{antennas}, every pair is there"
    more = ", …" if len(absent) > 6 else ""
    return "warning", f"{antennas}; {len(absent)} of {n * (n - 1) // 2} pairs have no file: {', '.join(absent[:6])}{more}"


class PairTable(QWidget):
    """Which antenna sent (Tx) and received (Rx) each file, counted from 1."""

    changed = Signal()
    row_chosen = Signal(int)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.spins: list[tuple[QSpinBox, QSpinBox]] = []
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self.tbl = QTableWidget(0, 3)
        self.tbl.setHorizontalHeaderLabels(["File", "Sent by (Tx)", "Received by (Rx)"])
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.tbl.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.tbl.setShowGrid(False)
        self.tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tbl.horizontalHeader().setMinimumSectionSize(90)
        for col in (1, 2):
            self.tbl.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl.currentCellChanged.connect(lambda row, *_: self.row_chosen.emit(row))
        lay.addWidget(self.tbl, 1)
        fill = WrapRow()
        self.lbl_fill = QLabel("Fill in:")
        self.lbl_fill.setProperty("role", "muted")
        self.btn_self = make_secondary_button("Each antenna to itself", "1–1, 2–2, 3–3, …", lambda: self.fill(False))
        self.btn_first = make_secondary_button("Antenna 1 to each", "1–2, 1–3, 1–4, …", lambda: self.fill(True))
        for w in (self.lbl_fill, self.btn_self, self.btn_first):
            fill.addWidget(w)
        lay.addLayout(fill)

    def set_files(self, files: list[str], pairs: list[tuple[int, int]], editable: bool = True) -> None:
        self.spins = []
        self.tbl.setRowCount(len(files))
        for row, (path, pair) in enumerate(zip(files, pairs)):
            item = QTableWidgetItem(Path(path).name)
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            item.setToolTip(path)
            self.tbl.setItem(row, 0, item)
            spins = (QSpinBox(), QSpinBox())
            for col, (spin, value) in enumerate(zip(spins, pair), start=1):
                spin.setRange(1, 512)
                spin.setValue(value)
                spin.setEnabled(editable)
                spin.valueChanged.connect(lambda *_, r=row: self._edited(r))
                self.tbl.setCellWidget(row, col, spin)
            self.spins.append(spins)
        for w in (self.lbl_fill, self.btn_self, self.btn_first):
            w.setVisible(editable)

    def _edited(self, row: int) -> None:
        self.changed.emit()
        self.row_chosen.emit(row)

    def fill(self, from_first: bool) -> None:
        for i, (tx, rx) in enumerate(self.spins):
            tx.setValue(1 if from_first else i + 1)
            rx.setValue(i + 2 if from_first else i + 1)

    def pairs(self) -> list[tuple[int, int]]:
        return [(tx.value(), rx.value()) for tx, rx in self.spins]


class AntennaMap(QWidget):
    """The antennas seen from above, with their numbers, and the path of the chosen file."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(200, 190)
        self.positions: Optional[np.ndarray] = None
        self.path: Optional[tuple[int, int]] = None
        self.setAccessibleName("Antenna layout seen from above")

    def show_antennas(self, positions: Optional[np.ndarray]) -> None:
        self.positions = None if positions is None else np.asarray(positions, dtype=np.float64)
        self.update()

    def show_path(self, tx: int, rx: int) -> None:
        """Mark the way of one file, antennas counted from 1; 0 marks none."""
        self.path = (tx, rx) if tx and rx else None
        self.update()

    def paintEvent(self, _ev: Any) -> None:  # noqa: N802 - Qt API
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        muted = QColor(color("text_muted"))
        small = QFont(self.font())
        small.setPointSizeF(8.5)
        p.setFont(small)
        if self.positions is None or not len(self.positions):
            p.setPen(muted)
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No antenna positions yet")
            return
        xy = self.positions[:, :2]
        low, high = xy.min(axis=0), xy.max(axis=0)
        across = float(max(high - low)) or 1e-3
        area = QRectF(self.rect()).adjusted(18, 16, -18, -36)
        scale = min(area.width(), area.height()) / across
        mid = (low + high) / 2

        def place(point: Any) -> QPointF:
            return QPointF(area.center().x() + (point[0] - mid[0]) * scale, area.center().y() - (point[1] - mid[1]) * scale)

        dots = [place(q) for q in xy]
        gaps = [np.hypot(a.x() - b.x(), a.y() - b.y()) for a, b in zip(dots, dots[1:])]
        radius = float(np.clip(0.42 * min(gaps, default=30.0), 2.5, 11.0))

        p.setPen(QPen(QColor(color("border")), 1, Qt.PenStyle.DashLine))
        zero = place((0.0, 0.0))
        if area.contains(zero):
            p.drawLine(QPointF(zero.x() - 7, zero.y()), QPointF(zero.x() + 7, zero.y()))
            p.drawLine(QPointF(zero.x(), zero.y() - 7), QPointF(zero.x(), zero.y() + 7))

        ends = tuple(i - 1 for i in self.path) if self.path and max(self.path) <= len(dots) else ()
        if ends and ends[0] != ends[1]:
            self._arrow(p, dots[ends[0]], dots[ends[1]], radius)
        p.setFont(small)
        for i, dot in enumerate(dots):
            marked = i in ends
            p.setPen(QPen(QColor(color("accent_fg" if marked or i == 0 else "border_hover")), 2 if marked else 1.2))
            p.setBrush(QColor(color("accent" if marked else "bg_input")))
            p.drawEllipse(dot, radius, radius)
            if radius >= 8:
                p.setPen(QColor(color("accent_text" if marked else "text")))
                p.drawText(QRectF(dot.x() - 14, dot.y() - 9, 28, 18), Qt.AlignmentFlag.AlignCenter, str(i + 1))
            elif i == 0 or marked:  # too close together for every number
                p.setPen(QColor(color("text")))
                p.drawText(QRectF(dot.x() - 14, dot.y() - radius - 16, 28, 15), Qt.AlignmentFlag.AlignCenter, str(i + 1))

        text = f"{len(dots)} antennas, {across * 1e3:.4g} mm across, seen from above"
        p.setPen(muted)
        fm = QFontMetrics(small)
        p.drawText(self.rect().adjusted(4, 0, -4, -3), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom,
                   fm.elidedText(text, Qt.TextElideMode.ElideRight, self.width() - 8))

    @staticmethod
    def _arrow(p: QPainter, start: QPointF, end: QPointF, radius: float) -> None:
        line = end - start
        length = float(np.hypot(line.x(), line.y())) or 1.0
        u = QPointF(line.x() / length, line.y() / length)
        side = QPointF(-u.y(), u.x())
        tip = end - u * (radius + 2)
        p.setPen(QPen(QColor(color("accent_fg")), 2))
        p.drawLine(start + u * radius, tip - u * 6)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(color("accent_fg")))
        p.drawPolygon(QPolygonF([tip, tip - u * 9 + side * 4.5, tip - u * 9 - side * 4.5]))


class ImportScanDialog(QDialog):
    """`values()` returns a plain dict, which is also the preset stored with a recent scan."""

    def __init__(
        self,
        groups: Optional[dict[str, list[str]]] = None,
        parent: Any = None,
        *,
        group: Optional[str] = None,
        target: Optional[list[str]] = None,
        empty_group: Optional[str] = None,
        coords_path: Optional[str] = None,
        last_positions: Optional[np.ndarray] = None,
        eps_r: Optional[float] = None,
        layout_only: bool = False,
        n_antennas: int = 0,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Antenna layout" if layout_only else "Import scan")
        self.resize(460 if layout_only else 960, 470 if layout_only else 620)
        self._groups = dict(groups or {})
        self._all_target = list(target or [])
        self._files: list[str] = []
        self._suggested: list[tuple[int, int]] = []
        self._names_ok = True
        self._layout_only = layout_only
        self._n_fixed = int(n_antennas)
        self._csv_path = coords_path
        self._last = None if last_positions is None else np.asarray(last_positions, dtype=np.float64)
        self._last_eps = eps_r

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(12)
        if layout_only:
            lay.addWidget(dialog_head("map-pin", "Where are the antennas?", "The image needs their positions. Antenna 1 is the first one in the scan."))
            self._build_layout_box(lay)
        else:
            lay.addWidget(dialog_head("folder-open", "Import scan", "Check who sent and who received each file, and where the antennas are."))
            columns = QHBoxLayout()
            columns.setSpacing(12)
            left, right = QVBoxLayout(), QVBoxLayout()
            right.setSpacing(12)
            self._build_files(left, group)
            self._build_layout_box(right)
            self._build_empty_and_medium(right, empty_group)
            columns.addLayout(left, 11)
            columns.addLayout(right, 10)
            lay.addLayout(columns, 1)

        self.lbl_problem = Notice(keep_space=True)
        lay.addWidget(self.lbl_problem)
        buttons, self.btn_ok = dialog_buttons(self, "Use this layout" if layout_only else "Import")
        lay.addWidget(buttons)

        if not layout_only:
            self._load_group()
        self._validate()

    # ---- file table ----
    def _build_files(self, lay: QVBoxLayout, group: Optional[str]) -> None:
        card, v = dialog_card("Files")
        self.cb_group = QComboBox()
        if len(self._groups) > 1:
            if self._all_target and group is None:
                self.cb_group.addItem("All other folders together", None)
            for name in self._groups:
                self.cb_group.addItem(name, name)
            if group is not None:
                self.cb_group.setCurrentIndex(self.cb_group.findData(group))
            row = QHBoxLayout()
            row.addWidget(QLabel("Scan with the object:"))
            row.addWidget(self.cb_group, 1)
            v.addLayout(row)
            self.cb_group.currentIndexChanged.connect(lambda *_: (self._load_group(), self._validate()))
        self.pairs_table = PairTable()
        self.tbl = self.pairs_table.tbl
        self.pairs_table.changed.connect(self._validate)
        self.pairs_table.row_chosen.connect(self._show_row)
        v.addWidget(self.pairs_table, 1)
        self.lbl_files = QLabel()
        self.lbl_files.setWordWrap(True)
        self.lbl_files.setProperty("role", "muted")
        v.addWidget(self.lbl_files)
        lay.addWidget(card)

    def _load_group(self) -> None:
        name = self.cb_group.currentData() if self.cb_group.count() else None
        self._files = list(self._groups[name]) if name is not None else list(self._all_target)
        self._suggested, self._names_ok = suggested_antennas(self._files)
        self.pairs_table.set_files(self._files, self._suggested, needs_pairs(self._files) if self._files else False)
        self.map.show_path(0, 0)

    def _show_row(self, row: int) -> None:
        pairs = self._pairs()
        if 0 <= row < len(pairs) and needs_pairs(self._files):
            self.map.show_path(*pairs[row])

    def _pairs(self) -> list[tuple[int, int]]:
        return self.pairs_table.pairs()

    # ---- antenna layout ----
    def _build_layout_box(self, lay: QVBoxLayout) -> None:
        card, v = dialog_card("Antenna layout")
        row = QHBoxLayout()
        row.setSpacing(8)
        self.cb_layout = QComboBox()
        for key, text in _LAYOUTS:
            if key == "keep" and self._last is None:
                continue
            if key == "none" and self._layout_only:
                continue
            self.cb_layout.addItem(text, key)
        # Nothing is assumed: without a coordinates file the user types the size or asks for the last layout.
        self.cb_layout.setCurrentIndex(self.cb_layout.findData("csv" if self._csv_path else "ring"))
        row.addWidget(self.cb_layout)
        self.lbl_size = QLabel()
        row.addWidget(self.lbl_size)
        self.ed_size = QLineEdit()
        self.ed_size.setPlaceholderText("mm")
        self.ed_size.setMaximumWidth(80)
        self.lbl_size.setBuddy(self.ed_size)
        row.addWidget(self.ed_size)
        self.btn_csv = make_secondary_button("Choose...", slot=self._pick_csv)
        row.addWidget(self.btn_csv)
        row.addStretch(1)
        self.btn_last = make_secondary_button(
            "Same as last time", "Use the antenna positions and the medium of the last scan.", self._use_last
        )
        self.btn_last.setVisible(self._last is not None)
        row.addWidget(self.btn_last)
        v.addLayout(row)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.lbl_places = QLabel("Places on the ring")
        row.addWidget(self.lbl_places)
        self.sp_places = QSpinBox()
        self.sp_places.setRange(0, 512)
        self.sp_places.setSpecialValueText("one per antenna")
        self.sp_places.setToolTip("How many places the ring has, also those where nothing was measured.")
        self.lbl_places.setBuddy(self.sp_places)
        row.addWidget(self.sp_places)
        self.lbl_used = QLabel("antennas are on")
        row.addWidget(self.lbl_used)
        self.ed_places = QLineEdit()
        self.ed_places.setPlaceholderText("1, 2, 3, …")
        self.ed_places.setToolTip("The place of antenna 1, of antenna 2 and so on: 1-4 or 1, 3, 5, 7. Empty: the first ones.")
        self.ed_places.setMaximumWidth(110)
        self.lbl_used.setBuddy(self.ed_places)
        row.addWidget(self.ed_places)
        row.addStretch(1)
        v.addLayout(row)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.lbl_start = QLabel("Place 1 at")
        row.addWidget(self.lbl_start)
        self.ed_start = QLineEdit("0")
        self.ed_start.setMaximumWidth(60)
        row.addWidget(self.ed_start)
        self.lbl_deg = QLabel("degrees")
        self.lbl_deg.setToolTip("Counted from the x axis, which points to the right.")
        row.addWidget(self.lbl_deg)
        row.addSpacing(8)
        self.chk_clockwise = QCheckBox("Clockwise")
        row.addWidget(self.chk_clockwise)
        row.addStretch(1)
        v.addLayout(row)
        self.lbl_csv = QLabel()
        self.lbl_csv.setProperty("role", "muted")
        self.lbl_csv.setWordWrap(True)
        v.addWidget(self.lbl_csv)
        self.map = AntennaMap()
        v.addWidget(self.map, 1)
        lay.addWidget(card, 1)
        self.cb_layout.currentIndexChanged.connect(lambda *_: self._validate())
        self.ed_size.textChanged.connect(lambda *_: self._validate())
        self.ed_start.textChanged.connect(lambda *_: self._validate())
        self.chk_clockwise.toggled.connect(lambda *_: self._validate())
        self.sp_places.valueChanged.connect(lambda *_: self._validate())
        self.ed_places.textChanged.connect(lambda *_: self._validate())

    def _use_last(self) -> None:
        self.cb_layout.setCurrentIndex(self.cb_layout.findData("keep"))
        if not self._layout_only and self._last_eps:
            self.cb_medium.setCurrentIndex(self.cb_medium.findData("last"))

    def _pick_csv(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Antenna coordinates (metres)", start_dir("coordinates"), "Coords (*.csv *.json *.npy)"
        )
        if path:
            remember_dir("coordinates", path)
            self._csv_path = path
            self.cb_layout.setCurrentIndex(self.cb_layout.findData("csv"))
            self._validate()

    # ---- empty scan and medium ----
    def _build_empty_and_medium(self, lay: QVBoxLayout, empty_group: Optional[str]) -> None:
        card, v = dialog_card("Empty scan and background")
        row = QHBoxLayout()
        row.setSpacing(8)
        lbl_empty = QLabel("Without the object:")
        lbl_empty.setToolTip("The same scan without the object. It is subtracted, so only the object remains.")
        row.addWidget(lbl_empty)
        self.cb_empty = QComboBox()
        self.cb_empty.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cb_empty.setMinimumContentsLength(8)
        self.cb_empty.addItem("None", None)
        for name in self._groups if len(self._groups) > 1 else []:
            self.cb_empty.addItem(name, name)
        if empty_group is not None:
            self.cb_empty.setCurrentIndex(self.cb_empty.findData(empty_group))
        row.addWidget(self.cb_empty, 1)
        row.addWidget(make_secondary_button("Files...", slot=self._pick_empty_files))
        row.addWidget(make_secondary_button("Folder...", slot=self._pick_empty_folder))
        v.addLayout(row)

        row = QHBoxLayout()
        row.setSpacing(8)
        lbl_medium = QLabel("Around the object:")
        lbl_medium.setToolTip("Waves are slower in a denser medium. A wrong value moves or blurs everything in the picture.")
        row.addWidget(lbl_medium)
        self.cb_medium = QComboBox()
        self.cb_medium.addItem("Choose…", None)
        if self._last_eps:
            self.cb_medium.addItem(f"Same as last time ({self._last_eps:g})", "last")
        for key, text, _eps in _MEDIA:
            self.cb_medium.addItem(text, key)
        lbl_medium.setBuddy(self.cb_medium)
        row.addWidget(self.cb_medium, 1)
        self.sp_eps = QDoubleSpinBox()
        self.sp_eps.setRange(0.0, 100.0)
        self.sp_eps.setDecimals(2)
        self.sp_eps.setSpecialValueText("permittivity")
        self.sp_eps.setAccessibleName("Permittivity of the medium")
        row.addWidget(self.sp_eps)
        v.addLayout(row)
        lay.addWidget(card)
        self.cb_medium.currentIndexChanged.connect(lambda *_: self._validate())
        self.sp_eps.valueChanged.connect(lambda *_: self._validate())

    def _permittivity(self) -> Optional[float]:
        """The chosen medium; None means: search after the import. Raises ValueError while nothing is chosen."""
        kind = self.cb_medium.currentData()
        if kind is None:
            raise ValueError("Choose what is around the object: it decides where things appear in the picture.")
        if kind == "last":
            return self._last_eps
        if kind == "own":
            if self.sp_eps.value() < 1.0:
                raise ValueError("Enter the permittivity of the medium. Air has 1, everything else more.")
            return self.sp_eps.value()
        return next(eps for key, _text, eps in _MEDIA if key == kind)

    def _add_empty(self, label: str, files: list[str]) -> None:
        self.cb_empty.addItem(label, list(files))
        self.cb_empty.setCurrentIndex(self.cb_empty.count() - 1)

    def _pick_empty_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Empty scan files", start_dir("empty"), "Touchstone (*.s1p *.s2p *.s*p *.sxp);;All Files (*)"
        )
        if paths:
            remember_dir("empty", paths[0])
            self._add_empty(f"{len(paths)} selected files", paths)

    def _pick_empty_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Empty scan folder", start_dir("empty"))
        if folder:
            remember_dir("empty", folder)
            files = touchstone_files(folder)
            self._add_empty(f"{Path(folder).name} ({len(files)} files)", files)

    # ---- result ----
    def n_antennas(self) -> int:
        if self._layout_only:
            return self._n_fixed
        if not self._files:
            return 0
        if not needs_pairs(self._files):
            suffix = Path(self._files[0]).suffix.lower()
            return int(suffix[2:-1])
        return max((max(p) for p in self._pairs()), default=0)

    def _positions(self) -> Optional[np.ndarray]:
        """Antenna positions for the chosen layout; raises ValueError with the reason when unusable."""
        kind = self.cb_layout.currentData()
        n = self.n_antennas()
        if kind == "none":
            return None
        if kind in ("ring", "line"):
            what = "radius of the ring" if kind == "ring" else "length of the line"
            if not self.ed_size.text().strip():
                raise ValueError(f"Enter the {what} in mm.")
            size = parse_length_mm(self.ed_size.text()) * 1e-3
            if size <= 0:
                raise ValueError(f"The {what} must be larger than 0.")
            if kind == "line":
                return array_positions(kind, n, size)
            total = self.sp_places.value() or n
            used = self.ed_places.text().strip()
            places = parse_places(used, total) if used else list(range(1, n + 1))
            if n > total:
                raise ValueError(f"A ring with {total} places cannot hold {n} antennas.")
            if len(places) != n:
                raise ValueError(f"The scan has {n} antennas, but {len(places)} places are given.")
            ring = array_positions(kind, total, size, parse_number(self.ed_start.text()), self.chk_clockwise.isChecked())
            return ring[[p - 1 for p in places]]
        if kind == "csv":
            if not self._csv_path:
                raise ValueError("Choose a coordinates CSV file.")
            pos = load_coordinates(self._csv_path)
        else:
            pos = self._last
        if pos is None or len(pos) < n:
            raise ValueError(f"These coordinates list {0 if pos is None else len(pos)} antennas, the scan uses {n}.")
        return pos

    def _mark(self, edit: QLineEdit, bad: bool) -> None:
        edit.setStyleSheet(f"border-color: {color('error')}; background-color: {color('error_bg')};" if bad else "")

    def _validate(self) -> None:
        kind = self.cb_layout.currentData()
        shaped = kind in ("ring", "line")
        self.lbl_size.setText("Length (mm)" if kind == "line" else "Radius (mm)")
        for w in (self.lbl_size, self.ed_size):
            w.setVisible(shaped)
        for w in (self.lbl_start, self.ed_start, self.lbl_deg, self.chk_clockwise,
                  self.lbl_places, self.sp_places, self.lbl_used, self.ed_places):
            w.setVisible(kind == "ring")
        self.btn_csv.setVisible(kind == "csv")
        self.lbl_csv.setVisible(kind == "csv")
        self.lbl_csv.setText(self._csv_path or "No file chosen.")

        for edit, parse in ((self.ed_size, parse_length_mm), (self.ed_start, parse_number)):
            try:
                parse(edit.text())
                self._mark(edit, False)
            except ValueError:
                self._mark(edit, bool(edit.text().strip()))
        problem, positions = "", None
        try:
            positions = self._positions()
        except Exception as exc:  # noqa: BLE001
            problem = str(exc)
        note = ("info", "")
        if not self._layout_only:
            self.sp_eps.setVisible(self.cb_medium.currentData() == "own")
            try:
                self._permittivity()
            except ValueError as exc:
                problem = problem or str(exc)
            if not self._files:
                problem = "No Touchstone files to import."
            elif needs_pairs(self._files):
                note = coverage(self._pairs())
                self.lbl_files.setText(f"{len(self._files)} files, {note[1]}" if note[0] == "info" else f"{len(self._files)} files")
            else:
                self.lbl_files.setText(f"One file with all {self.n_antennas()} antennas; there is nothing to assign.")
        self.map.show_antennas(None if positions is None else positions[: self.n_antennas()])
        if problem:
            self.lbl_problem.say("error", problem)
        else:
            self.lbl_problem.say("warning", note[1] if note[0] == "warning" else "")
        self.btn_ok.setEnabled(not problem)

    def values(self) -> dict:
        pos = self._positions()
        out: dict = {
            "layout": self.cb_layout.currentData(),
            "positions": None if pos is None else np.asarray(pos, dtype=float).tolist(),
        }
        if self._layout_only:
            return out
        edited = self._pairs() != self._suggested or not self._names_ok
        names = [Path(f).name for f in self._files]
        keys = names if len(set(names)) == len(names) else self._files
        out["pairs"] = (
            {k: [tx - 1, rx - 1] for k, (tx, rx) in zip(keys, self._pairs())}
            if edited and needs_pairs(self._files)
            else None
        )
        out["group"] = self.cb_group.currentData() if self.cb_group.count() else None
        empty = self.cb_empty.currentData()
        out["empty_group"] = empty if isinstance(empty, str) else None
        out["empty"] = empty if isinstance(empty, list) else None
        out["no_empty"] = empty is None
        out["medium"] = self.cb_medium.currentData()
        out["eps_r"] = self._permittivity() if out["medium"] else None
        return out
