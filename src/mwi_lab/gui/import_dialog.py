"""One dialog for importing a Touchstone set: Tx/Rx per file, antenna layout, empty scan, background."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from mwi_lab.geometry.lengths import array_positions, parse_length_mm, parse_number
from mwi_lab.gui.paths import remember_dir, start_dir
from mwi_lab.gui.widgets import make_secondary_button
from mwi_lab.io.loader import load_coordinates
from mwi_lab.io.scan_folder import needs_pairs, suggested_antennas, touchstone_files

_BAD = "border: 1px solid #d9534f; background: rgba(217, 83, 79, 0.25);"
_LAYOUTS = (("ring", "Ring"), ("line", "Line"), ("csv", "From CSV file"), ("keep", "Keep last"), ("none", "Set later"))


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
        eps_r: float = 1.0,
        layout_only: bool = False,
        n_antennas: int = 0,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Antenna layout" if layout_only else "Import scan")
        self.resize(640, 240 if layout_only else 600)
        self._groups = dict(groups or {})
        self._all_target = list(target or [])
        self._files: list[str] = []
        self._suggested: list[tuple[int, int]] = []
        self._names_ok = True
        self._spins: list[tuple[QSpinBox, QSpinBox]] = []
        self._layout_only = layout_only
        self._n_fixed = int(n_antennas)
        self._csv_path = coords_path
        self._last = None if last_positions is None else np.asarray(last_positions, dtype=np.float64)

        lay = QVBoxLayout(self)
        if not layout_only:
            self._build_files(lay, group)
        self._build_layout_box(lay)
        if not layout_only:
            self._build_empty_and_medium(lay, empty_group, eps_r)

        self.lbl_problem = QLabel("")
        self.lbl_problem.setWordWrap(True)
        lay.addWidget(self.lbl_problem)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.btn_ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.btn_ok.setText("Apply" if layout_only else "Import")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

        if not layout_only:
            self._load_group()
        self._validate()

    # ---- file table ----
    def _build_files(self, lay: QVBoxLayout, group: Optional[str]) -> None:
        self.cb_group = QComboBox()
        if len(self._groups) > 1:
            if self._all_target and group is None:
                self.cb_group.addItem("All other folders together", None)
            for name in self._groups:
                self.cb_group.addItem(name, name)
            if group is not None:
                self.cb_group.setCurrentIndex(self.cb_group.findData(group))
            row = QHBoxLayout()
            row.addWidget(QLabel("Target scan folder:"))
            row.addWidget(self.cb_group, 1)
            lay.addLayout(row)
            self.cb_group.currentIndexChanged.connect(lambda *_: (self._load_group(), self._validate()))

        row = QHBoxLayout()
        row.addWidget(QLabel("Check which antenna sent (Tx) and received (Rx) each file."), 1)
        row.addWidget(make_secondary_button("Each antenna to itself", slot=lambda: self._fill_pairs(False)))
        row.addWidget(make_secondary_button("Antenna 1 to each", slot=lambda: self._fill_pairs(True)))
        lay.addLayout(row)

        self.tbl = QTableWidget(0, 3)
        self.tbl.setHorizontalHeaderLabels(["File", "Tx antenna", "Rx antenna"])
        self.tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        lay.addWidget(self.tbl, 1)

    def _load_group(self) -> None:
        name = self.cb_group.currentData() if self.cb_group.count() else None
        self._files = list(self._groups[name]) if name is not None else list(self._all_target)
        self._suggested, self._names_ok = suggested_antennas(self._files)
        self._spins = []
        self.tbl.setRowCount(len(self._files))
        for row, (path, pair) in enumerate(zip(self._files, self._suggested)):
            item = QTableWidgetItem(Path(path).name)
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            item.setToolTip(path)
            self.tbl.setItem(row, 0, item)
            spins = (QSpinBox(), QSpinBox())
            for col, (spin, value) in enumerate(zip(spins, pair), start=1):
                spin.setRange(1, 512)
                spin.setValue(value)
                spin.setEnabled(needs_pairs(self._files))
                spin.valueChanged.connect(lambda *_: self._validate())
                self.tbl.setCellWidget(row, col, spin)
            self._spins.append(spins)

    def _fill_pairs(self, from_first: bool) -> None:
        for i, (tx, rx) in enumerate(self._spins):
            tx.setValue(1 if from_first else i + 1)
            rx.setValue(i + 2 if from_first else i + 1)

    # ---- antenna layout ----
    def _build_layout_box(self, lay: QVBoxLayout) -> None:
        box = QGroupBox("Antenna layout")
        v = QVBoxLayout(box)
        row = QHBoxLayout()
        self.cb_layout = QComboBox()
        for key, text in _LAYOUTS:
            if key == "keep" and self._last is None:
                continue
            if key == "none" and self._layout_only:
                continue
            self.cb_layout.addItem(text, key)
        start = "csv" if self._csv_path else ("keep" if self._last is not None else "ring")
        self.cb_layout.setCurrentIndex(self.cb_layout.findData(start))
        row.addWidget(self.cb_layout)
        self.lbl_size = QLabel()
        row.addWidget(self.lbl_size)
        self.ed_size = QLineEdit("80")
        row.addWidget(self.ed_size)
        self.lbl_start = QLabel("Antenna 1 at")
        row.addWidget(self.lbl_start)
        self.ed_start = QLineEdit("0")
        self.ed_start.setMaximumWidth(60)
        row.addWidget(self.ed_start)
        self.lbl_deg = QLabel("°")
        row.addWidget(self.lbl_deg)
        self.chk_clockwise = QCheckBox("Clockwise")
        row.addWidget(self.chk_clockwise)
        self.btn_csv = make_secondary_button("Choose CSV...", slot=self._pick_csv)
        row.addWidget(self.btn_csv)
        row.addStretch(1)
        v.addLayout(row)
        self.lbl_csv = QLabel()
        self.lbl_csv.setWordWrap(True)
        v.addWidget(self.lbl_csv)
        lay.addWidget(box)
        self.cb_layout.currentIndexChanged.connect(lambda *_: self._validate())
        self.ed_size.textChanged.connect(lambda *_: self._validate())
        self.ed_start.textChanged.connect(lambda *_: self._validate())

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
    def _build_empty_and_medium(self, lay: QVBoxLayout, empty_group: Optional[str], eps_r: float) -> None:
        row = QHBoxLayout()
        row.addWidget(QLabel("Empty scan (optional):"))
        self.cb_empty = QComboBox()
        self.cb_empty.addItem("None", None)
        for name in self._groups if len(self._groups) > 1 else []:
            self.cb_empty.addItem(f"Folder {name}", name)
        if empty_group is not None:
            self.cb_empty.setCurrentIndex(self.cb_empty.findData(empty_group))
        row.addWidget(self.cb_empty, 1)
        row.addWidget(make_secondary_button("Files...", slot=self._pick_empty_files))
        row.addWidget(make_secondary_button("Folder...", slot=self._pick_empty_folder))
        lay.addLayout(row)

        row = QHBoxLayout()
        row.addWidget(QLabel("Background εr (1 = air):"))
        self.sp_eps = QDoubleSpinBox()
        self.sp_eps.setRange(1.0, 100.0)
        self.sp_eps.setDecimals(2)
        self.sp_eps.setValue(float(eps_r))
        row.addWidget(self.sp_eps)
        row.addStretch(1)
        lay.addLayout(row)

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
    def _pairs(self) -> list[tuple[int, int]]:
        return [(tx.value(), rx.value()) for tx, rx in self._spins]

    def n_antennas(self) -> int:
        if self._layout_only:
            return self._n_fixed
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
            size = parse_length_mm(self.ed_size.text()) * 1e-3
            if size <= 0:
                raise ValueError("The radius or length must be larger than 0.")
            return array_positions(
                kind, n, size, parse_number(self.ed_start.text()), self.chk_clockwise.isChecked()
            )
        if kind == "csv":
            if not self._csv_path:
                raise ValueError("Choose a coordinates CSV file.")
            pos = load_coordinates(self._csv_path)
        else:
            pos = self._last
        if pos is None or len(pos) < n:
            raise ValueError(f"These coordinates list {0 if pos is None else len(pos)} antennas, the scan uses {n}.")
        return pos

    def _validate(self) -> None:
        kind = self.cb_layout.currentData()
        shaped = kind in ("ring", "line")
        self.lbl_size.setText("Length (mm)" if kind == "line" else "Radius (mm)")
        for w in (self.lbl_size, self.ed_size):
            w.setVisible(shaped)
        for w in (self.lbl_start, self.ed_start, self.lbl_deg, self.chk_clockwise):
            w.setVisible(kind == "ring")
        self.btn_csv.setVisible(kind == "csv")
        self.lbl_csv.setVisible(kind == "csv")
        self.lbl_csv.setText(self._csv_path or "No file chosen.")

        for edit, parse in ((self.ed_size, parse_length_mm), (self.ed_start, parse_number)):
            try:
                parse(edit.text())
                edit.setStyleSheet("")
            except ValueError:
                edit.setStyleSheet(_BAD)
        problem = ""
        try:
            self._positions()
        except Exception as exc:  # noqa: BLE001
            problem = str(exc)
        if not self._layout_only and not self._files:
            problem = "No Touchstone files to import."
        note = ""
        if not problem and not self._layout_only and len(set(self._pairs())) < len(self._files):
            note = "Two files have the same Tx/Rx pair; only one of them will be kept."
        self.lbl_problem.setText(problem or note)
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
        out["eps_r"] = self.sp_eps.value()
        return out
