"""Geometry, Array Builders & Aperture Sampling Panel."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Callable, Optional
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.core.dataset import MWIDataset
from mwi_lab.geometry.arrays import (
    make_circular_array,
    make_cylindrical_array,
    make_linear_array,
    make_planar_array,
)
from mwi_lab.geometry.grid import ImagingDomain, check_aperture_and_sampling
from mwi_lab.gui.plotting import make_plot_detachable
from mwi_lab.gui.widgets import (
    add_form_row,
    constrain_input,
    make_card,
    make_page_header,
    make_scroll_column,
    make_primary_button,
    make_secondary_button,
    right_aligned_row,
    safe_text,
)


def _sanitize_json(obj: object) -> object:
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


class GeometryPanel(QWidget):
    """Configure imaging domain, build 1D/2D/3D arrays, and inspect lambda_min/2 sampling warnings."""

    properties_changed = Signal()  # ProvidesProperties (the form is static)

    def __init__(
        self,
        on_apply_array: Optional[Callable[[np.ndarray], None]] = None,
        on_apply_antenna_subset: Optional[Callable[[list[int]], None]] = None,
        on_remap_file_pairs: Optional[Callable[[list[dict[str, Any]]], None]] = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._on_apply_array = on_apply_array
        self._on_apply_antenna_subset = on_apply_antenna_subset
        self._on_remap_file_pairs = on_remap_file_pairs
        self._last_dataset: Optional[MWIDataset] = None
        self.dataset_buttons: list[QPushButton] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(8)
        root.addWidget(
            make_page_header(
                "Geometry & Imaging Grid",
                "Build 1D/2D/3D antenna arrays, configure domain bounds & phantom ROI mask, and check Nyquist spatial sampling (lambda_min / 2).",
            )
        )

        left_inner = QWidget()
        left_lay = QVBoxLayout(left_inner)
        left_lay.setContentsMargins(0, 0, 8, 0)
        left_lay.setSpacing(10)

        # Card 1: Array Builder
        c_arr, l_arr = make_card("Array Builder (1D / 2D / 3D)")
        f_arr = QFormLayout()
        f_arr.setSpacing(8)
        f_arr.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.cb_array_type = QComboBox()
        self.cb_array_type.addItems(["Circular 2D Ring", "Linear 1D", "Planar 2D Grid", "Cylindrical 3D"])
        constrain_input(self.cb_array_type)
        self.sp_arr_n = QSpinBox()
        self.sp_arr_n.setRange(2, 256)
        self.sp_arr_n.setValue(36)
        constrain_input(self.sp_arr_n)
        self.sp_arr_size = QDoubleSpinBox()
        self.sp_arr_size.setRange(0.01, 2.00)
        self.sp_arr_size.setDecimals(3)
        self.sp_arr_size.setSingleStep(0.01)
        self.sp_arr_size.setSuffix(" m")
        self.sp_arr_size.setValue(0.080)
        self.sp_arr_size.setToolTip("Radius (circular/cylindrical) or total length/width (linear/planar).")
        constrain_input(self.sp_arr_size)
        self.sp_arr_nz = QSpinBox()
        self.sp_arr_nz.setRange(1, 32)
        self.sp_arr_nz.setValue(4)
        self.sp_arr_nz.setToolTip("Ny (for Planar) or Nz rings (for Cylindrical).")
        constrain_input(self.sp_arr_nz)

        add_form_row(f_arr, "Array Type", self.cb_array_type)
        add_form_row(f_arr, "Elements / N", self.sp_arr_n)
        add_form_row(f_arr, "Radius / Span", self.sp_arr_size)
        add_form_row(f_arr, "Ny / Nz", self.sp_arr_nz)
        l_arr.addLayout(f_arr)
        self.btn_preview_arr = make_secondary_button("Preview Array", "Preview generated aperture coordinates.", self._preview_built_array)
        self.btn_apply_arr = make_secondary_button("Attach to Dataset", "Attach built antenna positions to active dataset.", self._commit_built_array)
        self.dataset_buttons.append(self.btn_apply_arr)
        l_arr.addLayout(right_aligned_row(self.btn_preview_arr, self.btn_apply_arr))
        left_lay.addWidget(c_arr)

        # Card 1b: Interactive Antenna Coordinates Editor (add/edit/remove + CSV import/export)
        self._syncing_coords = False
        c_coords, l_coords = make_card("Antenna Coordinates (X, Y, Z in m)")
        self.tbl_coords = QTableWidget(0, 3)
        self.tbl_coords.setHorizontalHeaderLabels(["X (m)", "Y (m)", "Z (m)"])
        self.tbl_coords.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_coords.setMinimumHeight(140)
        self.tbl_coords.setMaximumHeight(220)
        self.tbl_coords.setAlternatingRowColors(True)
        self.tbl_coords.itemChanged.connect(self._on_coord_cell_changed)
        l_coords.addWidget(self.tbl_coords)

        coord_row1 = QHBoxLayout()
        coord_row1.setSpacing(6)
        self.btn_add_coord = make_secondary_button("+ Add", "Add a new antenna coordinate row.", self._on_add_coord_row)
        self.btn_del_coord = make_secondary_button("- Remove", "Remove selected antenna coordinate row(s).", self._on_remove_coord_rows)
        self.btn_import_csv = make_secondary_button("Import CSV...", "Load antenna coordinates (x, y[, z]) from a CSV file.", self._on_import_coords_csv)
        self.btn_export_csv = make_secondary_button("Export CSV...", "Save antenna coordinates to a CSV file.", self._on_export_coords_csv)
        for _b in (self.btn_add_coord, self.btn_del_coord, self.btn_import_csv, self.btn_export_csv):
            coord_row1.addWidget(_b)
        l_coords.addLayout(coord_row1)

        self.btn_apply_coords = make_secondary_button(
            "Apply Coordinates to Dataset",
            "Attach the edited antenna coordinates to the active dataset (undoable via Ctrl+Z).",
            self._commit_table_coords,
        )
        self.dataset_buttons.append(self.btn_apply_coords)
        l_coords.addLayout(right_aligned_row(self.btn_apply_coords))
        left_lay.addWidget(c_coords)

        # Card 2: Imaging Domain Bounds
        c_dom, l_dom = make_card("Imaging Domain Bounds")
        f_dom = QFormLayout()
        f_dom.setSpacing(8)
        f_dom.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        def _make_coord(val: float, tip: str) -> QDoubleSpinBox:
            sp = QDoubleSpinBox()
            sp.setRange(-2.00, 2.00)
            sp.setDecimals(3)
            sp.setSingleStep(0.010)
            sp.setSuffix(" m")
            sp.setValue(val)
            sp.setToolTip(tip)
            constrain_input(sp)
            sp.valueChanged.connect(lambda *_: self._replot_overlays())
            return sp

        self.sp_xmin = _make_coord(-0.060, "Minimum X boundary of reconstructed grid (meters).")
        self.sp_xmax = _make_coord(0.060, "Maximum X boundary of reconstructed grid (meters).")
        self.sp_ymin = _make_coord(-0.060, "Minimum Y boundary of reconstructed grid (meters).")
        self.sp_ymax = _make_coord(0.060, "Maximum Y boundary of reconstructed grid (meters).")
        self.sp_prad = QDoubleSpinBox()
        self.sp_prad.setRange(0.005, 1.000)
        self.sp_prad.setDecimals(3)
        self.sp_prad.setSingleStep(0.005)
        self.sp_prad.setSuffix(" m")
        self.sp_prad.setValue(0.055)
        self.sp_prad.setToolTip("Circular phantom mask radius used for prior-masked metrics and ROI isolation.")
        constrain_input(self.sp_prad)
        self.sp_prad.valueChanged.connect(lambda *_: self._replot_overlays())

        add_form_row(f_dom, "X Min", self.sp_xmin)
        add_form_row(f_dom, "X Max", self.sp_xmax)
        add_form_row(f_dom, "Y Min", self.sp_ymin)
        self.sp_zmin = _make_coord(-0.040, "Minimum Z boundary for 3D volume imaging (meters).")
        self.sp_zmax = _make_coord(0.040, "Maximum Z boundary for 3D volume imaging (meters).")
        add_form_row(f_dom, "Y Max", self.sp_ymax)
        add_form_row(f_dom, "Z Min", self.sp_zmin)
        add_form_row(f_dom, "Z Max", self.sp_zmax)
        add_form_row(f_dom, "Phantom Radius", self.sp_prad)
        l_dom.addLayout(f_dom)
        left_lay.addWidget(c_dom)

        # Card 3: Grid Sampling
        c_grid, l_grid = make_card("Grid Sampling")
        f_grid = QFormLayout()
        f_grid.setSpacing(8)
        f_grid.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.sp_nx = QSpinBox()
        self.sp_nx.setRange(9, 401)
        self.sp_nx.setSingleStep(4)
        self.sp_nx.setSuffix(" px")
        self.sp_nx.setValue(65)
        self.sp_nx.setToolTip("Number of grid pixels along X.")
        constrain_input(self.sp_nx)

        self.sp_ny = QSpinBox()
        self.sp_ny.setRange(9, 401)
        self.sp_ny.setSingleStep(4)
        self.sp_ny.setSuffix(" px")
        self.sp_ny.setValue(65)
        self.sp_ny.setToolTip("Number of grid pixels along Y.")
        constrain_input(self.sp_ny)

        self.sp_nz = QSpinBox()
        self.sp_nz.setRange(1, 129)
        self.sp_nz.setSingleStep(2)
        self.sp_nz.setSuffix(" px")
        self.sp_nz.setValue(1)
        self.sp_nz.setToolTip("Number of slices along Z (1 = 2D plane; >1 = 3D volume for X/Y/Z slicing & 3D Plotly view).")
        constrain_input(self.sp_nz)
        add_form_row(f_grid, "Grid Nx", self.sp_nx)
        add_form_row(f_grid, "Grid Ny", self.sp_ny)
        add_form_row(f_grid, "Grid Nz (3D)", self.sp_nz)
        l_grid.addLayout(f_grid)
        left_lay.addWidget(c_grid)

        # Card 4: Aperture & Sampling Checks
        c_chk, l_chk = make_card("Aperture & Sampling Checks")
        self.lbl_sampling_warn = QLabel("Load a dataset or preview an array.")
        self.lbl_sampling_warn.setProperty("role", "status_pill")
        self.lbl_sampling_warn.setWordWrap(True)
        l_chk.addWidget(self.lbl_sampling_warn)

        self.txt_geom_checks = QPlainTextEdit()
        self.txt_geom_checks.setReadOnly(True)
        self.txt_geom_checks.setMinimumHeight(90)
        l_chk.addWidget(self.txt_geom_checks)

        card_plot, l_plot = make_card("Antenna Aperture & Imaging Domain View")
        self.plot_geom = pg.PlotWidget(title="Antenna Positions & Domain (m)")
        self.plot_geom.setAspectLocked(True)
        self.plot_geom.showGrid(x=True, y=True, alpha=0.25)
        self.plot_geom.setLabel("bottom", "X", units="m")
        self.plot_geom.setLabel("left", "Y", units="m")
        self.plot_geom.addLegend()
        make_plot_detachable(self.plot_geom, "Antenna Aperture & Imaging Domain")
        l_plot.addWidget(self.plot_geom)

        # Array/domain/grid fields live in the properties dock; the centre is plot-first.
        left_lay.addStretch(1)
        self._props = make_scroll_column(left_inner, 320)
        # Bottom tabbed workspace: Active Antennas (Illumination), File <-> Tx/Rx Mapping (.sXp), Aperture Checks
        self.geom_tabs = QTabWidget()

        # Tab 1: Active Antennas & Illumination Subset
        tab_ant = QWidget()
        ant_lay = QVBoxLayout(tab_ant)
        ant_lay.setContentsMargins(6, 6, 6, 6)
        ant_lay.setSpacing(6)
        ant_top = QHBoxLayout()
        self.lbl_ant_subset = QLabel("Select which antennas illuminate the image (e.g. 1, 3, 5, 7):")
        self.lbl_ant_subset.setProperty("role", "muted")
        btn_all = make_secondary_button("All", "Select all antennas.", lambda: self._select_antenna_pattern("all"))
        btn_odd = make_secondary_button("Odd (1,3,5…)", "Select odd-numbered antennas.", lambda: self._select_antenna_pattern("odd"))
        btn_even = make_secondary_button("Even (2,4,6…)", "Select even-numbered antennas.", lambda: self._select_antenna_pattern("even"))
        self.btn_apply_subset = make_primary_button(
            "Apply Active Antennas",
            "Filter the dataset S-matrix, time traces, and coordinates to only the checked antennas (Ctrl+Z to undo).",
            self._on_commit_antenna_subset,
        )
        ant_top.addWidget(self.lbl_ant_subset, 1)
        for _b in (btn_all, btn_odd, btn_even, self.btn_apply_subset):
            ant_top.addWidget(_b)
        ant_lay.addLayout(ant_top)

        self.tbl_active_ant = QTableWidget(0, 5)
        self.tbl_active_ant.setHorizontalHeaderLabels(["Use", "Antenna", "X (m)", "Y (m)", "Z (m)"])
        self.tbl_active_ant.verticalHeader().setVisible(False)
        self.tbl_active_ant.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_active_ant.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        for _c in (2, 3, 4):
            self.tbl_active_ant.horizontalHeader().setSectionResizeMode(_c, QHeaderView.ResizeMode.Stretch)
        self.tbl_active_ant.setAlternatingRowColors(True)
        self.tbl_active_ant.itemChanged.connect(self._on_active_ant_toggled)
        ant_lay.addWidget(self.tbl_active_ant, 1)
        self._syncing_active_ant = False

        # Tab 2: File <-> Tx/Rx Pair Mapping (.sXp)
        tab_files = QWidget()
        files_lay = QVBoxLayout(tab_files)
        files_lay.setContentsMargins(6, 6, 6, 6)
        files_lay.setSpacing(6)
        f_top = QHBoxLayout()
        self.lbl_file_map = QLabel("Loaded .sXp files and their Transmitter (Tx) / Receiver (Rx) antenna mapping (1-based):")
        self.lbl_file_map.setProperty("role", "muted")
        self.btn_apply_remap = make_primary_button(
            "Apply Tx/Rx Mapping",
            "Re-orient the S-matrix using the edited Tx/Rx antenna numbers below (Ctrl+Z to undo).",
            self._on_commit_file_remap,
        )
        self.btn_save_setup = make_secondary_button(
            "Save Setup JSON...",
            "Save antenna coordinates, active antennas, and Tx/Rx file mapping to a reusable JSON preset.",
            self._on_save_setup_json,
        )
        self.btn_load_setup = make_secondary_button(
            "Load Setup JSON...",
            "Load a saved antenna coordinates + active subset + Tx/Rx mapping JSON preset.",
            self._on_load_setup_json,
        )
        f_top.addWidget(self.lbl_file_map, 1)
        f_top.addWidget(self.btn_save_setup)
        f_top.addWidget(self.btn_load_setup)
        f_top.addWidget(self.btn_apply_remap)
        files_lay.addLayout(f_top)

        self.tbl_file_map = QTableWidget(0, 6)
        self.tbl_file_map.setHorizontalHeaderLabels(["File (.sXp)", "Tx #", "Rx #", "Reflection", "Transmission", "Cable Check"])
        self.tbl_file_map.verticalHeader().setVisible(False)
        self.tbl_file_map.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for _c in (1, 2, 3, 4, 5):
            self.tbl_file_map.horizontalHeader().setSectionResizeMode(_c, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_file_map.setAlternatingRowColors(True)
        files_lay.addWidget(self.tbl_file_map, 1)

        self.geom_tabs.addTab(tab_ant, "Active Antennas (Illumination)")
        self.geom_tabs.addTab(tab_files, "File ↔ Tx/Rx Mapping (.sXp)")
        self.geom_tabs.addTab(c_chk, "Aperture & Sampling Checks")

        central = QSplitter(Qt.Orientation.Vertical)
        central.addWidget(card_plot)
        central.addWidget(self.geom_tabs)
        self.plot_geom.setMinimumHeight(240)
        central.setSizes([380, 260])
        root.addWidget(central, 1)

    def properties_widget(self) -> QWidget | None:
        """Array builder, domain bounds and grid fields for the properties dock."""
        return self._props

    def _build_array_from_controls(self) -> np.ndarray:
        kind = self.cb_array_type.currentText()
        n = self.sp_arr_n.value()
        size = self.sp_arr_size.value()
        nz = self.sp_arr_nz.value()
        if kind == "Circular 2D Ring":
            return make_circular_array(n, size)
        if kind == "Linear 1D":
            return make_linear_array(n, size)
        if kind == "Planar 2D Grid":
            nx = max(2, int(round(np.sqrt(n))))
            return make_planar_array(nx, max(2, nz), size, size)
        return make_cylindrical_array(n, max(2, nz), size, size)

    def _preview_built_array(self) -> None:
        pos = self._build_array_from_controls()
        self.set_coordinates_table(pos)
        freqs = self._last_dataset.frequencies if self._last_dataset is not None else None
        vel = self._last_dataset.propagation_velocity if self._last_dataset is not None else 299_792_458.0
        self._render_geometry(pos, freqs, vel, ground_truth=self._last_dataset.ground_truth if self._last_dataset else None)

    def set_coordinates_table(self, pos: np.ndarray) -> None:
        """Populate the editable (X, Y, Z) table from an [N, 2..3] numpy array."""
        self._syncing_coords = True
        try:
            arr = np.asarray(pos, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 3) if arr.size % 3 == 0 else arr.reshape(-1, 2)
            self.tbl_coords.setRowCount(arr.shape[0])
            for r in range(arr.shape[0]):
                x = float(arr[r, 0]) if arr.shape[1] >= 1 else 0.0
                y = float(arr[r, 1]) if arr.shape[1] >= 2 else 0.0
                z = float(arr[r, 2]) if arr.shape[1] >= 3 else 0.0
                for c, val in enumerate((x, y, z)):
                    self.tbl_coords.setItem(r, c, QTableWidgetItem(f"{val:.5f}"))
        finally:
            self._syncing_coords = False

    def coordinates_from_table(self) -> np.ndarray:
        """Read all valid rows from the editable (X, Y, Z) table as float64 [N, 3]."""
        rows: list[list[float]] = []
        for r in range(self.tbl_coords.rowCount()):
            vals: list[float] = []
            for c in range(3):
                it = self.tbl_coords.item(r, c)
                try:
                    vals.append(float(it.text().strip()) if it is not None and it.text().strip() else 0.0)
                except ValueError:
                    vals.append(0.0)
            rows.append(vals)
        return np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, 3), dtype=np.float64)

    def _preview_table_coords(self) -> None:
        pos = self.coordinates_from_table()
        if pos.shape[0] == 0:
            return
        freqs = self._last_dataset.frequencies if self._last_dataset is not None else None
        vel = self._last_dataset.propagation_velocity if self._last_dataset is not None else 299_792_458.0
        self._render_geometry(pos, freqs, vel, ground_truth=self._last_dataset.ground_truth if self._last_dataset else None)

    def _on_coord_cell_changed(self, _item: QTableWidgetItem) -> None:
        if not self._syncing_coords:
            self._preview_table_coords()

    def _on_add_coord_row(self) -> None:
        self._syncing_coords = True
        try:
            r = self.tbl_coords.rowCount()
            self.tbl_coords.insertRow(r)
            for c in range(3):
                self.tbl_coords.setItem(r, c, QTableWidgetItem("0.00000"))
        finally:
            self._syncing_coords = False
        self._preview_table_coords()

    def _on_remove_coord_rows(self) -> None:
        rows = sorted({idx.row() for idx in self.tbl_coords.selectedIndexes()}, reverse=True)
        if not rows and self.tbl_coords.rowCount() > 0:
            rows = [self.tbl_coords.rowCount() - 1]
        self._syncing_coords = True
        try:
            for r in rows:
                self.tbl_coords.removeRow(r)
        finally:
            self._syncing_coords = False
        self._preview_table_coords()

    def _on_import_coords_csv(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import Antenna Coordinates CSV", "", "CSV Files (*.csv);;All Files (*)")
        if not path:
            return
        pts: list[list[float]] = []
        try:
            with open(path, "r", encoding="utf-8", newline="") as fh:
                for row in csv.reader(fh):
                    nums: list[float] = []
                    for cell in row:
                        try:
                            nums.append(float(cell.strip()))
                        except ValueError:
                            pass
                    if len(nums) >= 2:
                        pts.append([nums[0], nums[1], nums[2] if len(nums) >= 3 else 0.0])
        except Exception as exc:
            QMessageBox.warning(self, "CSV Import Error", str(exc))
            return
        if not pts:
            QMessageBox.warning(self, "CSV Import", "No numeric (x, y[, z]) coordinate rows found in the CSV file.")
            return
        self.set_coordinates_table(np.asarray(pts, dtype=np.float64))
        self._preview_table_coords()

    def _on_export_coords_csv(self) -> None:
        pos = self.coordinates_from_table()
        if pos.shape[0] == 0:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Antenna Coordinates CSV", "antenna_coordinates.csv", "CSV Files (*.csv)")
        if not path:
            return
        with open(path, "w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["x_m", "y_m", "z_m"])
            for r in pos:
                writer.writerow([f"{r[0]:.6f}", f"{r[1]:.6f}", f"{r[2]:.6f}"])

    def _commit_table_coords(self) -> None:
        pos = self.coordinates_from_table()
        if pos.shape[0] == 0:
            return
        if self._on_apply_array is not None:
            self._on_apply_array(pos)

    def _commit_built_array(self) -> None:
        if self._on_apply_array is not None:
            pos = self._build_array_from_controls()
            self._on_apply_array(pos)

    def current_domain(self) -> ImagingDomain:
        x0, x1 = sorted((self.sp_xmin.value(), self.sp_xmax.value()))
        y0, y1 = sorted((self.sp_ymin.value(), self.sp_ymax.value()))
        if x1 - x0 < 1e-4:
            x1 = x0 + 0.01
        if y1 - y0 < 1e-4:
            y1 = y0 + 0.01
        nz = self.sp_nz.value()
        z_range = None
        if nz > 1:
            z0, z1 = sorted((self.sp_zmin.value(), self.sp_zmax.value()))
            if z1 - z0 < 1e-4:
                z1 = z0 + 0.01
            z_range = (z0, z1)
        return ImagingDomain(
            x_range=(x0, x1),
            y_range=(y0, y1),
            z_range=z_range,
            nx=self.sp_nx.value(),
            ny=self.sp_ny.value(),
            nz=nz,
            phantom_radius_m=self.sp_prad.value(),
        )

    def _replot_overlays(self) -> None:
        if self._last_dataset is not None and self._last_dataset.antenna_positions is not None:
            self._render_geometry(
                self._last_dataset.antenna_positions,
                self._last_dataset.frequencies,
                self._last_dataset.propagation_velocity,
                ground_truth=self._last_dataset.ground_truth,
            )

    def _render_geometry(
        self,
        pos: np.ndarray,
        frequencies: Optional[np.ndarray],
        velocity: float,
        ground_truth: Optional[dict] = None,
    ) -> None:
        self.plot_geom.clear()
        finite = np.all(np.isfinite(pos), axis=1)
        pos_ok = pos[finite]
        if pos_ok.size > 0:
            self.plot_geom.plot(
                pos_ok[:, 0], pos_ok[:, 1], pen=None, symbol="o", symbolBrush="#14B8A6", symbolPen="#FFFFFF", symbolSize=9, name="Antennas"
            )
            # Numbered antenna labels (1..N)
            n_pos = pos_ok.shape[0]
            label_step = 1 if n_pos <= 24 else max(1, n_pos // 16)
            for idx_a in range(0, n_pos, label_step):
                txt = pg.TextItem(f"{idx_a + 1}", color="#E2E8F0", anchor=(0.5, 1.25))
                self.plot_geom.addItem(txt)
                txt.setPos(float(pos_ok[idx_a, 0]), float(pos_ok[idx_a, 1]))
            # Directional Tx -> Rx link arrows
            ds_cur = self._last_dataset
            if ds_cur is not None and ds_cur.tx_rx_pairs is not None and len(ds_cur.tx_rx_pairs) > 0:
                pairs_draw = [(int(tx), int(rx)) for tx, rx in ds_cur.tx_rx_pairs if int(tx) != int(rx) and int(tx) < n_pos and int(rx) < n_pos]
                if 0 < len(pairs_draw) <= 64:
                    xs_l, ys_l = [], []
                    for tx, rx in pairs_draw:
                        x0, y0 = float(pos_ok[tx, 0]), float(pos_ok[tx, 1])
                        x1, y1 = float(pos_ok[rx, 0]), float(pos_ok[rx, 1])
                        xs_l.extend([x0, x1, np.nan])
                        ys_l.extend([y0, y1, np.nan])
                        ang_deg = float(np.degrees(np.arctan2(y1 - y0, x1 - x0)))
                        mx, my = x0 + 0.65 * (x1 - x0), y0 + 0.65 * (y1 - y0)
                        arr_it = pg.ArrowItem(angle=180.0 - ang_deg, tipAngle=30, headLen=9, brush="#F59E0B", pen=None)
                        arr_it.setPos(mx, my)
                        self.plot_geom.addItem(arr_it)
                    self.plot_geom.plot(
                        np.asarray(xs_l, dtype=np.float64),
                        np.asarray(ys_l, dtype=np.float64),
                        pen=pg.mkPen("#F59E0B", width=1.1, style=Qt.PenStyle.DashLine),
                        connect="finite",
                        name="Tx → Rx Links",
                    )

        # Imaging domain box & phantom circle
        x0, x1 = sorted((self.sp_xmin.value(), self.sp_xmax.value()))
        y0, y1 = sorted((self.sp_ymin.value(), self.sp_ymax.value()))
        self.plot_geom.plot(
            [x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0],
            pen=pg.mkPen("#38BDF8", width=1.4, style=Qt.PenStyle.DashLine),
            name="Imaging Domain",
        )
        th = np.linspace(0.0, 2.0 * np.pi, 121)
        r = self.sp_prad.value()
        self.plot_geom.plot(r * np.cos(th), r * np.sin(th), pen=pg.mkPen("#F59E0B", width=1.2, style=Qt.PenStyle.DotLine), name="Phantom ROI")

        if ground_truth and isinstance(ground_truth.get("targets"), list):
            txs = [t["x"] for t in ground_truth["targets"] if "x" in t and "y" in t]
            tys = [t["y"] for t in ground_truth["targets"] if "x" in t and "y" in t]
            if txs:
                self.plot_geom.plot(txs, tys, pen=None, symbol="+", symbolBrush="#22C55E", symbolPen="#22C55E", symbolSize=13, name="Ground Truth")

        info = check_aperture_and_sampling(pos_ok if pos_ok.size else pos, frequencies, velocity)
        warns = info.get("warnings", [])
        dr = info.get("physical_range_resolution_m")
        nyq = info.get("nyquist_spatial_step_m")
        if warns:
            self.lbl_sampling_warn.setText("WARNING: " + "; ".join(warns))
            self.lbl_sampling_warn.setProperty("severity", "Warning")
        elif dr is not None and nyq is not None and np.isfinite(dr):
            self.lbl_sampling_warn.setText(
                f"Sampling OK | lambda_min/2={nyq*1e3:.2f} mm | Range Res={dr*1e3:.2f} mm"
            )
            self.lbl_sampling_warn.setProperty("severity", "Valid")
        else:
            self.lbl_sampling_warn.setText("Aperture geometry valid (load wideband frequencies for lambda_min/2 check).")
            self.lbl_sampling_warn.setProperty("severity", "Valid")
        self.lbl_sampling_warn.style().unpolish(self.lbl_sampling_warn)
        self.lbl_sampling_warn.style().polish(self.lbl_sampling_warn)

        self.txt_geom_checks.setPlainText(json.dumps(_sanitize_json(info), indent=2))

    def refresh(self, ds: MWIDataset | None) -> None:
        self._last_dataset = ds
        if ds is not None:
            self._populate_file_mapping_table(ds)
        if ds is None or ds.antenna_positions is None:
            self.plot_geom.clear()
            self.lbl_sampling_warn.setText("No antenna_positions loaded (use Array Builder above or load geometry).")
            self.lbl_sampling_warn.setProperty("severity", "Warning")
            self.lbl_sampling_warn.style().unpolish(self.lbl_sampling_warn)
            self.lbl_sampling_warn.style().polish(self.lbl_sampling_warn)
            self.txt_geom_checks.setPlainText("No antenna_positions loaded.")
            return
        self.set_coordinates_table(ds.antenna_positions)
        self._populate_active_antennas_table(ds.antenna_positions)
        self._populate_file_mapping_table(ds)
        self._render_geometry(ds.antenna_positions, ds.frequencies, ds.propagation_velocity, ground_truth=ds.ground_truth)

    def _populate_active_antennas_table(self, pos: np.ndarray) -> None:
        self._syncing_active_ant = True
        try:
            arr = np.asarray(pos, dtype=np.float64)
            n = arr.shape[0]
            self.tbl_active_ant.setRowCount(n)
            for i in range(n):
                chk = QTableWidgetItem("")
                chk.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                chk.setCheckState(Qt.CheckState.Checked)
                self.tbl_active_ant.setItem(i, 0, chk)
                lbl = QTableWidgetItem(f"Ant {i + 1} (T{i + 1}/R{i + 1})")
                lbl.setFlags(lbl.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.tbl_active_ant.setItem(i, 1, lbl)
                for j in range(3):
                    val = float(arr[i, j]) if j < arr.shape[1] else 0.0
                    it = QTableWidgetItem(f"{val:.5f}")
                    it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    self.tbl_active_ant.setItem(i, j + 2, it)
            self.lbl_ant_subset.setText(f"Active antennas: {n} / {n} selected (check/uncheck to choose illumination subset)")
        finally:
            self._syncing_active_ant = False

    def selected_antenna_indices(self) -> list[int]:
        indices: list[int] = []
        for i in range(self.tbl_active_ant.rowCount()):
            it = self.tbl_active_ant.item(i, 0)
            if it is not None and it.checkState() == Qt.CheckState.Checked:
                indices.append(i)
        return indices

    def _select_antenna_pattern(self, mode: str) -> None:
        self._syncing_active_ant = True
        try:
            for i in range(self.tbl_active_ant.rowCount()):
                it = self.tbl_active_ant.item(i, 0)
                if it is None:
                    continue
                if mode == "all":
                    on = True
                elif mode == "odd":
                    on = (i % 2 == 0)  # 1-based odd: Ant 1, 3, 5...
                else:
                    on = (i % 2 == 1)  # 1-based even: Ant 2, 4, 6...
                it.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
        finally:
            self._syncing_active_ant = False
        self._on_active_ant_toggled()

    def _on_active_ant_toggled(self, *_args: Any) -> None:
        if self._syncing_active_ant:
            return
        sel = self.selected_antenna_indices()
        total = self.tbl_active_ant.rowCount()
        shown = ", ".join(str(i + 1) for i in sel[:12]) + ("…" if len(sel) > 12 else "")
        self.lbl_ant_subset.setText(f"Active antennas: {len(sel)} / {total} ({shown or 'none'})")
        if self._last_dataset is not None and self._last_dataset.antenna_positions is not None:
            pos = np.asarray(self._last_dataset.antenna_positions, dtype=np.float64)
            self._render_geometry(pos, self._last_dataset.frequencies, self._last_dataset.propagation_velocity, ground_truth=self._last_dataset.ground_truth)
            excluded = [i for i in range(pos.shape[0]) if i not in sel]
            if excluded:
                self.plot_geom.plot(
                    pos[excluded, 0],
                    pos[excluded, 1],
                    pen=None,
                    symbol="x",
                    symbolSize=10,
                    symbolBrush="#64748B",
                    symbolPen=pg.mkPen("#94A3B8", width=1.5),
                    name="Excluded Antennas",
                )

    def _on_commit_antenna_subset(self) -> None:
        sel = self.selected_antenna_indices()
        if not sel:
            QMessageBox.warning(self, "No Antennas Selected", "Check at least 1 antenna to keep.")
            return
        if self._on_apply_antenna_subset is not None:
            self._on_apply_antenna_subset(sel)

    def _populate_file_mapping_table(self, ds: MWIDataset) -> None:
        recs = (ds.metadata or {}).get("file_records") or []
        if not recs and ds.tx_rx_pairs is not None:
            f0 = float(ds.frequencies[0]) / 1e9 if ds.frequencies is not None and ds.frequencies.size else 0.0
            f1 = float(ds.frequencies[-1]) / 1e9 if ds.frequencies is not None and ds.frequencies.size else 0.0
            nf = int(ds.frequencies.size) if ds.frequencies is not None else 0
            recs = [
                {"filename": f"{ds.name} [pair {k+1}]", "tx_idx": int(tx), "rx_idx": int(rx), "f_min_hz": f0 * 1e9, "f_max_hz": f1 * 1e9, "n_freq": nf}
                for k, (tx, rx) in enumerate(ds.tx_rx_pairs[:256])
            ]
        self.tbl_file_map.setRowCount(len(recs))
        for i, rec in enumerate(recs):
            tx_i = int(rec.get("tx_idx", 0))
            rx_i = int(rec.get("rx_idx", 0))
            fn = QTableWidgetItem(str(rec.get("filename", "")))
            fn.setFlags(fn.flags() & ~Qt.ItemFlag.ItemIsEditable)
            tx_it = QTableWidgetItem(str(tx_i + 1))
            rx_it = QTableWidgetItem(str(rx_i + 1))
            refl_s = str(rec.get("reflection_channels") or f"S11 (Ant {tx_i + 1})")
            trans_s = str(rec.get("transmission_channels") or (f"S21 (Ant {tx_i + 1}→{rx_i + 1})" if tx_i != rx_i else "Monostatic"))
            cable_s = str(rec.get("cable_status") or "OK")
            it_refl = QTableWidgetItem(refl_s)
            it_refl.setFlags(it_refl.flags() & ~Qt.ItemFlag.ItemIsEditable)
            it_trans = QTableWidgetItem(trans_s)
            it_trans.setFlags(it_trans.flags() & ~Qt.ItemFlag.ItemIsEditable)
            it_cab = QTableWidgetItem(cable_s)
            it_cab.setFlags(it_cab.flags() & ~Qt.ItemFlag.ItemIsEditable)
            if cable_s.startswith("WARN"):
                it_cab.setForeground(pg.mkColor("#F59E0B"))
            else:
                it_cab.setForeground(pg.mkColor("#22C55E"))
            self.tbl_file_map.setItem(i, 0, fn)
            self.tbl_file_map.setItem(i, 1, tx_it)
            self.tbl_file_map.setItem(i, 2, rx_it)
            self.tbl_file_map.setItem(i, 3, it_refl)
            self.tbl_file_map.setItem(i, 4, it_trans)
            self.tbl_file_map.setItem(i, 5, it_cab)
        self.btn_apply_remap.setEnabled(bool((ds.metadata or {}).get("file_records")))

    def _on_commit_file_remap(self) -> None:
        if self._last_dataset is None:
            return
        orig_recs = (self._last_dataset.metadata or {}).get("file_records") or []
        if not orig_recs:
            return
        updated: list[dict[str, Any]] = []
        for i, orig in enumerate(orig_recs):
            try:
                tx1 = int(self.tbl_file_map.item(i, 1).text().strip())
                rx1 = int(self.tbl_file_map.item(i, 2).text().strip())
                if tx1 < 1 or rx1 < 1:
                    raise ValueError("Indices must be >= 1")
            except Exception as exc:  # noqa: BLE001
                QMessageBox.warning(self, "Invalid Tx/Rx Index", f"Row {i+1}: {exc}")
                return
            rec_new = dict(orig)
            rec_new["old_tx_idx"] = int(orig["tx_idx"])
            rec_new["old_rx_idx"] = int(orig["rx_idx"])
            rec_new["tx_idx"] = tx1 - 1
            rec_new["rx_idx"] = rx1 - 1
            updated.append(rec_new)
        if self._on_remap_file_pairs is not None:
            self._on_remap_file_pairs(updated)

    def _on_save_setup_json(self, path: str | None = None) -> str | None:
        if path is None:
            path, _ = QFileDialog.getSaveFileName(self, "Save .sXp Setup Preset", "mwi_setup_preset.json", "JSON (*.json)")
        if not path:
            return None
        pos = self.coordinates_from_table()
        recs = []
        for i in range(self.tbl_file_map.rowCount()):
            recs.append({
                "filename": self.tbl_file_map.item(i, 0).text() if self.tbl_file_map.item(i, 0) else "",
                "tx_idx": int(self.tbl_file_map.item(i, 1).text()) - 1 if self.tbl_file_map.item(i, 1) else 0,
                "rx_idx": int(self.tbl_file_map.item(i, 2).text()) - 1 if self.tbl_file_map.item(i, 2) else 0,
            })
        payload = {
            "antenna_positions": pos.tolist(),
            "active_antennas": self.selected_antenna_indices(),
            "file_records": recs,
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def _on_load_setup_json(self, path: str | None = None) -> bool:
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, "Load .sXp Setup Preset", "", "JSON (*.json)")
        if not path:
            return False
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if "antenna_positions" in data and data["antenna_positions"]:
            pos = np.asarray(data["antenna_positions"], dtype=np.float64)
            self.set_coordinates_table(pos)
            if self._on_apply_array is not None:
                self._on_apply_array(pos)
        if "active_antennas" in data:
            active_set = set(int(i) for i in data["active_antennas"])
            self._syncing_active_ant = True
            try:
                for i in range(self.tbl_active_ant.rowCount()):
                    it = self.tbl_active_ant.item(i, 0)
                    if it is not None:
                        it.setCheckState(Qt.CheckState.Checked if i in active_set else Qt.CheckState.Unchecked)
            finally:
                self._syncing_active_ant = False
            self._on_active_ant_toggled()
        return True
