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
    QCheckBox,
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
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.gui.error_box import show_problem
from mwi_lab.gui.theme import color as theme_color, readable
from mwi_lab.gui.paths import remember_dir, start_dir, start_path
from mwi_lab.core.setup_ops import antenna_labels
from mwi_lab.gui.controllers._common import os_headless
from mwi_lab.io.setup_preset import apply_preset, load_preset, save_preset
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.geometry.arrays import (
    make_circular_array,
    make_cylindrical_array,
    make_linear_array,
    make_planar_array,
)
from mwi_lab.geometry.grid import ImagingDomain, check_aperture_and_sampling, suggest_domain
from mwi_lab.gui.plotting import make_plot_detachable
from mwi_lab.gui.widgets import (
    PageTabs,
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
        on_expand_channels: Optional[Callable[[], None]] = None,
        on_apply_preset: Optional[Callable[[MWIDataset, list[str]], None]] = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._on_apply_array = on_apply_array
        self._on_apply_antenna_subset = on_apply_antenna_subset
        self._on_remap_file_pairs = on_remap_file_pairs
        self._on_expand_channels = on_expand_channels
        self._on_apply_preset = on_apply_preset
        self._last_dataset: Optional[MWIDataset] = None
        self.dataset_buttons: list[QPushButton] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(8)
        root.addWidget(
            make_page_header(
                "Geometry & Imaging Grid",
                "Where the antennas are, and which area is imaged.",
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
        lbl_arr_mm = QLabel(f"Radius / span = {round(self.sp_arr_size.value() * 1000)} mm")
        lbl_arr_mm.setProperty("role", "muted")
        self.sp_arr_size.valueChanged.connect(lambda v: lbl_arr_mm.setText(f"Radius / span = {round(v * 1000)} mm"))
        l_arr.addWidget(lbl_arr_mm)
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
        self.tbl_coords.setMinimumHeight(280)  # eight antennas in view
        self.tbl_coords.setMaximumHeight(420)
        self.tbl_coords.setAlternatingRowColors(True)
        self.tbl_coords.itemChanged.connect(self._on_coord_cell_changed)
        l_coords.addWidget(self.tbl_coords)

        self.btn_add_coord = make_secondary_button("+ Add", "Add a new antenna coordinate row.", self._on_add_coord_row)
        self.btn_del_coord = make_secondary_button("- Remove", "Remove selected antenna coordinate row(s).", self._on_remove_coord_rows)
        self.btn_import_csv = make_secondary_button("Import CSV...", "Load antenna coordinates (x, y[, z]) from a CSV file.", self._on_import_coords_csv)
        self.btn_export_csv = make_secondary_button("Export CSV...", "Save antenna coordinates to a CSV file.", self._on_export_coords_csv)
        l_coords.addLayout(right_aligned_row(self.btn_add_coord, self.btn_del_coord, self.btn_import_csv, self.btn_export_csv))

        self.btn_apply_coords = make_secondary_button(
            "Apply Coordinates to Dataset",
            "Attach the edited antenna coordinates to the active dataset (undoable via Ctrl+Z).",
            self._commit_table_coords,
        )
        self.dataset_buttons.append(self.btn_apply_coords)
        l_coords.addLayout(right_aligned_row(self.btn_apply_coords))
        left_lay.insertWidget(0, c_coords)  # the loaded antennas first, the builder under them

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
        self.lbl_domain_mm = QLabel("")
        self.lbl_domain_mm.setProperty("role", "muted")
        self.lbl_domain_mm.setWordWrap(True)
        l_dom.addWidget(self.lbl_domain_mm)
        self.btn_fit_array = make_secondary_button(
            "Fit to array", "Set the grid and phantom radius from the antenna positions.", self.fit_to_array
        )
        self.dataset_buttons.append(self.btn_fit_array)
        l_dom.addLayout(right_aligned_row(self.btn_fit_array))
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

        self.domain_user_edited = False
        self._applying_domain = False
        self._phantom_center = (0.0, 0.0)
        for box in (self.sp_xmin, self.sp_xmax, self.sp_ymin, self.sp_ymax, self.sp_prad, self.sp_nx, self.sp_ny):
            box.valueChanged.connect(self._on_domain_edited)
        for box in (self.sp_zmin, self.sp_zmax):
            box.valueChanged.connect(lambda *_: self._update_domain_label())
        self._update_domain_label()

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
        self.plot_geom = pg.PlotWidget()
        self.plot_geom.setAspectLocked(True)
        self.plot_geom.getViewBox().setDefaultPadding(0.12)  # room for the numbers above the antennas
        self.plot_geom.showGrid(x=True, y=True, alpha=0.25)
        self.plot_geom.setLabel("bottom", "X", units="m")
        self.plot_geom.setLabel("left", "Y", units="m")
        self.plot_geom.addLegend()
        make_plot_detachable(self.plot_geom, "Antenna Aperture & Imaging Domain")
        opts = QHBoxLayout()
        self.chk_numbers = QCheckBox("Numbers")
        self.chk_links = QCheckBox("Links")
        for _chk in (self.chk_numbers, self.chk_links):
            _chk.setChecked(True)
            _chk.toggled.connect(lambda *_: self._replot_overlays())
            opts.addWidget(_chk)
        self.cb_link_tx = QComboBox()
        self.cb_link_tx.addItem("Tx: All", None)
        self.cb_link_tx.setToolTip("Show the links of one transmitter only.")
        self.cb_link_tx.currentIndexChanged.connect(lambda *_: self._replot_overlays())
        opts.addWidget(self.cb_link_tx)
        opts.addStretch(1)
        l_plot.addLayout(opts)
        l_plot.addWidget(self.plot_geom)

        # Array/domain/grid fields live in the properties dock; the centre is plot-first.
        left_lay.addStretch(1)
        self._props = make_scroll_column(left_inner, 320)
        # Bottom tabbed workspace: Active Antennas (Illumination), File <-> Tx/Rx Mapping (.sXp), Aperture Checks
        self.geom_tabs = PageTabs()

        # Tab 1: Active Antennas & Illumination Subset
        tab_ant = QWidget()
        ant_lay = QVBoxLayout(tab_ant)
        ant_lay.setContentsMargins(6, 6, 6, 6)
        ant_lay.setSpacing(6)
        ant_top = QHBoxLayout()
        self.lbl_ant_subset = QLabel("Load a dataset to choose its antennas.")
        self.lbl_ant_subset.setProperty("role", "muted")
        self.lbl_ant_subset.setWordWrap(True)
        self.lbl_ant_subset.setMinimumWidth(120)
        btn_all = make_secondary_button("All", "Select all antennas.", lambda: self._select_antenna_pattern("all"))
        btn_odd = make_secondary_button("Odd (1,3,5…)", "Select odd-numbered antennas.", lambda: self._select_antenna_pattern("odd"))
        btn_even = make_secondary_button("Even (2,4,6…)", "Select even-numbered antennas.", lambda: self._select_antenna_pattern("even"))
        self.btn_apply_subset = make_primary_button(
            "Apply Active Antennas",
            "Filter the dataset S-matrix, time traces, and coordinates to only the checked antennas (Ctrl+Z to undo).",
            self._on_commit_antenna_subset,
        )
        ant_top.addWidget(self.lbl_ant_subset, 1)
        ant_top.addLayout(right_aligned_row(btn_all, btn_odd, btn_even, self.btn_apply_subset))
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
        self.lbl_file_map = QLabel("Which antenna sends (Tx) and which receives (Rx) in each file, counted from 1.")
        self.lbl_file_map.setProperty("role", "muted")
        self.lbl_file_map.setWordWrap(True)
        self.lbl_file_map.setMinimumWidth(120)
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
        f_top.addLayout(right_aligned_row(self.btn_save_setup, self.btn_load_setup, self.btn_apply_remap))
        files_lay.addLayout(f_top)
        self.btn_expand = make_secondary_button(
            "Use S11/S22/S12 as extra channels",
            "Add S11→(i,i), S22→(j,j) and S12→(j,i) from the raw files. Do this before subtraction or calibration.",
            self._on_expand_channels,
        )
        self.btn_expand.setEnabled(False)
        files_lay.addLayout(right_aligned_row(self.btn_expand))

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
        self.geom_tabs.addTab(c_chk, safe_text("Aperture & Sampling Checks"))

        central = QSplitter(Qt.Orientation.Horizontal)  # side by side: table and drawing both get the height
        central.addWidget(card_plot)
        central.addWidget(self.geom_tabs)
        self.plot_geom.setMinimumHeight(240)
        central.setSizes([460, 520])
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
        path, _ = QFileDialog.getOpenFileName(self, "Import Antenna Coordinates CSV", start_dir("coordinates"), "CSV Files (*.csv);;All Files (*)")
        remember_dir("coordinates", path)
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
            show_problem(self, "CSV Import Error", str(exc))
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
        path, _ = QFileDialog.getSaveFileName(self, "Export Antenna Coordinates CSV", start_path("coordinates", "antenna_coordinates.csv"), "CSV Files (*.csv)")
        remember_dir("coordinates", path)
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

    def _builder_from(self, pos: np.ndarray) -> None:
        """Set the builder to the loaded ring, so that building it again changes nothing."""
        p = np.asarray(pos, dtype=np.float64)
        radius = np.linalg.norm(p[:, :2], axis=1)
        if len(p) >= 3 and radius.mean() > 0 and np.ptp(radius) < 0.02 * radius.mean() and np.ptp(p[:, 2]) < 1e-3:
            self.cb_array_type.setCurrentText("Circular 2D Ring")
            self.sp_arr_n.setValue(len(p))
            self.sp_arr_size.setValue(float(radius.mean()))

    def replace_question(self, new: np.ndarray) -> str:
        """What "Attach to Dataset" would replace, or "" when nothing is lost."""
        ds = self._last_dataset
        if ds is None or ds.antenna_positions is None:
            return ""
        old = np.asarray(ds.antenna_positions)
        if old.shape == new.shape and np.allclose(old, new, atol=1e-4):
            return ""
        size = lambda p: 1e3 * float(np.linalg.norm(p[:, :2], axis=1).mean())  # noqa: E731
        return f"Replace {len(old)} antennas at {size(old):.0f} mm by {len(new)} at {size(new):.0f} mm?"

    def _commit_built_array(self) -> None:
        if self._on_apply_array is not None:
            pos = self._build_array_from_controls()
            question = self.replace_question(np.asarray(pos))
            if question and not os_headless():
                if QMessageBox.question(self, "Antenna positions", question) != QMessageBox.StandardButton.Yes:
                    return
            self._on_apply_array(pos)

    def _on_domain_edited(self, *_: object) -> None:
        if not self._applying_domain:
            self.domain_user_edited = True
        self._update_domain_label()

    def _update_domain_label(self) -> None:
        def mm(box: QDoubleSpinBox) -> str:
            value = round(box.value() * 1000)
            return f"{value:+d} mm" if value else "0 mm"

        self.lbl_domain_mm.setText(
            f"X = {mm(self.sp_xmin)} … {mm(self.sp_xmax)}, Y = {mm(self.sp_ymin)} … {mm(self.sp_ymax)}, "
            f"Z = {mm(self.sp_zmin)} … {mm(self.sp_zmax)}, "
            f"phantom radius {round(self.sp_prad.value() * 1000)} mm"
        )

    def apply_domain(self, domain: ImagingDomain) -> None:
        """Show `domain` in the boxes without marking it as edited by the user."""
        self._applying_domain = True
        try:
            self._phantom_center = domain.phantom_center
            for box, value in (
                (self.sp_xmin, domain.x_range[0]),
                (self.sp_xmax, domain.x_range[1]),
                (self.sp_ymin, domain.y_range[0]),
                (self.sp_ymax, domain.y_range[1]),
                (self.sp_nx, domain.nx),
                (self.sp_ny, domain.ny),
            ):
                box.setValue(value)
            if domain.phantom_radius_m is not None:
                self.sp_prad.setValue(domain.phantom_radius_m)
        finally:
            self._applying_domain = False
        self._update_domain_label()

    def auto_fit(self, ds: MWIDataset | None) -> None:
        """Fit the grid to the antennas of `ds` unless the user has set it by hand."""
        if self.domain_user_edited or ds is None or ds.antenna_positions is None:
            return
        f_max = float(ds.frequencies.max()) if ds.frequencies is not None and ds.frequencies.size else None
        domain = suggest_domain(ds.antenna_positions, ds.propagation_velocity, f_max)
        if domain is not None:
            self.apply_domain(domain)

    def fit_to_array(self) -> None:
        self.domain_user_edited = False
        self.auto_fit(self._last_dataset)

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
            phantom_center=self._phantom_center,
        )

    def _replot_overlays(self) -> None:
        if self._last_dataset is not None and self._last_dataset.antenna_positions is not None:
            self._render_geometry(
                self._last_dataset.antenna_positions,
                self._last_dataset.frequencies,
                self._last_dataset.propagation_velocity,
                ground_truth=self._last_dataset.ground_truth,
            )

    def _draw_links(self, pos: np.ndarray, finite: np.ndarray) -> None:
        """Directional Tx -> Rx arrows between ticked antennas, optionally for one Tx."""
        ds = self._last_dataset
        if ds is None or ds.tx_rx_pairs is None:
            return
        n = pos.shape[0]
        use = np.ones(n, dtype=bool)
        if self.tbl_active_ant.rowCount() == n:
            use = np.zeros(n, dtype=bool)
            use[self.selected_antenna_indices()] = True
        only_tx = self.cb_link_tx.currentData()
        xs_l: list[float] = []
        ys_l: list[float] = []
        for tx, rx in ds.tx_rx_pairs:
            tx, rx = int(tx), int(rx)
            if tx == rx or max(tx, rx) >= n or (only_tx is not None and tx != only_tx):
                continue
            if not (finite[tx] and finite[rx] and use[tx] and use[rx]):
                continue
            x0, y0 = float(pos[tx, 0]), float(pos[tx, 1])
            x1, y1 = float(pos[rx, 0]), float(pos[rx, 1])
            xs_l.extend([x0, x1, np.nan])
            ys_l.extend([y0, y1, np.nan])
            ang_deg = float(np.degrees(np.arctan2(y1 - y0, x1 - x0)))
            arr_it = pg.ArrowItem(angle=180.0 - ang_deg, tipAngle=30, headLen=9, brush=readable("#F59E0B"), pen=None)
            arr_it.setPos(x0 + 0.65 * (x1 - x0), y0 + 0.65 * (y1 - y0))
            self.plot_geom.addItem(arr_it)
        if xs_l:
            self.plot_geom.plot(
                np.asarray(xs_l, dtype=np.float64),
                np.asarray(ys_l, dtype=np.float64),
                pen=pg.mkPen(readable("#F59E0B"), width=1.1, style=Qt.PenStyle.DashLine),
                connect="finite",
                name="Tx → Rx Links",
            )

    def _refresh_link_selector(self, ds: MWIDataset) -> None:
        """One entry per transmitter; above 64 links start on the first one."""
        links = [] if ds.tx_rx_pairs is None else [(int(t), int(r)) for t, r in ds.tx_rx_pairs if t != r]
        txs = sorted({t for t, _ in links})
        labels = antenna_labels(ds)
        previous = self.cb_link_tx.currentData()
        self.cb_link_tx.blockSignals(True)
        self.cb_link_tx.clear()
        self.cb_link_tx.addItem("Tx: All", None)
        for t in txs:
            self.cb_link_tx.addItem(f"Tx: {labels[t] if t < len(labels) else t + 1}", t)
        index = self.cb_link_tx.findData(previous) if previous is not None else -1
        if index < 0:
            index = 1 if len(links) > 64 else 0
        self.cb_link_tx.setCurrentIndex(index)
        self.cb_link_tx.blockSignals(False)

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
        if self.chk_numbers.isChecked():
            # Numbered by row, so a non-finite row never shifts the other numbers
            labels = self._labels(pos.shape[0])
            label_step = 1 if pos.shape[0] <= 24 else max(1, pos.shape[0] // 16)
            for idx_a in range(0, pos.shape[0], label_step):
                if not finite[idx_a]:
                    continue
                txt = pg.TextItem(f"{labels[idx_a]}", color=theme_color("text"), anchor=(0.5, 1.25))
                self.plot_geom.addItem(txt)
                txt.setPos(float(pos[idx_a, 0]), float(pos[idx_a, 1]))
        if self.chk_links.isChecked():
            self._draw_links(pos, finite)

        # Imaging domain box & phantom circle
        x0, x1 = sorted((self.sp_xmin.value(), self.sp_xmax.value()))
        y0, y1 = sorted((self.sp_ymin.value(), self.sp_ymax.value()))
        self.plot_geom.plot(
            [x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0],
            pen=pg.mkPen(readable("#38BDF8"), width=1.4, style=Qt.PenStyle.DashLine),
            name="Imaging Domain",
        )
        th = np.linspace(0.0, 2.0 * np.pi, 121)
        r = self.sp_prad.value()
        cx, cy = self._phantom_center
        self.plot_geom.plot(cx + r * np.cos(th), cy + r * np.sin(th), pen=pg.mkPen(readable("#F59E0B"), width=1.2, style=Qt.PenStyle.DotLine), name="Phantom ROI")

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

    def adopt(self, ds: MWIDataset | None) -> None:
        """Know the new data at once; tables and drawing follow with `refresh` when the page is shown."""
        self._last_dataset = ds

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
        self._builder_from(ds.antenna_positions)
        self.set_coordinates_table(ds.antenna_positions)
        self._populate_active_antennas_table(ds.antenna_positions)
        self._populate_file_mapping_table(ds)
        self._refresh_link_selector(ds)
        self._render_geometry(ds.antenna_positions, ds.frequencies, ds.propagation_velocity, ground_truth=ds.ground_truth)

    def _labels(self, n: int) -> list[int]:
        """Original 1-based antenna numbers (they survive an antenna subset)."""
        if self._last_dataset is None:
            return list(range(1, n + 1))
        return antenna_labels(self._last_dataset, n)

    def _populate_active_antennas_table(self, pos: np.ndarray) -> None:
        self._syncing_active_ant = True
        try:
            arr = np.asarray(pos, dtype=np.float64)
            n = arr.shape[0]
            labels = self._labels(n)
            self.tbl_active_ant.setRowCount(n)
            for i in range(n):
                chk = QTableWidgetItem("")
                chk.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                chk.setCheckState(Qt.CheckState.Checked)
                self.tbl_active_ant.setItem(i, 0, chk)
                lab = labels[i]
                lbl = QTableWidgetItem(f"Ant {lab} (T{lab}/R{lab})")
                lbl.setFlags(lbl.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.tbl_active_ant.setItem(i, 1, lbl)
                for j in range(3):
                    val = float(arr[i, j]) if j < arr.shape[1] else 0.0
                    it = QTableWidgetItem(f"{val:.5f}")
                    it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    self.tbl_active_ant.setItem(i, j + 2, it)
            self.lbl_ant_subset.setText(f"All {n} antennas are used.")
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
        labels = self._labels(total)
        shown = ", ".join(str(labels[i]) for i in sel[:12]) + ("…" if len(sel) > 12 else "")
        self.lbl_ant_subset.setText(f"{len(sel)} of {total} antennas chosen: {shown or 'none'}")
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
        labels = antenna_labels(ds)
        self.tbl_file_map.setRowCount(len(recs))
        for i, rec in enumerate(recs):
            tx_i = int(rec.get("tx_idx", 0))
            rx_i = int(rec.get("rx_idx", 0))
            fn = QTableWidgetItem(str(rec.get("filename", "")))
            fn.setFlags(fn.flags() & ~Qt.ItemFlag.ItemIsEditable)
            lt = labels[tx_i] if tx_i < len(labels) else tx_i + 1
            lr = labels[rx_i] if rx_i < len(labels) else rx_i + 1
            tx_it = QTableWidgetItem(str(lt))
            rx_it = QTableWidgetItem(str(lr))
            refl_s = str(rec.get("reflection_channels") or f"S11 (Ant {lt})")
            trans_s = str(rec.get("transmission_channels") or (f"S21 (Ant {lt}→{lr})" if tx_i != rx_i else "Monostatic"))
            cable_s = str(rec.get("cable_status") or "OK")
            it_refl = QTableWidgetItem(refl_s)
            it_refl.setFlags(it_refl.flags() & ~Qt.ItemFlag.ItemIsEditable)
            it_trans = QTableWidgetItem(trans_s)
            it_trans.setFlags(it_trans.flags() & ~Qt.ItemFlag.ItemIsEditable)
            it_cab = QTableWidgetItem(cable_s)
            it_cab.setFlags(it_cab.flags() & ~Qt.ItemFlag.ItemIsEditable)
            if cable_s.startswith("WARN"):
                it_cab.setForeground(pg.mkColor(theme_color("warning")))
            else:
                it_cab.setForeground(pg.mkColor(theme_color("success")))
            self.tbl_file_map.setItem(i, 0, fn)
            self.tbl_file_map.setItem(i, 1, tx_it)
            self.tbl_file_map.setItem(i, 2, rx_it)
            self.tbl_file_map.setItem(i, 3, it_refl)
            self.tbl_file_map.setItem(i, 4, it_trans)
            self.tbl_file_map.setItem(i, 5, it_cab)
        meta = ds.metadata or {}
        self.btn_apply_remap.setEnabled(bool(meta.get("file_records")))
        self.btn_expand.setEnabled(
            self._on_expand_channels is not None
            and meta.get("S11_matrix") is not None
            and not meta.get("extra_channels")
        )

    def _on_commit_file_remap(self) -> None:
        if self._last_dataset is None:
            return
        orig_recs = (self._last_dataset.metadata or {}).get("file_records") or []
        if not orig_recs:
            return
        labels = antenna_labels(self._last_dataset)
        subsetted = labels != list(range(1, len(labels) + 1))

        def _index(label: int) -> int:
            if label in labels:
                return labels.index(label)
            return -1 if subsetted else label - 1  # -1 is rejected by remap_pairs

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
            rec_new["tx_idx"] = _index(tx1)
            rec_new["rx_idx"] = _index(rx1)
            updated.append(rec_new)
        if self._on_remap_file_pairs is not None:
            self._on_remap_file_pairs(updated)

    def _on_save_setup_json(self, path: str | None = None) -> str | None:
        if path is None:
            path, _ = QFileDialog.getSaveFileName(self, "Save .sXp Setup Preset", start_path("save", "mwi_setup_preset.json"), "JSON (*.json)")
            remember_dir("save", path)
        if not path:
            return None
        recs = []
        for i in range(self.tbl_file_map.rowCount()):
            cells = [self.tbl_file_map.item(i, c) for c in (0, 1, 2)]
            records = (self._last_dataset.metadata or {}).get("file_records") if self._last_dataset else None
            if records and i < len(records):
                tx, rx = int(records[i]["tx_idx"]), int(records[i]["rx_idx"])
            else:
                tx, rx = int(cells[1].text()) - 1, int(cells[2].text()) - 1
            recs.append({"filename": cells[0].text() if cells[0] else "", "tx_idx": tx, "rx_idx": rx})
        try:
            save_preset(path, self._last_dataset, self.coordinates_from_table(), self.selected_antenna_indices(), recs)
        except (OSError, ValueError) as exc:
            self._preset_error("Save Setup", str(exc))
            return None
        return path

    def _preset_error(self, title: str, message: str) -> None:
        self.lbl_file_map.setText(f"{title}: {message}")
        if not os_headless():
            QMessageBox.warning(self, title, message)

    def _on_load_setup_json(self, path: str | None = None) -> bool:
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, "Load .sXp Setup Preset", start_dir("open"), "JSON (*.json)")
            remember_dir("open", path)
        if not path:
            return False
        try:
            preset = load_preset(path)
            if self._last_dataset is None:
                if "antenna_positions" in preset:
                    self.set_coordinates_table(preset["antenna_positions"])
                return True
            out, notes = apply_preset(self._last_dataset, preset)
        except ValueError as exc:
            self._preset_error("Load Setup", str(exc))
            return False
        if self._on_apply_preset is not None:
            self._on_apply_preset(out, notes)
        return True
