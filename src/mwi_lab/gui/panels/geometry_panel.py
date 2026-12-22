"""Geometry, Array Builders & Aperture Sampling Panel."""

from __future__ import annotations

import csv
import json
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
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._on_apply_array = on_apply_array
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
        central = QSplitter(Qt.Orientation.Vertical)
        central.addWidget(card_plot)
        central.addWidget(c_chk)
        self.plot_geom.setMinimumHeight(260)
        central.setSizes([520, 150])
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
        if ds is None or ds.antenna_positions is None:
            self.plot_geom.clear()
            self.lbl_sampling_warn.setText("No antenna_positions loaded (use Array Builder above or load geometry).")
            self.lbl_sampling_warn.setProperty("severity", "Warning")
            self.lbl_sampling_warn.style().unpolish(self.lbl_sampling_warn)
            self.lbl_sampling_warn.style().polish(self.lbl_sampling_warn)
            self.txt_geom_checks.setPlainText("No antenna_positions loaded.")
            return
        self.set_coordinates_table(ds.antenna_positions)
        self._render_geometry(ds.antenna_positions, ds.frequencies, ds.propagation_velocity, ground_truth=ds.ground_truth)
