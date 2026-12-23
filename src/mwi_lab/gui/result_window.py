"""Independent floating Algorithm Result Windows & 2D Multi-Slice Montage viewer.

Allows users to keep multiple algorithm reconstructions open side-by-side in
independent windows, each with its own Scale/Floor/Colormap, Refresh button,
3D orthogonal slice scrollbar, 2D multi-slice montage grid, and 3D Plotly view.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.gui.paths import remember_dir, start_path
from mwi_lab.core.dataset import ReconstructionResult
from mwi_lab.gui.plotting import ImageMarkerWidget, format_si
from mwi_lab.gui.volume_viewer import open_result_3d, peak_indices
from mwi_lab.gui.widgets import constrain_input, safe_text


class MultiSliceMontageDialog(QDialog):
    """Display a 2D grid of evenly spaced slices across Z, Y, or X for a 3D volume."""

    def __init__(
        self,
        result: ReconstructionResult,
        axis_idx: int = 0,
        use_db: bool = True,
        db_floor: float = -35.0,
        cmap_name: str = "inferno",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._result = result
        self._use_db = use_db
        self._db_floor = db_floor
        self._cmap_name = cmap_name
        self.setWindowTitle(f"Multi-Slice 2D Montage — {result.algorithm_name}")
        self.resize(920, 720)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel("Axis:"))
        self.cb_axis = QComboBox()
        self.cb_axis.addItems(["Z (XY slices)", "Y (XZ slices)", "X (YZ slices)"])
        self.cb_axis.setCurrentIndex(int(np.clip(axis_idx, 0, 2)))
        self.cb_axis.currentIndexChanged.connect(self._render_montage)
        ctrl.addWidget(self.cb_axis)

        ctrl.addWidget(QLabel("Slices:"))
        self.cb_count = QComboBox()
        self.cb_count.addItems(["6 (2x3)", "9 (3x3)", "12 (3x4)"])
        self.cb_count.setCurrentIndex(1)
        self.cb_count.currentIndexChanged.connect(self._render_montage)
        ctrl.addWidget(self.cb_count)

        ctrl.addStretch(1)
        self.btn_export = QPushButton("Export Montage PNG...")
        self.btn_export.clicked.connect(self._export_png)
        ctrl.addWidget(self.btn_export)
        root.addLayout(ctrl)

        self.lbl_canvas = QLabel()
        self.lbl_canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.lbl_canvas)
        root.addWidget(scroll, 1)

        self._last_pixmap: QPixmap | None = None
        self._render_montage()

    def _render_montage(self) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from io import BytesIO

        img_data = self._result.normalized_image
        if img_data is None or img_data.ndim != 3:
            self.lbl_canvas.setText("3D volume data not available.")
            return

        ny, nx, nz = img_data.shape
        axis_idx = self.cb_axis.currentIndex()
        n_map = {0: (2, 3), 1: (3, 3), 2: (3, 4)}
        rows, cols = n_map.get(self.cb_count.currentIndex(), (3, 3))
        n_total = rows * cols

        dim_len = nz if axis_idx == 0 else (ny if axis_idx == 1 else nx)
        indices = np.unique(np.linspace(0, dim_len - 1, min(n_total, dim_len)).round().astype(int))

        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.1, rows * 2.8), dpi=110)
        fig.patch.set_facecolor("#0f172a")
        axes_flat = np.atleast_1d(axes).ravel()

        vmin, vmax = (self._db_floor, 0.0) if self._use_db else (0.0, 1.0)
        eps = 10.0 ** (self._db_floor / 10.0)

        for ax_i, ax in enumerate(axes_flat):
            ax.set_facecolor("#0f172a")
            if ax_i >= len(indices):
                ax.axis("off")
                continue
            idx = int(indices[ax_i])
            if axis_idx == 0:
                sl = img_data[:, :, idx]
                pos = float(self._result.grid_z[idx]) * 1e3 if self._result.grid_z is not None else float(idx)
                lbl = f"z = {pos:+.1f} mm"
                extent = [
                    float(self._result.grid_x[0]) * 1e3,
                    float(self._result.grid_x[-1]) * 1e3,
                    float(self._result.grid_y[0]) * 1e3,
                    float(self._result.grid_y[-1]) * 1e3,
                ]
            elif axis_idx == 1:
                sl = img_data[idx, :, :].T
                pos = float(self._result.grid_y[idx]) * 1e3
                lbl = f"y = {pos:+.1f} mm"
                extent = [
                    float(self._result.grid_x[0]) * 1e3,
                    float(self._result.grid_x[-1]) * 1e3,
                    float(self._result.grid_z[0]) * 1e3,
                    float(self._result.grid_z[-1]) * 1e3,
                ]
            else:
                sl = img_data[:, idx, :].T
                pos = float(self._result.grid_x[idx]) * 1e3
                lbl = f"x = {pos:+.1f} mm"
                extent = [
                    float(self._result.grid_y[0]) * 1e3,
                    float(self._result.grid_y[-1]) * 1e3,
                    float(self._result.grid_z[0]) * 1e3,
                    float(self._result.grid_z[-1]) * 1e3,
                ]
            disp = np.clip(10.0 * np.log10(np.maximum(sl, eps)), self._db_floor, 0.0) if self._use_db else sl
            ax.imshow(disp, origin="lower", cmap=self._cmap_name, vmin=vmin, vmax=vmax, extent=extent, aspect="equal")
            ax.set_title(lbl, color="#e2e8f0", fontsize=9, pad=3)
            ax.tick_params(colors="#94a3b8", labelsize=7)

        fig.suptitle(f"{self._result.algorithm_name} — Multi-Slice Montage", color="#f8fafc", fontsize=11)
        fig.tight_layout()
        buf = BytesIO()
        fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
        plt.close(fig)
        qimg = QImage.fromData(buf.getvalue(), "PNG")
        self._last_pixmap = QPixmap.fromImage(qimg)
        self.lbl_canvas.setPixmap(self._last_pixmap)

    def _export_png(self) -> None:
        if self._last_pixmap is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Montage PNG", start_path("save", "multi_slice_montage.png"), "PNG (*.png)")
        remember_dir("save", path)
        if path:
            self._last_pixmap.save(str(Path(path)), "PNG")


def window_title(result: ReconstructionResult) -> str:
    """Name, key parameters and time, so two runs of one algorithm can be told apart."""
    params = [
        f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}"
        for k, v in (result.config or {}).items()
        if isinstance(v, (bool, int, float, str))
    ][:3]
    created = (result.metadata or {}).get("created", "")
    title = f"Result — {result.algorithm_name}"
    if params:
        title += f" [{', '.join(params)}]"
    return f"{title} {created}".rstrip()


class AlgorithmResultWindow(QWidget):
    """Independent non-modal window holding a single algorithm result for side-by-side comparison."""

    def __init__(
        self,
        result: ReconstructionResult,
        metrics: dict[str, Any] | None = None,
        ground_truth_xy: list[tuple[float, float]] | None = None,
        scale_text: str = "dB",
        db_floor: float = -35.0,
        cmap_name: str = "inferno",
        on_refresh_provider: Callable[[], dict[str, Any]] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._result = result
        self._metrics = dict(metrics or {})
        self._gt = list(ground_truth_xy or [])
        self._on_refresh_provider = on_refresh_provider

        self.setWindowTitle(safe_text(window_title(result)))
        self.resize(740, 620)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(6)

        # Toolbar row
        top = QHBoxLayout()
        top.addWidget(QLabel("Scale:"))
        self.cb_scale = QComboBox()
        self.cb_scale.addItems(["dB", "Normalized Linear [0..1]"])
        idx_s = self.cb_scale.findText(scale_text)
        if idx_s >= 0:
            self.cb_scale.setCurrentIndex(idx_s)
        constrain_input(self.cb_scale, 120, 180)
        self.cb_scale.currentIndexChanged.connect(self.redraw)
        top.addWidget(self.cb_scale)

        top.addWidget(QLabel("Floor:"))
        self.sp_db_floor = QDoubleSpinBox()
        self.sp_db_floor.setRange(-80.0, -5.0)
        self.sp_db_floor.setSingleStep(5.0)
        self.sp_db_floor.setSuffix(" dB")
        self.sp_db_floor.setValue(db_floor)
        constrain_input(self.sp_db_floor, 85, 115)
        self.sp_db_floor.valueChanged.connect(self.redraw)
        top.addWidget(self.sp_db_floor)

        top.addWidget(QLabel("Colormap:"))
        self.cb_cmap = QComboBox()
        self.cb_cmap.addItems(["inferno", "viridis", "plasma", "cividis", "gray"])
        idx_c = self.cb_cmap.findText(cmap_name)
        if idx_c >= 0:
            self.cb_cmap.setCurrentIndex(idx_c)
        constrain_input(self.cb_cmap, 95, 125)
        self.cb_cmap.currentIndexChanged.connect(self.redraw)
        top.addWidget(self.cb_cmap)

        self.btn_refresh = QPushButton("↻ Refresh")
        self.btn_refresh.setToolTip("Re-read latest display settings / values without re-running the algorithm.")
        self.btn_refresh.clicked.connect(self._on_refresh)
        top.addWidget(self.btn_refresh)
        top.addStretch(1)
        root.addLayout(top)

        self.lbl_stale = QLabel("Image is from an earlier dataset state")
        self.lbl_stale.setProperty("role", "status_pill")
        self.lbl_stale.setProperty("severity", "Warning")
        self.lbl_stale.setVisible(False)
        root.addWidget(self.lbl_stale)

        # 3D Slice bar
        self.slice_bar = QWidget()
        sb = QHBoxLayout(self.slice_bar)
        sb.setContentsMargins(0, 0, 0, 0)
        sb.setSpacing(6)
        sb.addWidget(QLabel("Slice:"))
        self.cb_slice_axis = QComboBox()
        self.cb_slice_axis.addItems(["Z (XY slice)", "Y (XZ slice)", "X (YZ slice)"])
        constrain_input(self.cb_slice_axis, 110, 140)
        self.cb_slice_axis.currentIndexChanged.connect(self._on_axis_changed)
        sb.addWidget(self.cb_slice_axis)
        self.sl_slice = QSlider(Qt.Orientation.Horizontal)
        self.sl_slice.setRange(0, 0)
        self.sl_slice.valueChanged.connect(self.redraw)
        sb.addWidget(self.sl_slice, 1)
        self.lbl_slice_pos = QLabel("—")
        self.lbl_slice_pos.setMinimumWidth(110)
        sb.addWidget(self.lbl_slice_pos)
        self.btn_montage = QPushButton("2D Montage")
        self.btn_montage.setToolTip("Show multiple 2D slices in a grid.")
        self.btn_montage.clicked.connect(self._on_open_montage)
        sb.addWidget(self.btn_montage)
        self.btn_open_3d = QPushButton("3D View")
        self.btn_open_3d.setToolTip("Open interactive 3D volume in browser.")
        self.btn_open_3d.clicked.connect(self._on_open_3d)
        sb.addWidget(self.btn_open_3d)
        self.slice_bar.setVisible(False)
        root.addWidget(self.slice_bar)

        self.img_view = ImageMarkerWidget()
        root.addWidget(self.img_view, 1)

        self.lbl_metrics = QLabel("")
        self.lbl_metrics.setProperty("role", "muted")
        self.lbl_metrics.setWordWrap(True)
        root.addWidget(self.lbl_metrics)

        self._update_metrics_summary()
        self.redraw()

    def _update_metrics_summary(self) -> None:
        parts: list[str] = [f"Algorithm: {self._result.algorithm_name}"]
        if self._result.runtime_s:
            parts.append(f"Runtime: {self._result.runtime_s:.3f} s")
        flat: dict[str, Any] = {}
        for k, v in self._metrics.items():
            if isinstance(v, dict):
                flat.update(v)
            else:
                flat[k] = v
        for key, label, unit in [
            ("SCR_dB", "SCR", "dB"),
            ("CNR_dB", "CNR", "dB"),
            ("SMR_dB", "SMR", "dB"),
            ("localization_error_m", "Loc Err", "m"),
            ("fwhm_x_m", "FWHM x", "m"),
        ]:
            v = flat.get(key)
            if isinstance(v, (int, float)) and np.isfinite(v):
                parts.append(f"{label}: {format_si(float(v), unit)}")
        self.lbl_metrics.setText("   |   ".join(parts))

    def set_current_hash(self, dataset_hash: str) -> None:
        """Flag the image when the active data is no longer the data it was computed from."""
        own = (self._result.metadata or {}).get("dataset_hash")
        self.lbl_stale.setVisible(own is not None and own != dataset_hash)

    def _on_refresh(self) -> None:
        """Re-read display settings and overlays only; the image never changes."""
        if self._on_refresh_provider is not None:
            info = self._on_refresh_provider()
            self._gt = list(info.get("ground_truth_xy", self._gt))
            widgets = (self.cb_scale, self.sp_db_floor, self.cb_cmap)
            for w in widgets:
                w.blockSignals(True)
            if info.get("scale_text"):
                self.cb_scale.setCurrentText(info["scale_text"])
            if info.get("db_floor") is not None:
                self.sp_db_floor.setValue(info["db_floor"])
            if info.get("cmap_name"):
                self.cb_cmap.setCurrentText(info["cmap_name"])
            for w in widgets:
                w.blockSignals(False)
            if info.get("dataset_hash"):
                self.set_current_hash(info["dataset_hash"])
        self._update_metrics_summary()
        self.redraw()

    def _on_axis_changed(self) -> None:
        img = self._result.normalized_image
        if img is not None and img.ndim == 3:
            ny, nx, nz = img.shape
            ax = self.cb_slice_axis.currentIndex()
            max_i = (nz - 1) if ax == 0 else ((ny - 1) if ax == 1 else (nx - 1))
            self.sl_slice.blockSignals(True)
            self.sl_slice.setMaximum(max_i)
            iy, ix, iz = peak_indices(img)
            self.sl_slice.setValue((iz, iy, ix)[ax])
            self.sl_slice.blockSignals(False)
        self.redraw()

    def redraw(self) -> None:
        res = self._result
        img_data = res.normalized_image
        if img_data is None:
            return
        floor = self.sp_db_floor.value()
        cmap = self.cb_cmap.currentText()
        pk_xy: tuple[float, float] | None = None
        loc = (res.target_localization or {}).get("primary_location")
        if loc:
            pk_xy = (float(loc["x"]), float(loc["y"]))

        is_3d = img_data.ndim == 3 and img_data.shape[2] > 1 and res.grid_z is not None
        self.slice_bar.setVisible(is_3d)
        if is_3d:
            ny, nx, nz = img_data.shape
            ax = self.cb_slice_axis.currentIndex()
            max_i = (nz - 1) if ax == 0 else ((ny - 1) if ax == 1 else (nx - 1))
            if self.sl_slice.maximum() != max_i:
                iy, ix, iz = peak_indices(img_data)
                self.sl_slice.blockSignals(True)
                self.sl_slice.setMaximum(max_i)
                self.sl_slice.setValue((iz, iy, ix)[ax])
                self.sl_slice.blockSignals(False)
            idx = int(np.clip(self.sl_slice.value(), 0, max_i))
            if ax == 0:
                slice_2d = img_data[:, :, idx]
                gx, gy = res.grid_x, res.grid_y
                self.lbl_slice_pos.setText(f"z={float(res.grid_z[idx])*1e3:+.1f} mm [{idx+1}/{nz}]")
                gt_show = self._gt
            elif ax == 1:
                slice_2d = img_data[idx, :, :].T
                gx, gy = res.grid_x, res.grid_z
                self.lbl_slice_pos.setText(f"y={float(res.grid_y[idx])*1e3:+.1f} mm [{idx+1}/{ny}]")
                gt_show, pk_xy = [], None
            else:
                slice_2d = img_data[:, idx, :].T
                gx, gy = res.grid_y, res.grid_z
                self.lbl_slice_pos.setText(f"x={float(res.grid_x[idx])*1e3:+.1f} mm [{idx+1}/{nx}]")
                gt_show, pk_xy = [], None
        else:
            slice_2d = img_data[:, :, 0] if img_data.ndim == 3 else img_data
            gx, gy = res.grid_x, res.grid_y
            gt_show = self._gt

        if "dB" in self.cb_scale.currentText():
            eps = 10.0 ** (floor / 10.0)
            arr = np.clip(10.0 * np.log10(np.maximum(slice_2d, eps)), floor, 0.0)
            self.img_view.set_image(arr, gx, gy, levels=(floor, 0.0), cmap_name=cmap, ground_truth_xy=gt_show, detected_peak_xy=pk_xy)
        else:
            self.img_view.set_image(slice_2d, gx, gy, levels=(0.0, 1.0), cmap_name=cmap, ground_truth_xy=gt_show, detected_peak_xy=pk_xy)

    def _on_open_montage(self) -> None:
        dlg = MultiSliceMontageDialog(
            self._result,
            axis_idx=self.cb_slice_axis.currentIndex(),
            use_db=("dB" in self.cb_scale.currentText()),
            db_floor=self.sp_db_floor.value(),
            cmap_name=self.cb_cmap.currentText(),
            parent=self,
        )
        dlg.exec()

    def _on_open_3d(self) -> None:
        open_result_3d(self._result, self.sp_db_floor.value(), self.cb_cmap.currentText())
