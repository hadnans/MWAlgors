"""Independent floating Algorithm Result Windows & 2D Multi-Slice Montage viewer.

Allows users to keep multiple algorithm reconstructions open side-by-side in
independent windows, each with its own Scale/Floor/Colormap, Refresh button,
3D orthogonal slice scrollbar, 2D multi-slice montage grid, and 3D Plotly view.
"""

from __future__ import annotations

from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.core.dataset import ReconstructionResult
from mwi_lab.gui.dialog_kit import Notice
from mwi_lab.gui.paths import remember_dir, start_path
from mwi_lab.gui.plotting import ImageMarkerWidget, format_si
from mwi_lab.gui.theme import color, set_icon, style_window
from mwi_lab.gui.volume_viewer import open_result_3d, peak_indices
from mwi_lab.gui.widgets import TileRow, constrain_input, make_primary_button, make_secondary_button, safe_text


class MultiSliceMontageDialog(QDialog):
    """Evenly spaced slices of a volume on one page. The page is redrawn to fit the window."""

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
        self.setWindowTitle(safe_text(f"Slices of {result.algorithm_name}"))
        self.resize(940, 720)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel("Slices along:"))
        self.cb_axis = QComboBox()
        self.cb_axis.addItems(["Z (XY slices)", "Y (XZ slices)", "X (YZ slices)"])
        self.cb_axis.setCurrentIndex(int(np.clip(axis_idx, 0, 2)))
        self.cb_axis.currentIndexChanged.connect(self._render_montage)
        ctrl.addWidget(self.cb_axis)
        ctrl.addSpacing(8)
        ctrl.addWidget(QLabel("Number:"))
        self.cb_count = QComboBox()
        self.cb_count.addItems(["6 (2x3)", "9 (3x3)", "12 (3x4)"])
        self.cb_count.setCurrentIndex(1)
        self.cb_count.currentIndexChanged.connect(self._render_montage)
        ctrl.addWidget(self.cb_count)
        ctrl.addStretch(1)
        self.btn_export = make_primary_button("Save as PNG...", slot=self._export_png)
        ctrl.addWidget(self.btn_export)
        root.addLayout(ctrl)

        self.lbl_canvas = QLabel()
        self.lbl_canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_canvas.setMinimumSize(320, 240)
        self.lbl_canvas.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)  # the picture follows the window
        root.addWidget(self.lbl_canvas, 1)

        self._last_pixmap: QPixmap | None = None
        self._redraw = QTimer(self)
        self._redraw.setSingleShot(True)
        self._redraw.timeout.connect(self._render_montage)
        self._render_montage()

    def resizeEvent(self, ev: Any) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(ev)
        if self._last_pixmap is not None:  # the old picture, stretched, until the new one is drawn
            self.lbl_canvas.setPixmap(self._last_pixmap.scaled(
                self.lbl_canvas.size() * self.devicePixelRatioF(), Qt.AspectRatioMode.KeepAspectRatio
            ))
            self._redraw.start(150)

    def _slices(self) -> tuple[list[tuple[np.ndarray, str]], np.ndarray, np.ndarray, tuple[str, str]]:
        """The slices with their positions, and what the two axes of each slice are."""
        res, volume, axis = self._result, self._result.normalized_image, self.cb_axis.currentIndex()
        rows, cols = self._shape()
        depth = {0: res.grid_z, 1: res.grid_y, 2: res.grid_x}[axis]
        n = volume.shape[(2, 0, 1)[axis]]
        chosen = np.unique(np.linspace(0, n - 1, min(rows * cols, n)).round().astype(int))
        out = []
        for i in chosen:
            image = volume[:, :, i] if axis == 0 else volume[i, :, :].T if axis == 1 else volume[:, i, :].T
            at = float(depth[i]) * 1e3 if depth is not None else float(i)
            out.append((image, f"{'zyx'[axis]} = {at:+.1f} mm"))
        across = res.grid_y if axis == 2 else res.grid_x
        up = res.grid_y if axis == 0 else res.grid_z
        return out, across, up, (("x", "y"), ("x", "z"), ("y", "z"))[axis]

    def _shape(self) -> tuple[int, int]:
        return {0: (2, 3), 1: (3, 3), 2: (3, 4)}.get(self.cb_count.currentIndex(), (3, 3))

    def _draw(self, width: float, height: float, dpi: float) -> QPixmap:
        """The page at `width` x `height` inches."""
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        slices, across, up, names = self._slices()
        rows, cols = self._shape()
        back, ink, muted = color("bg_window"), color("text"), color("text_muted")
        fig = Figure(figsize=(width, height), dpi=dpi, facecolor=back, layout="constrained")
        FigureCanvasAgg(fig)
        axes = np.atleast_2d(fig.subplots(rows, cols, sharex=True, sharey=True))
        low, high = (self._db_floor, 0.0) if self._use_db else (0.0, 1.0)
        extent = [float(g) * 1e3 for g in (across[0], across[-1], up[0], up[-1])]
        shown = None
        for k, ax in enumerate(axes.ravel()):
            ax.set_facecolor(back)
            if k >= len(slices):
                ax.axis("off")
                continue
            image, title = slices[k]
            if self._use_db:
                image = np.clip(10.0 * np.log10(np.maximum(image, 10.0 ** (self._db_floor / 10.0))), self._db_floor, 0.0)
            shown = ax.imshow(image, origin="lower", cmap=self._cmap_name, vmin=low, vmax=high, extent=extent, aspect="equal")
            ax.set_title(title, color=ink, fontsize=9, pad=4)
            ax.tick_params(colors=muted, labelsize=7.5)
            for spine in ax.spines.values():
                spine.set_color(color("border"))
        fig.supxlabel(f"{names[0]} (mm)", color=muted, fontsize=9)
        fig.supylabel(f"{names[1]} (mm)", color=muted, fontsize=9)
        if shown is not None:
            bar = fig.colorbar(shown, ax=axes, fraction=0.03, pad=0.02)
            bar.ax.tick_params(colors=muted, labelsize=7.5)
            bar.outline.set_edgecolor(color("border"))
            bar.set_label("dB" if self._use_db else "relative", color=muted, fontsize=9)
        buf = BytesIO()
        fig.savefig(buf, format="png", facecolor=back)
        return QPixmap.fromImage(QImage.fromData(buf.getvalue(), "PNG"))

    def _render_montage(self) -> None:
        img = self._result.normalized_image
        if img is None or img.ndim != 3:
            self.lbl_canvas.setText("This image has no depth, so there are no slices to show.")
            self.btn_export.setEnabled(False)
            return
        ratio = self.devicePixelRatioF()
        size = self.lbl_canvas.size() if self.isVisible() else QSize(910, 640)
        self._last_pixmap = self._draw(max(size.width(), 320) / 100, max(size.height(), 240) / 100, 100 * ratio)
        self._last_pixmap.setDevicePixelRatio(ratio)
        self.lbl_canvas.setPixmap(self._last_pixmap)

    def _export_png(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save the slices", start_path("save", "slices.png"), "PNG (*.png)")
        remember_dir("save", path)
        if path:
            size = self.lbl_canvas.size()
            self._draw(size.width() / 100, size.height() / 100, 250).save(str(Path(path)), "PNG")


def _settings(result: ReconstructionResult) -> list[str]:
    return [
        f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}"
        for k, v in (result.config or {}).items()
        if isinstance(v, (bool, int, float, str))
    ]


def run_text(result: ReconstructionResult) -> str:
    """When and with which settings the image was made."""
    created = str((result.metadata or {}).get("created", ""))
    return "  ·  ".join(x for x in (created, ", ".join(_settings(result))) if x)


def window_title(result: ReconstructionResult) -> str:
    """Name, key parameters and time, so two runs of one algorithm can be told apart."""
    params = _settings(result)[:3]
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
        if parent is None:
            style_window(self)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._result = result
        self._metrics = dict(metrics or {})
        self._gt = list(ground_truth_xy or [])
        self._on_refresh_provider = on_refresh_provider

        self.setWindowTitle(safe_text(window_title(result)))
        self.resize(740, 620)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 10, 14, 12)
        root.setSpacing(8)

        head = QHBoxLayout()
        words = QVBoxLayout()
        words.setSpacing(0)
        lbl_name = QLabel(result.algorithm_name)
        lbl_name.setProperty("role", "dialog_title")
        words.addWidget(lbl_name)
        self.lbl_run = QLabel(run_text(result))
        self.lbl_run.setProperty("role", "muted")
        self.lbl_run.setMinimumWidth(1)  # long settings are cut, they do not widen the window
        self.lbl_run.setToolTip(self.lbl_run.text())
        words.addWidget(self.lbl_run)
        head.addLayout(words, 1)
        root.addLayout(head)

        top = QHBoxLayout()
        top.setSpacing(6)
        top.addWidget(QLabel("Scale:"))
        self.cb_scale = QComboBox()
        self.cb_scale.addItems(["dB", "Normalized Linear [0..1]"])  # same names as on the Algorithms page
        idx_s = self.cb_scale.findText(scale_text)
        if idx_s >= 0:
            self.cb_scale.setCurrentIndex(idx_s)
        constrain_input(self.cb_scale, 90, 190)
        self.cb_scale.currentIndexChanged.connect(self.redraw)
        top.addWidget(self.cb_scale)

        top.addSpacing(6)
        top.addWidget(QLabel("Floor:"))
        self.sp_db_floor = QDoubleSpinBox()
        self.sp_db_floor.setRange(-80.0, -5.0)
        self.sp_db_floor.setSingleStep(5.0)
        self.sp_db_floor.setSuffix(" dB")
        self.sp_db_floor.setValue(db_floor)
        constrain_input(self.sp_db_floor, 85, 115)
        self.sp_db_floor.valueChanged.connect(self.redraw)
        top.addWidget(self.sp_db_floor)

        top.addSpacing(6)
        top.addWidget(QLabel("Colors:"))
        self.cb_cmap = QComboBox()
        self.cb_cmap.addItems(["inferno", "viridis", "plasma", "cividis", "gray"])
        idx_c = self.cb_cmap.findText(cmap_name)
        if idx_c >= 0:
            self.cb_cmap.setCurrentIndex(idx_c)
        constrain_input(self.cb_cmap, 95, 125)
        self.cb_cmap.currentIndexChanged.connect(self.redraw)
        top.addWidget(self.cb_cmap)

        top.addStretch(1)
        self.btn_refresh = make_secondary_button(
            " Same view as main window", "Take over scale, floor, colors and true targets. The image itself stays.", self._on_refresh
        )
        set_icon(self.btn_refresh, "refresh-cw")
        top.addWidget(self.btn_refresh)
        root.addLayout(top)

        self.lbl_stale = Notice()
        self.lbl_stale.say("warning", "The data has changed since this image was made.")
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
        self.btn_montage = make_secondary_button(" All slices", "Several slices side by side.", self._on_open_montage)
        set_icon(self.btn_montage, "grid")
        sb.addWidget(self.btn_montage)
        self.btn_open_3d = make_secondary_button(" 3D view", "The volume in the browser, to turn and cut.", self._on_open_3d)
        set_icon(self.btn_open_3d, "layers")
        sb.addWidget(self.btn_open_3d)
        self.slice_bar.setVisible(False)
        root.addWidget(self.slice_bar)

        self.img_view = ImageMarkerWidget()
        root.addWidget(self.img_view, 1)

        figures = self._key_figures()
        self.tiles = TileRow([name for name, _value, _note in figures])
        self.tiles.set_values([(value, note) for _name, value, note in figures])
        self.tiles.setVisible(bool(figures))
        root.addWidget(self.tiles)
        self.redraw()

    def _key_figures(self) -> list[tuple[str, str, str]]:
        """Name, value and explanation of what is known about this image."""
        flat: dict[str, Any] = {}
        for k, v in self._metrics.items():
            if isinstance(v, dict):
                flat.update(v)
            else:
                flat[k] = v
        out = []
        for key, name, unit, note in (
            ("localization_error_m", "Position error", "m", "from the true target"),
            ("peak_over_background_dB", "Peak over background", "dB", "not proof of a target"),
            ("SCR_dB", "Signal to clutter", "dB", "SCR"),
            ("CNR_dB", "Contrast to noise", "dB", "CNR"),
            ("SMR_dB", "Signal to mean", "dB", "SMR"),
            ("fwhm_x_m", "Width in x", "m", "at half height"),
        ):
            v = flat.get(key)
            if key == "SCR_dB" and "peak_over_background_dB" in flat:
                continue  # only results of older versions show it
            if isinstance(v, (int, float)) and np.isfinite(v):
                out.append((name, format_si(float(v), unit), note))
        if self._result.runtime_s:
            out.append(("Computed in", f"{self._result.runtime_s:.3g} s", ""))
        return out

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
            self.img_view.set_image(arr, gx, gy, levels=(floor, 0.0), cmap_name=cmap, ground_truth_xy=gt_show, detected_peak_xy=pk_xy,
                                    evidence=self._result.metadata.get("evidence"), chance_colour=self._result.algorithm_id == "robust_image")
        else:
            self.img_view.set_image(slice_2d, gx, gy, levels=(0.0, 1.0), cmap_name=cmap, ground_truth_xy=gt_show, detected_peak_xy=pk_xy,
                                    evidence=self._result.metadata.get("evidence"), chance_colour=self._result.algorithm_id == "robust_image")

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
