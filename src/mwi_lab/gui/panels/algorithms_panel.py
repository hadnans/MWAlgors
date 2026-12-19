"""Manifest-Driven Algorithms & Educational Lab Panel."""

from __future__ import annotations

import json
from typing import Any, Callable, Optional
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.algorithms.registry import RegisteredAlgorithm
from mwi_lab.core.compatibility import check_algorithm_compatibility
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.gui.plotting import ImageMarkerWidget
from mwi_lab.gui.widgets import (
    constrain_input,
    make_card,
    make_danger_button,
    make_page_header,
    make_primary_button,
    make_scroll_column,
    right_aligned_row,
    safe_text,
)


class AlgorithmsPanel(QWidget):
    """Manifest-driven algorithm browser, dynamic param form, compatibility gating, cancelable execution, and 2D ImageMarkerWidget."""

    def __init__(
        self,
        on_algo_changed: Callable[[], None],
        on_run_algorithm: Callable[[], None],
        on_scale_changed: Callable[[], None],
        on_cancel_algorithm: Optional[Callable[[], None]] = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.dataset_buttons: list[QPushButton] = []
        self._on_algo_changed = on_algo_changed
        self._on_scale_changed = on_scale_changed
        self._registry: dict[str, RegisteredAlgorithm] = {}
        self._param_widgets: dict[str, QWidget] = {}
        self._syncing_params = False
        self._last_result: Optional[ReconstructionResult] = None
        self._last_gt: list[tuple[float, float]] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(8)
        root.addWidget(
            make_page_header(
                "Algorithms & Educational Lab",
                "Search & filter all 39+ registered algorithms; incompatible methods are gated with exact physical rules.",
            )
        )

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left column: Browser + Dynamic Params + Educational Panel
        left_inner = QWidget()
        left = QVBoxLayout(left_inner)
        left.setContentsMargins(0, 0, 8, 0)
        left.setSpacing(8)

        c_cfg, l_cfg = make_card("Manifest-Driven Algorithm Browser")

        filter_row = QHBoxLayout()
        self.ed_search = QLineEdit()
        self.ed_search.setPlaceholderText("Search algorithms (e.g. DMAS, MUSIC, Born)...")
        self.ed_search.textChanged.connect(self._filter_list)
        self.cb_category = QComboBox()
        self.cb_category.addItem("All Categories")
        constrain_input(self.cb_category, 140, 180)
        self.cb_category.currentIndexChanged.connect(self._filter_list)
        filter_row.addWidget(self.ed_search, 1)
        filter_row.addWidget(self.cb_category)
        l_cfg.addLayout(filter_row)

        self.lst_algos = QListWidget()
        self.lst_algos.setMaximumHeight(160)
        self.lst_algos.currentItemChanged.connect(self._on_list_selected)
        l_cfg.addWidget(self.lst_algos)

        f_cfg = QFormLayout()
        f_cfg.setSpacing(8)
        f_cfg.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.cb_algo = QComboBox()
        self.cb_algo.setMinimumWidth(220)
        self.cb_algo.setMaximumWidth(380)
        self.cb_algo.setToolTip("Select any registered algorithm (Qwen #1-#39 and extensions).")
        self.cb_algo.currentIndexChanged.connect(self._on_combo_selected)

        self.lbl_compat = QLabel("Compatibility: Load a dataset first")
        self.lbl_compat.setProperty("role", "status_pill")
        self.lbl_compat.setWordWrap(True)

        f_cfg.addRow("Selected:", self.cb_algo)
        f_cfg.addRow("Status:", self.lbl_compat)
        l_cfg.addLayout(f_cfg)

        # Dynamic manifest parameter form
        self.param_form_host = QWidget()
        self.param_form = QFormLayout(self.param_form_host)
        self.param_form.setContentsMargins(0, 4, 0, 4)
        self.param_form.setSpacing(6)
        l_cfg.addWidget(self.param_form_host)

        l_cfg.addWidget(QLabel("Parameters (JSON):"))
        self.txt_params = QPlainTextEdit("{}")
        self.txt_params.setMaximumHeight(75)
        self.txt_params.setToolTip("Editable JSON dictionary passed to the selected algorithm runner.")
        l_cfg.addWidget(self.txt_params)

        self.btn_run = make_primary_button(
            "Run Selected Algorithm",
            "Execute the chosen algorithm on a background QThreadPool worker.",
            on_run_algorithm,
        )
        self.btn_cancel = make_danger_button(
            "Cancel",
            "Request cooperative cancellation of the active algorithm task.",
            on_cancel_algorithm,
        )
        self.btn_cancel.setEnabled(False)
        self.dataset_buttons.append(self.btn_run)
        l_cfg.addLayout(right_aligned_row(self.btn_cancel, self.btn_run))
        left.addWidget(c_cfg)

        c_edu, l_edu = make_card("Educational Panel (Physics, Math, Symbols, Failure Modes)")
        self.txt_edu = QPlainTextEdit()
        self.txt_edu.setReadOnly(True)
        self.txt_edu.setMinimumHeight(140)
        l_edu.addWidget(self.txt_edu, 1)
        left.addWidget(c_edu, 1)

        # Right column: Display controls + ImageMarkerWidget + Metrics
        right_w = QWidget()
        right = QVBoxLayout(right_w)
        right.setContentsMargins(8, 0, 0, 0)
        right.setSpacing(8)

        c_img, l_img = make_card("Reconstruction Image & Line Profile Cuts")
        top_img = QHBoxLayout()
        top_img.addWidget(QLabel("Intensity Scale:"))
        self.cb_scale = QComboBox()
        self.cb_scale.addItems(["dB", "Normalized Linear [0..1]"])
        self.cb_scale.setToolTip("Switch between log-compressed dB scale and linear normalized intensity.")
        constrain_input(self.cb_scale, 150, 200)
        self.cb_scale.currentIndexChanged.connect(on_scale_changed)
        top_img.addWidget(self.cb_scale)

        top_img.addWidget(QLabel("dB Floor:"))
        self.sp_db_floor = QDoubleSpinBox()
        self.sp_db_floor.setRange(-80.0, -5.0)
        self.sp_db_floor.setSingleStep(5.0)
        self.sp_db_floor.setSuffix(" dB")
        self.sp_db_floor.setValue(-35.0)
        constrain_input(self.sp_db_floor, 90, 120)
        self.sp_db_floor.valueChanged.connect(lambda *_: self.redraw_image(self._last_result, self._last_gt))
        top_img.addWidget(self.sp_db_floor)

        top_img.addWidget(QLabel("Colormap:"))
        self.cb_cmap = QComboBox()
        self.cb_cmap.addItems(["inferno", "viridis", "plasma", "cividis", "gray"])
        constrain_input(self.cb_cmap, 100, 130)
        self.cb_cmap.currentIndexChanged.connect(lambda *_: self.redraw_image(self._last_result, self._last_gt))
        top_img.addWidget(self.cb_cmap)
        top_img.addStretch(1)
        l_img.addLayout(top_img)

        self.img_view = ImageMarkerWidget()
        l_img.addWidget(self.img_view, 1)
        right.addWidget(c_img, 1)

        c_met, l_met = make_card("Quantitative Metrics")
        self.txt_metrics = QPlainTextEdit()
        self.txt_metrics.setReadOnly(True)
        self.txt_metrics.setMaximumHeight(130)
        l_met.addWidget(self.txt_metrics)
        right.addWidget(c_met)

        splitter.addWidget(make_scroll_column(left_inner))
        splitter.addWidget(right_w)
        splitter.setSizes([500, 620])
        root.addWidget(splitter, 1)

    def populate_registry(self, registry: dict[str, RegisteredAlgorithm]) -> None:
        self._registry = registry
        self.cb_algo.blockSignals(True)
        self.cb_algo.clear()
        cats: list[str] = []
        for aid, entry in registry.items():
            qnum = f"#{entry.manifest.original_number} " if entry.manifest.original_number else ""
            self.cb_algo.addItem(safe_text(f"{aid} — {qnum}{entry.manifest.name}"), userData=aid)
            if entry.manifest.category not in cats:
                cats.append(entry.manifest.category)
        self.cb_algo.blockSignals(False)

        self.cb_category.blockSignals(True)
        self.cb_category.clear()
        self.cb_category.addItem("All Categories")
        self.cb_category.addItems(cats)
        self.cb_category.blockSignals(False)
        self._filter_list()

    def _filter_list(self) -> None:
        self.update_compatibility(None, {}) if not self._registry else None
        q = self.ed_search.text().strip().lower()
        cat = self.cb_category.currentText()
        cur_aid = self.cb_algo.currentData()

        self.lst_algos.blockSignals(True)
        self.lst_algos.clear()
        for aid, entry in self._registry.items():
            if cat != "All Categories" and entry.manifest.category != cat:
                continue
            qnum = f"#{entry.manifest.original_number} " if entry.manifest.original_number else ""
            label = f"[{entry.manifest.category}] {aid} — {qnum}{entry.manifest.name}"
            if q and q not in label.lower():
                continue
            it = QListWidgetItem(safe_text(label))
            it.setData(Qt.ItemDataRole.UserRole, aid)
            self.lst_algos.addItem(it)
            if aid == cur_aid:
                self.lst_algos.setCurrentItem(it)
        self.lst_algos.blockSignals(False)

    def update_compatibility(self, dataset: Optional[MWIDataset], context: dict[str, Any]) -> None:
        for i in range(self.lst_algos.count()):
            it = self.lst_algos.item(i)
            aid = it.data(Qt.ItemDataRole.UserRole)
            entry = self._registry.get(aid)
            if entry is None:
                continue
            if dataset is None:
                it.setForeground(QColor("#94A3B8"))
                it.setToolTip("Load a dataset to evaluate compatibility.")
                continue
            comp = check_algorithm_compatibility(entry.manifest, dataset, context=context)
            if comp.can_run:
                it.setForeground(QColor("#E6EDF5") if not comp.warnings else QColor("#F59E0B"))
                it.setToolTip("; ".join(comp.warnings) if comp.warnings else "Compatible")
            else:
                it.setForeground(QColor("#64748B"))
                it.setToolTip(f"{comp.status}: " + "; ".join(comp.reasons))

    def _on_list_selected(self, current: Optional[QListWidgetItem], _prev: Optional[QListWidgetItem]) -> None:
        if current is None:
            return
        aid = current.data(Qt.ItemDataRole.UserRole)
        idx = self.cb_algo.findData(aid)
        if idx >= 0 and idx != self.cb_algo.currentIndex():
            self.cb_algo.setCurrentIndex(idx)

    def _on_combo_selected(self) -> None:
        aid = self.cb_algo.currentData()
        for i in range(self.lst_algos.count()):
            if self.lst_algos.item(i).data(Qt.ItemDataRole.UserRole) == aid:
                self.lst_algos.blockSignals(True)
                self.lst_algos.setCurrentRow(i)
                self.lst_algos.blockSignals(False)
                break
        self._on_algo_changed()

    def build_param_form(self, default_params: dict[str, Any]) -> None:
        """Dynamically generate typed parameter inputs from the algorithm manifest."""
        while self.param_form.count():
            child = self.param_form.takeAt(0)
            if child.widget() is not None:
                child.widget().deleteLater()
        self._param_widgets.clear()

        for key, val in default_params.items():
            if isinstance(val, bool):
                w = QCheckBox()
                w.setChecked(val)
                w.stateChanged.connect(self._sync_form_to_json)
            elif isinstance(val, int):
                w = QSpinBox()
                w.setRange(-10_000, 100_000)
                w.setValue(val)
                constrain_input(w, 130, 180)
                w.valueChanged.connect(self._sync_form_to_json)
            elif isinstance(val, float):
                w = QDoubleSpinBox()
                w.setRange(-1e6, 1e6)
                w.setDecimals(5)
                w.setSingleStep(max(abs(val) * 0.1, 1e-3))
                w.setValue(val)
                constrain_input(w, 130, 180)
                w.valueChanged.connect(self._sync_form_to_json)
            else:
                w = QLineEdit(str(val))
                constrain_input(w, 130, 200)
                w.textChanged.connect(self._sync_form_to_json)
            self._param_widgets[key] = w
            self.param_form.addRow(f"{key}:", w)

    def _sync_form_to_json(self) -> None:
        if self._syncing_params:
            return
        d: dict[str, Any] = {}
        for k, w in self._param_widgets.items():
            if isinstance(w, QCheckBox):
                d[k] = w.isChecked()
            elif isinstance(w, QSpinBox):
                d[k] = w.value()
            elif isinstance(w, QDoubleSpinBox):
                d[k] = w.value()
            elif isinstance(w, QLineEdit):
                txt = w.text().strip()
                try:
                    d[k] = json.loads(txt)
                except Exception:  # noqa: BLE001
                    d[k] = txt
        self.txt_params.setPlainText(json.dumps(d, indent=2))

    def set_params_dict(self, params: dict[str, Any]) -> None:
        """Load a dict (e.g. from Optimization best-config) into both dynamic form and JSON."""
        self._syncing_params = True
        try:
            for k, val in params.items():
                w = self._param_widgets.get(k)
                if isinstance(w, QCheckBox):
                    w.setChecked(bool(val))
                elif isinstance(w, QSpinBox) and isinstance(val, (int, float)):
                    w.setValue(int(val))
                elif isinstance(w, QDoubleSpinBox) and isinstance(val, (int, float)):
                    w.setValue(float(val))
                elif isinstance(w, QLineEdit):
                    w.setText(str(val))
            self.txt_params.setPlainText(json.dumps(params, indent=2, default=str))
        finally:
            self._syncing_params = False

    def redraw_image(
        self,
        result: ReconstructionResult | None,
        ground_truth_xy: Optional[list[tuple[float, float]]] = None,
    ) -> None:
        self._last_result = result
        if ground_truth_xy is not None:
            self._last_gt = list(ground_truth_xy)
        if result is None:
            return

        floor = self.sp_db_floor.value()
        cmap = self.cb_cmap.currentText()
        pk_xy: Optional[tuple[float, float]] = None
        if isinstance(result.target_localization, dict) and "x" in result.target_localization and "y" in result.target_localization:
            pk_xy = (float(result.target_localization["x"]), float(result.target_localization["y"]))

        if "dB" in self.cb_scale.currentText() and result.normalized_image is not None:
            eps = 10.0 ** (floor / 10.0)
            arr = np.clip(10.0 * np.log10(np.maximum(result.normalized_image, eps)), floor, 0.0)
            self.img_view.set_image(
                arr, result.grid_x, result.grid_y, levels=(floor, 0.0), cmap_name=cmap,
                ground_truth_xy=self._last_gt, detected_peak_xy=pk_xy,
            )
        elif result.normalized_image is not None:
            self.img_view.set_image(
                result.normalized_image, result.grid_x, result.grid_y, levels=(0.0, 1.0), cmap_name=cmap,
                ground_truth_xy=self._last_gt, detected_peak_xy=pk_xy,
            )
