"""ML / DL Laboratory Panel with explicit leakage guards and optional-extras gating."""

from __future__ import annotations

from typing import Callable, Optional
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from mwi_lab import HAS_TORCH, HAS_XGBOOST
from mwi_lab.gui.plotting import MarkerPlotWidget
from mwi_lab.gui.widgets import (
    make_card,
    make_page_header,
    make_primary_button,
    right_aligned_row,
    safe_text,
)


class MLDLPanel(QWidget):
    """Machine Learning & Deep Learning Lab enforcing strict group-split leakage guards."""

    def __init__(self, on_run_ml: Callable[[], None], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.dataset_buttons: list[QPushButton] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(8)
        root.addWidget(
            make_page_header(
                "ML / DL Laboratory",
                "Unsupervised clustering/anomaly detection, PCA/KPCA/NMF/Wavelet features, and leakage-free GroupShuffleSplit classification.",
            )
        )

        c_cfg, l_cfg = make_card("Learning Mode & Environment Guards")
        dl_hint = (
            "PyTorch & XGBoost ready"
            if (HAS_TORCH and HAS_XGBOOST)
            else "Install extras (`pip install -e .[dl]`) or use `notebooks/Colab_Engine_Bridge.ipynb` for DL/XGBoost."
        )
        self.lbl_env = QLabel(
            f"Leakage Guard: GroupShuffleSplit enforced | PyTorch: {'Yes' if HAS_TORCH else 'No'} | "
            f"XGBoost: {'Yes' if HAS_XGBOOST else 'No'} — {dl_hint}"
        )
        self.lbl_env.setProperty("role", "status_pill")
        self.lbl_env.setWordWrap(True)
        l_cfg.addWidget(self.lbl_env)

        f_cfg = QFormLayout()
        f_cfg.setSpacing(8)
        f_cfg.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.cb_ml_mode = QComboBox()
        self.cb_ml_mode.addItems([
            "Unsupervised (IsolationForest + PCA)",
            "Unsupervised (KMeans / GMM Clustering)",
            "Feature Spectrum (PCA + KPCA + Wavelet Scattering)",
            "Supervised Demo (GroupShuffleSplit SVM / RF)",
            "Supervised XGBoost (requires xgboost extra)",
            "Deep Learning CNN/Diffusion (requires torch extra)",
        ])
        # Disable optional-extra items cleanly when dependencies are missing
        model = self.cb_ml_mode.model()
        if not HAS_XGBOOST:
            it_xgb = model.item(4)
            if it_xgb is not None:
                it_xgb.setEnabled(False)
                it_xgb.setToolTip("Install extras (`pip install -e .[dl]`) or use Colab_Engine_Bridge.ipynb")
        if not HAS_TORCH:
            it_dl = model.item(5)
            if it_dl is not None:
                it_dl.setEnabled(False)
                it_dl.setToolTip("Install extras (`pip install -e .[dl]`) or use Colab_Engine_Bridge.ipynb")

        self.cb_ml_mode.setMinimumWidth(300)
        self.cb_ml_mode.setMaximumWidth(460)
        self.cb_ml_mode.setToolTip("Select unsupervised channel analysis, feature extraction, or leakage-free supervised CV.")
        f_cfg.addRow("Learning Mode:", self.cb_ml_mode)
        l_cfg.addLayout(f_cfg)

        self.btn_ml = make_primary_button(
            "Run ML / Feature Analysis",
            "Extract channel features and run leakage-free ML/feature pipeline.",
            on_run_ml,
        )
        self.dataset_buttons.append(self.btn_ml)
        l_cfg.addLayout(right_aligned_row(self.btn_ml))
        root.addWidget(c_cfg)

        split = QSplitter(Qt.Orientation.Horizontal)
        c_out, l_out = make_card("ML / DL Output & Split Audit")
        self.txt_ml_out = QPlainTextEdit()
        self.txt_ml_out.setReadOnly(True)
        l_out.addWidget(self.txt_ml_out, 1)

        c_plt, l_plt = make_card("Feature / Variance / Score Curve")
        self.plot_ml = MarkerPlotWidget(title="ML Feature Diagnostic", x_label="Component / Channel", y_label="Value")
        l_plt.addWidget(self.plot_ml, 1)

        split.addWidget(c_out)
        split.addWidget(c_plt)
        split.setSizes([520, 560])
        root.addWidget(split, 1)

    def plot_series(self, x: np.ndarray, y: np.ndarray, name: str, title: str, x_lbl: str, y_lbl: str) -> None:
        self.plot_ml.clear_curves()
        self.plot_ml.setTitle(title)
        self.plot_ml.setLabel("bottom", x_lbl)
        self.plot_ml.setLabel("left", y_lbl)
        self.plot_ml.plot_curve(x, y, name, color="#38BDF8", width=2.0)
