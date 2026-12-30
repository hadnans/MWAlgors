"""Parameter Optimization Laboratory Panel with live convergence plot, importance, stop, and Apply."""

from __future__ import annotations

import json

from typing import Any, Callable, Optional
import numpy as np
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QSpinBox,
    QDoubleSpinBox,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.gui.words import nice_name
from mwi_lab.algorithms.registry import build_algorithm_registry
from mwi_lab.gui.key_combo import KeyCombo
from mwi_lab.gui.plotting import MarkerPlotWidget
from mwi_lab.gui.widgets import (
    constrain_input,
    make_card,
    make_danger_button,
    make_page_header,
    make_primary_button,
    make_secondary_button,
    right_aligned_row,
)


class OptimizationPanel(QWidget):
    """Run grid, random, or GP-UCB Bayesian parameter sweeps with convergence & Apply to Algorithms."""

    def __init__(
        self,
        on_run_opt: Callable[[], None],
        on_stop_opt: Optional[Callable[[], None]] = None,
        on_apply_best: Optional[Callable[[str, dict[str, Any]], None]] = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.dataset_buttons: list[QPushButton] = []
        self._on_apply_best = on_apply_best
        self._best_algo: str = ""
        self._best_params: dict[str, Any] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(8)
        root.addWidget(
            make_page_header(
                "Parameter Optimization Laboratory",
                "Try many settings of one algorithm and keep the best.",
            )
        )

        c_cfg, l_cfg = make_card("Sweep Configuration")
        f_cfg = QFormLayout()
        f_cfg.setSpacing(8)
        f_cfg.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.cb_opt_algo = KeyCombo()
        self.cb_opt_algo.addItems(["mvdr", "itdas", "cf_das", "born_tikhonov", "fista", "f_dmas"])
        self.cb_opt_algo.setToolTip("Target algorithm whose parameter values will be swept.")
        constrain_input(self.cb_opt_algo, 230, 260)

        self.cb_opt_strat = KeyCombo()
        self.cb_opt_strat.addItems(["grid", "random", "bayesian_gp"])
        self.cb_opt_strat.setToolTip("Search strategy: exhaustive grid, random sampling, or Gaussian-Process UCB.")
        constrain_input(self.cb_opt_strat, 230, 260)

        self.ed_opt_grid = QLineEdit('{"diagonal_loading": [0.005, 0.02, 0.05, 0.1, 0.25]}')
        self.ed_opt_grid.setMinimumWidth(260)
        self.ed_opt_grid.setMaximumWidth(560)
        self.ed_opt_grid.setToolTip("JSON mapping of parameter name -> list of candidate values.")

        f_cfg.addRow("Algorithm:", self.cb_opt_algo)
        f_cfg.addRow("Strategy:", self.cb_opt_strat)
        self.cb_param = QComboBox()
        self.sp_from, self.sp_to = QDoubleSpinBox(), QDoubleSpinBox()
        for box in (self.sp_from, self.sp_to):
            box.setDecimals(4)
            box.setRange(-1e9, 1e9)
            constrain_input(box, 190, 220)
        self.sp_steps = QSpinBox()
        self.sp_steps.setRange(2, 50)
        self.sp_steps.setValue(5)
        constrain_input(self.cb_param, 180, 260)
        constrain_input(self.sp_steps, 95, 110)
        f_cfg.addRow("Setting:", self.cb_param)
        f_cfg.addRow("From:", self.sp_from)
        f_cfg.addRow("To:", self.sp_to)
        f_cfg.addRow("Steps:", self.sp_steps)
        self.chk_text = QCheckBox("Type the values as text")
        self.ed_opt_grid.setVisible(False)
        self.chk_text.toggled.connect(self.ed_opt_grid.setVisible)
        f_cfg.addRow(self.chk_text, self.ed_opt_grid)
        self._specs: dict[str, Any] = {}
        self.cb_opt_algo.currentIndexChanged.connect(self._load_params)
        self.cb_param.currentIndexChanged.connect(self._load_range)
        for box in (self.sp_from, self.sp_to, self.sp_steps):
            box.valueChanged.connect(self._write_grid)
        self._load_params()
        l_cfg.addLayout(f_cfg)

        self.btn_opt = make_primary_button(
            "Run Parameter Sweep",
            "Execute sweep on background worker and find the setting with the highest peak over background. That is not proof of a target.",
            on_run_opt,
        )
        self.btn_stop = make_danger_button("Stop", "Cancel active sweep.", on_stop_opt)
        self.btn_stop.setEnabled(False)
        self.btn_apply_best = make_secondary_button(
            "Apply Best to Algorithms",
            "Send the winning parameter configuration directly to the Algorithms panel.",
            self._handle_apply_best,
        )
        self.btn_apply_best.setEnabled(False)
        self.btn_show_best = make_secondary_button("Show best picture", "Set the best values and run the algorithm once.", self._show_best)
        self.btn_show_best.setEnabled(False)
        self.dataset_buttons.append(self.btn_opt)
        l_cfg.addLayout(right_aligned_row(self.btn_stop, self.btn_apply_best, self.btn_show_best, self.btn_opt))
        root.addWidget(c_cfg)

        split = QSplitter(Qt.Orientation.Horizontal)
        c_out, l_out = make_card("Optimization Table & Parameter Importance")
        self.txt_opt_out = QPlainTextEdit()
        self.txt_opt_out.setReadOnly(True)
        l_out.addWidget(self.txt_opt_out, 1)

        c_plt, l_plt = make_card("Convergence Trace (Objective vs Trial)")
        self.plot_conv = MarkerPlotWidget(name="Optimization Convergence", x_label="Trial #", y_label="Peak over background", y_unit="dB")
        l_plt.addWidget(self.plot_conv, 1)

        split.addWidget(c_out)
        split.addWidget(c_plt)
        split.setSizes([520, 560])
        root.addWidget(split, 1)

    def show_results(self, algo_id: str, df: pd.DataFrame, best: dict[str, Any], param_keys: list[str]) -> None:
        self._best_algo = algo_id
        self._best_params = {k: best[k] for k in param_keys if k in best}
        self.btn_apply_best.setEnabled(bool(self._best_params) and self._on_apply_best is not None)
        self.btn_show_best.setEnabled(self.btn_apply_best.isEnabled() and self.run_best is not None)

        # Compute simple parameter correlation / importance
        imp_lines: list[str] = []
        if "objective_value" in df.columns and df["objective_value"].notna().sum() >= 2:
            y = pd.to_numeric(df["objective_value"], errors="coerce")
            for k in param_keys:
                if k in df.columns:
                    x = pd.to_numeric(df[k], errors="coerce")
                    if x.notna().sum() >= 2 and x.std() > 0 and y.std() > 0:
                        corr = float(x.corr(y))
                        imp_lines.append(f"  {k}: corr={corr:+.3f}")

        txt = f"Best Config ({algo_id}): {self._best_params}\n"
        if not best:
            txt = "No setting gave a valid picture, so there is no best one. The reasons are in the column error.\n"
        if imp_lines:
            txt += "Parameter Sensitivity (Pearson r with objective):\n" + "\n".join(imp_lines) + "\n"
        txt += f"\n{df.to_string(index=False)}"
        self.txt_opt_out.setPlainText(txt)

        self.plot_conv.clear_curves()
        if "objective_value" in df.columns and not df.empty:
            trials = np.arange(1, len(df) + 1, dtype=np.float64)
            vals = pd.to_numeric(df["objective_value"], errors="coerce").to_numpy(dtype=np.float64)
            best_so_far = np.maximum.accumulate(np.where(np.isfinite(vals), vals, -np.inf))
            best_so_far[~np.isfinite(best_so_far)] = np.nan  # nothing valid so far
            self.plot_conv.plot_curve(trials, vals, "Trial", color="#38BDF8")
            self.plot_conv.plot_curve(trials, best_so_far, "Best So Far", color="#22C55E", width=2.2)

    run_best: Any = None  # set by the window: run the algorithm on the Algorithms page

    def _show_best(self) -> None:
        self._handle_apply_best()
        if self.run_best is not None:
            self.run_best()

    def _load_params(self, *_: Any) -> None:
        """The numeric settings of the chosen algorithm."""
        entry = build_algorithm_registry().get(self.cb_opt_algo.currentText())
        self._specs = {s.name: s for s in (entry.params if entry else []) if s.type in ("float", "int", "optional_float")}
        self.cb_param.blockSignals(True)
        self.cb_param.clear()
        for name in self._specs:
            self.cb_param.addItem(nice_name(name), name)
        self.cb_param.blockSignals(False)
        self._load_range()

    def _load_range(self, *_: Any) -> None:
        spec = self._specs.get(self.cb_param.currentData())
        if spec is None:
            return
        value = float(spec.default) if isinstance(spec.default, (int, float)) else 0.1
        low, high = (value / 10, value * 5) if value > 0 else (0.0, 1.0)
        if spec.min is not None:
            low = max(low, spec.min)
        if spec.max is not None:
            high = min(high, spec.max)
        for box, number in ((self.sp_from, low), (self.sp_to, high)):
            box.blockSignals(True)
            box.setValue(number)
            box.blockSignals(False)
        self._write_grid()

    def _write_grid(self, *_: Any) -> None:
        spec = self._specs.get(self.cb_param.currentData())
        if spec is None:
            return
        low, high, n = self.sp_from.value(), self.sp_to.value(), self.sp_steps.value()
        spaced = np.geomspace if spec.log_scale and low > 0 and high > 0 else np.linspace
        values = spaced(low, high, n)
        out = sorted({int(round(v)) for v in values}) if spec.type == "int" else [float(f"{v:.4g}") for v in values]
        self.ed_opt_grid.setText(json.dumps({spec.name: out}))

    def _handle_apply_best(self) -> None:
        if self._on_apply_best is not None and self._best_algo:
            self._on_apply_best(self._best_algo, dict(self._best_params))
