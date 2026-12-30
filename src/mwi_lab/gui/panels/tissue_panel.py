"""Tissue and Physics panel (Feature 1).

All numbers come from ``mwi_lab.physics.tissue``; this widget only gathers inputs,
calls the engine and draws the returned arrays on MarkerPlotWidgets.
"""

from __future__ import annotations

from typing import Callable, Optional
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.gui.error_box import show_problem
from mwi_lab.gui.words import nice_name
from mwi_lab.gui.key_combo import KeyCombo
from mwi_lab.gui.paths import remember_dir, start_dir
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.gui.panels.setup_card import SetupCard
from mwi_lab.gui.plotting import MarkerPlotWidget, MarkerTableWidget
from mwi_lab.gui.state import AppState, BackgroundMedium
from mwi_lab.gui.theme import set_icon
from mwi_lab.gui.widgets import (
    constrain_input,
    make_card,
    make_page_header,
    make_primary_button,
    make_scroll_column,
    make_secondary_button,
    right_aligned_row,
)
from mwi_lab.physics.link_budget import depth_budget, exposure_check
from mwi_lab.physics.tissue import (
    ColeColeModel,
    ColeColeTerm,
    ConstantModel,
    Layer,
    MixtureModel,
    TemperatureAdjustedModel,
    get_tissue,
    layered_impulse_response,
    list_tissues,
    load_dielectric_csv,
    multilayer_reflection,
    predict_layer_echoes,
    register_tissue,
    tissue_properties,
)


def _dspin(lo: float, hi: float, val: float, dec: int = 3, step: float = 0.1, suffix: str = "", tip: str = "") -> QDoubleSpinBox:
    sp = QDoubleSpinBox()
    sp.setRange(lo, hi)
    sp.setDecimals(dec)
    sp.setSingleStep(step)
    sp.setValue(val)
    if suffix:
        sp.setSuffix(suffix)
    if tip:
        sp.setToolTip(tip)
    constrain_input(sp)
    return sp


class TissuePanel(QWidget):
    """Tissue dielectric library, derived wave quantities, layered media and background medium."""

    def __init__(
        self,
        state: AppState,
        on_use_background: Callable[[str, float], None],
        on_compensate: Callable[[float], None],
        on_apply_setup: Optional[Callable[[str, list[Layer]], None]] = None,
        on_measure_medium: Optional[Callable[[], str]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.state = state
        self._on_use_background = on_use_background
        self._on_compensate = on_compensate
        self._on_apply_setup = on_apply_setup or (lambda _m, _l: None)
        self._on_measure_medium = on_measure_medium or (lambda: "")
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(8)
        root.addWidget(make_page_header(
            "Tissue and Physics",
            "What the waves cross, and the medium around the object.",
        ))
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(make_scroll_column(self._build_controls()))
        split.addWidget(self._build_plots())
        split.setSizes([440, 900])
        root.addWidget(split, 1)
        self.dataset_buttons = [self.btn_compensate]
        state.dataset_changed.connect(self._on_dataset_changed)
        state.background_medium_changed.connect(self._on_background_changed)
        self._reload_tissue_list()
        for name in ("muscle", "fat"):
            self._select_tissue(name)
        self.replot()
        self._init_layers()

    # ------------------------------------------------------------------ UI
    def _build_controls(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 8, 0)
        lay.setSpacing(10)

        c_lib, l_lib = make_card("Tissue Library")
        self.ed_search = QLineEdit()
        self.ed_search.setPlaceholderText("Search tissues (e.g. breast, brain, bone)…")
        self.ed_search.setToolTip("Filter the tissue list by name or description.")
        self.ed_search.textChanged.connect(self._reload_tissue_list)
        self.list_tissues = QListWidget()
        self.list_tissues.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list_tissues.setMinimumHeight(170)
        self.list_tissues.setToolTip("Select one or more tissues (Ctrl/Shift-click) to overlay their spectra.")
        self.list_tissues.itemSelectionChanged.connect(self.replot)
        l_lib.addWidget(self.ed_search)
        l_lib.addWidget(self.list_tissues)
        f_band = QFormLayout()
        self.sp_fmin = _dspin(0.001, 100.0, 0.5, 3, 0.1, " GHz", "Start frequency of the plotted band.")
        self.sp_fmax = _dspin(0.002, 100.0, 10.0, 3, 0.5, " GHz", "Stop frequency of the plotted band.")
        self.sp_npts = QSpinBox()
        self.sp_npts.setRange(11, 4001)
        self.sp_npts.setValue(301)
        self.sp_npts.setToolTip("Number of frequency points.")
        constrain_input(self.sp_npts)
        self.chk_log = QCheckBox("Log-frequency axis")
        self.chk_log.setToolTip("Plot frequency on a logarithmic axis.")
        self.chk_follow = QCheckBox("Follow dataset band")
        self.chk_follow.setChecked(True)
        self.chk_follow.setToolTip("When a dataset is loaded, use its frequency band.")
        for sp in (self.sp_fmin, self.sp_fmax):
            sp.editingFinished.connect(self.replot)
        self.sp_npts.editingFinished.connect(self.replot)
        self.chk_log.toggled.connect(self.replot)
        f_band.addRow("f start:", self.sp_fmin)
        f_band.addRow("f stop:", self.sp_fmax)
        f_band.addRow("Points:", self.sp_npts)
        l_lib.addLayout(f_band)
        l_lib.addWidget(self.chk_log)
        l_lib.addWidget(self.chk_follow)
        lay.addWidget(c_lib)

        c_info, l_info = make_card("Readout at Reference Frequency")
        f_ref = QFormLayout()
        self.sp_fref = _dspin(0.001, 100.0, 3.0, 3, 0.1, " GHz", "Reference frequency for the readout table and background medium.")
        self.sp_fref.editingFinished.connect(self._update_readout)
        f_ref.addRow("f ref:", self.sp_fref)
        l_info.addLayout(f_ref)
        self.txt_readout = QPlainTextEdit()
        self.txt_readout.setReadOnly(True)
        self.txt_readout.setMinimumHeight(150)
        l_info.addWidget(self.txt_readout)
        lay.addWidget(c_info)

        c_bg, l_bg = make_card("Background Medium")
        self.lbl_bg = QLabel("Background: not set (algorithms use dataset permittivity)")
        self.lbl_bg.setWordWrap(True)
        self.lbl_bg.setProperty("role", "muted")
        self.btn_use_bg = make_primary_button(
            "Use as Background Medium",
            "Push the first selected tissue to the application state. With a dataset loaded this adds an undoable "
            "step setting εr, sigma and phase velocity at f ref; DSP distance axis, Geometry checks and "
            "Algorithms update.",
            self._use_background,
        )
        self.btn_compensate = make_secondary_button(
            "Apply Dispersion Compensation",
            "Change the loaded data so that every algorithm sees one constant wave speed: f' = v beta(f) / 2 pi, right for "
            "every distance. The frequency axis shifts slightly. Attach the empty scan first. "
            "The switch on the Algorithms page does the same without changing the data.",
            self._compensate,
        )
        self.sp_maxgain = _dspin(0.0, 80.0, 40.0, 1, 5.0, " dB", "Cap on loss-compensation gain (noise guard).")
        f_bg = QFormLayout()
        f_bg.addRow("Max loss gain:", self.sp_maxgain)
        l_bg.addWidget(self.lbl_bg)
        l_bg.addLayout(f_bg)
        l_bg.addWidget(self.btn_compensate)  # stacked: side by side they are wider than the column
        l_bg.addWidget(self.btn_use_bg)
        lay.addWidget(c_bg)

        c_cus, l_cus = make_card("Custom Tissue / Coupling Medium")
        f_cus = QFormLayout()
        self.ed_cus_name = QLineEdit("my coupling")
        self.ed_cus_name.setToolTip("Name of the custom tissue (must not clash with a built-in tissue).")
        constrain_input(self.ed_cus_name)
        self.cb_cus_kind = QComboBox()
        self.cb_cus_kind.addItems(["Constant eps + sigma", "Debye / 1-pole Cole-Cole"])
        self.cb_cus_kind.setToolTip("Constant: ε* = εr - j σ/(ω ε0). Cole-Cole: ε∞ + Δε/(1+(jωτ)^(1-α)) + σ/(jω ε0).")
        constrain_input(self.cb_cus_kind)
        self.sp_cus_eps = _dspin(1.0, 200.0, 20.0, 3, 1.0, "", "eps_r (constant) or eps_inf (Cole-Cole).")
        self.sp_cus_de = _dspin(0.0, 1e4, 30.0, 3, 1.0, "", "Dispersion strength Δε (Cole-Cole only).")
        self.sp_cus_tau = _dspin(0.01, 1e6, 10.0, 3, 1.0, " ps", "Relaxation time tau (Cole-Cole only).")
        self.sp_cus_alpha = _dspin(0.0, 0.99, 0.0, 3, 0.05, "", "Broadening alpha (0 = Debye).")
        self.sp_cus_sig = _dspin(0.0, 100.0, 0.1, 4, 0.05, " S/m", "Static (ionic) conductivity.")
        for lbl, wdg in (("Name:", self.ed_cus_name), ("Model:", self.cb_cus_kind), ("εr / ε∞:", self.sp_cus_eps),
                         ("Δε:", self.sp_cus_de), ("tau:", self.sp_cus_tau), ("alpha:", self.sp_cus_alpha),
                         ("sigma:", self.sp_cus_sig)):
            f_cus.addRow(lbl, wdg)
        l_cus.addLayout(f_cus)
        self.btn_add_custom = make_secondary_button("Add Custom", "Register the custom model in this session's library.", self._add_custom)
        self.btn_import_csv = make_secondary_button(
            "Import DAK / CSV…", "Import measured data: frequency, eps' and eps'', sigma or tan delta.", self._import_csv)
        l_cus.addLayout(right_aligned_row(self.btn_import_csv, self.btn_add_custom))
        lay.addWidget(c_cus)

        self.btn_more = make_secondary_button(" More: mixtures, temperature", "Show tools that derive a new material.")
        self.btn_more.setCheckable(True)
        set_icon(self.btn_more, "chevron-right")
        self.btn_more.toggled.connect(lambda on: set_icon(self.btn_more, "chevron-down" if on else "chevron-right"))
        lay.addLayout(right_aligned_row(self.btn_more))

        c_mix, l_mix = make_card("Mixture Rule")
        f_mix = QFormLayout()
        self.cb_mix_host, self.cb_mix_incl = KeyCombo(), KeyCombo()
        for cb, tip in ((self.cb_mix_host, "Host (matrix) medium."), (self.cb_mix_incl, "Spherical inclusion medium.")):
            cb.setToolTip(tip)
            constrain_input(cb)
        self.sp_mix_frac = _dspin(0.0, 1.0, 0.3, 3, 0.05, "", "Inclusion volume fraction f.")
        self.cb_mix_rule = QComboBox()
        self.cb_mix_rule.addItems(["maxwell_garnett", "bruggeman"])
        self.cb_mix_rule.setToolTip("Maxwell Garnett (dilute inclusions) or symmetric Bruggeman (Sihvola 1999).")
        constrain_input(self.cb_mix_rule)
        f_mix.addRow("Host:", self.cb_mix_host)
        f_mix.addRow("Inclusion:", self.cb_mix_incl)
        f_mix.addRow("Fraction:", self.sp_mix_frac)
        f_mix.addRow("Rule:", self.cb_mix_rule)
        l_mix.addLayout(f_mix)
        self.btn_add_mix = make_secondary_button("Add Mixture", "Register the mixture as a new tissue.", self._add_mixture)
        l_mix.addLayout(right_aligned_row(self.btn_add_mix))
        lay.addWidget(c_mix)

        c_tmp, l_tmp = make_card("Temperature Hook")
        f_tmp = QFormLayout()
        self.sp_temp = _dspin(0.0, 60.0, 37.0, 2, 0.5, " °C", "Tissue temperature T.")
        self.sp_c_eps = _dspin(-0.1, 0.1, 0.0, 4, 0.001, " /K", "Linear coefficient of eps' per kelvin (user input, no default).")
        self.sp_c_sig = _dspin(-0.1, 0.1, 0.0, 4, 0.001, " /K", "Linear coefficient of sigma per kelvin (user input, no default).")
        f_tmp.addRow("T:", self.sp_temp)
        f_tmp.addRow("c_eps:", self.sp_c_eps)
        f_tmp.addRow("c_sigma:", self.sp_c_sig)
        l_tmp.addLayout(f_tmp)
        self.btn_add_temp = make_secondary_button(
            "Add Temperature Copy", "eps'(T) = eps'(37 C)(1 + c_eps dT), sigma(T) = sigma(37 C)(1 + c_sigma dT).", self._add_temperature)
        l_tmp.addLayout(right_aligned_row(self.btn_add_temp))
        lay.addWidget(c_tmp)
        for card in (c_mix, c_tmp):
            card.setVisible(False)
            self.btn_more.toggled.connect(card.setVisible)
        self.setup = SetupCard(
            lambda: self.sp_fref.value() * 1e9, self._on_apply_setup, self._on_measure_medium,
            self._import_csv, self._show_setup_layers)
        lay.addStretch(1)
        return w

    def _build_plots(self) -> QWidget:
        self.tabs = QTabWidget()
        spec = QWidget()
        g = QGridLayout(spec)
        g.setContentsMargins(4, 4, 4, 4)
        self.plot_eps = MarkerPlotWidget(title="Permittivity", x_label="Frequency", x_unit="Hz", y_label="ε′")
        self.plot_sigma = MarkerPlotWidget(title="Conductivity", x_label="Frequency", x_unit="Hz", y_label="σ", y_unit="S/m")
        self.plot_tand = MarkerPlotWidget(title="Loss tangent", x_label="Frequency", x_unit="Hz", y_label="tan δ")
        self.plot_len = MarkerPlotWidget(title="λ and depth", x_label="Frequency", x_unit="Hz",
                                         y_label="Length", y_unit="m")
        self.spectra_plots = [self.plot_eps, self.plot_sigma, self.plot_tand, self.plot_len]
        for i, p in enumerate(self.spectra_plots):
            p.setMinimumHeight(190)  # the page scrolls before the legend covers the curves
            g.addWidget(p, i // 2, i % 2)
        self.tbl_markers = MarkerTableWidget()
        for p, n in zip(self.spectra_plots, ("eps'", "sigma", "tan d", "length")):
            self.tbl_markers.track(p, n)
        self.tbl_markers.setMaximumHeight(140)
        g.addWidget(self.tbl_markers, 2, 0, 1, 2)
        self.btn_markers = make_secondary_button("Add Marker to All", "Drop a cursor at f ref on every spectrum plot.", self._markers_at_fref)
        g.addLayout(right_aligned_row(self.btn_markers), 3, 0, 1, 2)
        page = QWidget()
        lp = QVBoxLayout(page)
        lp.addWidget(self.setup)
        lp.addStretch(1)
        self.tabs.addTab(make_scroll_column(page), "My Setup")
        self.tabs.addTab(spec, "Dielectric Spectra")
        self.tabs.addTab(self._build_layers_tab(), "Layered Media")
        self.tabs.addTab(self._build_depth_tab(), "How Deep")
        return self.tabs

    def _build_layers_tab(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        f = QFormLayout()
        self.cb_incident, self.cb_substrate = KeyCombo(), KeyCombo()
        self.cb_incident.setToolTip("Semi-infinite medium the wave arrives from (antenna side).")
        self.cb_substrate.setToolTip("Semi-infinite medium behind the last layer.")
        self.sp_angle = _dspin(0.0, 89.0, 0.0, 1, 5.0, " °", "Angle of incidence in the incident medium.")
        self.cb_pol = QComboBox()
        self.cb_pol.addItems(["TE", "TM"])
        self.cb_pol.setToolTip("TE (s) or TM (p); tangential-E reflection coefficient.")
        for wdg in (self.cb_incident, self.cb_substrate, self.cb_pol):
            constrain_input(wdg)
        f.addRow("Incident:", self.cb_incident)
        f.addRow("Substrate:", self.cb_substrate)
        f.addRow("Angle:", self.sp_angle)
        f.addRow("Polarization:", self.cb_pol)
        ll.addLayout(f)
        self.tbl_layers = QTableWidget(0, 2)
        self.tbl_layers.setHorizontalHeaderLabels(["Tissue", "mm"])
        self.tbl_layers.horizontalHeaderItem(1).setToolTip("Thickness in mm.")
        self.tbl_layers.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_layers.setToolTip("Layers from the incident side inward.")
        ll.addWidget(self.tbl_layers, 1)
        self.btn_add_layer = make_secondary_button("Add Layer", "Append a layer.", lambda: self.add_layer("fat", 10.0))
        self.btn_del_layer = make_secondary_button("Remove Layer", "Remove the selected (or last) layer.", self._remove_layer)
        self.btn_calc_layers = make_primary_button("Compute", "Compute reflection coefficient and echo prediction.", self.compute_layers)
        ll.addLayout(right_aligned_row(self.btn_add_layer, self.btn_del_layer, self.btn_calc_layers))
        self.txt_echo = QPlainTextEdit()
        self.txt_echo.setReadOnly(True)
        self.txt_echo.setMinimumHeight(120)
        ll.addWidget(self.txt_echo)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        self.plot_gamma = MarkerPlotWidget(title="Reflection", x_label="Frequency", x_unit="Hz", y_label="|Γ|", y_unit="dB")
        self.plot_gamma_ph = MarkerPlotWidget(title="Phase", x_label="Frequency", x_unit="Hz", y_label="Phase", y_unit="deg")
        self.plot_echo = MarkerPlotWidget(title="Echo", x_label="Time", x_unit="s", y_label="r(t)")
        for p in (self.plot_gamma, self.plot_gamma_ph, self.plot_echo):
            p.setMinimumHeight(170)
            rl.addWidget(p)
        sp = QSplitter(Qt.Orientation.Horizontal)
        sp.addWidget(left)
        sp.addWidget(right)
        sp.setSizes([330, 600])
        lay.addWidget(sp)
        return w

    def _build_depth_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        form = QFormLayout()
        self.sp_gap = _dspin(1.0, 500.0, 20.0, 1, 5.0, " mm", "Distance from the antenna to the first layer, in the incident medium.")
        self.sp_tx = _dspin(-60.0, 40.0, 0.0, 1, 1.0, " dBm", "Power sent into the antenna.")
        self.sp_noise = _dspin(-150.0, 0.0, -80.0, 1, 5.0, " dBm", "Noise floor of your receiver.")
        self.sp_target = _dspin(-80.0, 0.0, -40.0, 1, 5.0, " dBsm", "Radar cross section of the target (rule of thumb).")
        form.addRow("Antenna to surface:", self.sp_gap)
        form.addRow("Transmit power:", self.sp_tx)
        form.addRow("Noise floor:", self.sp_noise)
        form.addRow("Target size:", self.sp_target)
        lay.addLayout(form)
        self.btn_depth = make_primary_button("Compute", "Uses the layers of the tab Layered Media.", self.compute_depth)
        lay.addLayout(right_aligned_row(self.btn_depth))
        self.plot_depth = MarkerPlotWidget(title="Deepest place with 10 dB left", x_label="Frequency", x_unit="Hz",
                                           y_label="Depth", y_unit="m")
        self.plot_depth.setMinimumHeight(220)
        lay.addWidget(self.plot_depth, 1)
        self.lbl_depth = QLabel("Press Compute.")
        self.lbl_depth.setWordWrap(True)
        lay.addWidget(self.lbl_depth)
        return w

    def compute_depth(self) -> None:
        f = self.frequencies()
        stack = [Layer(self.cb_incident.currentText(), self.sp_gap.value() * 1e-3), *self.layers(),
                 Layer(self.cb_substrate.currentText(), 1.0)]
        budget = depth_budget(stack, f, self.sp_tx.value(), self.sp_noise.value(), self.sp_target.value())
        self.plot_depth.clear_curves()
        self.plot_depth.plot_curve(f, budget.deepest_m, "deepest")
        best = int(np.argmax(budget.deepest_m))
        seen = (f"Deepest: {budget.deepest_m[best] * 1e3:.0f} mm from the antenna at {f[best] / 1e9:.2f} GHz."
                if budget.deepest_m[best] > 0 else "No depth has 10 dB left. Raise the power or lower the noise.")
        self.lbl_depth.setText(f"{seen} Plane waves, flat layers, estimate only.\n{exposure_check(self.sp_tx.value())['text']}")

    # ------------------------------------------------------------- helpers
    def frequencies(self) -> np.ndarray:
        f0, f1 = sorted((self.sp_fmin.value(), self.sp_fmax.value()))
        if f1 <= f0:
            f1 = f0 * 1.01
        n = self.sp_npts.value()
        if self.chk_log.isChecked():
            return np.logspace(np.log10(f0 * 1e9), np.log10(f1 * 1e9), n)
        return np.linspace(f0 * 1e9, f1 * 1e9, n)

    def selected_tissues(self) -> list[str]:
        return [it.data(Qt.ItemDataRole.UserRole) for it in self.list_tissues.selectedItems()]

    def _reload_tissue_list(self) -> None:
        q = self.ed_search.text().strip().lower() if hasattr(self, "ed_search") else ""
        sel = set(self.selected_tissues()) if hasattr(self, "list_tissues") else set()
        self.list_tissues.blockSignals(True)
        self.list_tissues.clear()
        for name in list_tissues():
            m = get_tissue(name)
            desc = getattr(m, "description", "")
            if q and q not in name.lower() and q not in desc.lower():
                continue
            it = QListWidgetItem(nice_name(name))
            it.setData(Qt.ItemDataRole.UserRole, name)
            it.setToolTip(f"{desc}\n{getattr(m, 'citation', '')}")
            self.list_tissues.addItem(it)
            it.setSelected(name in sel)
        self.list_tissues.blockSignals(False)
        names = list_tissues()
        for cb in [getattr(self, a, None) for a in ("cb_mix_host", "cb_mix_incl", "cb_incident", "cb_substrate")]:
            if cb is None:
                continue
            cur = cb.currentText()
            cb.blockSignals(True)
            cb.clear()
            cb.addItems(names)
            if cur in names:
                cb.setCurrentText(cur)
            cb.blockSignals(False)

    # -------------------------------------------------------------- spectra
    def replot(self) -> None:
        f = self.frequencies()
        for p in self.spectra_plots:
            p.clear_curves()
            p.set_log_x(self.chk_log.isChecked())
        warns: list[str] = []
        for name in self.selected_tissues():
            pr = tissue_properties(name, f)
            warns.extend(pr.warnings)
            self.plot_eps.plot_curve(f, pr.eps_real, name)
            self.plot_sigma.plot_curve(f, pr.sigma_s_m, name)
            self.plot_tand.plot_curve(f, pr.loss_tangent, name)
            self.plot_len.plot_curve(f, pr.wavelength_m, f"{name} lambda")
            self.plot_len.plot_curve(f, np.minimum(pr.penetration_depth_m, 10.0), f"{name} 1/alpha",
                                     style=Qt.PenStyle.DashLine)
        self._warnings = warns
        self._update_readout()

    def _update_readout(self) -> None:
        fr = self.sp_fref.value() * 1e9
        lines = [f"f ref = {fr/1e9:.3f} GHz"]
        for name in self.selected_tissues():
            p = tissue_properties(name, fr)
            m = get_tissue(name)
            lines.append(
                f"\n{name}: eps' {p.eps_real[0]:.3f} | eps'' {p.eps_imag[0]:.3f} | sigma {p.sigma_s_m[0]:.4f} S/m\n"
                f"  v {p.phase_velocity_m_s[0]/1e8:.4f}e8 m/s | lambda {p.wavelength_m[0]*100:.3f} cm | "
                f"atten {p.attenuation_db_cm[0]:.3f} dB/cm | 1/alpha {min(p.penetration_depth_m[0], 1e3)*100:.2f} cm\n"
                f"  Source: {getattr(m, 'citation', '')}"
            )
            lines.extend(f"  ⚠ {w}" for w in p.warnings)
        self.txt_readout.setPlainText("\n".join(lines))

    def _markers_at_fref(self) -> None:
        for p in self.spectra_plots:
            p.add_marker(self.sp_fref.value() * 1e9)

    # ------------------------------------------------------- library edits
    def _add_custom(self) -> None:
        name = self.ed_cus_name.text().strip()
        if not name:
            return
        try:
            if self.cb_cus_kind.currentIndex() == 0:
                m = ConstantModel(name, self.sp_cus_eps.value(), self.sp_cus_sig.value(), description="Custom constant medium")
            else:
                m = ColeColeModel(
                    name, self.sp_cus_eps.value(),
                    (ColeColeTerm(self.sp_cus_de.value(), self.sp_cus_tau.value() * 1e-12, self.sp_cus_alpha.value()),),
                    sigma_i=self.sp_cus_sig.value(), citation="user-defined", description="Custom Cole-Cole medium",
                    valid_range_hz=(1e6, 100e9),
                )
            register_tissue(m, overwrite=False)
        except ValueError as exc:
            show_problem(self, "Custom Tissue", str(exc))
            return
        self._after_library_change(name)

    def _import_csv(self, path: Optional[str] = None) -> Optional[str]:
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Import Measured Permittivity", start_dir("open"),
                "Measured permittivity (*.csv *.txt *.prn *.dat *.tsv);;All files (*)")
            remember_dir("open", path)
        if not path:
            return None
        try:
            m = load_dielectric_csv(path)
        except Exception as exc:  # noqa: BLE001 - shown to the user
            show_problem(self, "Import Measured Permittivity", str(exc))
            return None
        self._after_library_change(m.name)
        return m.name

    def _show_setup_layers(self, medium: str, layers: list[Layer], target: str) -> None:
        """Copy the setup to the Layered Media tab, which predicts the echoes."""
        self._reload_tissue_list()
        self.cb_incident.setCurrentText("air")
        self.cb_substrate.setCurrentText(medium)
        self.tbl_layers.setRowCount(0)
        for la in layers:
            self.add_layer(str(la.medium), la.thickness_m * 1e3)
        self.compute_layers()

    def _add_mixture(self) -> None:
        host, incl = self.cb_mix_host.currentText(), self.cb_mix_incl.currentText()
        frac, rule = self.sp_mix_frac.value(), self.cb_mix_rule.currentText()
        name = f"mix_{host}_{incl}_{frac:.2f}_{'mg' if rule == 'maxwell_garnett' else 'br'}"
        register_tissue(MixtureModel(name, get_tissue(host), get_tissue(incl), frac, rule,  # type: ignore[arg-type]
                                     description=f"{rule}: {frac:.2f} {incl} in {host}"), overwrite=True)
        self._after_library_change(name)

    def _add_temperature(self) -> None:
        sel = self.selected_tissues()
        if not sel:
            return
        base = sel[0]
        t = self.sp_temp.value()
        name = f"{base}_T{t:.1f}C"
        register_tissue(TemperatureAdjustedModel(name, get_tissue(base), t, 37.0, self.sp_c_eps.value(), self.sp_c_sig.value(),
                                                 description=f"{base} at {t:.1f} C (linear hook)"), overwrite=True)
        self._after_library_change(name)

    def _select_tissue(self, key: str) -> None:
        for i in range(self.list_tissues.count()):
            if self.list_tissues.item(i).data(Qt.ItemDataRole.UserRole) == key:
                self.list_tissues.item(i).setSelected(True)

    def _after_library_change(self, select: str) -> None:
        self.ed_search.clear()
        self._reload_tissue_list()
        self.setup.reload_materials()
        self._select_tissue(select)
        self.replot()

    # ------------------------------------------------------ background medium
    def _use_background(self) -> None:
        sel = self.selected_tissues()
        if not sel:
            QMessageBox.information(self, "Background Medium", "Select a tissue first.")
            return
        self._on_use_background(sel[0], self.sp_fref.value() * 1e9)

    def _compensate(self) -> None:
        self._on_compensate(self.sp_maxgain.value())

    def _on_background_changed(self, m: Optional[BackgroundMedium]) -> None:
        if m is None:
            self.lbl_bg.setText("Background: not set (algorithms use dataset permittivity)")
            return
        self.lbl_bg.setText(
            f"Background: {m.name} @ {m.f_ref_hz/1e9:.3f} GHz — eps' {m.eps_r:.2f}, sigma {m.sigma_s_m:.3f} S/m, "
            f"v {m.velocity_m_s/1e8:.4f}e8 m/s"
        )

    def _on_dataset_changed(self, ds: Optional[MWIDataset]) -> None:
        if ds is None or ds.frequencies is None or ds.frequencies.size < 2 or not self.chk_follow.isChecked():
            return
        f0, f1 = float(ds.frequencies[0]) / 1e9, float(ds.frequencies[-1]) / 1e9
        if abs(f0 - self.sp_fmin.value()) < 1e-9 and abs(f1 - self.sp_fmax.value()) < 1e-9:
            return
        self.sp_fmin.setValue(max(f0, 0.001))
        self.sp_fmax.setValue(f1)
        self.sp_fref.setValue(0.5 * (f0 + f1))
        self.setup.reload_materials()
        self.replot()

    # ------------------------------------------------------------- layers
    def _init_layers(self) -> None:
        self.cb_incident.setCurrentText("air")
        self.cb_substrate.setCurrentText("muscle")
        self.add_layer("skin_wet", 2.0)
        self.add_layer("fat", 15.0)
        self.compute_layers()

    def add_layer(self, tissue: str, thickness_mm: float) -> None:
        r = self.tbl_layers.rowCount()
        self.tbl_layers.insertRow(r)
        cb = KeyCombo()
        cb.addItems(list_tissues())
        cb.setCurrentText(tissue)
        self.tbl_layers.setCellWidget(r, 0, cb)
        sp = _dspin(0.0, 1000.0, thickness_mm, 3, 0.5, "")
        self.tbl_layers.setCellWidget(r, 1, sp)

    def _remove_layer(self) -> None:
        r = self.tbl_layers.currentRow()
        if r < 0:
            r = self.tbl_layers.rowCount() - 1
        if r >= 0:
            self.tbl_layers.removeRow(r)

    def layers(self) -> list[Layer]:
        out: list[Layer] = []
        for r in range(self.tbl_layers.rowCount()):
            cb = self.tbl_layers.cellWidget(r, 0)
            sp = self.tbl_layers.cellWidget(r, 1)
            out.append(Layer(cb.currentText(), sp.value() * 1e-3))  # type: ignore[union-attr]
        return out

    def compute_layers(self) -> None:
        f = self.frequencies()
        inc, sub, layers = self.cb_incident.currentText(), self.cb_substrate.currentText(), self.layers()
        g = multilayer_reflection(inc, layers, sub, f, np.deg2rad(self.sp_angle.value()), self.cb_pol.currentText())  # type: ignore[arg-type]
        self.plot_gamma.clear_curves()
        self.plot_gamma_ph.clear_curves()
        self.plot_gamma.plot_curve(f, 20 * np.log10(np.maximum(np.abs(g), 1e-12)), "|Gamma|")
        self.plot_gamma_ph.plot_curve(f, np.degrees(np.angle(g)), "angle")
        t, r = layered_impulse_response(inc, layers, sub, float(f[0]), float(f[-1]), n_time=4096)
        rows = predict_layer_echoes(inc, layers, sub, self.sp_fref.value() * 1e9)
        t_max = max(2.5 * max((float(rw["time_s"]) for rw in rows), default=0.0), 2e-9)
        keep = t <= t_max
        self.plot_echo.clear_curves()
        self.plot_echo.plot_curve(t[keep], r[keep], "r(t)")
        self.plot_echo.plot_curve(t[keep], np.abs(r[keep]), "|r(t)|", style=Qt.PenStyle.DotLine)
        self.plot_echo.remove_markers()
        for rw in rows:
            self.plot_echo.add_marker(float(rw["time_s"]))
        self.last_echoes = rows
        self.txt_echo.setPlainText(
            "First-order echoes (normal incidence, f ref):\n"
            + "\n".join(f"  {rw['interface']}: t = {float(rw['time_s'])*1e9:.3f} ns, |A| = {float(rw['amplitude']):.3f} "
                        f"({float(rw['amplitude_db']):.1f} dB)" for rw in rows)
            + "\nMultiple reflections are included in r(t) but not in this table."
        )
