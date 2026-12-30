"""'My measurement setup' card: layers, medium and target chosen from the library or typed in."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFormLayout, QGridLayout, QHeaderView, QLabel, QSpinBox, QTableWidget, QVBoxLayout, QWidget,
)

from mwi_lab.gui.key_combo import KeyCombo
from mwi_lab.gui.widgets import make_card, make_primary_button, make_secondary_button
from mwi_lab.physics.tissue import (
    ConstantModel, Layer, fresnel_coefficients, get_tissue, list_tissues, register_tissue, tissue_properties,
)

CUSTOM = "Custom value…"

#: name -> layers [(material, mm)] from the antennas inward
TEMPLATES: dict[str, list[tuple[str, float]]] = {
    "Antennas on glass, gel inside": [("glass_borosilicate", 3.0)],
    "Antennas on plastic, gel inside": [("acrylic", 3.0)],
    "Antennas directly in the medium": [],
}


def _spin(hi: float, val: float, dec: int, tip: str, lo: float = 0.0) -> QDoubleSpinBox:
    sp = QDoubleSpinBox()
    sp.setRange(lo, hi)
    sp.setDecimals(dec)
    sp.setValue(val)
    sp.setToolTip(tip)
    sp.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)  # narrow: four columns share the card
    sp.setStyleSheet("padding: 0px 1px; min-width: 0px;")
    sp.setFixedWidth(70)  # a number box must show its number
    return sp


class MaterialRow:
    """Material choice + eps_r + sigma. The numbers are editable for a custom value, else they show the library."""

    def __init__(self, material: str, eps: float = 20.0, sigma: float = 0.5) -> None:
        self.f_ref = 3e9
        self.cb = KeyCombo()
        self.cb.setMinimumWidth(90)
        self.eps = _spin(200.0, eps, 3, "Relative permittivity ε′ at the reference frequency.", lo=1.0)
        self.sigma = _spin(100.0, sigma, 4, "Conductivity σ in S/m at the reference frequency.")
        self.reload(material)
        self.cb.currentTextChanged.connect(lambda _t: self.show_values())

    def reload(self, select: Optional[str] = None) -> None:
        cur = select or self.cb.currentText()
        self.cb.blockSignals(True)
        self.cb.clear()
        self.cb.addItems([CUSTOM, *list_tissues()])
        self.cb.setCurrentText(cur)
        self.cb.blockSignals(False)
        self.show_values()

    def show_values(self) -> None:
        custom = self.cb.currentText() == CUSTOM
        self.eps.setEnabled(custom)
        self.sigma.setEnabled(custom)
        if not custom:
            p = tissue_properties(self.cb.currentText(), self.f_ref)
            if np.isfinite(p.eps_real[0]):
                self.eps.setValue(float(p.eps_real[0]))
                self.sigma.setValue(float(p.sigma_s_m[0]))

    def material(self) -> str:
        """Library name; a typed value is registered under a name that states it."""
        if self.cb.currentText() != CUSTOM:
            return self.cb.currentText()
        e, s = self.eps.value(), self.sigma.value()
        name = f"custom_er{e:g}_s{s:g}"
        register_tissue(ConstantModel(name, e, s, description="Typed in the measurement setup"), overwrite=True)
        return name


class SetupCard(QWidget):
    def __init__(
        self,
        f_ref: Callable[[], float],
        on_apply: Callable[[str, list[Layer]], None],
        on_measure: Callable[[], str],
        on_import: Callable[[], Optional[str]],
        on_checked: Callable[[str, list[Layer], str], None],
    ) -> None:
        super().__init__()
        self._f_ref, self._on_apply, self._on_measure = f_ref, on_apply, on_measure
        self._on_import, self._on_checked = on_import, on_checked
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        card, lay = make_card("My Measurement Setup")
        outer.addWidget(card)
        form = QFormLayout()
        self.cb_template = QComboBox()
        self.cb_template.addItems(list(TEMPLATES))
        self.cb_template.setToolTip("Fills the table. Every entry can be changed afterwards.")
        self.sp_count = QSpinBox()
        self.sp_count.setRange(0, 10)
        self.sp_count.setToolTip("Layers between the antennas and the imaging medium (glass, plastic, matching layer).")
        form.addRow("Setup:", self.cb_template)
        form.addRow("Layers:", self.sp_count)
        lay.addLayout(form)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Material", "ε′", "σ (S/m)", "mm"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in (1, 2, 3):  # as wide as a number box, so that every digit shows
            self.table.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeMode.Fixed)
            self.table.setColumnWidth(c, 72)
        self.table.verticalHeader().setVisible(False)
        self.table.setFixedHeight(190)
        self.table.setToolTip("From the antennas inward. The last row is the medium the image is computed in.")
        lay.addWidget(self.table)
        self.rows: list[tuple[MaterialRow, QDoubleSpinBox]] = []
        self.medium = MaterialRow(CUSTOM)
        self.table.insertRow(0)
        for c, wdg in enumerate((self.medium.cb, self.medium.eps, self.medium.sigma)):
            self.table.setCellWidget(0, c, wdg)
        tag = QLabel("medium")
        tag.setToolTip("The image is computed inside this material.")
        self.table.setCellWidget(0, 3, tag)
        self.target = KeyCombo()
        for cb in (self.cb_template, self.target):
            cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(12)
        self.target.setToolTip("Only used to predict how strongly the object should reflect. It does not change the image.")
        f2 = QFormLayout()
        f2.addRow("Object (expected):", self.target)
        lay.addLayout(f2)
        self.btn_dak = make_secondary_button(
            "Load DAK file…", "Measured permittivity of the gel over frequency (text or CSV export).", self._load)
        self.btn_measure = make_secondary_button(
            "Compare to data", "Estimate ε′ from the antenna-to-antenna signals and compare it with the medium.", self._measure)
        self.btn_check = make_secondary_button("Check", "Show the expected delays and reflections.", self.check)
        self.btn_apply = make_primary_button(
            "Apply to data", "Set the medium and correct the delay of the layers (one undo step each).", self.apply)
        grid = QGridLayout()
        for k, btn in enumerate((self.btn_dak, self.btn_measure, self.btn_check, self.btn_apply)):
            grid.addWidget(btn, k // 2, k % 2)
        lay.addLayout(grid)
        self.lbl = QLabel("")
        self.lbl.setWordWrap(True)
        lay.addWidget(self.lbl)
        self.reload_materials()
        self.target.setCurrentText("breast_tumor")
        self.sp_count.valueChanged.connect(self._set_count)
        self.cb_template.currentTextChanged.connect(self._apply_template)
        self._apply_template(self.cb_template.currentText())

    # ---- table ----
    def _set_count(self, n: int) -> None:
        while len(self.rows) > n:
            self.rows.pop()
            self.table.removeRow(len(self.rows))
        while len(self.rows) < n:
            row, mm = MaterialRow("glass_borosilicate"), _spin(1000.0, 3.0, 2, "Thickness in mm.")
            r = len(self.rows)
            self.table.insertRow(r)
            for c, wdg in enumerate((row.cb, row.eps, row.sigma, mm)):
                self.table.setCellWidget(r, c, wdg)
            self.rows.append((row, mm))

    def _apply_template(self, name: str) -> None:
        layers = TEMPLATES.get(name, [])
        self.sp_count.setValue(len(layers))
        self._set_count(len(layers))
        for (row, mm), (material, thick) in zip(self.rows, layers):
            row.cb.setCurrentText(material)
            mm.setValue(thick)

    def reload_materials(self) -> None:
        for row in [self.medium, *(r for r, _ in self.rows)]:
            row.f_ref = self._f_ref()
            row.reload()
        cur = self.target.currentText()
        self.target.clear()
        self.target.addItems(list_tissues())
        self.target.setCurrentText(cur)

    def layers(self) -> list[Layer]:
        return [Layer(row.material(), mm.value() * 1e-3) for row, mm in self.rows]

    # ---- actions ----
    def _load(self) -> None:
        name = self._on_import()
        if name:
            self.reload_materials()
            self.medium.cb.setCurrentText(name)
            m = get_tissue(name)
            lo, hi = m.valid_range_hz  # type: ignore[attr-defined]
            self.lbl.setText(f"{name}: {lo / 1e9:.3g} to {hi / 1e9:.3g} GHz. {getattr(m, 'description', '')}")

    def check(self) -> None:
        f = self._f_ref()
        medium, layers, target = self.medium.material(), self.layers(), self.target.currentText()
        p = tissue_properties(medium, f)
        if not np.isfinite(p.eps_real[0]):
            self.lbl.setText(f"{medium} has no data at {f / 1e9:.3g} GHz. Change f ref or load another file.")
            return
        lines = [
            f"At {f / 1e9:.2f} GHz the wave travels at {p.phase_velocity_m_s[0] / 1e8:.2f}e8 m/s in the medium: "
            f"wavelength {p.wavelength_m[0] * 1e3:.1f} mm, loss {p.attenuation_db_cm[0]:.2f} dB/cm."
        ]
        extra = 0.0
        for la in layers:
            v = float(tissue_properties(la.medium, f).phase_velocity_m_s[0])
            extra += 2 * la.thickness_m * (1 / v - 1 / float(p.phase_velocity_m_s[0]))
        if layers:
            lines.append(f"The layers shift every echo by {extra * 1e12:+.0f} ps compared with the medium alone.")
        g, _ = fresnel_coefficients(p.eps_complex, get_tissue(target).complex_permittivity(f), f)
        lines.append(f"{target} in this medium should reflect about {abs(g[0]) * 100:.0f} % of the field.")
        self.lbl.setText("\n".join(lines))
        self._on_checked(medium, layers, target)

    def _measure(self) -> None:
        self.lbl.setText(self._on_measure())

    def apply(self) -> None:
        self._on_apply(self.medium.material(), self.layers())
