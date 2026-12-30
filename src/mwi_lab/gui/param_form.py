"""Typed inputs for `ParamSpec` parameters, shared by the Algorithms page and the Workbench."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QLineEdit,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.gui.key_combo import KeyCombo
from mwi_lab.gui.widgets import add_form_row, constrain_input


def param_type(value: Any, spec: Any = None) -> str:
    """The spec's type, or the closest one for a default value without a spec."""
    if spec is not None:
        return str(spec.type)
    if isinstance(value, bool):
        return "bool"
    return "int" if isinstance(value, int) else "float" if isinstance(value, float) else "str"


def make_param_widget(ptype: str, val: Any, s: Any, on_change: Callable[..., None], min_w: int = 110) -> QWidget:
    """The input for one parameter. `on_change` is called after every edit."""
    if ptype == "bool":
        w = QCheckBox()
        w.setChecked(bool(val))
        w.stateChanged.connect(on_change)
        return w
    if ptype == "choice" and s is not None and s.choices:
        w = KeyCombo()
        w.addItems([str(c) for c in s.choices])
        if str(val) in s.choices:
            w.setCurrentText(str(val))
        constrain_input(w, min_w + 20, 200)
        w.currentIndexChanged.connect(on_change)
        return w
    if ptype == "int":
        w = QSpinBox()
        lo = int(s.min) if s is not None and s.min is not None else -10_000
        hi = int(s.max) if s is not None and s.max is not None else 1_000_000
        w.setRange(lo, hi)
        w.setValue(int(val))
        if s is not None and s.step:
            w.setSingleStep(int(s.step))
        constrain_input(w, min_w, 160)
        w.valueChanged.connect(on_change)
        return w
    if ptype == "float" and not (s is not None and s.log_scale):
        w = QDoubleSpinBox()
        lo = float(s.min) if s is not None and s.min is not None else -1e6
        hi = float(s.max) if s is not None and s.max is not None else 1e6
        w.setRange(lo, hi)
        w.setDecimals(6 if abs(float(val)) < 0.01 else 4)
        w.setSingleStep(float(s.step) if s is not None and s.step else max(abs(float(val)) * 0.1, 1e-3))
        w.setValue(float(val))
        constrain_input(w, min_w, 160)
        w.valueChanged.connect(on_change)
        return w
    # log-scale floats, optional numbers, strings, complex: free text (validated on run)
    w = QLineEdit("" if val is None else (f"{val:.4g}" if isinstance(val, float) else str(val)))
    if ptype.startswith("optional"):
        w.setPlaceholderText("auto")
    constrain_input(w, min_w, 200)
    w.textChanged.connect(on_change)
    return w


def read_param_widget(w: QWidget, ptype: str) -> Any:
    if isinstance(w, QCheckBox):
        return w.isChecked()
    if isinstance(w, QComboBox):
        return w.currentText()
    if isinstance(w, (QSpinBox, QDoubleSpinBox)):
        return w.value()
    assert isinstance(w, QLineEdit)
    txt = w.text().strip()
    if txt == "" and ptype.startswith("optional"):
        return None
    try:
        return json.loads(txt)
    except ValueError:
        return txt


class ParamForm(QWidget):
    """A form for a list of parameters. `edited` fires on a change made by the user, not on `set_params`."""

    edited = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._host = QWidget()
        self._lay.addWidget(self._host)
        self._widgets: dict[str, tuple[QWidget, str]] = {}
        self._given: dict[str, Any] = {}
        self._shown: dict[str, Any] = {}  # a value the user did not touch is returned exactly as it was given

    def set_params(
        self, values: Mapping[str, Any], specs: Sequence[Any], names: Optional[Sequence[str]] = None,
        labels: Optional[Mapping[str, str]] = None,
    ) -> None:
        """Rebuild the form for `names` (default: every value)."""
        old, self._host = self._host, QWidget()
        self._host.setObjectName("ParamFormHost")
        form = QFormLayout(self._host)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(6)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        by_name = {s.name: s for s in specs}
        self._widgets, self._given = {}, dict(values)
        for name in names if names is not None else list(values):
            s = by_name.get(name)
            ptype = param_type(values[name], s)
            w = make_param_widget(ptype, values[name], s, lambda *_: self.edited.emit(), min_w=90)
            label = (labels or {}).get(name) or (s.display_label if s is not None else name)
            add_form_row(form, label, w, s.unit if s is not None else "", s.help if s is not None else "")
            self._widgets[name] = (w, ptype)
        self._shown = {k: read_param_widget(w, t) for k, (w, t) in self._widgets.items()}
        self._lay.addWidget(self._host)
        old.hide()
        old.deleteLater()

    def values(self) -> dict[str, Any]:
        now = {k: read_param_widget(w, t) for k, (w, t) in self._widgets.items()}
        return {**self._given, **{k: v for k, v in now.items() if v != self._shown[k]}}

    def is_changed(self) -> bool:
        return any(read_param_widget(w, t) != self._shown[k] for k, (w, t) in self._widgets.items())

    def widget(self, name: str) -> QWidget:
        return self._widgets[name][0]
