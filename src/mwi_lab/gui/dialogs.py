"""Calibration, welcome, shortcuts, file pairs, CSV columns and About dialogs."""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import skrf as rf
from PySide6 import __version__ as PYSIDE_VERSION
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from mwi_lab import C0, __version__
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.gui.dialog_kit import Notice, dialog_buttons, dialog_card, dialog_head, key_caps
from mwi_lab.gui.import_dialog import PairTable, coverage
from mwi_lab.gui.paths import remember_dir, start_dir
from mwi_lab.gui.shell.actions import ActionRegistry
from mwi_lab.gui.theme import color, icon
from mwi_lab.gui.widgets import constrain_input, make_secondary_button
from mwi_lab.io.loader import CSVColumnMapping
from mwi_lab.io.scan_folder import suggested_antennas
from mwi_lab.preprocessing.calibration import (
    apply_2x_thru_deembedding,
    apply_afr_deembedding,
    apply_reference_plane_extension,
    apply_sol_1port_calibration,
    apply_solt_calibration,
    apply_trl_calibration,
    standard_on_grid,
)


# ------------------------------------------------------------------ calibration
class StandardField(QWidget):
    """One measured standard: its file, and at once whether that file fits the scan."""

    changed = Signal()

    def __init__(self, caption: str, frequencies: np.ndarray, ports: int, optional: bool = False) -> None:
        super().__init__()
        self._caption, self._f, self._ports, self.optional = caption, frequencies, ports, optional
        self.network: Optional[rf.Network] = None
        self.problem = ""
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.edit = QLineEdit()
        self.edit.setPlaceholderText("Optional" if optional else "Touchstone file")
        self.edit.textChanged.connect(self._read)
        row.addWidget(self.edit, 1)
        row.addWidget(make_secondary_button("Browse...", slot=self._pick))
        lay.addLayout(row)
        self.note = QLabel("")
        self.note.setProperty("role", "caption")
        self.note.setWordWrap(True)
        lay.addWidget(self.note)

    def _pick(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, self._caption, start_dir("open"), "Touchstone (*.s1p *.s2p *.s*p);;All (*)"
        )
        remember_dir("open", path)
        if path:
            self.edit.setText(path)

    def _read(self) -> None:
        self.network, self.problem, note = None, "", ""
        text = self.edit.text().strip().strip('"')
        if text:
            try:
                if not Path(text).is_file():
                    raise ValueError("There is no such file.")
                net = rf.Network(text)
                if net.nports < self._ports:
                    raise ValueError(f"This file has {net.nports} port, {self._ports} are needed.")
                self.network = standard_on_grid(net, self._f)
                note = f"{net.f.size} points, {net.f[0] / 1e9:.4g} to {net.f[-1] / 1e9:.4g} GHz"
                if self.network is not net:
                    note += ", converted to the points of the scan"
            except Exception as exc:  # noqa: BLE001 - any unreadable file ends up as a line under the field
                self.problem = str(exc) or type(exc).__name__
        self.note.setText(self.problem or note)
        self.note.setProperty("severity", "error" if self.problem else "success" if note else "")
        self.note.style().unpolish(self.note)
        self.note.style().polish(self.note)
        self.changed.emit()

    def ready(self) -> bool:
        return not self.problem and (self.optional or self.network is not None)


#: id, name in the list, icon, what it does, what it needs
_METHODS = (
    ("plane", "Known delay", "sliders", "Takes out the delay of a cable or adapter that you know.",
     "Only the delay; no files."),
    ("solt", "SOLT (two ports)", "link-2", "Moves the measurement to the ends of the cables. The usual choice for coaxial cables.",
     "A short, an open, a load and a thru, measured with the same cables."),
    ("trl", "TRL (two ports)", "git-branch", "For boards, probes and waveguides, where a good load is hard to make.",
     "A thru, a reflect (short or open) and a line about a quarter wavelength longer than the thru."),
    ("fixture", "Fixture removal", "layers", "Takes the fixture or the adapters out of the measurement.",
     "The fixture measured against its own mirror image (2x-Thru), or the time in which the object answers."),
    ("sol1", "SOL (one port)", "crosshair", "Corrects the reflection of each antenna (S11, S22, …) and leaves the rest as it is.",
     "A short, an open and a load."),
)
_FIRST_METHOD = {"solt": 1, "trl": 2, "2x_thru": 3, "afr": 3, "sol_1port": 4}


class CalibrationDialog(QDialog):
    """VNA calibration with measured standards. Every file is checked before anything can be applied."""

    def __init__(
        self,
        dataset: MWIDataset,
        on_calibrated: Callable[[MWIDataset], None],
        parent: Optional[QWidget] = None,
        initial_tab: Optional[str] = None,
    ) -> None:
        super().__init__(parent)
        self.dataset = dataset
        self.on_calibrated = on_calibrated
        self._f = np.asarray(dataset.frequencies if dataset.frequencies is not None else [], dtype=np.float64)
        self.setWindowTitle("Calibrate with measured standards")
        self.resize(780, 470)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(12)
        span = f"The scan runs from {self._f[0] / 1e9:.4g} to {self._f[-1] / 1e9:.4g} GHz." if self._f.size else ""
        lay.addWidget(dialog_head(
            "sliders", "Calibrate with measured standards",
            f"{span} The standards must cover this band and use the same cables. No standards? "
            "The Clean and calibrate tab works with the empty scan instead.",
        ))

        body = QHBoxLayout()
        body.setSpacing(12)
        self.lst = QListWidget()
        self.lst.setObjectName("MethodList")
        self.lst.setFixedWidth(184)
        self.lst.setIconSize(QSize(17, 17))
        for _id, name, icon_name, _what, _needs in _METHODS:
            self.lst.addItem(QListWidgetItem(icon(icon_name, "text_muted"), name))
        body.addWidget(self.lst)
        self.tabs = QTabWidget()
        self.tabs.tabBar().hide()  # the list on the left takes its place
        self.tabs.setObjectName("CalibrationPages")
        body.addWidget(self.tabs, 1)
        lay.addLayout(body, 1)

        self._fields: list[list[StandardField]] = []
        self._build_plane()
        self._build_solt()
        self._build_trl()
        self._build_fixture()
        self._build_sol_1port()

        self.notice = Notice(keep_space=True)
        lay.addWidget(self.notice)
        buttons, self.btn_apply = dialog_buttons(self, "Apply", "Close", self._apply)
        lay.addWidget(buttons)

        self.lst.currentRowChanged.connect(self._show_method)
        self.lst.setCurrentRow(_FIRST_METHOD.get(initial_tab or "", 0))

    # ---- pages ----
    def _page(self, index: int) -> QFormLayout:
        _id, name, _icon, what, needs = _METHODS[index]
        card, v = dialog_card(name)
        lbl_what = QLabel(what)
        lbl_what.setWordWrap(True)
        v.addWidget(lbl_what)
        lbl_needs = QLabel(f"You need: {needs[0].lower()}{needs[1:]}")
        lbl_needs.setProperty("role", "muted")
        lbl_needs.setWordWrap(True)
        v.addWidget(lbl_needs)
        form = QFormLayout()
        form.setContentsMargins(0, 6, 0, 0)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(6)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
        v.addLayout(form)
        v.addStretch(1)
        self.tabs.addTab(card, name)
        self._fields.append([])
        return form

    def _standard(self, form: QFormLayout, label: str, ports: int, optional: bool = False) -> StandardField:
        field = StandardField(f"Measured {label.lower()}", self._f, ports, optional)
        field.changed.connect(self._check)
        form.addRow(f"{label}:", field)
        self._fields[-1].append(field)
        return field

    def _spin(self, low: float, high: float, value: float, unit: str) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setDecimals(2)
        spin.setValue(value)
        spin.setSuffix(f" {unit}")
        constrain_input(spin, 120, 160)
        return spin

    def _build_plane(self) -> None:
        form = self._page(0)
        self.sp_delay = self._spin(-10_000.0, 10_000.0, 100.0, "ps")
        self.lbl_delay = QLabel()
        self.lbl_delay.setProperty("role", "caption")
        form.addRow("Total delay:", self.sp_delay)
        form.addRow("", self.lbl_delay)
        self.sp_delay.valueChanged.connect(self._say_delay)
        self._say_delay()

    def _say_delay(self) -> None:
        ps = self.sp_delay.value()
        mm = abs(ps) * 1e-12 * C0 * 1e3
        way = "earlier" if ps >= 0 else "later"
        self.lbl_delay.setText(f"Echoes move {abs(ps):.4g} ps {way}: {mm:.1f} mm of air, or {0.7 * mm:.1f} mm of common coaxial cable.")

    def _build_solt(self) -> None:
        form = self._page(1)
        self._short, self._open = self._standard(form, "Short", 2), self._standard(form, "Open", 2)
        self._load, self._thru = self._standard(form, "Load", 2), self._standard(form, "Thru", 2, optional=True)
        self._thru.edit.setPlaceholderText("Needed unless the ports are already ideal")
        self.ed_short, self.ed_open, self.ed_load, self.ed_thru = (
            f.edit for f in (self._short, self._open, self._load, self._thru)
        )

    def _build_trl(self) -> None:
        form = self._page(2)
        self._trl_t, self._trl_r = self._standard(form, "Thru", 2), self._standard(form, "Reflect", 2)
        self._trl_l = self._standard(form, "Line", 2)
        self.ed_trl_t, self.ed_trl_r, self.ed_trl_l = self._trl_t.edit, self._trl_r.edit, self._trl_l.edit

    def _build_fixture(self) -> None:
        form = self._page(3)
        self.cb_fixture = QComboBox()
        self.cb_fixture.addItem("With a 2x-Thru measurement", "2x")
        self.cb_fixture.addItem("Without: keep only a time interval (AFR)", "afr")
        form.addRow("Method:", self.cb_fixture)
        self._two = self._standard(form, "2x-Thru", 2)
        self.ed_2x = self._two.edit
        self.sp_z0 = self._spin(1.0, 500.0, 50.0, "Ω")
        form.addRow("Impedance:", self.sp_z0)
        self.sp_afr0 = self._spin(0.0, 100.0, 0.2, "ns")
        form.addRow("Keep from:", self.sp_afr0)
        self.sp_afr1 = self._spin(0.0, 100.0, 3.0, "ns")
        form.addRow("Keep until:", self.sp_afr1)
        self._fixture_form = form
        self.cb_fixture.currentIndexChanged.connect(lambda *_: self._show_fixture())
        for spin in (self.sp_afr0, self.sp_afr1):
            spin.valueChanged.connect(lambda *_: self._check())

    def _build_sol_1port(self) -> None:
        form = self._page(4)
        self._sol_s, self._sol_o = self._standard(form, "Short", 1), self._standard(form, "Open", 1)
        self._sol_l = self._standard(form, "Load", 1)
        self.ed_sol1_s, self.ed_sol1_o, self.ed_sol1_l = self._sol_s.edit, self._sol_o.edit, self._sol_l.edit

    # ---- state ----
    def _show_method(self, row: int) -> None:
        self.tabs.setCurrentIndex(row)
        self.notice.say("info", "")
        self._show_fixture()

    def _show_fixture(self) -> None:
        by_time = self.cb_fixture.currentData() == "afr"
        for w, shown in ((self._two, not by_time), (self.sp_z0, not by_time), (self.sp_afr0, by_time), (self.sp_afr1, by_time)):
            self._fixture_form.setRowVisible(w, shown)
        self._check()

    def _check(self) -> None:
        """Say what is missing or does not fit; Apply waits until everything does."""
        if not hasattr(self, "btn_apply"):
            return
        row = self.tabs.currentIndex()
        fields = self._fields[row]
        if row == 3 and self.cb_fixture.currentData() == "afr":
            fields = []
            if self.sp_afr1.value() <= self.sp_afr0.value():
                self.notice.say("error", "The interval must end later than it starts.")
                self.btn_apply.setEnabled(False)
                return
        self.notice.say("info", "")
        self.btn_apply.setEnabled(all(f.ready() for f in fields))

    # ---- apply ----
    def _apply(self) -> None:
        by_time = self.cb_fixture.currentData() == "afr"
        (self._run_ref_plane, self._run_solt, self._run_trl, self._run_afr if by_time else self._run_2x_thru,
         self._run_sol_1port)[self.tabs.currentIndex()]()

    def _finish(self, make: Callable[[], MWIDataset]) -> None:
        """Run one method; a reason why it cannot work stays on screen with the filled-in files."""
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            out = make()
        except Exception as exc:  # noqa: BLE001
            self.notice.say("error", str(exc) or type(exc).__name__)
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.on_calibrated(out)
        self.accept()

    @staticmethod
    def _net(field: StandardField) -> rf.Network:
        if field.network is None:
            raise ValueError(field.problem or f"Choose the file of the {field._caption.lower()}.")
        return field.network

    def _run_ref_plane(self) -> None:
        self._finish(lambda: apply_reference_plane_extension(self.dataset, self.sp_delay.value() * 1e-12))

    def _run_sol_1port(self) -> None:
        self._finish(lambda: apply_sol_1port_calibration(
            self.dataset, measured_short=self._net(self._sol_s), measured_open=self._net(self._sol_o),
            measured_load=self._net(self._sol_l),
        ))

    def _run_solt(self) -> None:
        self._finish(lambda: apply_solt_calibration(
            self.dataset, self._net(self._short), self._net(self._open), self._net(self._load),
            measured_thru=self._thru.network,
        ))

    def _run_trl(self) -> None:
        self._finish(lambda: apply_trl_calibration(
            self.dataset, self._net(self._trl_t), self._net(self._trl_r), [self._net(self._trl_l)]
        ))

    def _run_2x_thru(self) -> None:
        self._finish(lambda: apply_2x_thru_deembedding(self.dataset, self._net(self._two), z0=self.sp_z0.value()))

    def _run_afr(self) -> None:
        self._finish(lambda: apply_afr_deembedding(
            self.dataset, t_gate_start_s=self.sp_afr0.value() * 1e-9, t_gate_stop_s=self.sp_afr1.value() * 1e-9
        ))


# ------------------------------------------------------------------ help
class WelcomeDialog(QDialog):
    """Four ways to begin, and the scans opened last."""

    def __init__(
        self,
        on_open_file: Callable[[], None],
        on_gen_demo: Callable[[], None],
        recent_files: list[str],
        on_open_recent: Callable[[str], None],
        parent: Optional[QWidget] = None,
        on_open_folder: Optional[Callable[[], None]] = None,
        on_tutorial: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Welcome to mwi_lab")
        self.resize(620, 420)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(12)
        lay.addWidget(dialog_head("scan", "Welcome to mwi_lab", "From measured S-parameters to a picture of what is inside. Where do you want to start?"))

        ways: list[tuple[str, str, str, str, Optional[Callable[[], None]]]] = [
            ("zap", "Simulate", "Try it with a simulated target", "No files needed; the target's true place is known.", on_gen_demo),
            ("folder-open", "Open folder", "Open a scan", "A folder of Touchstone files, one per antenna pair.", on_open_folder),
            ("file-text", "Open files", "Open single files", "Touchstone, CSV, NPZ, MAT or HDF5.", on_open_file),
            ("help-circle", "Start tour", "Take the guided tour", "Seven steps, right on the real pages.", on_tutorial),
        ]
        card, v = dialog_card()
        v.setSpacing(2)
        for icon_name, verb, title, text, run in ways:
            if run is not None:
                v.addWidget(self._way(icon_name, verb, title, text, run))
        lay.addWidget(card)

        if recent_files:
            recent, rv = dialog_card("Opened last")
            self.lst = QListWidget()
            self.lst.setObjectName("MethodList")
            self.lst.setIconSize(QSize(17, 17))
            for path in recent_files[:5]:
                item = QListWidgetItem(icon("database", "text_muted"), f"{Path(path).name}   in {Path(path).parent}")
                item.setData(Qt.ItemDataRole.UserRole, path)
                item.setToolTip(path)
                self.lst.addItem(item)
            self.lst.itemClicked.connect(
                lambda it: (self.accept(), on_open_recent(str(it.data(Qt.ItemDataRole.UserRole))))
            )
            self.lst.setMinimumHeight(min(3, self.lst.count()) * 36)
            rv.addWidget(self.lst)
            lay.addWidget(recent, 1)
        else:
            lay.addStretch(1)
        buttons, _ok = dialog_buttons(self, "Close", "")
        lay.addWidget(buttons)

    def _way(self, icon_name: str, verb: str, title: str, text: str, run: Callable[[], None]) -> QWidget:
        row_w = QWidget()
        row = QHBoxLayout(row_w)
        row.setContentsMargins(0, 4, 0, 4)
        words = QVBoxLayout()
        words.setSpacing(0)
        lbl = QLabel(title)
        lbl.setProperty("role", "card_title")
        sub = QLabel(text)
        sub.setProperty("role", "muted")
        words.addWidget(lbl)
        words.addWidget(sub)
        row.addLayout(words, 1)
        btn = make_secondary_button(f" {verb}", slot=lambda *_: (self.accept(), run()))
        btn.setIcon(icon(icon_name, "accent_fg"))
        btn.setAccessibleName(title)
        btn.setMinimumWidth(124)
        row.addWidget(btn)
        return row_w


#: Keys that are not commands of the menus: they work while a plot or an image has the keyboard.
PLOT_KEYS = (
    ("Double-click", "Put a marker on the curve"),
    ("M", "Put a marker at the cursor"),
    ("←+→", "Move the chosen marker by one point, with Shift by ten"),
    ("Del", "Delete the chosen marker"),
    ("L", "Lock or unlock the markers"),
    ("C", "Cursor on or off"),
    ("F11", "Full screen"),
    ("Right-click", "Peak, −3 dB width, Q, first arrival, gate, crop"),
)
IMAGE_KEYS = (
    ("Click", "Put the cursor there and show the cuts"),
    ("←+→+↑+↓", "Move the cursor by one pixel, with Shift by ten"),
    ("F11", "Full screen"),
)


class ShortcutsHelpDialog(QDialog):
    """All keys on one searchable page. The commands come from the `ActionRegistry`."""

    def __init__(self, registry: ActionRegistry, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Keyboard shortcuts")
        self.resize(860, 600)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(12)
        top = QHBoxLayout()
        top.addWidget(dialog_head("list", "Keyboard shortcuts", "Ctrl+K finds everything else by name."), 1)
        self.ed_find = QLineEdit()
        self.ed_find.setPlaceholderText("Find a key or a command")
        self.ed_find.setClearButtonEnabled(True)
        self.ed_find.setFixedWidth(230)
        self.ed_find.textChanged.connect(self._filter)
        top.addWidget(self.ed_find, 0, Qt.AlignmentFlag.AlignVCenter)
        lay.addLayout(top)

        commands = [(spec.shortcut, action.text(), spec.id) for spec, action in registry.all() if spec.shortcut]
        pages = sorted((k, t) for k, t, sid in commands if sid.startswith("window.workspace."))
        general = [(k, t) for k, t, sid in commands if not sid.startswith("window.workspace.")]
        self._rows: list[tuple[QWidget, str]] = []
        self._groups: list[tuple[QWidget, list[int]]] = []
        inner = QWidget()
        columns = QHBoxLayout(inner)
        columns.setContentsMargins(0, 0, 4, 0)
        columns.setSpacing(12)
        for groups in ((("Commands", general), ("Images", IMAGE_KEYS)), (("Go to a page", pages), ("Curves and markers", PLOT_KEYS))):
            column = QVBoxLayout()
            column.setSpacing(12)
            for title, keys in groups:
                column.addWidget(self._group(title, keys))
            column.addStretch(1)
            columns.addLayout(column, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(inner)
        lay.addWidget(scroll, 1)

        self.lbl_none = QLabel("Nothing found.")
        self.lbl_none.setProperty("role", "muted")
        self.lbl_none.hide()
        lay.addWidget(self.lbl_none)
        rules = QLabel("Conventions in all files: time factor exp(+jωt), outgoing waves exp(−jkR), data as S[Tx, Rx, frequency].")
        rules.setProperty("role", "muted")
        rules.setWordWrap(True)
        lay.addWidget(rules)
        buttons, _ok = dialog_buttons(self, "Close", "")
        lay.addWidget(buttons)
        self.ed_find.setFocus()

    def _group(self, title: str, keys: Sequence[tuple[Optional[str], str]]) -> QWidget:
        card, v = dialog_card(title)
        v.setSpacing(5)
        numbers = []
        for shortcut, text in keys:
            row_w = QWidget()
            row = QHBoxLayout(row_w)
            row.setContentsMargins(0, 0, 0, 0)
            lbl = QLabel(text)
            lbl.setWordWrap(True)
            row.addWidget(lbl, 1)
            row.addWidget(key_caps(shortcut or ""), 0, Qt.AlignmentFlag.AlignTop)
            v.addWidget(row_w)
            numbers.append(len(self._rows))
            self._rows.append((row_w, f"{text} {shortcut}".lower()))
        self._groups.append((card, numbers))
        return card

    def _filter(self, query: str) -> None:
        tokens = query.lower().split()
        fits = [all(t in text for t in tokens) for _w, text in self._rows]
        for (row_w, _text), ok in zip(self._rows, fits):
            row_w.setVisible(ok)
        for card, numbers in self._groups:
            card.setVisible(any(fits[i] for i in numbers))
        self.lbl_none.setVisible(not any(fits))


def optional_parts() -> str:
    from mwi_lab.gui.shell.status_bar import HAS_TORCH, HAS_XGBOOST

    return f"PyTorch {'yes' if HAS_TORCH else 'no'}, XGBoost {'yes' if HAS_XGBOOST else 'no'}"


class AboutDialog(QDialog):
    """Version numbers, ready to copy into a bug report."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("About mwi_lab")
        self.resize(460, 260)
        import scipy

        self.facts = [
            ("mwi_lab", __version__), ("Python", platform.python_version()), ("Qt for Python", PYSIDE_VERSION),
            ("NumPy", np.__version__), ("SciPy", scipy.__version__), ("scikit-rf", rf.__version__),
            ("System", f"{platform.system()} {platform.release()}"),
            ("Optional parts", optional_parts()),
        ]
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(12)
        lay.addWidget(dialog_head("scan", f"mwi_lab {__version__}", "Microwave imaging and sensing laboratory."))
        card, v = dialog_card()
        form = QFormLayout()
        form.setHorizontalSpacing(18)
        form.setVerticalSpacing(4)
        for name, value in self.facts[1:]:
            lbl = QLabel(name)
            lbl.setProperty("role", "muted")
            form.addRow(lbl, QLabel(value))
        v.addLayout(form)
        lay.addWidget(card)
        lay.addStretch(1)
        buttons, _ok = dialog_buttons(self, "Close", "")
        self.btn_copy = make_secondary_button("Copy", "Copy these numbers for a bug report.", self._copy)
        buttons.addButton(self.btn_copy, buttons.ButtonRole.ActionRole)
        lay.addWidget(buttons)

    def _copy(self) -> None:
        QApplication.clipboard().setText("\n".join(f"{name}: {value}" for name, value in self.facts))
        self.btn_copy.setText("Copied")


# ------------------------------------------------------------------ files
class MultiFilePairDialog(QDialog):
    """Ask for the (Tx, Rx) antennas of files whose names do not say them."""

    def __init__(self, paths: list[str], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Antennas of each file")
        self.resize(600, 440)
        self._paths = list(paths)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(12)
        lay.addWidget(dialog_head(
            "database", "Which antennas does each file belong to?",
            f"The names of these {len(paths)} files do not say it. Antennas are counted from 1, as in the import.",
        ))
        self.pairs_table = PairTable()
        pairs, _all_named = suggested_antennas(self._paths)
        self.pairs_table.set_files(self._paths, pairs)
        self.pairs_table.changed.connect(self._check)
        lay.addWidget(self.pairs_table, 1)
        self.notice = Notice(keep_space=True)
        lay.addWidget(self.notice)
        buttons, self.btn_ok = dialog_buttons(self, "Use these antennas")
        lay.addWidget(buttons)
        self._check()

    def _check(self) -> None:
        kind, text = coverage(self.pairs_table.pairs())
        self.notice.say(kind, f"{text}." if kind == "info" and text else text)

    def pair_overrides(self) -> dict[str, tuple[int, int]]:
        """The antennas of each file counted from 0, as the assembly expects them."""
        return {path: (tx - 1, rx - 1) for path, (tx, rx) in zip(self._paths, self.pairs_table.pairs())}


class CsvColumnsDialog(QDialog):
    """What each column of a table of S-parameters means, with the first lines of the file in view."""

    _NONE = "none"

    def __init__(self, head: Any, name: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Columns of the file")
        self.resize(720, 500)
        self._head = head
        cols = [str(c) for c in head.columns]
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(12)
        lay.addWidget(dialog_head("grid", "What is in which column?", f"The first lines of {name or 'the file'}. The names were used for a first guess; please check it."))

        self.tbl = QTableWidget(len(head), len(cols))
        self.tbl.setHorizontalHeaderLabels(cols)
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for r in range(len(head)):
            for c in range(len(cols)):
                self.tbl.setItem(r, c, QTableWidgetItem(str(head.iat[r, c])))
        self.tbl.verticalHeader().setDefaultSectionSize(26)
        self.tbl.setFixedHeight(self.tbl.horizontalHeader().sizeHint().height() + 26 * len(head) + 4)
        lay.addWidget(self.tbl)

        card, v = dialog_card("Meaning")
        form = QFormLayout()
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(7)
        self.cb_freq = self._columns(cols)
        self.cb_funit = self._choice(("Hz", "hz"), ("kHz", "khz"), ("MHz", "mhz"), ("GHz", "ghz"))
        self.cb_rep = self._choice(("Real and imaginary part", "re_im"), ("Magnitude and phase", "mag_phase"))
        self.cb_a, self.cb_b = self._columns(cols), self._columns(cols)
        self.cb_mag = self._choice(("Linear", "linear"), ("dB", "db"))
        self.cb_ph = self._choice(("Radians", "rad"), ("Degrees", "deg"))
        self.cb_tx, self.cb_rx, self.cb_ch = (self._columns(cols, optional=True) for _ in range(3))
        self.lbl_a, self.lbl_b = QLabel(), QLabel()
        form.addRow("Frequency:", self._pair(self.cb_freq, self.cb_funit))
        form.addRow("The values are:", self.cb_rep)
        form.addRow(self.lbl_a, self._pair(self.cb_a, self.cb_mag))
        form.addRow(self.lbl_b, self._pair(self.cb_b, self.cb_ph))
        form.addRow("Tx antenna:", self.cb_tx)
        form.addRow("Rx antenna:", self.cb_rx)
        form.addRow("Channel:", self.cb_ch)
        v.addLayout(form)
        lay.addWidget(card)
        lay.addStretch(1)
        self.notice = Notice(keep_space=True)
        lay.addWidget(self.notice)
        buttons, self.btn_ok = dialog_buttons(self, "Read the file")
        lay.addWidget(buttons)

        self._guess(cols)
        for box in (self.cb_freq, self.cb_funit, self.cb_rep, self.cb_a, self.cb_b, self.cb_mag, self.cb_ph,
                    self.cb_tx, self.cb_rx, self.cb_ch):
            box.currentIndexChanged.connect(lambda *_: self._check())
        self._check()

    def _columns(self, cols: list[str], optional: bool = False) -> QComboBox:
        box = QComboBox()
        if optional:
            box.addItem("Not in the file", self._NONE)
        for c in cols:
            box.addItem(c, c)
        constrain_input(box, 180, 260)
        return box

    def _choice(self, *options: tuple[str, str]) -> QComboBox:
        box = QComboBox()
        for text, key in options:
            box.addItem(text, key)
        constrain_input(box, 90, 260)
        return box

    @staticmethod
    def _pair(first: QWidget, second: QWidget) -> QWidget:
        host = QWidget()
        row = QHBoxLayout(host)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        row.addWidget(first)
        row.addWidget(second)
        row.addStretch(1)
        return host

    def _guess(self, cols: list[str]) -> None:
        def pick(box: QComboBox, key: str) -> None:
            box.setCurrentIndex(max(0, box.findData(key)))

        self.cb_a.setCurrentIndex(min(1, len(cols) - 1))
        self.cb_b.setCurrentIndex(min(2, len(cols) - 1))
        for c in cols:
            low = c.lower()
            if "freq" in low:
                pick(self.cb_freq, c)
                pick(self.cb_funit, "ghz" if "ghz" in low else "mhz" if "mhz" in low else "khz" if "khz" in low else "hz")
            elif low in ("tx", "tx_idx"):
                pick(self.cb_tx, c)
            elif low in ("rx", "rx_idx"):
                pick(self.cb_rx, c)
            elif low in ("ch", "channel"):
                pick(self.cb_ch, c)
            elif low in ("re", "real", "s_real"):
                pick(self.cb_a, c)
            elif low in ("im", "imag", "s_imag"):
                pick(self.cb_b, c)
            elif "mag" in low:
                pick(self.cb_rep, "mag_phase")
                pick(self.cb_a, c)
                if "db" in low:
                    pick(self.cb_mag, "db")
            elif "phase" in low or "ang" in low:
                pick(self.cb_rep, "mag_phase")
                pick(self.cb_b, c)
                if "deg" in low:
                    pick(self.cb_ph, "deg")

    def _check(self) -> None:
        """Say what the first lines mean with these choices, or why they cannot be read."""
        polar = self.cb_rep.currentData() == "mag_phase"
        self.lbl_a.setText("Magnitude:" if polar else "Real part:")
        self.lbl_b.setText("Phase:" if polar else "Imaginary part:")
        self.cb_mag.setVisible(polar)
        self.cb_ph.setVisible(polar)
        problem = ""
        used = [self.cb_freq.currentData(), self.cb_a.currentData(), self.cb_b.currentData()]
        named = {*used, *(box.currentData() for box in (self.cb_tx, self.cb_rx, self.cb_ch))}
        for c in range(self.tbl.columnCount()):  # the columns in use stand out
            chosen = self.tbl.horizontalHeaderItem(c).text() in named
            for r in range(self.tbl.rowCount()):
                self.tbl.item(r, c).setBackground(QColor(color("selection_bg")) if chosen else QBrush())
        if len(set(used)) < 3:
            problem = "Frequency and the two values must be three different columns."
        else:
            try:
                numbers = self._head[used].astype(float).to_numpy()
            except (ValueError, TypeError):
                problem = "One of the chosen columns does not hold numbers."
        if problem:
            self.notice.say("error", problem)
        else:
            f = numbers[:, 0] * {"hz": 1.0, "khz": 1e3, "mhz": 1e6, "ghz": 1e9}[self.cb_funit.currentData()]
            a, b = numbers[:, 1], numbers[:, 2]
            size = np.hypot(a, b) if not polar else 10 ** (a / 20) if self.cb_mag.currentData() == "db" else np.abs(a)
            text = f"The first lines read as {f[0] / 1e9:.4g} to {f[-1] / 1e9:.4g} GHz with |S| up to {size.max():.3g}."
            odd = not 1e6 <= f[0] <= 1e13 or size.max() > 10
            self.notice.say("warning" if odd else "success", text + (" Is that right?" if odd else ""))
        self.btn_ok.setEnabled(not problem)

    def mapping(self) -> CSVColumnMapping:
        def optional(box: QComboBox) -> Optional[str]:
            return None if box.currentData() == self._NONE else box.currentData()

        return CSVColumnMapping(
            freq_col=self.cb_freq.currentData(), freq_unit=self.cb_funit.currentData(),
            representation=self.cb_rep.currentData(), col_a=self.cb_a.currentData(), col_b=self.cb_b.currentData(),
            mag_unit=self.cb_mag.currentData(), phase_unit=self.cb_ph.currentData(),
            tx_col=optional(self.cb_tx), rx_col=optional(self.cb_rx), channel_col=optional(self.cb_ch),
        )
