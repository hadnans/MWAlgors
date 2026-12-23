"""Modular dialogs for VNA Calibration/De-embedding, Command Palette (Ctrl+K), Welcome Tour, and Help."""

from __future__ import annotations

from typing import Callable, Optional
import skrf as rf
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.gui.paths import remember_dir, start_dir
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.gui.shell.actions import ActionRegistry
from mwi_lab.gui.widgets import (
    constrain_input,
    make_primary_button,
    make_secondary_button,
    right_aligned_row,
    safe_text,
)
from mwi_lab.io.multi_s2p import suggest_pair_from_filename
from mwi_lab.preprocessing.calibration import (
    apply_2x_thru_deembedding,
    apply_afr_deembedding,
    apply_reference_plane_extension,
    apply_sol_1port_calibration,
    apply_solt_calibration,
    apply_trl_calibration,
)


def _file_picker_row(parent: QWidget, caption: str) -> tuple[QLineEdit, QWidget]:
    ed = QLineEdit()
    ed.setPlaceholderText("Select .s1p/.s2p Touchstone standard...")
    btn = make_secondary_button("Browse...", slot=lambda: _pick(parent, caption, ed))
    row_w = QWidget()
    h = QHBoxLayout(row_w)
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(6)
    h.addWidget(ed, 1)
    h.addWidget(btn)
    return ed, row_w


def _pick(parent: QWidget, caption: str, ed: QLineEdit) -> None:
    p, _ = QFileDialog.getOpenFileName(parent, caption, start_dir("open"), "Touchstone (*.s1p *.s2p *.s*p);;All (*)")
    remember_dir("open", p)
    if p:
        ed.setText(p)


class CalibrationDialog(QDialog):
    """VNA Calibration (#20 SOLT, #21 TRL) & De-embedding (#23 2x-Thru, #24 AFR, Ref-Plane)."""

    def __init__(self, dataset: MWIDataset, on_calibrated: Callable[[MWIDataset], None], parent: Optional[QWidget] = None, initial_tab: Optional[str] = None) -> None:
        super().__init__(parent)
        self.dataset = dataset
        self.on_calibrated = on_calibrated
        self.setWindowTitle("VNA Calibration & Fixture De-embedding")
        self.resize(620, 400)

        lay = QVBoxLayout(self)
        tabs = QTabWidget()

        # 1. Reference Plane Extension
        t_ref = QWidget()
        f_ref = QFormLayout(t_ref)
        self.sp_delay = QDoubleSpinBox()
        self.sp_delay.setRange(-10_000.0, 10_000.0)
        self.sp_delay.setDecimals(2)
        self.sp_delay.setSuffix(" ps")
        self.sp_delay.setValue(100.0)
        constrain_input(self.sp_delay)
        f_ref.addRow("Electrical Delay:", self.sp_delay)
        btn_ref = make_primary_button("Apply Reference Plane Extension", slot=self._run_ref_plane)
        f_ref.addRow(right_aligned_row(btn_ref))
        tabs.addTab(t_ref, "Ref Plane Shift")

        # 2. SOLT (#20)
        t_solt = QWidget()
        f_solt = QFormLayout(t_solt)
        self.ed_short, w_s = _file_picker_row(self, "Measured Short (.s2p)")
        self.ed_open, w_o = _file_picker_row(self, "Measured Open (.s2p)")
        self.ed_load, w_l = _file_picker_row(self, "Measured Load (.s2p)")
        self.ed_thru, w_t = _file_picker_row(self, "Measured Thru (.s2p, optional)")
        f_solt.addRow("Short:", w_s)
        f_solt.addRow("Open:", w_o)
        f_solt.addRow("Load:", w_l)
        f_solt.addRow("Thru (opt):", w_t)
        btn_solt = make_primary_button("Apply SOLT Calibration (#20)", slot=self._run_solt)
        f_solt.addRow(right_aligned_row(btn_solt))
        tabs.addTab(t_solt, "SOLT (#20)")

        # 3. TRL (#21)
        t_trl = QWidget()
        f_trl = QFormLayout(t_trl)
        self.ed_trl_t, wt = _file_picker_row(self, "Measured Thru (.s2p)")
        self.ed_trl_r, wr = _file_picker_row(self, "Measured Reflect (.s2p)")
        self.ed_trl_l, wl = _file_picker_row(self, "Measured Line (.s2p)")
        f_trl.addRow("Thru:", wt)
        f_trl.addRow("Reflect:", wr)
        f_trl.addRow("Line:", wl)
        btn_trl = make_primary_button("Apply TRL Calibration (#21)", slot=self._run_trl)
        f_trl.addRow(right_aligned_row(btn_trl))
        tabs.addTab(t_trl, "TRL (#21)")

        # 4. 2x-Thru (#23) & AFR (#24)
        t_2x = QWidget()
        f_2x = QFormLayout(t_2x)
        self.ed_2x, w2 = _file_picker_row(self, "Measured 2x-Thru Fixture (.s2p)")
        self.sp_z0 = QDoubleSpinBox()
        self.sp_z0.setRange(1.0, 500.0)
        self.sp_z0.setValue(50.0)
        self.sp_z0.setSuffix(" Ohm")
        constrain_input(self.sp_z0)
        self.sp_afr0 = QDoubleSpinBox()
        self.sp_afr0.setRange(0.0, 100.0)
        self.sp_afr0.setValue(0.2)
        self.sp_afr0.setSuffix(" ns")
        constrain_input(self.sp_afr0)
        self.sp_afr1 = QDoubleSpinBox()
        self.sp_afr1.setRange(0.0, 100.0)
        self.sp_afr1.setValue(3.0)
        self.sp_afr1.setSuffix(" ns")
        constrain_input(self.sp_afr1)
        f_2x.addRow("2x-Thru (.s2p):", w2)
        f_2x.addRow("Reference Z0:", self.sp_z0)
        f_2x.addRow("AFR Gate Start:", self.sp_afr0)
        f_2x.addRow("AFR Gate Stop:", self.sp_afr1)
        btn_2x = make_secondary_button("Apply 2x-Thru (#23)", slot=self._run_2x_thru)
        btn_afr = make_primary_button("Apply AFR (#24)", slot=self._run_afr)
        f_2x.addRow(right_aligned_row(btn_2x, btn_afr))
        tabs.addTab(t_2x, "2x-Thru / AFR")

        # 5. 1-Port SOL Calibration (3-term error box)
        t_sol1 = QWidget()
        f_sol1 = QFormLayout(t_sol1)
        self.ed_sol1_s, w1s = _file_picker_row(self, "Measured 1-Port Short (.s1p/.s2p)")
        self.ed_sol1_o, w1o = _file_picker_row(self, "Measured 1-Port Open (.s1p/.s2p)")
        self.ed_sol1_l, w1l = _file_picker_row(self, "Measured 1-Port Load (.s1p/.s2p)")
        f_sol1.addRow("Short:", w1s)
        f_sol1.addRow("Open:", w1o)
        f_sol1.addRow("Load:", w1l)
        btn_sol1 = make_primary_button("Apply 1-Port SOL Calibration", slot=self._run_sol_1port)
        f_sol1.addRow(right_aligned_row(btn_sol1))
        tabs.addTab(t_sol1, "1-Port SOL")

        if initial_tab:
            tab_map = {"solt": 1, "trl": 2, "2x_thru": 3, "afr": 3, "sol_1port": 4}
            if initial_tab in tab_map:
                tabs.setCurrentIndex(tab_map[initial_tab])

        lay.addWidget(tabs, 1)
        note = QLabel(
            "One set of standards is valid only for the VNA ports and cables it was measured with. "
            "On a multi-antenna scan, SOLT, TRL, 2x-Thru and AFR are applied to each Tx≠Rx file in turn."
        )
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        lay.addWidget(note)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)

    def _run_ref_plane(self) -> None:
        try:
            out = apply_reference_plane_extension(self.dataset, self.sp_delay.value() * 1e-12)
            self.on_calibrated(out)
            self.accept()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Calibration Guard", str(exc))

    def _run_sol_1port(self) -> None:
        try:
            if not (self.ed_sol1_s.text() and self.ed_sol1_o.text() and self.ed_sol1_l.text()):
                raise ValueError("Provide Short, Open, and Load Touchstone files.")
            n_s = rf.Network(self.ed_sol1_s.text())
            n_o = rf.Network(self.ed_sol1_o.text())
            n_l = rf.Network(self.ed_sol1_l.text())
            out = apply_sol_1port_calibration(
                self.dataset,
                measured_short=n_s,
                measured_open=n_o,
                measured_load=n_l,
            )
            self.on_calibrated(out)
            self.accept()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "1-Port SOL Guard", str(exc))

    def _run_solt(self) -> None:
        try:
            if not (self.ed_short.text() and self.ed_open.text() and self.ed_load.text()):
                raise ValueError("Provide Short, Open, and Load Touchstone files.")
            thru = rf.Network(self.ed_thru.text()) if self.ed_thru.text() else None
            out = apply_solt_calibration(
                self.dataset,
                rf.Network(self.ed_short.text()),
                rf.Network(self.ed_open.text()),
                rf.Network(self.ed_load.text()),
                measured_thru=thru,
            )
            self.on_calibrated(out)
            self.accept()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "SOLT Guard", str(exc))

    def _run_trl(self) -> None:
        try:
            if not (self.ed_trl_t.text() and self.ed_trl_r.text() and self.ed_trl_l.text()):
                raise ValueError("Provide Thru, Reflect, and Line Touchstone files.")
            out = apply_trl_calibration(
                self.dataset,
                rf.Network(self.ed_trl_t.text()),
                rf.Network(self.ed_trl_r.text()),
                [rf.Network(self.ed_trl_l.text())],
            )
            self.on_calibrated(out)
            self.accept()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "TRL Guard", str(exc))

    def _run_2x_thru(self) -> None:
        try:
            if not self.ed_2x.text():
                raise ValueError("Provide a measured 2x-Thru Touchstone file.")
            out = apply_2x_thru_deembedding(self.dataset, rf.Network(self.ed_2x.text()), z0=self.sp_z0.value())
            self.on_calibrated(out)
            self.accept()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "2x-Thru Guard", str(exc))

    def _run_afr(self) -> None:
        try:
            ntwk = rf.Network(self.ed_2x.text()) if self.ed_2x.text() else None
            out = apply_afr_deembedding(
                self.dataset,
                measured_2x_thru=ntwk,
                t_gate_start_s=self.sp_afr0.value() * 1e-9,
                t_gate_stop_s=self.sp_afr1.value() * 1e-9,
            )
            self.on_calibrated(out)
            self.accept()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "AFR Guard", str(exc))


class CommandPaletteDialog(QDialog):
    """Global Ctrl+K Command Palette: every `ActionRegistry` command plus page
    jumps and quick actions not yet promoted to the registry."""

    def __init__(
        self,
        registry: ActionRegistry,
        extra_commands: list[tuple[str, Callable[[], None]]],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Command Palette (Ctrl+K)")
        self.resize(520, 340)

        # (lowercased search text, display label, shortcut text, callable)
        self._entries: list[tuple[str, str, str, Callable[[], None]]] = []
        for spec, action in registry.all():
            label = f"{spec.category}: {spec.text}"
            self._entries.append((f"{spec.category} {spec.text}".lower(), label, spec.shortcut or "", action.trigger))
        for label, fn in extra_commands:
            self._entries.append((label.lower(), label, "", fn))

        lay = QVBoxLayout(self)
        self.ed_query = QLineEdit()
        self.ed_query.setPlaceholderText("Type command (e.g. 'go to dsp', 'run das', 'theme', 'save session')...")
        self.ed_query.textChanged.connect(self._filter)
        lay.addWidget(self.ed_query)

        self.lst = QListWidget()
        self.lst.itemActivated.connect(self._execute)
        lay.addWidget(self.lst, 1)

        self._filter("")
        self.ed_query.setFocus()

    def _filter(self, q: str) -> None:
        tokens = q.strip().lower().split()
        self.lst.clear()
        for search_text, label, shortcut, fn in self._entries:
            if tokens and not all(t in search_text for t in tokens):
                continue
            text = f"{label}    ({shortcut})" if shortcut else label
            it = QListWidgetItem(safe_text(text))
            it.setData(Qt.ItemDataRole.UserRole, fn)
            self.lst.addItem(it)
        if self.lst.count() > 0:
            self.lst.setCurrentRow(0)

    def _execute(self, item: QListWidgetItem) -> None:
        fn = item.data(Qt.ItemDataRole.UserRole)
        self.accept()
        if callable(fn):
            fn()


class WelcomeDialog(QDialog):
    """First-run Welcome & Guided Tour pointing to synthetic demo, file loading, and curve markers."""

    def __init__(
        self,
        on_open_file: Callable[[], None],
        on_gen_demo: Callable[[], None],
        recent_files: list[str],
        on_open_recent: Callable[[str], None],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Welcome to mwi_lab — Microwave Imaging Laboratory")
        self.resize(620, 420)

        lay = QVBoxLayout(self)
        hdr = QLabel("mwi_lab — Microwave Imaging & Sensing Workstation")
        hdr.setProperty("role", "section_header")
        lay.addWidget(hdr)

        tour = QLabel(
            "Quick Guided Tour:\n"
            "1. Data & Multi-S2P: Drag-and-drop Touchstone (.s1p-.sNp, .sxp), CSV/NPZ/MAT/HDF5, or generate synthetic benchmarks.\n"
            "2. Curve Markers (Key Feature): Hover any 1D plot for a snapping crosshair (toggle C). Double-click or press M to drop up to 10 markers, drag them, nudge with Left/Right arrows, or right-click for Peak/-3dB/Q/First-Arrival & Delta readout in the Marker Table dock.\n"
            "3. DSP Toolbox & Preprocessing: Windowing, IFFT/ICZT/TDR, smooth gates, DWT/NLMS/SVD/RPCA clutter DSP, STFT/CWT.\n"
            "4. Algorithms & Pipelines: 39+ manifest-driven beamformers & inverse solvers gated by physical compatibility."
        )
        tour.setWordWrap(True)
        lay.addWidget(tour)

        if recent_files:
            lay.addWidget(QLabel("Recent Files:"))
            lst = QListWidget()
            lst.setMaximumHeight(110)
            for p in recent_files[:6]:
                lst.addItem(p)
            lst.itemDoubleClicked.connect(lambda it: (self.accept(), on_open_recent(it.text())))
            lay.addWidget(lst)

        btn_demo = make_primary_button("Generate Synthetic Demo", slot=lambda: (self.accept(), on_gen_demo()))
        btn_open = make_secondary_button("Open Measurement File...", slot=lambda: (self.accept(), on_open_file()))
        btn_close = make_secondary_button("Explore Workspace", slot=self.accept)
        lay.addLayout(right_aligned_row(btn_close, btn_open, btn_demo))


class ShortcutsHelpDialog(QDialog):
    """Keyboard shortcuts & scientific conventions reference dialog.

    The global-shortcuts table is built from the `ActionRegistry` (no hand-written
    list); plot/marker shortcuts and the physics convention aren't registry
    commands, so they stay as static text below it.
    """

    def __init__(self, registry: ActionRegistry, parent: Optional[QWidget] = None) -> None:
        from PySide6.QtWidgets import QHeaderView, QTableWidget, QTableWidgetItem

        super().__init__(parent)
        self.setWindowTitle("Keyboard Shortcuts & Conventions")
        self.resize(560, 460)
        lay = QVBoxLayout(self)

        lay.addWidget(QLabel("Global Shortcuts:"))
        rows = sorted(
            ((spec.shortcut, spec.text, spec.category) for spec, _ in registry.all() if spec.shortcut),
            key=lambda r: (r[2], r[1]),
        )
        tbl = QTableWidget(len(rows), 3)
        tbl.setHorizontalHeaderLabels(["Shortcut", "Command", "Category"])
        tbl.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        tbl.verticalHeader().setVisible(False)
        for i, (shortcut, text, category) in enumerate(rows):
            tbl.setItem(i, 0, QTableWidgetItem(shortcut))
            tbl.setItem(i, 1, QTableWidgetItem(text))
            tbl.setItem(i, 2, QTableWidgetItem(category))
        tbl.setMaximumHeight(180)
        lay.addWidget(tbl)

        txt = QLabel(
            "Plot & Marker Shortcuts (when plot has focus):\n"
            "  C : Toggle snapping Crosshair\n"
            "  M / Double-click : Drop numbered Marker (M1..M10)\n"
            "  Left / Right : Nudge selected marker by 1 sample (Shift = 10)\n"
            "  Del : Delete selected marker\n"
            "  Right-click plot : Peak/Min/-3dB/Q/First-Arrival, Delta ref, Region Gate/Crop\n\n"
            "Physics Convention:\n"
            "  Time-harmonic exp(+jwt), outgoing exp(-j*k*R), S[n_tx, n_rx, n_freq]"
        )
        txt.setWordWrap(True)
        lay.addWidget(txt, 1)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
        btns.accepted.connect(self.accept)
        lay.addWidget(btns)


class MultiFilePairDialog(QDialog):
    """Assign (Tx, Rx) port/antenna indices when multiple selected Touchstone filenames lack standard indices."""

    def __init__(self, paths: list[str], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        from pathlib import Path
        from PySide6.QtWidgets import QHeaderView, QSpinBox, QTableWidget, QTableWidgetItem

        self.setWindowTitle("Assign Tx / Rx Pairs for Selected Touchstone Files")
        self.resize(580, 380)
        self._paths = list(paths)

        lay = QVBoxLayout(self)
        lbl = QLabel(
            f"{len(paths)} Touchstone files selected. Confirm or assign 0-based (Tx, Rx) indices for each file:"
        )
        lbl.setWordWrap(True)
        lay.addWidget(lbl)

        preset_row = QHBoxLayout()
        btn_mono = make_secondary_button("Sequential Monostatic (i -> i)", slot=self._fill_monostatic)
        btn_bist = make_secondary_button("Sequential Tx=0 -> Rx=k", slot=self._fill_tx0)
        preset_row.addWidget(btn_mono)
        preset_row.addWidget(btn_bist)
        preset_row.addStretch(1)
        lay.addLayout(preset_row)

        self.tbl = QTableWidget(len(paths), 3)
        self.tbl.setHorizontalHeaderLabels(["Filename", "Tx Index", "Rx Index"])
        self.tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self._tx_spins: list[QSpinBox] = []
        self._rx_spins: list[QSpinBox] = []

        for r, p_str in enumerate(paths):
            bname = Path(p_str).name
            tx_sug, rx_sug, _ = suggest_pair_from_filename(bname)
            self.tbl.setItem(r, 0, QTableWidgetItem(bname))
            sp_tx = QSpinBox()
            sp_tx.setRange(0, 512)
            sp_tx.setValue(tx_sug if tx_sug is not None else r)
            sp_rx = QSpinBox()
            sp_rx.setRange(0, 512)
            sp_rx.setValue(rx_sug if rx_sug is not None else r)
            self.tbl.setCellWidget(r, 1, sp_tx)
            self.tbl.setCellWidget(r, 2, sp_rx)
            self._tx_spins.append(sp_tx)
            self._rx_spins.append(sp_rx)

        lay.addWidget(self.tbl, 1)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)

    def _fill_monostatic(self) -> None:
        for i, (st, sr) in enumerate(zip(self._tx_spins, self._rx_spins)):
            st.setValue(i)
            sr.setValue(i)

    def _fill_tx0(self) -> None:
        for i, (st, sr) in enumerate(zip(self._tx_spins, self._rx_spins)):
            st.setValue(0)
            sr.setValue(i + 1)

    def pair_overrides(self) -> dict[str, tuple[int, int]]:
        return {
            p_str: (st.value(), sr.value())
            for p_str, st, sr in zip(self._paths, self._tx_spins, self._rx_spins)
        }
