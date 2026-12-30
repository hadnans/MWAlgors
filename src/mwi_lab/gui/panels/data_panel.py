"""Data, Synthetic Generator & Multi-S2P Assembler Panel."""

from __future__ import annotations

import html
from typing import Callable, Optional
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QTableWidget,
    QTableWidgetItem,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QLabel,
    QListWidget,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.gui.paths import remember_dir, start_path
from mwi_lab.gui.theme import color as theme_color
from mwi_lab.io.measurement_checklist import check_folder, checklist_lines
from mwi_lab.core.scan_check import check_scan
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.gui.widgets import (
    constrain_input,
    make_card,
    make_page_header,
    make_primary_button,
    make_scroll_column,
    make_secondary_button,
    right_aligned_row,
    safe_text,
)


class DataPanel(QWidget):
    """Workspace page for synthetic data generation, file loading, Multi-S2P assembly, and recent files."""

    def __init__(
        self,
        on_gen_point: Callable[[], None],
        on_gen_2d: Callable[[], None],
        on_load_file: Callable[[], None],
        on_assemble_folder: Callable[[], None],
        on_assemble_zip: Callable[[], None],
        on_gen_tissue_phantom: Optional[Callable[[], None]] = None,
        on_open_recent: Optional[Callable[[str], None]] = None,
        on_select_multi_files: Optional[Callable[[], None]] = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.dataset_buttons: list[QPushButton] = []
        self._on_open_recent = on_open_recent

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(8)
        root.addWidget(
            make_page_header(
                "Data & Multi-S2P Assembler",
                "Load a scan, or simulate one with a known answer.",
            )
        )

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left column: constrained cards inside scroll area
        left_inner = QWidget()
        left_lay = QVBoxLayout(left_inner)
        left_lay.setContentsMargins(0, 0, 8, 0)
        left_lay.setSpacing(10)

        # Real & Simulation Import / Multi-Touchstone Assembler
        card_file, l_file = make_card("Simulation & Measurement Import (sXp / CSV / Arrays)")
        lbl_hint = QLabel(
            "Supports multiport Touchstone (.s1p, .s2p, ..., .sNp, .sxp), CSV/TXT, NPZ, MAT, HDF5, "
            "or multi-file folders/ZIPs. Drag and drop files directly onto the window."
        )
        lbl_hint.setProperty("role", "muted")
        lbl_hint.setWordWrap(True)
        l_file.addWidget(lbl_hint)

        self.btn_load_file = make_secondary_button(
            "Open File(s) (.sXp / CSV / Array)...",
            "Select one file or multi-select (Ctrl/Shift-click) multiple Touchstone (.s1p/.s2p/.sNp/.sxp) files.",
            on_load_file,
        )
        self.btn_load_multi_s2p = make_secondary_button(
            "Select Multiple .s2p / .s1p Files...",
            "Multi-select Touchstone files directly and assemble them into one multistatic/monostatic dataset.",
            on_select_multi_files or on_load_file,
        )
        self.btn_load_s2p_dir = make_secondary_button(
            "Assemble Touchstone Folder...",
            "Assemble a directory of .s1p/.s2p/.sNp/.sxp files plus optional antenna coordinate CSV/JSON.",
            on_assemble_folder,
        )
        self.btn_load_s2p_zip = make_secondary_button(
            "Assemble Touchstone ZIP...",
            "Assemble a compressed .zip archive of Touchstone (.s1p/.s2p/.sNp/.sxp) files.",
            on_assemble_zip,
        )
        l_file.addLayout(right_aligned_row(self.btn_load_file))
        l_file.addLayout(right_aligned_row(self.btn_load_multi_s2p))
        l_file.addLayout(right_aligned_row(self.btn_load_s2p_zip, self.btn_load_s2p_dir))
        left_lay.addWidget(card_file)

        # Practice data
        card_synth, l_synth = make_card("Practice data")
        f_synth = QFormLayout()
        f_synth.setSpacing(8)
        f_synth.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.sp_tx = QDoubleSpinBox()
        self.sp_tx.setRange(-0.50, 0.50)
        self.sp_tx.setDecimals(3)
        self.sp_tx.setSingleStep(0.005)
        self.sp_tx.setSuffix(" m")
        self.sp_tx.setValue(0.020)
        self.sp_tx.setToolTip("True point-scatterer X coordinate in meters.")
        constrain_input(self.sp_tx)

        self.sp_ty = QDoubleSpinBox()
        self.sp_ty.setRange(-0.50, 0.50)
        self.sp_ty.setDecimals(3)
        self.sp_ty.setSingleStep(0.005)
        self.sp_ty.setSuffix(" m")
        self.sp_ty.setValue(-0.015)
        self.sp_ty.setToolTip("True point-scatterer Y coordinate in meters.")
        constrain_input(self.sp_ty)

        self.sp_nant = QSpinBox()
        self.sp_nant.setRange(4, 144)
        self.sp_nant.setSingleStep(2)
        self.sp_nant.setValue(36)
        self.sp_nant.setToolTip("Number of circular aperture antenna elements / scan positions.")
        constrain_input(self.sp_nant)

        self.cb_synth_mode = QComboBox()
        self.cb_synth_mode.addItems(["monostatic", "multistatic"])
        self.cb_synth_mode.setToolTip("Monostatic (S11 at M positions) vs full multistatic M x M matrix.")
        constrain_input(self.cb_synth_mode)

        self.sp_snr = QDoubleSpinBox()
        self.sp_snr.setRange(0.0, 80.0)
        self.sp_snr.setDecimals(2)
        self.sp_snr.setSingleStep(1.0)
        self.sp_snr.setSuffix(" dB")
        self.sp_snr.setValue(35.0)
        self.sp_snr.setToolTip("Additive complex white Gaussian noise SNR relative to scattered signal power.")
        constrain_input(self.sp_snr)

        f_synth.addRow("Target X:", self.sp_tx)
        f_synth.addRow("Target Y:", self.sp_ty)
        f_synth.addRow("Antennas:", self.sp_nant)
        f_synth.addRow("Array Mode:", self.cb_synth_mode)
        f_synth.addRow("Noise SNR:", self.sp_snr)
        l_synth.addLayout(f_synth)

        self.btn_gen_pt = make_primary_button(
            "Generate Point Scatterers",
            "Simulate wideband scalar Green's scattering from the target point.",
            on_gen_point,
        )
        self.btn_gen_2d = make_secondary_button(
            "Generate 2D MoM Phantom",
            "Simulate a full-wave 2D TM Method-of-Moments dielectric inclusion for inverse scattering.",
            on_gen_2d,
        )
        self.btn_gen_tissue = make_secondary_button(
            "Generate Dispersive Tissue Phantom",
            "Simulate a 2D Cole-Cole dispersive breast tissue phantom (adipose/glandular/tumor).",
            on_gen_tissue_phantom,
        )
        self.btn_gen_tissue.setEnabled(on_gen_tissue_phantom is not None)
        l_synth.addLayout(right_aligned_row(self.btn_gen_2d, self.btn_gen_pt))
        l_synth.addLayout(right_aligned_row(self.btn_gen_tissue))
        left_lay.addWidget(card_synth)

        card_list, l_list = make_card("Measurement Checklist")
        self.lbl_checklist = QLabel("Shows which measurements a folder holds and what is missing.")
        self.lbl_checklist.setWordWrap(True)
        self.lbl_checklist.setTextFormat(Qt.TextFormat.PlainText)
        l_list.addWidget(self.lbl_checklist)
        self.btn_checklist = make_secondary_button("Check a folder…", "Reads the file names and files; changes nothing.", self.check_measurements)
        l_list.addLayout(right_aligned_row(self.btn_checklist))
        left_lay.addWidget(card_list)

        # Card 3: Recent Files
        card_rec, l_rec = make_card("Recent Files")
        self.lst_recent = QListWidget()
        self.lst_recent.setMaximumHeight(110)
        self.lst_recent.setToolTip("Double-click a recent file or folder to reload it.")
        self.lst_recent.itemDoubleClicked.connect(self._handle_recent_double_click)
        l_rec.addWidget(self.lst_recent)
        left_lay.addWidget(card_rec)
        left_lay.addStretch(1)

        # Right column: Dataset summary & provenance inspector
        right_card, r_lay = make_card("Load Summary & Provenance Inspector")
        self.lbl_summary_badge = QLabel("No dataset loaded")
        self.lbl_summary_badge.setProperty("role", "status_pill")
        self.lbl_summary_badge.setWordWrap(True)
        r_lay.addWidget(self.lbl_summary_badge)

        self.lbl_check = QLabel("")
        self.lbl_check.setWordWrap(True)
        self.lbl_check.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_check.setVisible(False)
        r_lay.addWidget(self.lbl_check)

        self.tbl_files = QTableWidget(0, 4)
        self.tbl_files.setHorizontalHeaderLabels(["File", "Reflection", "Transmission", "Cable Check"])
        self.tbl_files.verticalHeader().setVisible(False)
        self.tbl_files.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_files.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for _c in (0, 2, 3):  # the file name stays readable
            self.tbl_files.horizontalHeader().setSectionResizeMode(_c, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_files.setVisible(False)
        self.tbl_files.setMinimumHeight(270)  # at least eight rows in view
        r_lay.addWidget(self.tbl_files, 3)
        self.txt_data_info = QPlainTextEdit()
        self.txt_data_info.setReadOnly(True)
        self.txt_data_info.setMinimumHeight(70)
        self.txt_data_info.setPlaceholderText(
            "No dataset loaded yet.\nUse the Synthetic Generator or Load / Drag-and-Drop Measurements on the left to start."
        )
        r_lay.addWidget(self.txt_data_info, 1)

        splitter.addWidget(make_scroll_column(left_inner, fit=True))
        splitter.addWidget(make_scroll_column(right_card, 420, fit=True))
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([450, 650])
        root.addWidget(splitter, 1)

    def check_measurements(self, folder: Optional[str] = None) -> None:
        if not folder or isinstance(folder, bool):
            folder = QFileDialog.getExistingDirectory(self, "Folder with measurements", start_path("open", ""))
            remember_dir("open", folder)
        if not folder:
            return
        try:
            lines = checklist_lines(check_folder(folder))
        except (OSError, ValueError) as exc:
            lines = [f"The folder cannot be read. Choose another one. ({exc})"]
        self.lbl_checklist.setText("\n".join(lines))

    def _handle_recent_double_click(self, item: object) -> None:
        if self._on_open_recent is not None and item is not None:
            self._on_open_recent(item.text())  # type: ignore[attr-defined]

    def set_recent_files(self, paths: list[str]) -> None:
        self.lst_recent.clear()
        for p in paths:
            self.lst_recent.addItem(p)

    def _refresh_file_table(self, ds: Optional[MWIDataset]) -> None:
        recs = ((ds.metadata or {}).get("file_records") or []) if ds is not None else []
        self.tbl_files.setRowCount(len(recs))
        for i, rec in enumerate(recs):
            status = str(rec.get("cable_status") or "OK")
            values = (rec.get("filename", ""), rec.get("reflection_channels", ""), rec.get("transmission_channels", ""), status)
            for j, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if j == 3:
                    item.setForeground(QColor(theme_color("warning" if status.startswith("WARN") else "success")))
                    item.setToolTip(status)
                self.tbl_files.setItem(i, j, item)
        self.tbl_files.setVisible(bool(recs))

    def refresh_summary(self, ds: Optional[MWIDataset]) -> None:
        self._refresh_file_table(ds)
        found = check_scan(ds) if ds is not None else []
        marks = {"ok": ("●", theme_color("success")), "warn": ("▲", theme_color("warning")), "bad": ("✖", theme_color("error"))}
        self.lbl_check.setText("<b>Can this scan make an image?</b><br>" + "<br>".join(
            f'<span style="color:{marks[lv][1]}">{marks[lv][0]}</span> {html.escape(text)}' for lv, text in found))
        self.lbl_check.setVisible(bool(found))
        if ds is None:
            self.lbl_summary_badge.setText("No dataset loaded")
            return
        if ds.frequencies is not None and ds.frequencies.size > 0:
            f_txt = f"{ds.frequencies[0]/1e9:.3f}–{ds.frequencies[-1]/1e9:.3f} GHz ({ds.n_freq} pts)"
        elif ds.time is not None and ds.time.size > 0:
            f_txt = f"Time {ds.time[0]*1e9:.2f}–{ds.time[-1]*1e9:.2f} ns ({ds.time.size} pts)"
        else:
            f_txt = "No axis"
        rec_err = (ds.metadata or {}).get("reciprocity_max_rel_error")
        rec_txt = f" | Reciprocity err: {rec_err*100:.2f}%" if rec_err is not None else ""
        self.lbl_summary_badge.setText(
            f"{ds.name} | Mode: {ds.measurement_mode} | Ports: {ds.n_tx}x{ds.n_rx} | "
            f"Channels: {ds.n_channels} | {f_txt} | eps_bg={ds.permittivity_bg:.2f}{rec_txt}"
        )
