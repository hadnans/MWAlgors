"""Export, Report Builder, Batch-Run & Validation Suite Panel."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.gui.widgets import (
    constrain_input,
    make_card,
    make_page_header,
    make_primary_button,
    make_scroll_column,
    make_secondary_button,
    right_aligned_row,
)


class ExportPanel(QWidget):
    """Export datasets, publication figures, full bundles + PDF/MD reports, run batch files, and run pytest."""

    def __init__(
        self,
        on_export: Callable[[], None],
        on_export_dataset: Callable[[], None],
        on_export_image: Callable[[], None],
        on_pytest: Callable[[], None],
        on_batch_run: Optional[Callable[[], None]] = None,
        on_build_report: Optional[Callable[[], None]] = None,
        on_lab_report: Optional[Callable[[], None]] = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.dataset_buttons: list[QPushButton] = []
        self.result_buttons: list[QPushButton] = []
        self._last_export_dir: Optional[Path] = None

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(8)
        root.addWidget(
            make_page_header(
                "Export, Batch Run & Validation Suite",
                "Export signals and publication-ready figures, build Markdown/PDF reports with markers, batch-run folders, and run pytest.",
            )
        )

        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_inner = QWidget()
        left_lay = QVBoxLayout(left_inner)
        left_lay.setContentsMargins(0, 0, 8, 0)
        left_lay.setSpacing(8)

        # Card 1: Direct Signal / Dataset Export
        c_ds, l_ds = make_card("Export Dataset (CSV / NPZ / MAT / HDF5)")
        lbl_ds = QLabel(
            "Save the active loaded or preprocessed S-parameters / time traces directly to CSV, NPZ, MAT, or HDF5."
        )
        lbl_ds.setProperty("role", "muted")
        lbl_ds.setWordWrap(True)
        l_ds.addWidget(lbl_ds)
        self.btn_exp_ds = make_secondary_button(
            "Export Dataset As...",
            "Save signals to .csv, .npz, .mat, or .h5/.hdf5.",
            on_export_dataset,
        )
        self.dataset_buttons.append(self.btn_exp_ds)
        l_ds.addLayout(right_aligned_row(self.btn_exp_ds))
        left_lay.addWidget(c_ds)

        # Card 2: Direct Image / Plot Export (publication DPI)
        c_img, l_img = make_card("Export Reconstruction Image / Plot (PNG / SVG / PDF / HTML / CSV)")
        f_img = QFormLayout()
        f_img.setSpacing(8)
        f_img.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.cb_export_scale = QComboBox()
        self.cb_export_scale.addItems(["db", "linear"])
        self.cb_export_scale.setToolTip("Intensity scaling used for PNG/SVG/PDF figure exports.")
        constrain_input(self.cb_export_scale, 140, 180)

        self.cb_export_dpi = QComboBox()
        self.cb_export_dpi.addItems(["300", "600", "150"])
        self.cb_export_dpi.setToolTip("Publication resolution (DPI) for raster PNG exports.")
        constrain_input(self.cb_export_dpi, 140, 180)

        f_img.addRow("Figure Scale:", self.cb_export_scale)
        f_img.addRow("Figure DPI:", self.cb_export_dpi)
        l_img.addLayout(f_img)

        self.btn_exp_img = make_primary_button(
            "Export Image / Plot As...",
            "Save the latest reconstruction to .png, .svg, .pdf, interactive .html, grid .csv, .npz, .mat, or .h5.",
            on_export_image,
        )
        self.result_buttons.append(self.btn_exp_img)
        l_img.addLayout(right_aligned_row(self.btn_exp_img))
        left_lay.addWidget(c_img)

        # Card 3: Full Bundle & Report Builder
        c_exp, l_exp = make_card("Full Bundle & Report Builder (REPORT.md + PDF)")
        lbl_exp = QLabel(
            "Writes signals CSV, image CSV, metrics CSV, JSON config, PNG/SVG/PDF plots, interactive HTML, NPZ, markers table, and REPORT.md/PDF."
        )
        lbl_exp.setProperty("role", "muted")
        lbl_exp.setWordWrap(True)
        l_exp.addWidget(lbl_exp)
        self.btn_exp = make_secondary_button(
            "Export Full Bundle Folder...",
            "Choose a folder to write the complete experiment bundle.",
            on_export,
        )
        self.btn_report = make_secondary_button(
            "Build Report (MD + PDF)...",
            "Assemble active plots, markers table, parameters, and metrics into REPORT.md and REPORT.pdf.",
            on_build_report,
        )
        self.btn_report.setEnabled(on_build_report is not None)
        self.btn_lab_report = make_primary_button(
            "1-Click Lab Report (HTML + PDF)...",
            "Bundle S-parameters, Time-Domain Fidelity Factor, Antenna Geometry, Cable Check, and 2D/3D Reconstructions into LAB_REPORT.html & LAB_REPORT.pdf.",
            on_lab_report,
        )
        self.btn_lab_report.setEnabled(on_lab_report is not None)
        self.dataset_buttons.append(self.btn_lab_report)
        self.result_buttons.extend([self.btn_exp, self.btn_report])
        l_exp.addLayout(right_aligned_row(self.btn_lab_report, self.btn_report, self.btn_exp))
        left_lay.addWidget(c_exp)

        # Card 4: Batch-Run over folder of files
        c_bat, l_bat = make_card("Batch-Run Over Multiple Files")
        lbl_bat = QLabel("Run the active algorithm over every Touchstone/NPZ/MAT/HDF5 file in a folder and save a summary CSV.")
        lbl_bat.setProperty("role", "muted")
        lbl_bat.setWordWrap(True)
        l_bat.addWidget(lbl_bat)
        self.btn_batch = make_secondary_button(
            "Batch-Run Folder...",
            "Select an input folder of measurement files to process with the currently selected algorithm.",
            on_batch_run,
        )
        self.btn_batch.setEnabled(on_batch_run is not None)
        l_bat.addLayout(right_aligned_row(self.btn_batch))
        left_lay.addWidget(c_bat)

        # Card 5: Scientific Verification
        c_tst, l_tst = make_card("Scientific Verification (pytest)")
        lbl_tst = QLabel("Runs unit tests and known-answer synthetic point-scatterer & 2D MoM benchmarks.")
        lbl_tst.setProperty("role", "muted")
        lbl_tst.setWordWrap(True)
        l_tst.addWidget(lbl_tst)
        self.btn_pytest = make_secondary_button(
            "Run Validation Suite (pytest)",
            "Execute full pytest verification suite in background worker.",
            on_pytest,
        )
        l_tst.addLayout(right_aligned_row(self.btn_pytest))
        left_lay.addWidget(c_tst)
        left_lay.addStretch(1)

        # Right side: Output log + Open Folder button
        c_log, l_log = make_card("Output Log & Written Artifacts")
        top_log = QHBoxLayout()
        self.lbl_last_path = QLabel("Last export: -")
        self.lbl_last_path.setProperty("role", "muted")
        self.btn_open_folder = make_secondary_button(
            "Open Folder",
            "Open the folder containing the last exported file or bundle.",
            self._on_open_folder,
        )
        self.btn_open_folder.setEnabled(False)
        top_log.addWidget(self.lbl_last_path, 1)
        top_log.addWidget(self.btn_open_folder)
        l_log.addLayout(top_log)

        self.txt_export_log = QPlainTextEdit()
        self.txt_export_log.setReadOnly(True)
        l_log.addWidget(self.txt_export_log, 1)

        splitter.addWidget(make_scroll_column(left_inner))
        splitter.addWidget(c_log)
        splitter.setSizes([470, 620])
        root.addWidget(splitter, 1)

    def record_export_path(self, path: str | Path, message: str) -> None:
        p = Path(path)
        folder = p if p.is_dir() else p.parent
        self._last_export_dir = folder
        self.lbl_last_path.setText(f"Last export: {p}")
        self.btn_open_folder.setEnabled(folder.exists())
        self.txt_export_log.setPlainText(message)

    def _on_open_folder(self) -> None:
        if self._last_export_dir is not None and self._last_export_dir.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._last_export_dir)))
