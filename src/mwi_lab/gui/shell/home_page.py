"""Home workspace page (Phase 6): Start / Recent / Guide cards in a 3-column grid.

Every button calls an existing main-window handler passed in as a callback;
the page itself holds no application logic.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QScrollArea, QVBoxLayout, QWidget

from mwi_lab.gui.shell.stepper import STEP_DEFS
from mwi_lab.gui.widgets import make_card, make_page_header, make_primary_button, make_secondary_button


def format_recent(path: str) -> str:
    """`path` plus the file's modification date (or 'missing').

    A key like "D:\\scans\\target (28 files)" names a scan made of several files.
    """
    real = re.sub(r" \(\d+ files\)$", "", path)
    try:
        stamp = datetime.fromtimestamp(Path(real).stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    except OSError:
        stamp = "missing"
    return f"{path}   ({stamp})"


class HomePage(QWidget):
    """`#HomePage`: shown on startup while no dataset is loaded."""

    def __init__(
        self,
        on_open_file: Callable[[], None],
        on_open_folder: Callable[[], None],
        on_open_session: Callable[[], None],
        on_demo_point: Callable[[], None],
        on_demo_2d: Callable[[], None],
        on_demo_tissue: Callable[[], None],
        on_open_recent: Callable[[str], None],
        on_show_step: Callable[[str], None],
        parent: QWidget | None = None,
        on_tutorial: Callable[[], None] | None = None,
        on_quick_image: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("HomePage")
        self._on_open_recent = on_open_recent

        grid = QGridLayout(self)
        grid.setContentsMargins(16, 12, 16, 12)
        grid.setSpacing(12)
        grid.addWidget(
            make_page_header("Welcome to mwi_lab", "Microwave imaging & sensing laboratory. Start here, then follow the stepper."),
            0, 0, 1, 3,
        )

        # ---- Start ----
        start, sl = make_card("Start")
        self.btn_quick_image = None
        if on_quick_image is not None:
            self.btn_quick_image = make_primary_button(
                "Quick Image", "Files to picture in one click (F6).", on_quick_image
            )
            sl.addWidget(self.btn_quick_image)
        self.btn_open_file = make_secondary_button("Open file...", "Touchstone, CSV, NPZ, MAT or HDF5.", on_open_file)
        self.btn_open_folder = make_secondary_button(
            "Open folder of Touchstone...", "Assemble a multi-S2P folder.", on_open_folder
        )
        self.btn_open_session = make_secondary_button("Open session...", "Restore a .mwisession file.", on_open_session)
        self.btn_workbench = make_secondary_button(
            "Workbench", "Every step from scan to image on one screen (Ctrl+8).",
            lambda *_: on_show_step("workbench.recipe"),
        )
        for b in (self.btn_open_file, self.btn_open_folder, self.btn_open_session, self.btn_workbench):
            sl.addWidget(b)
        self.btn_restore = make_primary_button(
            "Restore unsaved work", "The app did not close normally last time.", lambda *_: self._on_restore()
        )
        self.btn_restore.setVisible(False)
        self._on_restore: Callable[[], None] = lambda: None
        sl.addWidget(self.btn_restore)
        lbl_demo = QLabel("Demo datasets")
        lbl_demo.setProperty("role", "caption")
        sl.addSpacing(6)
        sl.addWidget(lbl_demo)
        self.btn_demo_point = make_secondary_button("Point scatterer", "Synthetic point scatterer.", on_demo_point)
        self.btn_demo_2d = make_secondary_button("2-D MoM phantom", "Synthetic 2-D MoM phantom.", on_demo_2d)
        self.btn_demo_tissue = make_secondary_button("Tissue phantom", "Dispersive tissue phantom.", on_demo_tissue)
        for b in (self.btn_demo_point, self.btn_demo_2d, self.btn_demo_tissue):
            sl.addWidget(b)
        self.btn_tutorial = None
        if on_tutorial is not None:
            self.btn_tutorial = make_secondary_button("Step-by-step tutorial", "7-step walkthrough.", on_tutorial)
            sl.addWidget(self.btn_tutorial)
        sl.addStretch(1)
        grid.addWidget(start, 1, 0)

        # ---- Recent ----
        recent, rl = make_card("Recent")
        self.lst_recent = QListWidget()
        self.lst_recent.setToolTip("Click to open.")
        self.lst_recent.itemClicked.connect(self._on_recent_clicked)
        self.lbl_no_recent = QLabel("Files you open appear here.")
        self.lbl_no_recent.setProperty("role", "muted")
        rl.addWidget(self.lst_recent, 1)
        rl.addWidget(self.lbl_no_recent, 0, Qt.AlignmentFlag.AlignTop)
        grid.addWidget(recent, 1, 1)

        # ---- Guide ----
        guide, gl = make_card("Guide: 7 steps")
        guide_scroll = QScrollArea()
        guide_scroll.setWidgetResizable(True)
        guide_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        guide_inner = QWidget()
        guide_lay = QVBoxLayout(guide_inner)
        guide_lay.setContentsMargins(2, 2, 6, 2)
        guide_lay.setSpacing(8)
        for _sid, title, page_id, desc in STEP_DEFS:
            row_w = QWidget()
            row_l = QHBoxLayout(row_w)
            row_l.setContentsMargins(0, 0, 0, 0)
            row_l.setSpacing(8)
            txt_col = QVBoxLayout()
            txt_col.setContentsMargins(0, 0, 0, 0)
            txt_col.setSpacing(2)
            row_title = QLabel(f"<b>{title}</b>")
            row_desc = QLabel(desc)
            row_desc.setWordWrap(True)
            row_desc.setProperty("role", "muted")
            txt_col.addWidget(row_title)
            txt_col.addWidget(row_desc)
            btn = make_secondary_button("Show me", f"Go to {title}.", lambda _=False, p=page_id: on_show_step(p))
            row_l.addLayout(txt_col, 1)
            row_l.addWidget(btn, 0, Qt.AlignmentFlag.AlignTop)
            guide_lay.addWidget(row_w)
        guide_lay.addStretch(1)
        guide_scroll.setWidget(guide_inner)
        gl.addWidget(guide_scroll, 1)
        grid.addWidget(guide, 1, 2)

        for col in range(3):
            grid.setColumnStretch(col, 1)
        grid.setRowStretch(1, 1)
        self.refresh_recent([])

    def show_restore(self, on_restore: Callable[[], None]) -> None:
        self._on_restore = on_restore
        self.btn_restore.setVisible(True)

    def hide_restore(self) -> None:
        self.btn_restore.setVisible(False)

    def refresh_recent(self, recent_files: Sequence[str]) -> None:
        self.lst_recent.clear()
        for p in recent_files:
            item = QListWidgetItem(format_recent(p))
            item.setData(Qt.ItemDataRole.UserRole, p)
            self.lst_recent.addItem(item)
        self.lbl_no_recent.setVisible(not recent_files)
        self.lst_recent.setVisible(bool(recent_files))

    def _on_recent_clicked(self, item: QListWidgetItem) -> None:
        path = item.data(Qt.ItemDataRole.UserRole)
        if path:
            self._on_open_recent(str(path))
