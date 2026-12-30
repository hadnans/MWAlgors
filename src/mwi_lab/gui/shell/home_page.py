"""Home workspace page (Phase 6): one large button, the recent scans, and the rest under More.

Every button calls an existing main-window handler passed in as a callback;
the page itself holds no application logic.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QVBoxLayout, QWidget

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

        outer = QHBoxLayout(self)
        outer.setContentsMargins(16, 12, 16, 12)
        column = QWidget()
        column.setMaximumWidth(640)
        col = QVBoxLayout(column)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(12)
        outer.addStretch(1)
        outer.addWidget(column, 3)
        outer.addStretch(1)
        col.addWidget(make_page_header("Welcome to mwi_lab", "Make a picture from your scan."))

        self.btn_quick_image = None
        if on_quick_image is not None:
            self.btn_quick_image = make_primary_button("Make an image", "Files to picture in one click (F6).", on_quick_image)
            self.btn_quick_image.setMinimumHeight(56)
            col.addWidget(self.btn_quick_image)
        self.btn_restore = make_primary_button(
            "Restore unsaved work", "The app did not close normally last time.", lambda *_: self._on_restore()
        )
        self.btn_restore.setVisible(False)
        self._on_restore: Callable[[], None] = lambda: None
        col.addWidget(self.btn_restore)

        # ---- Recent ----
        recent, rl = make_card("Recent")
        self.lst_recent = QListWidget()
        self.lst_recent.setToolTip("Click to open.")
        self.lst_recent.itemClicked.connect(self._on_recent_clicked)
        self.lbl_no_recent = QLabel("Files you open appear here.")
        self.lbl_no_recent.setProperty("role", "muted")
        rl.addWidget(self.lst_recent, 1)
        rl.addWidget(self.lbl_no_recent, 0, Qt.AlignmentFlag.AlignTop)
        col.addWidget(recent, 1)

        # ---- More ----
        self.btn_more = make_secondary_button("More", "Open files and folders, sessions, demo data and the tutorial.", lambda *_: None)
        self.btn_more.setCheckable(True)
        col.addWidget(self.btn_more, 0, Qt.AlignmentFlag.AlignLeft)
        self.more = QWidget()
        sl = QGridLayout(self.more)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(8)
        self.more.setVisible(False)
        self.btn_more.toggled.connect(self.more.setVisible)
        col.addWidget(self.more)

        self.btn_open_file = make_secondary_button("Open file...", "Touchstone, CSV, NPZ, MAT or HDF5.", on_open_file)
        self.btn_open_folder = make_secondary_button(
            "Open folder of Touchstone...", "Assemble a multi-S2P folder.", on_open_folder
        )
        self.btn_open_session = make_secondary_button("Open session...", "Restore a .mwisession file.", on_open_session)
        self.btn_workbench = make_secondary_button(
            "Workbench", "Every step from scan to image on one screen (Ctrl+8).",
            lambda *_: on_show_step("workbench.recipe"),
        )
        self.btn_demo_point = make_secondary_button("Demo: point scatterer", "Synthetic point scatterer.", on_demo_point)
        self.btn_demo_2d = make_secondary_button("Demo: 2-D phantom", "Synthetic 2-D MoM phantom.", on_demo_2d)
        self.btn_demo_tissue = make_secondary_button("Demo: tissue phantom", "Dispersive tissue phantom.", on_demo_tissue)
        items = [self.btn_open_file, self.btn_open_folder, self.btn_open_session, self.btn_workbench,
                 self.btn_demo_point, self.btn_demo_2d, self.btn_demo_tissue]
        self.btn_tutorial = None
        if on_tutorial is not None:
            self.btn_tutorial = make_secondary_button("Step-by-step tutorial", "7-step walkthrough.", on_tutorial)
            items.append(self.btn_tutorial)
        for n, b in enumerate(items):
            sl.addWidget(b, n // 2, n % 2)
        col.addStretch(0)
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
