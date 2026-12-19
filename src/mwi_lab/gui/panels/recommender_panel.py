"""Automatic Algorithm Recommender Panel with one-click Run This."""

from __future__ import annotations

from typing import Any, Callable, Optional
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFormLayout,
    QHeaderView,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.gui.widgets import (
    constrain_input,
    make_card,
    make_page_header,
    make_primary_button,
    make_secondary_button,
    right_aligned_row,
)


class RecommenderPanel(QWidget):
    """Interactive objective & speed questionnaire recommending compatible algorithms with one-click run."""

    def __init__(
        self,
        on_recommend: Callable[[], None],
        on_run_recommended: Optional[Callable[[str], None]] = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._on_run_recommended = on_run_recommended
        self._rec_ids: list[str] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(8)
        root.addWidget(
            make_page_header(
                "Algorithm Recommender",
                "Select your imaging goal and compute budget to rank compatible algorithms and launch the best fit in one click.",
            )
        )

        c_q, l_q = make_card("Analysis Questionnaire")
        f_q = QFormLayout()
        f_q.setSpacing(8)
        f_q.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.cb_obj = QComboBox()
        self.cb_obj.addItems(
            ["localize_target", "quantify_permittivity", "suppress_clutter", "classify_signal", "metrology_calibration"]
        )
        self.cb_obj.setToolTip("Primary scientific objective.")
        constrain_input(self.cb_obj, 180, 240)

        self.cb_speed = QComboBox()
        self.cb_speed.addItems(["balanced", "real_time", "offline_high_accuracy"])
        self.cb_speed.setToolTip("Acceptable compute latency trade-off.")
        constrain_input(self.cb_speed, 180, 240)

        f_q.addRow("Objective:", self.cb_obj)
        f_q.addRow("Speed Priority:", self.cb_speed)
        l_q.addLayout(f_q)

        self.btn_rec = make_primary_button(
            "Recommend Compatible Algorithms",
            "Rank compatible methods and explain requirements and failure limits.",
            on_recommend,
        )
        self.btn_run_this = make_secondary_button(
            "Run Selected Recommendation",
            "Jump to Algorithms and run the highlighted recommended algorithm.",
            self._handle_run_selected,
        )
        self.btn_run_this.setEnabled(False)
        l_q.addLayout(right_aligned_row(self.btn_run_this, self.btn_rec))
        root.addWidget(c_q)

        split = QSplitter(Qt.Orientation.Vertical)
        c_tbl, l_tbl = make_card("Ranked Recommendations (Select row -> Run Selected Recommendation)")
        self.tbl_rec = QTableWidget(0, 5)
        self.tbl_rec.setAlternatingRowColors(True)
        self.tbl_rec.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tbl_rec.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_rec.setHorizontalHeaderLabels(["Fit Score", "ID", "Name", "Status", "Why It Fits"])
        hdr = self.tbl_rec.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        l_tbl.addWidget(self.tbl_rec)

        c_out, l_out = make_card("Detailed Rationale, Requirements & Failure Limits")
        self.txt_rec = QPlainTextEdit()
        self.txt_rec.setReadOnly(True)
        l_out.addWidget(self.txt_rec, 1)

        split.addWidget(c_tbl)
        split.addWidget(c_out)
        split.setSizes([240, 260])
        root.addWidget(split, 1)

    def set_recommendations(self, recs: list[Any]) -> None:
        self._rec_ids = [r.algorithm_id for r in recs]
        self.tbl_rec.setRowCount(len(recs))
        for i, r in enumerate(recs):
            self.tbl_rec.setItem(i, 0, QTableWidgetItem(f"{r.fit_score:.1f}"))
            self.tbl_rec.setItem(i, 1, QTableWidgetItem(str(r.algorithm_id)))
            self.tbl_rec.setItem(i, 2, QTableWidgetItem(str(r.name)))
            self.tbl_rec.setItem(i, 3, QTableWidgetItem(str(r.compatibility_status)))
            self.tbl_rec.setItem(i, 4, QTableWidgetItem(str(r.why_it_fits)))
        if recs:
            self.tbl_rec.selectRow(0)
        self.btn_run_this.setEnabled(bool(recs) and self._on_run_recommended is not None)

    def _handle_run_selected(self) -> None:
        if self._on_run_recommended is None or not self._rec_ids:
            return
        row = max(0, self.tbl_rec.currentRow())
        if row < len(self._rec_ids):
            self._on_run_recommended(self._rec_ids[row])
