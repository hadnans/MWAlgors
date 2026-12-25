"""The text check of the window must see the faults it is there for."""

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QTableWidget, QTableWidgetItem, QWidget

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def audit_module():
    spec = importlib.util.spec_from_file_location("gui_audit", ROOT / "tools" / "gui_audit.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["gui_audit"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def audit(audit_module):
    QApplication.instance() or QApplication([])
    a = audit_module.Audit(set(audit_module.CHECKS))
    a.scenario = "test"
    return a


def _checks(audit):
    return {p.check for p in audit.found}


def test_cut_text_and_clipped_widget_are_reported(audit):
    box = QWidget()
    box.resize(300, 100)
    label = QLabel("a sentence that is far too long for this place", box)
    label.setGeometry(0, 0, 60, 20)
    button = QPushButton("Run", box)
    button.setGeometry(250, 10, 90, 30)
    box.show()
    audit.fits(label)
    audit.fits(button)
    assert {"TEXT_CUT", "CLIPPED"} <= _checks(audit)


def test_a_label_that_fits_is_not_reported(audit):
    box = QWidget()
    box.resize(300, 100)
    label = QLabel("short", box)
    label.setGeometry(0, 0, 200, 30)
    box.show()
    audit.fits(label)
    assert audit.found == []


def test_raw_names_and_counting_from_zero_but_not_file_names(audit):
    for text in ("Run born_tikhonov now", "Ch 0 (Tx 0 -> Rx 1)", r"Opened C:\data\my_first_scan.s2p"):
        audit.words(QLabel(text), "page")
    assert [p.where for p in audit.found if p.check == "RAW_NAME"] == ["born_tikhonov"]
    assert sum(p.check == "COUNTS_FROM_0" for p in audit.found) == 1


def test_a_table_with_too_few_rows_in_view_is_reported(audit):
    table = QTableWidget(20, 2)
    table.setHorizontalHeaderLabels(["A", "B"])
    for r in range(20):
        table.setItem(r, 0, QTableWidgetItem(str(r)))
    table.resize(240, 60)
    table.show()
    QApplication.processEvents()
    audit.table(table, "page")
    assert "FEW_ROWS" in _checks(audit)
