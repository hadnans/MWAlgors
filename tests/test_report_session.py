"""9.14: one-press report, and a session that keeps every run."""

import time

import pytest

from mwi_lab.export.lab_report import generate_lab_report


@pytest.fixture
def main_window():
    from PySide6.QtWidgets import QApplication

    from mwi_lab.gui.app import MWILabMainWindow

    QApplication.instance() or QApplication([])

    win = MWILabMainWindow()
    yield win
    win.close()


def _load(win):
    from PySide6.QtWidgets import QApplication

    win._on_generate_point_scatterer()
    end = time.monotonic() + 30
    while win.dataset is None and time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.02)


def test_save_reopen_and_compare_two_runs(tmp_path, main_window):
    win = main_window
    _load(win)
    for aid in ("bpa", "robust_image"):
        win.experiment_mgr.run_and_record(win.dataset, win._current_domain(), aid)
    path = tmp_path / "two.mwisession"
    from mwi_lab.gui.session import save_session

    save_session(path, win.state, win._all_marker_plots(), records=win.experiment_mgr.records)
    win.experiment_mgr.records.clear()
    win._open_session_file(path)
    records = win.experiment_mgr.records
    assert [r.algorithm_id for r in records] == ["bpa", "robust_image"]
    assert records[0].result.normalized_image is not None
    win.comparison_panel.show_multi_comparison(records)
    assert len(win.comparison_panel._last_multi_records) == 2


def test_report_of_a_picture_that_is_not_supported_says_so(tmp_path, main_window):
    win = main_window
    _load(win)
    rec = win.experiment_mgr.run_and_record(win.dataset, win._current_domain(), "bpa")
    rec.result.metadata["evidence"] = {"grade": "not supported", "sentence": "Not supported: the paths do not agree."}
    page, pdf = generate_lab_report(win.dataset, results=[rec.result], output_dir=tmp_path)
    text = page.read_text(encoding="utf-8")
    assert "THIS PICTURE IS NOT SUPPORTED" in text and "How far to trust" in text and "Steps" in text
    assert pdf.stat().st_size > 1000
