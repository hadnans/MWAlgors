"""The Machine Learning page shows what the studies found, including when there is no answer."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from mwi_lab.algorithms.ml.studies import check_channels, cross_validate, group_channels
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.gui.panels.mldl_panel import MLDLPanel, guess_group, guess_label


@pytest.fixture
def panel():
    QApplication.instance() or QApplication([])
    p = MLDLPanel(lambda: None)
    yield p
    p.close()


def _ds() -> MWIDataset:
    f = np.linspace(1e9, 5e9, 101)
    rng = np.random.default_rng(0)
    s = 10 ** (rng.normal(-30, 1, 20)[:, None] / 20) * np.exp(-2j * np.pi * f * 2e-9)
    s[4] *= 0.05
    return MWIDataset(S=s[None], frequencies=f)


def test_names_are_guessed_from_files() -> None:
    assert guess_label("D:/x/Phantom_Metal_T1_R2.s2p") == "Phantom_Metal"
    assert guess_group("EmptyBeakerA_T1_R3_v2.s2p") == "EmptyBeakerA_T1_R3"


def test_unusual_channel_is_named(panel) -> None:
    panel.show_check(check_channels(_ds()))
    assert "level -26" in panel.findings.text() and panel.tiles.values[1].text() == "1"
    panel.refresh_theme()


def test_groups_and_training_results(panel) -> None:
    panel.show_groups(group_channels(_ds()))
    assert panel.txt_ml_out.toPlainText()
    rng = np.random.default_rng(1)
    y = np.repeat([0, 1], 8)
    res = cross_validate(rng.normal(size=(16, 3)) + 4 * y[:, None], y, np.arange(16), n_permutations=30)
    panel.cb_ml_mode.setCurrentIndex(3)
    panel.show_training(res, ["note"])
    assert "same phantom name" in panel.findings.text()
    assert "%" in panel.tiles.values[0].text()


def test_scan_list_is_editable_and_has_no_duplicates(panel) -> None:
    panel.add_scans(["a/A_T1_R2.s2p", "a/A_T1_R3.s2p"])
    panel.add_scans(["a/A_T1_R2.s2p"])
    paths, labels, groups = panel.scan_table()
    assert paths == ["a/A_T1_R2.s2p", "a/A_T1_R3.s2p"] and labels == ["A", "A"] and groups == ["A_T1_R2", "A_T1_R3"]
    panel.tbl_scans.selectRow(0)
    panel._remove_selected()
    assert panel.tbl_scans.rowCount() == 1


def test_reason_is_shown_when_there_is_no_answer(panel) -> None:
    panel.show_message("warn", "Set the antenna positions first.")
    assert "antenna positions" in panel.findings.text() and "antenna positions" in panel.txt_ml_out.toPlainText()
