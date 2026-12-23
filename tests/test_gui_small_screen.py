"""The Algorithms page fits a 1920x1080 display at 150 % scaling (about 1280x640 for the window)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# Offscreen Qt has no fonts of its own and its fallback glyphs are far wider than real text.
FONT_DIR = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
if FONT_DIR.is_dir():
    os.environ.setdefault("QT_QPA_FONTDIR", str(FONT_DIR))
needs_fonts = pytest.mark.skipif(not FONT_DIR.is_dir(), reason="text widths need real fonts")


@pytest.fixture(scope="module")
def win():
    from PySide6.QtWidgets import QApplication

    from mwi_lab.gui.app import MWILabMainWindow

    app = QApplication.instance() or QApplication([])
    w = MWILabMainWindow()
    w.resize(1280, 640)
    w._goto_page("imaging.algorithms")
    w.show()
    app.processEvents()
    yield w
    w.close()


@needs_fonts
@pytest.mark.parametrize("preset", ["focus", "standard"])
def test_algorithms_columns_stay_inside_the_page(win, preset):
    from PySide6.QtWidgets import QApplication, QScrollArea, QSplitter

    win.apply_layout_preset(preset)
    QApplication.processEvents()
    assert (win.width(), win.height()) == (1280, 640)
    page = win.algorithms_panel
    content = page.findChild(QScrollArea).widget()
    assert content.minimumSizeHint().width() <= page.width()
    splitter = page.findChildren(QSplitter)[0]
    for position in (0, splitter.width() // 2, splitter.width()):  # drag the divider to both ends
        splitter.moveSplitter(position, 1)
        QApplication.processEvents()
        for i in range(splitter.count()):
            g = splitter.widget(i).geometry()
            assert g.width() >= 300 and g.left() >= 0 and g.right() <= splitter.width()


def test_every_page_scrolls_instead_of_squashing_its_content(win):
    from PySide6.QtWidgets import QApplication, QScrollArea

    win.apply_layout_preset("standard")
    for index in range(win.tabs.count()):
        win.tabs.setCurrentIndex(index)
        QApplication.processEvents()
        page = win.stack.widget(index)
        scroll = page.findChild(QScrollArea)
        content, view = scroll.widget(), scroll.viewport()
        need = content.minimumSizeHint()
        assert content.width() >= need.width() and content.height() >= need.height(), type(page).__name__
        assert scroll.verticalScrollBar().maximum() == max(0, content.height() - view.height())
        assert scroll.horizontalScrollBar().maximum() == max(0, content.width() - view.width())


def test_focus_shortcut_also_leaves_focus_layout(win):
    win.apply_layout_preset("standard")
    win._on_toggle_focus_layout()
    assert win.dock_properties.isHidden()
    win._on_toggle_focus_layout()
    assert not win.dock_properties.isHidden()
