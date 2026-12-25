"""Readable colours in every theme, transitions, and the guided tutorial."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

from mwi_lab.gui.theme import PALETTES, active, contrast, readable  # noqa: E402

# (text, background) pairs the stylesheet really uses
TEXT_PAIRS = [
    ("text", "bg_window"), ("text", "bg_card"), ("text", "bg_input"), ("text", "selection_bg"), ("text", "bg_hover"),
    ("text_muted", "bg_window"), ("text_muted", "bg_card"), ("text_muted", "bg_surface"), ("text_muted", "header_bg"),
    ("accent_text", "accent"), ("accent_text", "accent_pressed"), ("accent_fg", "bg_card"), ("accent_fg", "bg_window"),
    ("accent_fg", "selection_bg"), ("success", "bg_card"), ("success", "success_bg"), ("warning", "bg_card"),
    ("error", "bg_card"), ("plot_fg", "plot_bg"), ("rail_fg", "rail_bg"),
]


@pytest.mark.parametrize("theme", PALETTES)
def test_text_and_outlines_stand_out(theme):
    c = PALETTES[theme]
    low = [(a, b, round(contrast(c[a], c[b]), 2)) for a, b in TEXT_PAIRS if contrast(c[a], c[b]) < 4.5]
    low += [(a, "bg_card", round(contrast(c[a], c["bg_card"]), 2))
            for a in ("border_input", "text_disabled") if contrast(c[a], c["bg_card"]) < 3.0]
    assert not low


@pytest.fixture()
def light():
    before = active.current()
    active.set_current("light")
    yield
    active.set_current(before)


def test_curve_colours_are_readable_on_white(light):
    from mwi_lab.gui.plotting import CURVE_COLORS

    drawn = [readable(col) for col in CURVE_COLORS]
    assert all(contrast(col, PALETTES["light"]["bg_card"]) >= 3.0 for col in drawn)
    assert len(set(drawn)) == len(drawn)


@pytest.fixture(scope="module")
def win():
    from PySide6.QtWidgets import QApplication

    from mwi_lab.gui.app import MWILabMainWindow

    app = QApplication.instance() or QApplication([])
    w = MWILabMainWindow(initial_theme="dark")
    w.resize(1420, 880)
    w.show()
    app.processEvents()
    yield w
    w.close()


@pytest.fixture()
def tour(win):
    from PySide6.QtWidgets import QApplication

    win._goto_workspace_home()
    win._on_open_tutorial()
    card = win._tutorial_dlg
    card._pick_step(0)
    QApplication.processEvents()
    yield card
    card.close()


def _icon_colour(button):
    image = button.icon().pixmap(18, 18).toImage()
    pixels = [image.pixelColor(x, y) for x in range(image.width()) for y in range(image.height())]
    return max(pixels, key=lambda c: c.alpha()).name().upper()


def test_icons_and_legends_follow_a_theme_switch(win):
    button = win.command_bar.btn_reset_raw
    button.setEnabled(True)
    legend = win.sparam_panel.plot_s11.legend
    for theme in ("light", "dark"):
        win._on_toggle_theme()
        assert win.current_theme == theme
        assert _icon_colour(button) == PALETTES[theme]["text"].upper()
        assert legend.opts["brush"].color().name().upper() == PALETTES[theme]["plot_bg"].upper()


def test_tutorial_visits_every_control(win, tour):
    """Each stop finds its own control (not the fallback), and the card never covers it."""
    from PySide6.QtCore import QRectF
    from PySide6.QtWidgets import QApplication

    from mwi_lab.gui.tutorial_dialog import TUTORIAL_STEPS, TUTORIAL_STOPS

    assert "Load a scan first" not in tour.lbl_text.text()
    tour._idx, tour._stop_idx = 3, 1
    tour._open_page_if_needed()
    tour._render_stop()
    assert "Load a scan first" in tour.lbl_text.text()  # the DSP plot is hidden until there is data
    win._on_load_demo_scan()
    win.tasks.wait_all(30)
    tour._pick_step(0)

    seen = 0
    while True:
        stop = tour._stop()
        QApplication.processEvents()
        widget, _part = tour._target()
        if stop.target:
            expected = win
            for name in stop.target.split("."):
                expected = getattr(expected, name)
            assert widget is expected, stop
        assert tour._pointer.ring is not None, stop
        card = QRectF(tour.geometry())
        assert win.rect().contains(tour.geometry()), stop
        assert not card.intersects(tour._pointer.ring), stop
        assert tour._pointer.arrow_line() is not None, stop
        seen += 1
        if tour.is_last():
            break
        tour._next()
    skipped = len(TUTORIAL_STEPS)  # a step whose page is already open starts at its second stop
    assert seen >= sum(map(len, TUTORIAL_STOPS.values())) - skipped
    tour._next()
    assert tour.isHidden() and tour._pointer.isHidden()


def test_app_stays_usable_and_clicking_the_target_moves_on(win, tour):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    rail = win.shell.activity_bar.button("data")
    at = rail.mapTo(win, rail.rect().center())
    assert win.childAt(at) is rail  # the arrow layer lets the click through
    QTest.mouseClick(rail, Qt.MouseButton.LeftButton, pos=QPoint(20, 20))
    assert win.shell.current_workspace == "data"
    QTest.qWait(450)
    assert (tour._idx, tour._stop_idx) == (0, 1)
    tour._prev()
    assert (tour._idx, tour._stop_idx) == (0, 0)


def test_page_fade_leaves_nothing_behind(win, monkeypatch):
    from PySide6.QtTest import QTest

    from mwi_lab.gui import motion

    monkeypatch.setattr(motion, "enabled", lambda: True)
    for index in (0, 7, 8, 4):
        win.tabs.setCurrentIndex(index)
    assert len(win.shell.workspace_stack.findChildren(motion._Blend)) >= 1
    win._on_toggle_theme()
    win._on_toggle_theme()
    assert win.current_theme == "dark"
    # a busy computer needs longer than the fade itself
    for _ in range(50):
        QTest.qWait(100)
        if not win.findChildren(motion._Blend):
            break
    assert not win.findChildren(motion._Blend)
