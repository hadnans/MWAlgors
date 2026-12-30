"""Command palette, import, calibration, CSV, result and error windows, and the algorithm information."""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

rf = pytest.importorskip("skrf")
pd = pytest.importorskip("pandas")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QPlainTextEdit, QPushButton  # noqa: E402

from mwi_lab.core.dataset import MWIDataset, ReconstructionResult  # noqa: E402
from mwi_lab.gui import command_palette  # noqa: E402
from mwi_lab.gui.command_palette import Command, CommandPaletteDialog, rank  # noqa: E402
from mwi_lab.gui.import_dialog import coverage  # noqa: E402
from mwi_lab.preprocessing.calibration import standard_on_grid  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def win(app):
    from mwi_lab.gui.app import MWILabMainWindow

    w = MWILabMainWindow(initial_theme="dark")
    w.resize(1366, 768)
    w.show()
    w._on_generate_point_scatterer()
    assert w.tasks.wait_all(60)
    app.processEvents()
    yield w
    w.close()


# ------------------------------------------------------------------ command palette
@pytest.fixture()
def palette(app, monkeypatch):
    monkeypatch.setattr(command_palette, "_used", [])
    ran: list[str] = []
    names = ("Open scan", "Open session", "Save session", "Run")
    commands = [Command(n, lambda n=n: ran.append(n)) for n in names]
    commands.append(Command("Undo", lambda: ran.append("Undo"), why_not="There is nothing to undo."))
    commands.append(Command("Delay-and-Sum", lambda: ran.append("das"), keywords="das", only_when_typed=True))
    dlg = CommandPaletteDialog(commands)
    dlg.show()
    yield dlg, ran
    dlg.close()


def _shown(dlg):
    return [dlg.lst.item(i).text() for i in range(dlg.lst.count())]


def test_typing_and_enter_runs_the_first_hit(palette):
    dlg, ran = palette
    QTest.keyClicks(dlg.ed_query, "sess")
    assert _shown(dlg) == ["Open session", "Save session"]
    QTest.keyClick(dlg.ed_query, Qt.Key.Key_Return)
    assert ran == ["Open session"]
    assert not dlg.isVisible()


def test_the_arrow_keys_choose_and_go_round(palette):
    dlg, ran = palette
    QTest.keyClicks(dlg.ed_query, "open")
    for key, row in ((Qt.Key.Key_Down, 1), (Qt.Key.Key_Down, 0), (Qt.Key.Key_Up, 1)):
        QTest.keyClick(dlg.ed_query, key)
        assert dlg.lst.currentRow() == row
    QTest.keyClick(dlg.ed_query, Qt.Key.Key_Return)
    assert ran == ["Open session"]


def test_a_command_that_cannot_run_says_why_and_stays(palette):
    dlg, ran = palette
    QTest.keyClicks(dlg.ed_query, "undo")
    assert dlg.lbl_count.text() == "There is nothing to undo."
    QTest.keyClick(dlg.ed_query, Qt.Key.Key_Return)
    assert ran == [] and dlg.isVisible()
    dlg.ed_query.setText("no such thing")
    assert dlg.lst.count() == 0 and dlg.lbl_count.text() == "Nothing found"
    QTest.keyClick(dlg.ed_query, Qt.Key.Key_Return)  # nothing to run, and no error


def test_ranking(monkeypatch):
    monkeypatch.setattr(command_palette, "_used", ["Used"])

    def best(query, *commands):
        hits = sorted((key, c.text) for c in commands if (key := rank(c, query)) is not None)
        return [text for _key, text in hits]

    def cmd(text, **kw):
        return Command(text, lambda: None, **kw)

    long_list = cmd("Delay-and-Sum", keywords="das", only_when_typed=True)
    assert best("", cmd("Used"), cmd("Other"), long_list)[0] == "Used"
    assert "Delay-and-Sum" not in best("", cmd("Used"), long_list)
    assert best("das", cmd("Show dashboard"), long_list)[0] == "Delay-and-Sum"  # its exact short name
    assert best("save", cmd("Autosave now"), cmd("Save session"))[0] == "Save session"
    assert best("run", cmd("Run", why_not="No data."), cmd("Run all"))[0] == "Run all"  # what cannot run comes last
    assert best("ss", cmd("Save session"), cmd("Open scan")) == ["Save session"]  # first letters
    assert best("session save", cmd("Save session"), cmd("Open session")) == ["Save session"]


def test_every_algorithm_and_page_is_in_the_palette(win):
    commands = win._palette_commands()
    names = " | ".join(f"{c.text} {c.keywords}" for c in commands)
    assert all(e.manifest.name in names for e in win.registry.values())
    das = min((c for c in commands if rank(c, "das") is not None), key=lambda c: rank(c, "das"))
    das.run()
    assert win.algorithms_panel.current_id() == "das"
    assert win.tabs.currentIndex() == win.stack.indexOf(win.algorithms_panel)


# ------------------------------------------------------------------ antenna pairs
@pytest.mark.parametrize("pairs, kind, words", [
    ([], "info", ""),
    ([(1, 1), (2, 2), (3, 3)], "info", "3 antennas, each to itself"),
    ([(1, 1), (3, 3)], "warning", "no file for 2"),
    ([(1, 2), (1, 3), (2, 3)], "info", "every pair is there"),
    ([(1, 2), (3, 1), (2, 3)], "info", "every pair is there"),  # a file holds both directions
    ([(1, 2), (2, 3)], "warning", "1 of 3 pairs have no file: 1–3"),
    ([(1, 2), (1, 2)], "warning", "same Tx/Rx pair"),
])
def test_what_the_files_cover(pairs, kind, words):
    got, text = coverage(pairs)
    assert got == kind and words in text


def test_antennas_are_shown_from_one_and_returned_from_zero(app):
    from mwi_lab.gui.dialogs import MultiFilePairDialog

    files = ["a.s2p", "b.s2p", "c.s2p"]
    dlg = MultiFilePairDialog(files)
    dlg.pairs_table.fill(from_first=False)
    assert dlg.pairs_table.pairs() == [(1, 1), (2, 2), (3, 3)]
    assert dlg.pair_overrides() == {"a.s2p": (0, 0), "b.s2p": (1, 1), "c.s2p": (2, 2)}
    dlg.pairs_table.fill(from_first=True)
    assert dlg.pairs_table.pairs() == [(1, 2), (1, 3), (1, 4)]
    assert dlg.notice.kind == "warning" and "3 of 6 pairs" in dlg.notice.text()


# ------------------------------------------------------------------ CSV columns
def test_csv_columns_are_guessed_and_checked(app):
    from mwi_lab.gui.dialogs import CsvColumnsDialog

    head = pd.DataFrame({"f_name": ["x", "y"], "Freq_GHz": [1.0, 2.0], "Tx": [0, 0], "rx": [1, 1],
                         "mag_dB": [-20.0, -26.0], "phase_deg": [10.0, 20.0]})
    dlg = CsvColumnsDialog(head, "scan.csv")
    m = dlg.mapping()
    assert (m.freq_col, m.freq_unit, m.representation, m.col_a, m.col_b, m.mag_unit, m.phase_unit, m.tx_col, m.rx_col) == (
        "Freq_GHz", "ghz", "mag_phase", "mag_dB", "phase_deg", "db", "deg", "Tx", "rx")
    assert m.channel_col is None
    assert dlg.btn_ok.isEnabled() and dlg.notice.kind == "success" and "1 to 2 GHz with |S| up to 0.1" in dlg.notice.text()

    dlg.cb_funit.setCurrentIndex(dlg.cb_funit.findData("hz"))  # 1 Hz cannot be right, but may still be read
    assert dlg.btn_ok.isEnabled() and dlg.notice.kind == "warning"
    dlg.cb_b.setCurrentIndex(dlg.cb_b.findData("mag_dB"))
    assert not dlg.btn_ok.isEnabled() and "three different columns" in dlg.notice.text()
    dlg.cb_b.setCurrentIndex(dlg.cb_b.findData("f_name"))
    assert not dlg.btn_ok.isEnabled() and "does not hold numbers" in dlg.notice.text()


# ------------------------------------------------------------------ calibration with standards
F = np.linspace(1e9, 6e9, 201)
F_STD = np.linspace(0.6e9, 6.5e9, 431)  # the standards were measured with other settings
REFLECTION = {"short": -1.0, "open": 1.0, "load": 0.0}


def _through_cable(f, gamma):
    """What an analyser reads for a reflection `gamma` behind an imperfect 2 ns cable."""
    e00 = 0.08 * np.exp(-2j * np.pi * f * 0.3e-9)
    e11 = 0.12 * np.exp(-2j * np.pi * f * 0.5e-9)
    path = 0.8 * (1 - 0.03 * f / 1e9) * np.exp(-2j * np.pi * f * 2e-9)
    return e00 + path * gamma / (1 - e11 * gamma)


def _object(f):
    return 0.4 * np.exp(-2j * np.pi * f * 1.1e-9) + 0.1 * np.exp(-2j * np.pi * f * 2.6e-9)


def _touchstone(path, f, s):
    rf.Network(f=f, s=np.asarray(s, dtype=complex).reshape(f.size, 1, 1), z0=50, f_unit="hz").write_touchstone(str(path))
    return str(path) + ".s1p"


def _one_antenna():
    return MWIDataset(name="one", frequencies=F, S=_through_cable(F, _object(F)).reshape(1, 1, -1),
                      tx_rx_pairs=np.array([[0, 0]]), measurement_mode="monostatic")


def test_calibration_waits_for_files_that_fit_and_then_finds_the_object(app, tmp_path):
    from mwi_lab.gui.dialogs import CalibrationDialog

    ds, got = _one_antenna(), []
    dlg = CalibrationDialog(ds, got.append, None, initial_tab="sol_1port")
    assert dlg.tabs.currentIndex() == 4 and dlg.lst.currentRow() == 4
    assert not dlg.btn_apply.isEnabled()

    files = {k: _touchstone(tmp_path / k, F_STD, _through_cable(F_STD, g * np.ones(F_STD.size))) for k, g in REFLECTION.items()}
    short_band = _touchstone(tmp_path / "narrow", F_STD[80:200], np.ones(120))
    dlg._sol_s.edit.setText(files["short"])
    dlg._sol_o.edit.setText(files["open"])
    dlg._sol_l.edit.setText(short_band)
    assert not dlg.btn_apply.isEnabled()
    assert "the scan needs 1 to 6 GHz" in dlg._sol_l.note.text()
    dlg._sol_l.edit.setText(str(tmp_path / "missing.s1p"))
    assert not dlg.btn_apply.isEnabled() and "no such file" in dlg._sol_l.note.text()

    dlg._sol_l.edit.setText(files["load"])
    assert dlg.btn_apply.isEnabled() and "converted to the points of the scan" in dlg._sol_l.note.text()
    dlg.btn_apply.click()
    assert len(got) == 1 and got[0].calibration_status == "SOL_1port_calibrated"
    inner = slice(5, -5)
    assert np.max(np.abs(got[0].S[0, 0] - _object(F))[inner]) < 0.004
    assert np.max(np.abs(ds.S[0, 0] - _object(F))) > 0.3  # the loaded data are not touched


def test_a_standard_is_moved_to_the_points_of_the_scan():
    def net(f):
        return rf.Network(f=f, s=_through_cable(f, np.ones(f.size)).reshape(-1, 1, 1), z0=50, f_unit="hz")

    same = net(F)
    assert standard_on_grid(same, F) is same
    moved = standard_on_grid(net(F_STD), F)
    assert np.array_equal(moved.f, F)
    error = np.abs(moved.s[:, 0, 0] - _through_cable(F, np.ones(F.size)))
    linear = np.interp(F, F_STD, _through_cable(F_STD, np.ones(F_STD.size)).real) + 1j * np.interp(
        F, F_STD, _through_cable(F_STD, np.ones(F_STD.size)).imag)
    assert np.sqrt(np.mean(error**2)) < 1e-3 < np.sqrt(np.mean(np.abs(linear - _through_cable(F, np.ones(F.size))) ** 2))
    with pytest.raises(ValueError, match="covers 2 to 6 GHz, the scan needs 1 to 6 GHz"):
        standard_on_grid(net(np.linspace(2e9, 6e9, 101)), F)


# ------------------------------------------------------------------ shortcuts
def test_shortcuts_are_all_there_and_can_be_searched(win):
    from mwi_lab.gui.dialogs import ShortcutsHelpDialog

    dlg = ShortcutsHelpDialog(win.action_registry)
    listed = " | ".join(text for _w, text in dlg._rows)
    assert all(action.text().lower() in listed for spec, action in win.action_registry.all() if spec.shortcut)
    dlg.ed_find.setText("full screen")
    shown = [text for w, text in dlg._rows if not w.isHidden()]
    assert shown and all("full screen" in text for text in shown) and dlg.lbl_none.isHidden()
    dlg.ed_find.setText("zzz")
    assert not dlg.lbl_none.isHidden()


# ------------------------------------------------------------------ result windows
def _volume(n=21):
    g = np.linspace(-0.08, 0.08, n)
    x, y, z = np.meshgrid(g, g, g)
    image = np.exp(-((x - 0.02) ** 2 + (y + 0.01) ** 2 + (z - 0.01) ** 2) / 4e-4)
    res = ReconstructionResult(algorithm_id="das", algorithm_name="DAS", image_shape=image.shape, runtime_s=0.42,
                               complex_image=image.astype(complex), grid_x=g, grid_y=g, grid_z=g)
    res.finalize_representations()
    return res


def test_result_window_shows_only_the_figures_there_are(app):
    from mwi_lab.gui.result_window import AlgorithmResultWindow

    known = AlgorithmResultWindow(_volume(), metrics={"localization_error_m": 0.0021, "SCR_dB": 14.2, "CNR_dB": float("nan")})
    assert [w.text() for w in known.tiles.names] == ["Position error", "Signal to clutter", "Computed in"]
    assert known.tiles.values[0].text() == "2.1 mm"
    assert known.lbl_stale.isHidden() and not known.slice_bar.isHidden()
    known.close()


def test_slices_fit_the_window_and_follow_the_theme(app):
    from mwi_lab.gui.result_window import MultiSliceMontageDialog
    from mwi_lab.gui.theme import PALETTES, active

    before = active.current()
    try:
        for theme in PALETTES:
            active.set_current(theme)
            dlg = MultiSliceMontageDialog(_volume())
            dlg.show()
            app.processEvents()
            for size in ((940, 720), (620, 480)):
                dlg.resize(*size)
                app.processEvents()
                dlg._render_montage()
                shown = dlg._last_pixmap.deviceIndependentSize()
                assert shown.width() <= dlg.lbl_canvas.width() + 1 and shown.height() <= dlg.lbl_canvas.height() + 1
            assert dlg._last_pixmap.toImage().pixelColor(2, 2).name().upper() == PALETTES[theme]["bg_window"].upper()
            dlg.close()
    finally:
        active.set_current(before)


def test_slices_are_cut_where_they_say(app):
    from mwi_lab.gui.result_window import MultiSliceMontageDialog

    res = _volume()
    peak = {0: "z = +8.0 mm", 1: "y = -8.0 mm", 2: "x = +16.0 mm"}  # the nearest grid planes, 8 mm apart
    for axis, title in peak.items():
        dlg = MultiSliceMontageDialog(res, axis_idx=axis)
        dlg._shape = lambda: (3, 7)  # every plane of the 21
        slices, _across, _up, names = dlg._slices()
        assert len(slices) == 21
        assert max(slices, key=lambda s: s[0].max())[1] == title
        image = max(slices, key=lambda s: s[0].max())[0]
        row, col = np.unravel_index(np.argmax(image), image.shape)
        at = {"x": 0.02, "y": -0.01, "z": 0.01}
        assert abs(res.grid_x[col] - at[names[0]]) <= 0.004 and abs(res.grid_y[row] - at[names[1]]) <= 0.004
        dlg.close()


# ------------------------------------------------------------------ errors
def test_error_window_uses_plain_words_and_keeps_the_details(app, monkeypatch):
    from mwi_lab.gui import errors

    text = "Traceback (most recent call last)\n  File 'x.py', line 1\nMemoryError: Unable to allocate 9 GiB"
    before = set(app.topLevelWidgets())
    errors._create_and_show_dialog(text)
    dlg = next(w for w in app.topLevelWidgets() if w not in before and w.isVisible() and w.windowTitle() == "Unexpected Error")
    try:
        assert not dlg.isModal()
        words = " ".join(lbl.text() for lbl in dlg.findChildren(QLabel))
        assert "Not enough memory" in words and "Traceback" not in words
        details = dlg.findChild(QPlainTextEdit)
        assert details.toPlainText() == text and not details.isVisible()
        buttons = {b.text(): b for b in dlg.findChildren(QPushButton)}
        buttons["Show details"].click()
        assert details.isVisible()
        buttons["Copy details"].click()
        assert app.clipboard().text() == text
    finally:
        dlg.close()


# ------------------------------------------------------------------ algorithm information
def test_a_missing_need_is_listed_exactly_when_run_would_refuse(win):
    from dataclasses import replace

    from mwi_lab.gui.panels.algorithms_panel import requirement_list

    ds = win.dataset
    scans = {
        "as loaded": ds,
        "no positions": replace(ds, antenna_positions=None, tx_rx_pairs=None),
        "no phase": replace(ds, S=np.abs(ds.S)),
        "one antenna": replace(ds, S=ds.S[:1, :1], antenna_positions=ds.antenna_positions[:1], tx_rx_pairs=None),
    }
    try:
        for name, scan in scans.items():
            win.state.dataset = scan
            for aid, entry in win.registry.items():
                if entry.kind == "unavailable" or entry.manifest.requires_calibration_standards:
                    continue
                items = requirement_list(entry.manifest, scan, win.context_flags)
                missing = [text for kind, text in items if kind == "warn"]
                comp = win._run_compatibility(entry)
                assert bool(missing) == (not comp.can_run), (name, aid, missing, comp.reasons)
    finally:
        win.state.dataset = ds


def test_the_reading_page_follows_the_theme(win):
    from mwi_lab.gui.theme import PALETTES

    panel = win.algorithms_panel
    try:
        for theme in ("light", "dark"):
            win._apply_theme(theme)
            assert PALETTES[theme]["text_muted"].lower() in panel.txt_edu.toHtml().lower()
            assert PALETTES[theme]["success"].lower() in panel.req_list.label.text().lower()
    finally:
        win._apply_theme("dark")


# ------------------------------------------------------------------ images and the Properties panel
def test_cut_curves_use_the_units_of_the_image(app):
    from mwi_lab.gui.plotting import ImageMarkerWidget

    w = ImageMarkerWidget()
    axes = (w.plot_xcut.getAxis("bottom"), w.plot_ycut.getAxis("left"))
    assert [a.scale for a in axes] == [1e3, 1e3]  # drawn in metres, labelled in millimetres like the image
    w.set_axis_unit_mm()
    assert [a.scale for a in axes] == [1.0, 1.0]


def test_f11_fills_the_screen_with_an_image(app, monkeypatch):
    from mwi_lab.gui.plotting import ImageMarkerWidget

    w, asked = ImageMarkerWidget(), []
    monkeypatch.setattr(w._detach, "toggle_fullscreen", lambda: asked.append(True))
    w.show()
    QTest.keyClick(w.glw, Qt.Key.Key_F11)
    assert asked == [True]
    w.close()


def test_menus_in_the_properties_panel_show_their_whole_text(win, app):
    from PySide6.QtWidgets import QComboBox, QStyle, QStyleOptionComboBox

    win.dock_properties.show()
    cut = []
    for i in range(win.tabs.count()):
        page = win.stack.widget(i)
        form = page.properties_widget() if hasattr(page, "properties_widget") else None
        if form is None:
            continue
        win.tabs.setCurrentIndex(i)
        app.processEvents()
        for box in form.findChildren(QComboBox):
            if not box.isVisible() or not box.count():
                continue
            option = QStyleOptionComboBox()
            box.initStyleOption(option)
            room = box.style().subControlRect(
                QStyle.ComplexControl.CC_ComboBox, option, QStyle.SubControl.SC_ComboBoxEditField, box).width()
            if box.fontMetrics().horizontalAdvance(box.currentText()) > room:
                cut.append((type(page).__name__, box.currentText()))
    assert cut == []


def test_a_legend_with_long_names_stays_inside_a_small_plot(app):
    from mwi_lab.gui.plotting import MarkerPlotWidget

    plot = MarkerPlotWidget(x_label="Frequency", x_unit="GHz", y_label="Magnitude", y_unit="dB", name="S11 Reflection")
    plot.resize(300, 320)
    plot.show()
    x = np.linspace(1, 6, 50)
    names = [f"a_rather_long_measurement_name_of_a_phantom [P{i}->P{i}] S11" for i in range(1, 5)]

    def inside():
        for _ in range(5):
            app.processEvents()
        box, area = plot.legend.sceneBoundingRect(), plot.getPlotItem().vb.sceneBoundingRect()
        return area.left() - 1 <= box.left() and box.right() <= area.right() + 1

    try:
        plot.plot_curve(x, np.sin(x), names[0])
        assert plot.legend.items[0][1].text.endswith("[P1->P1] S11") and inside()  # one name alone: its end is shown
        for i, name in enumerate(names[1:], start=1):
            plot.plot_curve(x, np.sin(x + i), name)
        assert [label.text for _s, label in plot.legend.items] == [f"[P{i}->P{i}] S11" for i in range(1, 5)]
        assert inside()
        plot.clear_curves()
        plot.plot_curve(x, np.sin(x), names[0])
        plot.resize(900, 320)
        assert inside() and plot.legend.items[0][1].text == names[0]  # room for all of it
        plot.resize(260, 320)
        assert inside() and plot.legend.items[0][1].text.startswith("…")
        for i, name in enumerate(names[1:], start=1):
            plot.plot_curve(x, np.sin(x + i), name)
        assert plot.curve_names() == names  # files and tables keep the full names
        assert plot.plot_name() == "S11 Reflection" and not plot.getPlotItem().titleLabel.isVisible()
    finally:
        plot.close()


def test_a_plot_title_ends_before_the_toolbar_or_is_left_out(app):
    """Behind the buttons nobody can read it, and "Nor…" says nothing."""
    from mwi_lab.gui.plotting import MarkerPlotWidget

    title = "Normalized aligned pulses of channel 12"
    plot = MarkerPlotWidget(title=title, x_label="Time", x_unit="ns", y_label="Level")
    try:
        for width in (1000, 520, 420, 300, 240, 1000):
            plot.resize(width, 260)
            plot.show()
            for _ in range(4):
                app.processEvents()
            label = plot.getPlotItem().titleLabel
            shown = label.text
            assert shown == title or shown == "" or (shown.endswith("…") and 2 * len(shown) >= len(title))
            if shown:
                left = label.mapToScene(label.item.pos()).x()
                assert left + label.item.boundingRect().width() <= plot.plot_toolbar.x() + 4
            assert plot.plot_name() == title  # windows and lists use the full title
        assert shown == title
        assert not plot.getAxis("left").autoSIPrefix  # a plain number stays as it is, no "(x0.001)"
        plot.setLabel("left", "Length", units="m")
        assert plot.getAxis("left").autoSIPrefix
    finally:
        plot.close()


def test_the_legend_takes_the_corner_with_the_fewest_curves(app):
    from PySide6.QtTest import QTest

    from mwi_lab.gui.plotting import MarkerPlotWidget

    x = np.linspace(0.0, 1.0, 51)
    plot = MarkerPlotWidget(name="Rising", x_label="Frequency", x_unit="GHz")
    try:
        plot.resize(420, 260)
        plot.show()
        plot.plot_curve(x, x, "rising")  # ends in the top-right corner
        QTest.qWait(120)
        assert plot.legend_position != "top-right"
        plot.clear_curves()
        plot.plot_curve(x, 1.0 - x, "falling")  # free there now, and it covers the top-left one
        QTest.qWait(120)
        assert plot.legend_position != "top-left"
        plot.set_legend_position("bottom-right")  # the user's own choice stays, whatever is drawn
        plot.plot_curve(x, 0.5 - 0.5 * x, "second")
        QTest.qWait(120)
        assert plot.legend_position == "bottom-right"
    finally:
        plot.close()


def test_a_page_description_ends_in_dots_when_the_window_is_narrow(app):
    from mwi_lab.gui.widgets import ElidedLabel

    label = ElidedLabel("Where the antennas are, and which area is imaged.")
    label.resize(400, 24)
    wide = label.grab().toImage()
    label.resize(120, 24)
    narrow = label.grab().toImage()
    assert label.minimumSizeHint().width() < 120 or label.minimumWidth() == 1
    assert label.toolTip() == label.text()
    assert wide != narrow and not narrow.isNull()
