"""Tests for the gui/theme package (GUI Redesign Phase 1)."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

REPO_ROOT = Path(__file__).resolve().parent.parent
GUI_ROOT = REPO_ROOT / "src" / "mwi_lab" / "gui"
THEME_ROOT = GUI_ROOT / "theme"

THEMES = ("dark", "light", "high_contrast")
DENSITIES = ("compact", "comfortable")


def test_palettes_share_keys():
    from mwi_lab.gui.theme import PALETTES

    key_sets = {theme: frozenset(colors) for theme, colors in PALETTES.items()}
    reference = next(iter(key_sets.values()))
    for theme, keys in key_sets.items():
        assert keys == reference, f"{theme} palette keys differ from {next(iter(key_sets))}"
    assert set(PALETTES) == set(THEMES)


@pytest.mark.parametrize("theme", THEMES)
@pytest.mark.parametrize("density", DENSITIES)
def test_build_qss_non_empty(theme, density):
    from mwi_lab.gui.theme import build_qss

    qss = build_qss(theme, density)
    assert isinstance(qss, str)
    assert len(qss.strip()) > 0


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("theme", THEMES)
def test_icon_non_null_for_every_theme(qapp, theme):
    from mwi_lab.gui.theme import icon, icons

    icons.set_theme(theme)
    qicon = icon("play")
    assert qicon is not None
    assert not qicon.isNull()


def test_icon_resources_present():
    from mwi_lab.gui.theme.icons import available_icons

    names = available_icons()
    assert "play" in names
    assert len(names) >= 40
    assert (GUI_ROOT / "resources" / "icons" / "LICENSE-lucide.txt").is_file()


_STYLESHEET_COLOR_RE = re.compile(r"""setStyleSheet\(\s*["'][^"']*#[0-9A-Fa-f]{3,8}""")


def test_no_inline_stylesheet_colors_outside_theme_package():
    offenders = []
    for py_file in GUI_ROOT.rglob("*.py"):
        if THEME_ROOT in py_file.parents:
            continue
        text = py_file.read_text(encoding="utf-8")
        if _STYLESHEET_COLOR_RE.search(text):
            offenders.append(str(py_file.relative_to(REPO_ROOT)))
    assert not offenders, f"Literal-colour setStyleSheet() calls found outside gui/theme/: {offenders}"
