# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec: packs the whole desktop app into the single file dist/MWI_Lab.exe."""

from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).parent
SRC = ROOT / "src"


def app_modules():
    """Every mwi_lab module, read from disk.

    collect_submodules() skips folders without an __init__.py (algorithms, gui, core, ...), and the
    algorithm plugins are imported by name at run time, so they would be missing without any warning.
    """
    names = []
    for path in sorted((SRC / "mwi_lab").rglob("*.py")):
        parts = path.relative_to(SRC).with_suffix("").parts
        names.append(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
    return names


a = Analysis(
    [str(ROOT / "run_app.py")],
    pathex=[str(SRC)],
    binaries=[],
    datas=[
        (str(ROOT / "docs"), "docs"),
        (str(ROOT / "md files" / "Qwen algorithms Explanation.md"), "."),
        (str(SRC / "mwi_lab" / "gui" / "resources" / "icons"), "mwi_lab/gui/resources/icons"),
    ]
    + collect_data_files("skrf"),
    hiddenimports=app_modules()
    + collect_submodules("skrf", filter=lambda name: ".tests" not in name)
    + ["h5py", "yaml", "plotly", "matplotlib"],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick", "pytest"],
    noarchive=False,
)
pyz = PYZ(a.pure)
# A one-file exe unpacks itself on every start; this picture is on screen meanwhile.
splash = Splash(str(ROOT / "packaging" / "splash.png"), binaries=a.binaries, datas=a.datas, always_on_top=False)
exe = EXE(
    pyz,
    splash,
    splash.binaries,
    a.scripts,
    a.binaries,
    a.datas,
    name="MWI_Lab",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)
