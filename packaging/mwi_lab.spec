# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec file for packaging mwi_lab as a standalone Windows desktop app."""

from PyInstaller.utils.hooks import collect_submodules

hidden = (
    collect_submodules("mwi_lab")
    + collect_submodules("PySide6")
    + collect_submodules("pyqtgraph")
    + collect_submodules("skrf")
    + collect_submodules("pywt")
    + collect_submodules("sklearn")
    + ["h5py", "yaml", "plotly", "matplotlib", "scipy.special._cdflib"]
)

a = Analysis(
    ["../run_app.py"],
    pathex=["../src"],
    binaries=[],
    datas=[
        ("../docs", "docs"),
        ("../Qwen algorithms Explanation.md", "."),
        ("../src/mwi_lab/gui/resources/icons", "mwi_lab/gui/resources/icons"),
    ],
    hiddenimports=hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="mwi_lab",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="mwi_lab",
)
