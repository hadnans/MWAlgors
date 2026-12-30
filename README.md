# `mwi_lab` — Microwave Imaging & Sensing Analysis Laboratory

A modular, scientifically rigorous local Python & PySide6 desktop laboratory for microwave imaging, VNA Touchstone processing, beamforming, inverse scattering, signal analysis, and ML/DL experiments.

**Start with a double-click:** run `Start MWI Lab.bat` in this folder.

## Quickstart

1. Activate the Python 3.12 virtual environment (`.venv`) or install dependencies:
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. Run the full automated verification suite (`pytest`):
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```
3. Launch the PySide6 desktop GUI:
   ```powershell
   .\.venv\Scripts\python.exe run_app.py
   ```
4. Or run via CLI:
   ```powershell
   .\.venv\Scripts\python.exe -m mwi_lab.cli.main list-algorithms
   .\.venv\Scripts\python.exe -m mwi_lab.cli.main run-synthetic --algorithm das
   ```

## Build the Windows app (`.exe`)

```powershell
.\packaging\build_windows_exe.ps1
```

This writes one self-contained file, `dist\MWI_Lab.exe`, that runs without Python. It is not stored in this
repository because it exceeds GitHub's 100 MB file limit. The exe unpacks itself on every start, so a picture is
shown first, followed by the loading screen (`src/mwi_lab/gui/startup.py`). Its log is `%USERPROFILE%\.mwi_lab\logs\mwi_lab.log`.

## Documentation & Guides

- [`docs/PROJECT_GUIDE.md`](docs/PROJECT_GUIDE.md) — File-by-file repository walkthrough and extension guide.
- [`docs/PROJECT_STRUCTURE.md`](docs/PROJECT_STRUCTURE.md) — Module layout and architecture overview.
- [`docs/ALGORITHM_CATALOG.md`](docs/ALGORITHM_CATALOG.md) — Catalog of implemented microwave imaging algorithms.
- [`docs/CONTRIBUTING_ALGORITHMS.md`](docs/CONTRIBUTING_ALGORITHMS.md) — Checklist for adding new algorithms.
- [`docs/REFERENCE_AUDIT.md`](docs/REFERENCE_AUDIT.md) — Audit of the algorithms and logged mathematical/citation discrepancies.
- [`docs/ALGORITHM_RUN_SHEET_AND_TUTORIAL.md`](docs/ALGORITHM_RUN_SHEET_AND_TUTORIAL.md) — Quick-Run Cheat Sheet Table and 6 Step-by-Step Hands-On Tutorials.
- [`docs/Microwave_Imaging_Analysis_Methodology.md`](docs/Microwave_Imaging_Analysis_Methodology.md) — Complete 14-section scientific methodology guide.
- [`docs/MEASUREMENT_CHECKLIST.md`](docs/MEASUREMENT_CHECKLIST.md) — Practical VNA measurement checklist.
- [`docs/CHANGELOG.md`](docs/CHANGELOG.md) — Project change history.
