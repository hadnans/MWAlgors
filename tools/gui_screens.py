"""Capture offscreen screenshots of every mwi_lab GUI page for visual regression checks.

Usage:
    python tools/gui_screens.py --out docs/screenshots/redesign/before --theme dark
    python tools/gui_screens.py --out docs/screenshots/redesign --theme light --pages data,algorithms
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Must be set before importing Qt / creating QApplication.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


PAGE_IDS: list[tuple[int, str]] = [
    (0, "data"),
    (1, "sparam"),
    (2, "validation"),
    (3, "tissue"),
    (4, "preprocessing"),
    (5, "dsp"),
    (6, "geometry"),
    (7, "algorithms"),
    (8, "psf"),
    (9, "pipelines"),
    (10, "comparison"),
    (11, "optimization"),
    (12, "mldl"),
    (13, "recommender"),
    (14, "export"),
]


def _pump(app, rounds: int = 8) -> None:  # noqa: ANN001
    for _ in range(rounds):
        app.processEvents()


def _select_das(win) -> None:  # noqa: ANN001
    cb = win.algorithms_panel.cb_algo
    for i in range(cb.count()):
        data = str(cb.itemData(i) or "").lower()
        text = cb.itemText(i).lower()
        if data == "das" or "delay-and-sum" in text or text.startswith("das"):
            cb.setCurrentIndex(i)
            return


def capture_screens(
    out_dir: Path,
    theme: str = "dark",
    pages: str = "all",
    width: int = 1600,
    height: int = 950,
) -> list[Path]:
    from PySide6.QtWidgets import QApplication

    from mwi_lab.gui.app import MWILabMainWindow
    from mwi_lab.gui.theme import PALETTES

    if theme not in PALETTES:
        raise ValueError(f"Unsupported theme '{theme}'. Available: {', '.join(PALETTES)}")

    app = QApplication.instance() or QApplication([])
    out_dir.mkdir(parents=True, exist_ok=True)

    if pages.strip().lower() == "all":
        selected = PAGE_IDS
    else:
        wanted = {p.strip().lower() for p in pages.split(",") if p.strip()}
        selected = [(idx, pid) for idx, pid in PAGE_IDS if pid in wanted or str(idx) in wanted]
        if not selected:
            known = ", ".join(pid for _, pid in PAGE_IDS)
            raise ValueError(f"No matching pages for '{pages}'. Known: {known}")

    win = MWILabMainWindow(initial_theme=theme)  # type: ignore[arg-type]
    win.resize(width, height)
    win.show()
    _pump(app)

    # Seed realistic demo state: generate point scatterer + F->T conversion + run DAS.
    win._on_generate_point_scatterer()
    win.tasks.wait_all(30)
    _pump(app)

    win._on_freq_to_time()
    win.tasks.wait_all(30)
    _pump(app)

    _select_das(win)
    win._on_algo_changed()
    _pump(app)

    win._on_run_algorithm()
    win.tasks.wait_all(60)
    _pump(app, rounds=12)

    saved: list[Path] = []
    for idx, page_id in selected:
        win.tabs.setCurrentIndex(idx)
        win.resize(width, height)
        _pump(app, rounds=10)
        out_path = out_dir / f"{theme}_{page_id}.png"
        pixmap = win.grab()
        if not pixmap.save(str(out_path), "PNG"):
            raise RuntimeError(f"Failed to save screenshot: {out_path}")
        saved.append(out_path)

    win.close()
    _pump(app, rounds=4)
    return saved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Capture offscreen mwi_lab GUI screenshots.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/screenshots/redesign"),
        help="Output directory for PNG screenshots.",
    )
    parser.add_argument(
        "--theme",
        choices=("dark", "light", "high_contrast"),
        default="dark",
        help="Theme to capture.",
    )
    parser.add_argument(
        "--pages",
        default="all",
        help="Comma-separated page ids or 'all'.",
    )
    args = parser.parse_args(argv)

    saved = capture_screens(out_dir=args.out, theme=args.theme, pages=args.pages)
    print(f"Saved {len(saved)} screenshot(s) to {args.out}")
    for path in saved:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
