"""Text-only check of the window, off screen: what is cut, squeezed, out of view, unnamed or slow.

    python tools/gui_audit.py [--scenario NAME] [--check NAME] [--max 40]

One line per problem, `SCENARIO | CHECK | class#name(text) | detail`, then `TOTAL n`. The same problem is reported once
per scenario. Exit code 1 when there is any. `run_audit()` returns the problems for tests. About 40 seconds.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, NamedTuple

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform == "win32":
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get("GUI_AUDIT_SRC") or str(ROOT / "src"))

import numpy as np  # noqa: E402
import pyqtgraph as pg  # noqa: E402
from PySide6.QtCore import QEventLoop, QPoint, QRect, Qt, QTimer  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QAbstractButton, QAbstractScrollArea, QAbstractSpinBox, QApplication, QCheckBox, QComboBox, QDockWidget, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QListWidget, QPushButton, QTableWidget, QToolButton, QWidget,
)

SCENARIOS = {"default": (1420, 880), "min": (1280, 672), "console_toggled": (1420, 880), "console_action": (1420, 880),
             "themes": (1280, 672), "speed": (1280, 672)}
CHECKS = ("CENTRAL_SQUEEZED", "DOCK_OVERSIZE", "CLIPPED", "SQUASHED", "TEXT_CUT", "OVERLAP", "BTN_ODD", "PICTURE_SMALL",
          "PICTURE_HIDDEN", "RAW_NAME", "COUNTS_FROM_0", "FEW_ROWS", "SIDEWAYS", "EMPTY_PLOT", "NO_TAB", "NO_NAME",
          "FREEZE", "SLOW_START", "DUP_SHORTCUT", "WORKSPACES", "INLINE_HEX")
RAW = re.compile(r"\b[a-z]+(?:_[a-z0-9]+)+\b")
ZERO = re.compile(r"\b(?:tx|rx|ant(?:enna)?|ch(?:annel)?)[ _#:=\[]*0\b|0-based|\[0, ?\d+\]|\(0 ?(?:->|→|,)", re.IGNORECASE)
FILE = re.compile(r"\S+[\\/.]\S+|mwi_demo\w+")  # paths and file names are the user's own words
PICTURE_PAGES = {"imaging.algorithms": "algorithms_panel", "workbench.recipe": "workbench_panel", "studies.comparison": "comparison_panel"}
INPUTS = (QAbstractButton, QComboBox, QAbstractSpinBox, QLineEdit)


class Problem(NamedTuple):
    scenario: str
    check: str
    where: str
    detail: str

    def __str__(self) -> str:
        return " | ".join(self)


def text_of(w: QWidget) -> str:
    for name in ("text", "currentText", "title"):
        get = getattr(w, name, None)
        if callable(get):
            try:
                return re.sub(r"<[^>]+>", " ", str(get())).replace("&&", "\0").replace("&", "").replace("\0", "&")
            except TypeError:
                continue
    return ""


def name_of(w: QWidget) -> str:
    text = " ".join(text_of(w).split())
    return f"{type(w).__name__}{'#' + w.objectName() if w.objectName() else ''}({text[:48]})"


def pump(ms: int = 40) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def wait(win: Any, seconds: float = 40.0) -> None:
    end = time.time() + seconds
    while win.tasks.active_count() and time.time() < end:
        QApplication.processEvents()
        time.sleep(0.005)
    pump()


def words_of(w: QWidget) -> list[str]:
    """Everything a widget shows, also rows and entries."""
    if isinstance(w, QComboBox):
        return [w.itemText(i) for i in range(w.count())]
    if isinstance(w, QTableWidget):
        heads = [w.horizontalHeaderItem(c) for c in range(w.columnCount())]
        cells = [w.item(r, c) for r in range(min(w.rowCount(), 30)) for c in range(w.columnCount())]
        return [i.text() for i in (*heads, *cells) if i is not None]
    if isinstance(w, QListWidget):
        return [w.item(i).text() for i in range(w.count())]
    if isinstance(w, pg.PlotWidget):
        return [str(i.name()) for i in w.getPlotItem().listDataItems() if i.name()]
    text = text_of(w)
    if not text and hasattr(w, "toPlainText"):
        text = w.toPlainText()
    return [text] if text else []


class Audit:
    def __init__(self, checks: set[str]) -> None:
        self.checks, self.found, self.seen = checks, [], set()
        self.scenario = ""

    def add(self, check: str, where: QWidget | str, detail: str) -> None:
        label = where if isinstance(where, str) else name_of(where)
        key = (self.scenario, check, label)
        if check in self.checks and key not in self.seen:
            self.seen.add(key)
            self.found.append(Problem(self.scenario, check, label, detail))

    def page(self, win: Any, page_id: str) -> None:
        """All checks of what is visible now."""
        centre = win.centralWidget()
        if centre.width() < 560 or centre.height() < 300:
            self.add("CENTRAL_SQUEEZED", page_id, f"{centre.width()}x{centre.height()}")
        for dock in win.findChildren(QDockWidget):
            if dock.isVisible() and not dock.isFloating():
                bottom = win.dockWidgetArea(dock) == Qt.DockWidgetArea.BottomDockWidgetArea
                share = dock.height() / win.height() if bottom else dock.width() / win.width()
                if share > (0.35 if bottom else 0.30):
                    self.add("DOCK_OVERSIZE", dock, f"{100 * share:.0f} % of the window")
        shown = [w for w in win.findChildren(QWidget) if w.isVisible() and w.width() and w.height()]
        in_view = [w for w in shown if not w.visibleRegion().isEmpty()]
        for w in shown:  # what lies below the edge is read after scrolling, so it counts too
            self.fits(w)
            self.words(w, page_id)
            self.reach(w, page_id)
            if isinstance(w, pg.PlotWidget):
                self.plot(w, page_id)
        for w in in_view:
            if isinstance(w, QTableWidget) and w.rowCount():
                self.table(w, page_id)
        if page_id in PICTURE_PAGES:
            self.picture(win, getattr(win, PICTURE_PAGES[page_id]), page_id)

    def fits(self, w: QWidget) -> None:
        parent = w.parentWidget()
        inside_scroll = isinstance(parent, QAbstractScrollArea) or isinstance(getattr(parent, "parentWidget", lambda: None)(), QAbstractScrollArea)
        if parent is not None and not w.isWindow() and not inside_scroll:
            if not parent.rect().adjusted(-2, -2, 2, 2).contains(w.geometry()):
                self.add("CLIPPED", w, f"{w.geometry().getRect()} in {parent.width()}x{parent.height()} of {type(parent).__name__}")
        hint = w.minimumSizeHint()
        if isinstance(w, (*INPUTS, QLabel)) and (w.width() < hint.width() - 1 or w.height() < hint.height() - 1):
            self.add("SQUASHED", w, f"{w.width()}x{w.height()}, needs {hint.width()}x{hint.height()}")
        text = text_of(w)
        if text and isinstance(w, (QPushButton, QLabel, QCheckBox, QComboBox)) and not (isinstance(w, QLabel) and (w.wordWrap() or "\n" in text)):
            room = {QComboBox: 30, QCheckBox: 24, QPushButton: 6}.get(next((k for k in (QComboBox, QCheckBox, QPushButton) if isinstance(w, k)), QLabel), -2)
            need = w.fontMetrics().horizontalAdvance(" ".join(text.split())) + room
            if need > w.width():
                self.add("TEXT_CUT", w, f"needs {need} px, has {w.width()}")
        lay = w.layout()
        if lay is None:
            return
        kids = [lay.itemAt(i).widget() for i in range(lay.count()) if lay.itemAt(i).widget() is not None]
        kids = [k for k in kids if k.isVisible()]
        for i, a in enumerate(kids):
            for b in kids[i + 1 :]:
                over = a.geometry().intersected(b.geometry())
                if over.width() > 2 and over.height() > 2:
                    self.add("OVERLAP", a, f"with {name_of(b)}")
        if isinstance(lay, QHBoxLayout):
            buttons = [k for k in kids if isinstance(k, QPushButton)]
            if buttons and max(b.height() for b in buttons) - min(b.height() for b in buttons) > 4:
                self.add("BTN_ODD", buttons[0], f"heights {sorted({b.height() for b in buttons})}")
            if len(buttons) == 1 and len(kids) == 1 and buttons[0].width() > max(0.6 * w.width(), 420):
                self.add("BTN_ODD", buttons[0], f"{buttons[0].width()} px wide")

    def words(self, w: QWidget, page_id: str) -> None:
        for text in words_of(w):
            for raw in RAW.findall(FILE.sub(" ", text)):
                self.add("RAW_NAME", raw, f"on {page_id}")
            zero = ZERO.search(text)
            if zero:
                near = text[max(0, zero.start() - 20) : zero.end() + 20]
                self.add("COUNTS_FROM_0", w, f"on {page_id}: {' '.join(near.split())}")

    def reach(self, w: QWidget, page_id: str) -> None:
        if not isinstance(w, INPUTS) or not w.isEnabled() or isinstance(w.parentWidget(), (QAbstractSpinBox, QComboBox)):
            return
        if w.objectName().startswith("qt_") or type(w).__name__ in ("QTabBar", "QTableCornerButton"):
            return
        if not w.focusPolicy() & Qt.FocusPolicy.TabFocus:
            self.add("NO_TAB", w, f"on {page_id}, in {type(w.parentWidget()).__name__}")
        if isinstance(w, (QPushButton, QToolButton)) and not text_of(w) and not w.accessibleName() and not w.toolTip():
            self.add("NO_NAME", w, f"on {page_id}, in {type(w.parentWidget()).__name__}")

    def table(self, t: QTableWidget, page_id: str) -> None:
        height = t.viewport().visibleRegion().boundingRect().height()
        rows = sum(0 <= t.rowViewportPosition(r) <= height - t.rowHeight(r) for r in range(t.rowCount()))
        heads = ", ".join(t.horizontalHeaderItem(c).text() for c in range(min(t.columnCount(), 3)) if t.horizontalHeaderItem(c))
        if rows < min(t.rowCount(), 4):
            self.add("FEW_ROWS", f"{type(t).__name__}({heads})", f"on {page_id}: {rows} of {t.rowCount()} rows in view")
        if t.horizontalScrollBar().maximum() > 0:
            self.add("SIDEWAYS", f"{type(t).__name__}({heads})", f"on {page_id}: scrolls sideways")

    def plot(self, p: Any, page_id: str) -> None:
        items = p.getPlotItem().items
        data = any(np.size(getattr(i, "xData", None)) > 1 for i in items if getattr(i, "xData", None) is not None)
        images = any(isinstance(i, pg.ImageItem) and i.image is not None for i in items)
        hint = any(isinstance(i, pg.TextItem) and i.isVisible() for i in items) or any(
            q.isVisible() and len(text_of(q).strip()) > 12 for q in p.findChildren(QLabel)
        )
        if not data and not images and not hint and p.width() > 80:
            axes = " over ".join(p.getPlotItem().getAxis(side).labelText or "?" for side in ("left", "bottom"))
            self.add("EMPTY_PLOT", f"{type(p).__name__}({axes})", f"on {page_id}: axes without data and without a hint")

    def picture(self, win: Any, panel: QWidget, page_id: str) -> None:
        best = None
        for view in panel.findChildren(pg.GraphicsView):
            if not view.isVisible():
                continue
            for item in view.scene().items():
                if isinstance(item, pg.ImageItem) and item.image is not None and min(item.image.shape[:2]) > 20:
                    r = view.mapFromScene(item.sceneBoundingRect()).boundingRect()
                    r = r.intersected(view.viewport().rect())
                    top = view.viewport().mapTo(win, r.topLeft())
                    port = view.viewport().visibleRegion().boundingRect().intersected(r)
                    size = r.width() * r.height()
                    seen = port.width() * port.height() / size if size and win.rect().intersects(QRect(top, r.size())) else 0.0
                    if best is None or size > best[0]:
                        best = (size, r.width(), r.height(), seen)
                    if page_id == "studies.comparison" and seen < 0.95:
                        self.add("PICTURE_HIDDEN", f"picture {r.width()}x{r.height()}", f"on {page_id}: {100 * seen:.0f} % in view")
        if best is None:
            return
        share, limit = best[0] / (win.width() * win.height()), 0.08 if win.width() <= 1300 else 0.17
        if page_id != "studies.comparison":
            if share < limit:
                self.add("PICTURE_SMALL", page_id, f"{best[1]}x{best[2]} px = {100 * share:.1f} % of the window, wanted {100 * limit:.0f} %")
            if best[3] < 0.95:
                self.add("PICTURE_HIDDEN", page_id, f"{100 * best[3]:.0f} % in view")
        elif best[1] < 180:
            self.add("PICTURE_SMALL", page_id, f"{best[1]}x{best[2]} px each, wanted 180 px wide")

    def speed(self, win: Any, build_s: float) -> None:
        if build_s > 2.5:
            self.add("SLOW_START", "main window", f"{build_s:.1f} s, wanted 2.5 s")
        from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers

        for n, points, limit in ((8, 51, 0.1), (16, 801, 0.35)):
            ds = simulate_point_scatterers([PointScatterer(0.02, -0.015)], n_antennas=n, n_freq=points, measurement_mode="multistatic")
            win._set_dataset(ds)
            wait(win)
            gaps, last = [0.0], [time.perf_counter()]

            def beat() -> None:
                now = time.perf_counter()
                gaps.append(now - last[0])
                last[0] = now

            timer = QTimer()
            timer.timeout.connect(beat)
            timer.start(5)
            last[0] = time.perf_counter()
            win._on_quick_image()
            wait(win)
            timer.stop()
            if max(gaps) > limit:
                self.add("FREEZE", "Quick Image", f"{ds.n_channels} channels x {points}: {1e3 * max(gaps):.0f} ms, wanted {1e3 * limit:.0f} ms")

    def once(self, win: Any) -> None:
        self.scenario = "source"
        used: dict[str, str] = {}
        for spec, action in win.action_registry.all():
            key = action.shortcut().toString()
            if key and key in used:
                self.add("DUP_SHORTCUT", key, f"{used[key]} and {spec.id}")
            used[key] = spec.id
        from mwi_lab.gui.shell import WORKSPACES

        if len(WORKSPACES) != 8:  # seven of the first design and the Workbench
            self.add("WORKSPACES", "shell", f"{len(WORKSPACES)} workspaces instead of 8")
        folder = Path(sys.modules["mwi_lab.gui.app"].__file__ or "").parent
        for path in sorted(folder.rglob("*.py")):
            if "theme" in path.relative_to(folder).parts:
                continue
            for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if re.search(r"setStyleSheet\(.*#[0-9a-fA-F]{3,6}", line):
                    self.add("INLINE_HEX", f"{path.relative_to(folder).as_posix()}:{i}", line.strip()[:70])


def run_audit(scenarios: set[str] | None = None, checks: set[str] | None = None) -> list[Problem]:
    from mwi_lab.gui.app import MWILabMainWindow
    from mwi_lab.gui.shell import all_pages
    from mwi_lab.gui.shell.layout_store import LayoutStore
    from mwi_lab.gui.theme import PALETTES, apply_theme

    app = QApplication.instance() or QApplication([])
    LayoutStore().clear()
    t = time.perf_counter()
    win = MWILabMainWindow()
    build_s = time.perf_counter() - t
    audit = Audit(checks or set(CHECKS))
    wanted = scenarios or set(SCENARIOS)
    win.show()
    if wanted & {"default", "min", "themes", "console_toggled", "console_action"}:
        win._on_load_demo_scan()
        wait(win)
        win._on_quick_image()
        wait(win)
        run = next((b for b in win.comparison_panel.findChildren(QPushButton) if b.text().startswith("Run 1-Click")), None)
        if run is not None:
            run.click()
            wait(win)
    for name in SCENARIOS:
        if name not in wanted:
            continue
        audit.scenario = name
        win.resize(*SCENARIOS[name])
        pump()
        if name == "speed":
            audit.speed(win, build_s)
            continue
        pages = [p.id for p in all_pages()]
        if name.startswith("console"):
            pages = ["imaging.algorithms"]
            win._goto_page(pages[0])
            if name == "console_toggled":
                win.dock_console.toggleViewAction().trigger()
                win.dock_console.toggleViewAction().trigger()
            if not win.dock_console.isVisible():
                win.dock_console.toggleViewAction().trigger()
        looks: list[tuple[str, str] | None] = [None]
        if name == "themes":
            pages = ["imaging.algorithms"]
            looks = [(theme, density) for theme in PALETTES for density in ("comfortable", "compact")]
        for look in looks:
            if look is not None:
                apply_theme(app, *look)
                audit.scenario = f"{look[0]}/{look[1]}"
            for page_id in pages:
                win._goto_page(page_id)
                pump(20)
                audit.page(win, page_id)
        if name == "themes":
            apply_theme(app, "dark")
        if name.startswith("console"):
            win.dock_console.hide()
    audit.once(win)
    win.tasks.wait_all(timeout_s=20.0)
    win.setWindowModified(False)
    win.close()
    return audit.found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=SCENARIOS)
    ap.add_argument("--check", choices=CHECKS)
    ap.add_argument("--max", type=int, default=40, help="lines to print, 0 = all")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    found = run_audit({args.scenario} if args.scenario else None, {args.check} if args.check else None)
    for p in found[: args.max or None]:
        print(p)
    if args.max and len(found) > args.max:
        print(f"... {len(found) - args.max} more (--max 0 prints all)")
    counts = {c: sum(p.check == c for p in found) for c in CHECKS}
    print("  ".join(f"{c} {n}" for c, n in counts.items() if n))
    print(f"TOTAL {len(found)}")
    return 1 if found else 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    if sys.platform == "win32":  # an orderly end unloads Qt while its threads still run, which can change the exit code
        import ctypes

        ctypes.windll.kernel32.TerminateProcess(ctypes.c_void_p(-1), code)
    os._exit(code)
