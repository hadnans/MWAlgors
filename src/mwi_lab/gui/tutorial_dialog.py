"""Guided tutorial: a card inside the main window with an arrow to each control it explains."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Optional

from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, QSizeF, Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF, QRegion
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.gui import motion
from mwi_lab.gui.shell.workspace import WORKSPACES
from mwi_lab.gui.theme import color
from mwi_lab.gui.widgets import make_ghost_button, make_primary_button, make_secondary_button

TUTORIAL_STEPS: list[tuple[str, str, str]] = [
    (
        "Step 1 of 7 — Load VNA .s2p / .sXp Files & Check Cables",
        "data",
        """<h3>1. Importing Your VNA Measurements</h3>
        <p>Start in the <b>Data</b> tab to load a single Touchstone file (<code>.s2p</code>/<code>.sNp</code>) or select multiple paired <code>.s2p</code> files (such as <code>Phantom_Beaker_T1_R2.s2p</code>, <code>T1_R3.s2p</code>, <code>T1_R4.s2p</code>).</p>
        <ul>
          <li><b>Automatic Channel ID:</b> Each file's reflection channels (<code>S11/S22</code>) and transmission channels (<code>S21</code>) are identified automatically.</li>
          <li><b>Cable Check:</b> Flat, unplugged, or noisy VNA cables are flagged right after import.</li>
          <li><b>No VNA files yet?</b> Click <b>Load demo scan</b> below: 8 antennas, one point target, with its empty scan already attached.</li>
          <li><b>One import dialog:</b> Check Tx/Rx, choose a ring, line or CSV antenna layout (in mm), add an empty scan and set the background εr. A folder with <code>target/</code> and <code>empty/</code> is sorted for you, and recent scans reopen without questions.</li>
          <li><b>Quick Image (F6):</b> On Home or in the top bar: subtracts the empty scan, converts to time signals and makes the picture in one step. The bar under the stepper always names the next step.</li>
          <li><b>Undo / Reset:</b> Use the top bar <b>Undo (Ctrl+Z)</b>, <b>Redo</b>, or <b>Reset to Raw</b> at any time.</li>
        </ul>""",
    ),
    (
        "Step 2 of 7 — Verify Antenna Geometry, Tx→Rx Arrows & Illumination Subset",
        "geometry",
        """<h3>2. Geometry, Tx→Rx Orientation & Active Antennas</h3>
        <p>Open the <b>Geometry</b> tab to visually verify your array before running any reconstruction:</p>
        <ul>
          <li><b>Numbered Antennas + Tx→Rx Arrows:</b> Every antenna dot is numbered (1, 2, 3…) with directional arrows showing your measured transmit-to-receive paths.</li>
          <li><b>Active Antennas (Illumination):</b> Check/uncheck antennas (e.g., 1, 3, 5, 7) and click <b>Apply Active Antennas</b>. <b>Use S11/S22/S12 as extra channels</b> adds the reflection and reverse paths.</li>
          <li><b>File ↔ Tx/Rx Mapping (.sXp):</b> Inspect reflection/transmission channels and cable health, or remap Tx/Rx indices if needed.</li>
          <li><b>Save / Load Setup JSON:</b> Save your coordinates, active subset, and file mapping as a reusable JSON preset for future scans.</li>
        </ul>""",
    ),
    (
        "Step 3 of 7 — Calibration, Empty-Scan & Rotation Subtraction",
        "preprocessing",
        """<h3>3. Remove Background Clutter & Calibrate</h3>
        <p>Background subtraction gives the biggest image-quality boost on real VNA data:</p>
        <ul>
          <li><b>Empty-Scan Subtraction (S<sub>target</sub> − S<sub>empty</sub>):</b> In <b>Preprocessing</b> under <b>Reference Subtraction</b>, click <b>Load Empty Scan (.s2p)...</b> or <b>Empty Folder...</b>, then <b>Subtract Empty</b>.</li>
          <li><b>Rotation Subtraction:</b> <b>Rotation: one step</b> subtracts the pair rotated by the chosen shift (same Tx→Rx spacing); <b>Rotation: mean</b> subtracts the mean of each spacing. Both need more than one transmitter.</li>
          <li><b>Calibration Shortcuts:</b> Clicking <b>Run</b> on <code>SOLT (#20)</code>, <code>TRL (#21)</code>, <code>2x-Thru (#23)</code>, or opening the Calibration dialog also gives you the <b>1-Port SOL</b> tab. Windowing, gating and calibration are under <b>Advanced</b>.</li>
        </ul>""",
    ),
    (
        "Step 4 of 7 — S-Parameters, Time-Domain IFFT & Fidelity Factor",
        "dsp",
        """<h3>4. Inspect S-Parameters, s(t) Pulses & UWB Fidelity</h3>
        <p>Use the <b>S-Parameters</b> and <b>DSP</b> tabs to inspect your signals before imaging:</p>
        <ul>
          <li><b>Floating Legend & Freeze Markers:</b> Drag the legend (or click the list button on any plot) to pull it out as its own box, and click the lock button (or press <code>L</code>) to freeze/lock markers while inspecting.</li>
          <li><b>Auto Time-Domain s(t):</b> Compute time-domain pulses from <code>S(f)/Δf</code> via IFFT in one click.</li>
          <li><b>Fidelity Factor Tab:</b> Open the <b>Fidelity</b> sub-tab in DSP to quantify UWB pulse distortion across channels.</li>
          <li><b>↻ Refresh Button:</b> Click <b>↻</b> on any plot toolbar to reload the latest values without re-running long computations.</li>
        </ul>""",
    ),
    (
        "Step 5 of 7 — Run Algorithms, Multi-Window View & 2D/3D Slices",
        "algorithms",
        """<h3>5. Reconstruct, Compare in Multiple Windows & Sweep 3D Slices</h3>
        <p>In the <b>Algorithms</b> tab, choose an algorithm (the <b>Recommended</b> list is a good start), change its settings if you want, and press <b>Run</b>:</p>
        <ul>
          <li><b>Multiple Independent Windows:</b> Click <b>Pop out</b> (or tick <b>New window per run</b> under <b>Display</b>) to keep multiple algorithm results open side by side.</li>
          <li><b>2D Slices & Montage:</b> For 3D reconstructions (<code>Nz &gt; 1</code> in Geometry), scrub smoothly across Z, Y, or X slices, or click <b>All slices</b> to view 6/9/12 slices in one grid.</li>
          <li><b>3D Interactive Volume:</b> Click <b>3D view</b> to inspect the full 3D volume with spherical ROI in your browser.</li>
        </ul>""",
    ),
    (
        "Step 6 of 7 — Guided Chaining & Pipelines",
        "pipelines",
        """<h3>6. Chain Algorithms Step by Step</h3>
        <p>Open the <b>Pipelines</b> tab:</p>
        <ul>
          <li><b>Guided chain:</b> only the steps that fit the current data are enabled; each runs on the previous result and can be undone.</li>
          <li><b>Editor:</b> preprocessing, then one or more reconstructions, then image post-processing.</li>
          <li><b>Fusion:</b> an inverse solver such as <code>born_tikhonov</code> <i>fused with</i> a beamformer such as <code>das</code> (both run on the same data), followed by <code>contrast_enhance</code> (display only) or <code>adaptive_otsu</code>.</li>
        </ul>""",
    ),
    (
        "Step 7 of 7 — 1-Click Multi-Algorithm Comparison & HTML/PDF Lab Report",
        "comparison",
        """<h3>7. Benchmark 2–5 Algorithms &amp; Export a Complete Lab Report</h3>
        <p>Finish your experiment with quantitative benchmarking and publication-ready documentation:</p>
        <ul>
          <li><b>1-Click Multi-Algorithm Comparison:</b> In the <b>Comparison</b> tab, check 2–5 algorithms (e.g., DAS, DMAS, CF-DAS, Born+Tikhonov) and click <b>Run 1-Click Comparison</b> to see side-by-side images with peak over background, CNR, SMR and FWHM.</li>
          <li><b>1-Click Lab Report (HTML + PDF):</b> In the <b>Export</b> tab, click <b>Export 1-Click Lab Report (HTML + PDF)...</b> to bundle S-parameters, Fidelity table, antenna geometry, cable diagnostics, and all reconstructed images into one shareable report.</li>
        </ul>""",
    ),
]


@dataclass(frozen=True)
class Stop:
    """One thing the arrow points at. `target` is a path on the main window; empty means the page's own tab."""

    page: str  # PageSpec.id
    title: str
    text: str
    target: str = ""


#: What each step of TUTORIAL_STEPS points at, by the step's tab. The first stop opens the page.
TUTORIAL_STOPS: dict[str, tuple[Stop, ...]] = {
    "data": (
        Stop("data.import", "Start with your data", "Everything about loading files is on this page."),
        Stop("data.import", "Pick your VNA files", "Select all the <b>.s2p</b> files of one scan together. Tx and Rx are read from the file names.", "data_panel.btn_load_multi_s2p"),
        Stop("data.import", "No files yet?", "Make a test scan here, or press <b>Load demo scan</b> below: 8 antennas and one target.", "data_panel.btn_gen_pt"),
        Stop("data.import", "What do I do next?", "This bar always names the next step, and its button does it.", "next_step_bar"),
        Stop("data.import", "Made a mistake?", "Undo and redo any change to the data. <b>Reset</b> goes back to the raw scan.", "command_bar.btn_undo"),
    ),
    "geometry": (
        Stop("imaging.geometry", "Check the antennas", "The image is only right when the antenna positions are."),
        Stop("imaging.geometry", "Look at the layout", "Every antenna is numbered. Arrows show the measured Tx → Rx paths.", "geometry_panel.plot_geom"),
        Stop("imaging.geometry", "Use only some antennas", "Tick the antennas to keep in the table, then press this button.", "geometry_panel.btn_apply_subset"),
    ),
    "preprocessing": (
        Stop("signal.preprocessing", "Clean the signals", "Removing the background improves real scans more than any other step."),
        Stop("signal.preprocessing", "Load the empty scan", "The same setup measured without the object.", "preprocessing_panel.btn_load_empty"),
        Stop("signal.preprocessing", "Subtract it", "What is left are the echoes of the object itself.", "preprocessing_panel.btn_sub_empty"),
    ),
    "dsp": (
        Stop("signal.dsp", "Inspect the signals", "Look at the spectrum and the pulses before making an image."),
        Stop("signal.dsp", "Read any plot", "Hover to read values, scroll to zoom. The buttons in the corner add markers and export.", "dsp_panel.plot_freq"),
        Stop("signal.dsp", "Get time signals", "Turns S(f) into pulses s(t) and stores them with the data.", "dsp_panel.btn_commit_time"),
    ),
    "algorithms": (
        Stop("imaging.algorithms", "Make the image", "Three moves: choose, adjust if you want, run."),
        Stop("imaging.algorithms", "Choose an algorithm", "Start with <b>DAS</b>. A green dot means it can run on your data.", "algorithms_panel.tree_algos"),
        Stop("imaging.algorithms", "Press Run", "Or press <b>F5</b>. If something is missing, the text beside the button says what.", "algorithms_panel.btn_run_main"),
        Stop("imaging.algorithms", "Keep results side by side", "Opens this result in its own window, so you can compare it with the next one.", "algorithms_panel.btn_popout_result"),
    ),
    "pipelines": (
        Stop("imaging.pipelines", "Chain algorithms", "Use the output of one step as the input of the next."),
        Stop("imaging.pipelines", "Pick the next step", "Only the steps that fit the current data can be chosen.", "pipelines_panel.lst_chain_options"),
        Stop("imaging.pipelines", "Run it", "Each step can be undone on its own.", "pipelines_panel.btn_chain_run"),
    ),
    "comparison": (
        Stop("studies.comparison", "Compare and report", "Find out which algorithm works best on your scan."),
        Stop("studies.comparison", "Run several at once", "Tick 2 to 5 algorithms, then press this for images and quality numbers.", "comparison_panel.btn_multi_cmp"),
        Stop("report.export", "Export the lab report", "One HTML and PDF file with the signals, geometry and images. That is the whole workflow.", "export_panel.btn_lab_report"),
    ),
}

_CARD_W = 390
_GAP = 64  # room for the arrow between the card and what it points at
_EDGE = 14
_RING_PAD = 6


class _Pointer(QWidget):
    """Click-through layer over the window: a ring around the target and an arrow from the card to it."""

    def __init__(self, window: QWidget) -> None:
        super().__init__(window)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.ring: Optional[QRectF] = None
        self.card = QRectF()
        self._pulse = 0.0
        self._dirty = QRegion()

    def set_shape(self, ring: Optional[QRectF], card: QRectF) -> None:
        self.ring, self.card = ring, card
        self._repaint()

    def set_pulse(self, value: float) -> None:
        self._pulse = value
        self._repaint()

    def _repaint(self) -> None:
        """Repaint only the ring and the arrow, so a plot in the middle is left alone."""
        now = QRegion()
        if self.ring is not None:
            outer = self.ring.adjusted(-16, -16, 16, 16).toAlignedRect()
            now = QRegion(outer).subtracted(QRegion(self.ring.adjusted(6, 6, -6, -6).toAlignedRect()))
            line = self.arrow_line()
            if line is not None:
                now = now.united(QRegion(QRectF(line[0], line[2]).normalized().adjusted(-34, -34, 34, 34).toAlignedRect()))
        self.update(self._dirty.united(now))
        self._dirty = now

    def arrow_line(self) -> Optional[tuple[QPointF, QPointF, QPointF]]:
        """Start, bend and tip of the arrow; None when the card touches the target."""
        if self.ring is None or self.ring.adjusted(-18, -18, 18, 18).intersects(self.card):
            return None

        def nearest(rect: QRectF, to: QPointF, inset: float) -> QPointF:
            r = rect.adjusted(inset, inset, -inset, -inset) if min(rect.width(), rect.height()) > 2 * inset else rect
            x = min(max(to.x(), r.left()), r.right())
            y = min(max(to.y(), r.top()), r.bottom())
            # push the point from the inset rectangle out to the real edge
            if to.x() < rect.left():
                x = rect.left()
            elif to.x() > rect.right():
                x = rect.right()
            if to.y() < rect.top() and rect.left() <= to.x() <= rect.right():
                y = rect.top()
            elif to.y() > rect.bottom() and rect.left() <= to.x() <= rect.right():
                y = rect.bottom()
            return QPointF(x, y)

        tip = nearest(self.ring, self.card.center(), min(10.0, self.ring.height() / 3))
        start = nearest(self.card, tip, 24.0)
        run = tip - start
        length = max(math.hypot(run.x(), run.y()), 1.0)
        unit = run / length
        tip = tip - unit * 6.0
        bend = (start + tip) / 2 + QPointF(-unit.y(), unit.x()) * min(length * 0.18, 26.0)
        return start, bend, tip

    def paintEvent(self, _event: Any) -> None:  # noqa: N802 - Qt API
        if self.ring is None:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        accent = QColor(color("accent_fg"))
        p.setBrush(Qt.BrushStyle.NoBrush)
        if self._pulse > 0:
            glow = QColor(accent)
            glow.setAlphaF(0.55 * (1.0 - self._pulse))
            grow = 12.0 * self._pulse
            p.setPen(QPen(glow, 3))
            p.drawRoundedRect(self.ring.adjusted(-grow, -grow, grow, grow), 9 + grow / 2, 9 + grow / 2)
        halo = QColor(color("bg_card"))  # keeps ring and arrow visible over the dark rail and over pictures
        for pen_colour, width in ((halo, 6.0), (accent, 2.5)):
            p.setPen(QPen(pen_colour, width))
            p.drawRoundedRect(self.ring, 9, 9)

        line = self.arrow_line()
        if line is not None:
            start, bend, tip = line
            along = tip - bend
            angle = math.atan2(along.y(), along.x())
            back = tip - QPointF(math.cos(angle), math.sin(angle)) * 9.0
            path = QPainterPath(start)
            path.quadTo(bend, back)
            head = QPolygonF([
                tip,
                tip - QPointF(math.cos(angle - 0.48), math.sin(angle - 0.48)) * 17.0,
                tip - QPointF(math.cos(angle + 0.48), math.sin(angle + 0.48)) * 17.0,
            ])
            for pen_colour, extra in ((halo, 4.0), (accent, 0.0)):
                pen = QPen(pen_colour, 3.0 + extra, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
                p.setPen(pen)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPath(path)
                p.setPen(QPen(pen_colour, 1.0 + extra, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                p.setBrush(pen_colour)
                p.drawPolygon(head)
        p.end()


class _StepDots(QWidget):
    """One bar per step: filled when done, wide for the current one. Click to go there."""

    picked = Signal(int)

    def __init__(self, titles: Sequence[str]) -> None:
        super().__init__()
        self._titles = titles
        self._current = 0
        self._done: list[bool] = [False] * len(titles)
        self.setFixedHeight(16)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)

    def set_state(self, current: int, done: list[bool]) -> None:
        self._current, self._done = current, done
        self.update()

    def _at(self, x: float) -> int:
        n = len(self._titles)
        return min(n - 1, max(0, int(x / max(self.width(), 1) * n)))

    def mouseMoveEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        self.setToolTip(self._titles[self._at(event.position().x())])

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        self.picked.emit(self._at(event.position().x()))

    def paintEvent(self, _event: Any) -> None:  # noqa: N802 - Qt API
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        n = len(self._titles)
        w = self.width() / n
        for i in range(n):
            now = i == self._current
            role = "accent_fg" if now else "success" if self._done[i] else "scroll_handle"
            p.setBrush(QColor(color(role)))
            h = 6 if now else 4
            p.drawRoundedRect(QRectF(i * w + 2, (self.height() - h) / 2, w - 4, h), h / 2, h / 2)
        p.end()


class InteractiveTutorialDialog(QFrame):
    """A small see-through card inside the main window, with an arrow to the control it explains.

    The app stays fully usable: click the control the arrow points at, or press Next. Opening the
    page the arrow asks for moves the tutorial on by itself. Drag the card to put it elsewhere.
    """

    def __init__(
        self,
        on_jump_to_tab: Optional[Callable[[str], None]] = None,
        parent: QWidget | None = None,
        on_load_demo: Optional[Callable[[], None]] = None,
        progress: Optional[Callable[[], dict[str, bool]]] = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("TutorialCard")
        self.setAccessibleName("Tutorial")
        self._win: Any = parent
        self._on_jump = on_jump_to_tab
        self._progress = progress
        self._idx = 0
        self._stop_idx = 0
        self._pointer = _Pointer(parent) if parent is not None else None
        if self._pointer is not None:
            self._pointer.hide()
        self._goal: Optional[QRectF] = None  # where the ring is, or is moving to
        self._anims: list[QVariantAnimation] = []
        self._drag: Optional[QPoint] = None
        self._placed_by_user = False
        self.setFixedWidth(_CARD_W)
        self.setCursor(Qt.CursorShape.SizeAllCursor)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 14, 12)
        root.setSpacing(6)

        top = QHBoxLayout()
        self.lbl_title = QLabel("")
        self.lbl_title.setProperty("role", "caption")
        self.lbl_title.setWordWrap(True)
        top.addWidget(self.lbl_title, 1)
        self.btn_close = make_ghost_button("", "Close the tutorial", self.close, "x")
        self.btn_close.setFixedSize(28, 26)
        top.addWidget(self.btn_close, 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(top)

        self.lbl_stop = QLabel("")
        self.lbl_stop.setProperty("role", "title")
        self.lbl_stop.setWordWrap(True)
        self.lbl_text = QLabel("")
        self.lbl_text.setWordWrap(True)
        root.addWidget(self.lbl_stop)
        root.addWidget(self.lbl_text)

        self.browser = QTextBrowser()
        self.browser.setOpenExternalLinks(True)
        self.browser.setFixedHeight(190)
        self.browser.setCursor(Qt.CursorShape.ArrowCursor)
        self.browser.setVisible(False)
        root.addWidget(self.browser)

        extra = QHBoxLayout()
        extra.setSpacing(6)
        self.btn_jump = make_secondary_button("Open this page", "Go to the page of this step.", lambda *_: self._jump())
        self.btn_demo = make_secondary_button("Load demo scan", "8 antennas and one target, with its empty scan.")
        if on_load_demo is not None:
            self.btn_demo.clicked.connect(lambda *_: on_load_demo())
        self.btn_demo.setEnabled(on_load_demo is not None)
        self.btn_details = make_ghost_button("More details", "Show everything about this step.")
        self.btn_details.setCheckable(True)
        self.btn_details.toggled.connect(self._show_details)
        extra.addWidget(self.btn_jump)
        extra.addWidget(self.btn_demo)
        extra.addStretch(1)
        root.addLayout(extra)

        self.dots = _StepDots([title for title, _tab, _html in TUTORIAL_STEPS])
        self.dots.picked.connect(self._pick_step)
        root.addWidget(self.dots)

        nav = QHBoxLayout()
        self.btn_prev = make_secondary_button("Back", "", lambda *_: self._prev())
        self.lbl_count = QLabel("")
        self.lbl_count.setProperty("role", "caption")
        self.btn_next = make_primary_button("Next", "", lambda *_: self._next())
        nav.addWidget(self.btn_prev)
        nav.addWidget(self.btn_details)
        nav.addStretch(1)
        nav.addWidget(self.lbl_count)
        nav.addSpacing(6)
        nav.addWidget(self.btn_next)
        root.addLayout(nav)
        for button in self.findChildren(QPushButton):
            button.setCursor(Qt.CursorShape.PointingHandCursor)

        # Layouts, scrolling and docks all move the target; checking is simpler and cheaper than hooking each.
        self._watch = QTimer(self)
        self._watch.setInterval(150)
        self._watch.timeout.connect(self._follow)
        self.hide()
        self._render_step()
        shell = getattr(parent, "shell", None)
        if shell is not None:
            shell.activity_bar.workspace_requested.connect(lambda *_: self._page_opened())
            for tabs in shell.tab_widgets.values():
                tabs.currentChanged.connect(lambda *_: self._page_opened())

    # ---- steps and stops ----
    def _stops(self) -> tuple[Stop, ...]:
        return TUTORIAL_STOPS[TUTORIAL_STEPS[self._idx][1]]

    def _stop(self) -> Stop:
        return self._stops()[self._stop_idx]

    def is_last(self) -> bool:
        return self._idx == len(TUTORIAL_STEPS) - 1 and self._stop_idx == len(self._stops()) - 1

    def _render_step(self) -> None:
        """Show the first stop of step `_idx`."""
        self._stop_idx = 0
        self.browser.setHtml(TUTORIAL_STEPS[self._idx][2])
        self.btn_demo.setVisible(self._idx == 0)
        self._render_stop()

    def _render_stop(self) -> None:
        stop = self._stop()
        self.lbl_stop.setText(stop.title)
        self.lbl_count.setText(f"{self._stop_idx + 1} / {len(self._stops())}")
        self.btn_prev.setEnabled(self._idx > 0 or self._stop_idx > 0)
        self.btn_next.setText("Finish" if self.is_last() else "Next")
        self.refresh_marks()
        self._sync_text()
        if self.isVisible():
            self._point(animated=True)

    def _sync_text(self) -> None:
        """The page stop asks for a click until its page is open."""
        stop = self._stop()
        away = not self._on_page(stop.page)
        if away:
            self.lbl_text.setText(f"{stop.text}<br><b>Click where the arrow points</b>, or press Next.")
        elif stop.target and self._target()[0] is not self._control(stop):
            self.lbl_text.setText(f"{stop.text}<br><b>Load a scan first</b>: this appears once there is data.")
        else:
            self.lbl_text.setText(stop.text)
        self.btn_jump.setVisible(self._on_jump is not None and away)

    def refresh_marks(self) -> None:
        """Show ✓ on the title and the bars of the steps that are really done."""
        done = self._progress() if self._progress is not None else {}
        title, tab_key, _ = TUTORIAL_STEPS[self._idx]
        self.lbl_title.setText(f"✓ {title}" if done.get(tab_key, False) else title)
        self.dots.set_state(self._idx, [done.get(tab, False) for _t, tab, _h in TUTORIAL_STEPS])

    def _prev(self) -> None:
        if self._stop_idx > 0:
            self._stop_idx -= 1
        elif self._idx > 0:
            self._idx -= 1
            self._render_step()
            self._stop_idx = len(self._stops()) - 1
        else:
            return
        self._open_page_if_needed()
        self._render_stop()

    def _next(self) -> None:
        if self.is_last():
            self.close()
            return
        if self._stop_idx < len(self._stops()) - 1:
            self._stop_idx += 1
        else:
            self._idx += 1
            self._render_step()
            if self._on_page(self._stop().page):  # nothing to click: the page is open already
                self._stop_idx = min(1, len(self._stops()) - 1)
        self._open_page_if_needed()
        self._render_stop()

    def _pick_step(self, index: int) -> None:
        self._idx = index
        self._render_step()

    def _jump(self) -> None:
        if self._on_jump is not None and self._stop_idx == 0:
            self._on_jump(TUTORIAL_STEPS[self._idx][1])
        elif self._win is not None:
            self._win._goto_page(self._stop().page)

    def _open_page_if_needed(self) -> None:
        """Pressing Next opens the page of a control; the first stop of a step waits for the user's click."""
        stop = self._stop()
        if stop.target and self._win is not None and not self._on_page(stop.page):
            self._win._goto_page(stop.page)

    def _page_opened(self) -> None:
        if not self.isVisible():
            return
        self._sync_text()
        stop = self._stop()
        if not stop.target and self._on_page(stop.page):
            QTimer.singleShot(350, self, lambda: self._advance_from(stop))
        else:
            self._point(animated=True)

    def _advance_from(self, stop: Stop) -> None:
        if self.isVisible() and self._stop() is stop and self._on_page(stop.page):
            self._next()

    # ---- finding the target ----
    def _tab_of(self, page_id: str) -> tuple[str, int]:
        """Workspace id and tab number of a page."""
        for ws in WORKSPACES:
            for i, page in enumerate(ws.pages):
                if page.id == page_id:
                    return ws.id, i
        raise KeyError(page_id)

    def _on_page(self, page_id: str) -> bool:
        shell = getattr(self._win, "shell", None)
        if shell is None:
            return True
        ws, tab = self._tab_of(page_id)
        return shell.current_workspace == ws and shell.tab_widgets[ws].currentIndex() == tab

    def _control(self, stop: Stop) -> Optional[QWidget]:
        widget: Any = self._win
        for name in stop.target.split("."):
            widget = getattr(widget, name, None)
        return widget if isinstance(widget, QWidget) else None

    def _target(self) -> tuple[Optional[QWidget], QRect]:
        """The widget to point at and the part of it that matters: the control, else the way to its page."""
        shell = getattr(self._win, "shell", None)
        if shell is None:
            return None, QRect()
        stop = self._stop()
        if self._on_page(stop.page) and stop.target:
            widget = self._control(stop)
            if widget is not None and widget.isVisible():
                return widget, widget.rect()
        ws, tab = self._tab_of(stop.page)
        if shell.current_workspace != ws:
            button = shell.activity_bar.button(ws)
            return button, button.rect()
        bar = shell.tab_widgets[ws].tabBar()
        return bar, bar.tabRect(tab)

    def _target_rect(self) -> Optional[QRectF]:
        """Visible part of the target in window coordinates."""
        widget, part = self._target()
        if widget is None:
            return None
        rect = QRect(widget.mapTo(self._win, part.topLeft()), part.size())
        up = widget.parentWidget()
        while up is not None and up is not self._win:
            rect = rect.intersected(QRect(up.mapTo(self._win, QPoint(0, 0)), up.size()))
            up = up.parentWidget()
        if rect.width() < 4 or rect.height() < 4:
            return None
        pad = _RING_PAD
        return QRectF(rect.adjusted(-pad, -pad, pad, pad).intersected(self._win.rect().adjusted(2, 2, -2, -2)))

    def _scroll_to_target(self) -> None:
        widget, _part = self._target()
        up = widget.parentWidget() if widget is not None else None
        while up is not None and up is not self._win:
            if isinstance(up, QScrollArea):
                up.ensureWidgetVisible(widget, 30, 30)
            up = up.parentWidget()

    # ---- moving the card and the ring ----
    def _place(self, ring: Optional[QRectF]) -> QPoint:
        """Best corner for the card: beside the target, inside the window, not over the target."""
        w, h = self.width(), self.height()
        room = self._win.rect().adjusted(_EDGE, _EDGE, -_EDGE, -_EDGE)
        right, bottom = max(room.left(), room.right() - w), max(room.top(), room.bottom() - h)

        def inside(x: float, y: float) -> QPoint:
            return QPoint(round(min(max(x, room.left()), right)), round(min(max(y, room.top()), bottom)))

        if ring is None:
            return inside(room.center().x() - w / 2, room.center().y() - h / 2)
        if self._placed_by_user and not ring.intersects(QRectF(self.geometry())):
            return inside(self.x(), self.y())
        cx, cy = ring.center().x(), ring.center().y()
        options = [
            inside(ring.right() + _GAP, cy - h / 3),
            inside(cx - w / 2, ring.bottom() + _GAP),
            inside(ring.left() - _GAP - w, cy - h / 3),
            inside(cx - w / 2, ring.top() - _GAP - h),
            inside(right, bottom),
            inside(room.left() + 60, bottom),
        ]

        def covered(pos: QPoint) -> float:
            over = QRectF(pos.x() - 24, pos.y() - 24, w + 48, h + 48).intersected(ring)
            return over.width() * over.height()

        return min(options, key=covered)  # min keeps the first of equals, so the order above is the preference

    def _point(self, animated: bool) -> None:
        if self._win is None or self._pointer is None:
            return
        self._scroll_to_target()
        self._fit_height()
        self._pointer.setGeometry(self._win.rect())
        ring = self._target_rect()
        old_ring = self._pointer.ring
        self._goal = ring
        self._stop_motion()
        start, end = self.pos(), self._place(ring)
        size = QSizeF(self.size())

        def show(t: float) -> None:
            pos = QPointF(start) + QPointF(end - start) * t
            self.move(pos.toPoint())
            now = ring
            if ring is not None and old_ring is not None:
                now = QRectF(
                    old_ring.topLeft() + (ring.topLeft() - old_ring.topLeft()) * t,
                    old_ring.size() + (ring.size() - old_ring.size()) * t,
                )
            self._pointer.set_shape(now, QRectF(QPointF(self.pos()), size))

        self._pointer.show()
        self._pointer.raise_()
        self.raise_()
        if not animated or not motion.enabled():
            show(1.0)
            return
        self._keep(motion.animate(self, 0.0, 1.0, show))
        pulse = motion.animate(self, 0.0, 1.0, self._pointer.set_pulse, 1100, lambda: self._pointer.set_pulse(0.0))
        if pulse is not None:
            pulse.setLoopCount(4)
        self._keep(pulse)

    def _keep(self, anim: Optional[QVariantAnimation]) -> None:
        if anim is not None:
            self._anims.append(anim)

    def _stop_motion(self) -> None:
        for anim in self._anims:
            anim.stop()
            anim.deleteLater()
        self._anims.clear()
        self._pointer.set_pulse(0.0)

    def _follow(self) -> None:
        """Keep up with a target that moved, scrolled away or came back."""
        if self._pointer.size() != self._win.size() or self._target_rect() != self._goal:
            self._goal = self._target_rect()
            self._stop_motion()
            self._pointer.setGeometry(self._win.rect())
            if self._goal is not None and self._goal.intersects(QRectF(self.geometry())) or not self._win.rect().contains(self.geometry()):
                self.move(self._place(self._goal))
            self._pointer.set_shape(self._goal, QRectF(self.geometry()))
            self._sync_text()  # a control may have appeared because data was loaded

    def _fit_height(self) -> None:
        """Word-wrapped labels need the height for this width, which adjustSize alone does not give."""
        self.layout().activate()
        self.resize(self.width(), self.layout().totalHeightForWidth(self.width()))

    def _show_details(self, on: bool) -> None:
        self.browser.setVisible(on)
        self.btn_details.setText(" Fewer details" if on else " More details")
        if self.isVisible():
            self._point(animated=False)

    # ---- window behaviour ----
    def showEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self.refresh_marks()
        self._sync_text()
        if self._win is not None:
            self._point(animated=False)
            self._point(animated=True)
            self._watch.start()

    def hideEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        super().hideEvent(event)
        self._watch.stop()
        if self._pointer is not None:
            self._stop_motion()
            self._pointer.hide()

    def _set_hover(self, on: bool) -> None:
        self.setProperty("hover", "true" if on else "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def enterEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        self._set_hover(True)
        super().enterEvent(event)

    def leaveEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        self._set_hover(False)
        super().leaveEvent(event)

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag = event.position().toPoint()
        event.accept()

    def mouseMoveEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        if self._drag is None or self._win is None:
            return
        self._stop_motion()
        self._placed_by_user = True
        pos = self.mapToParent(event.position().toPoint() - self._drag)
        limit = self._win.rect().adjusted(0, 0, -self.width(), -self.height())
        self.move(min(max(pos.x(), 0), max(limit.right(), 0)), min(max(pos.y(), 0), max(limit.bottom(), 0)))
        self._pointer.set_shape(self._goal, QRectF(self.geometry()))

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        self._drag = None
        event.accept()
