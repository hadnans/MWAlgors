"""Built-in Step-by-Step Interactive Tutorial Dialog for MWI Lab."""

from __future__ import annotations

from collections.abc import Callable
from typing import Optional

from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)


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
          <li><b>Floating Legend & Freeze Markers:</b> Drag the legend (or click <b>☰</b> on any plot toolbar) to pull it out as its own box, and click <b>🔒</b> (or press <code>L</code>) to freeze/lock markers while inspecting.</li>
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
          <li><b>2D Slices & Montage:</b> For 3D reconstructions (<code>Nz &gt; 1</code> in Geometry), scrub smoothly across Z, Y, or X slices, or click <b>2D Montage</b> to view 6/9/12 slices in one grid.</li>
          <li><b>3D Interactive Volume:</b> Click <b>3D View (Plotly)</b> to inspect the full 3D volume with spherical ROI in your browser.</li>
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
          <li><b>1-Click Multi-Algorithm Comparison:</b> In the <b>Comparison</b> tab, check 2–5 algorithms (e.g., DAS, DMAS, CF-DAS, Born+Tikhonov) and click <b>Run 1-Click Comparison</b> to see side-by-side images + SCR/CNR/SMR/FWHM metric cards.</li>
          <li><b>1-Click Lab Report (HTML + PDF):</b> In the <b>Export</b> tab, click <b>Export 1-Click Lab Report (HTML + PDF)...</b> to bundle S-parameters, Fidelity table, antenna geometry, cable diagnostics, and all reconstructed images into one shareable report.</li>
        </ul>""",
    ),
]


class InteractiveTutorialDialog(QDialog):
    """Non-modal step-by-step walkthrough with direct tab-jump buttons."""

    def __init__(
        self,
        on_jump_to_tab: Optional[Callable[[str], None]] = None,
        parent: QWidget | None = None,
        on_load_demo: Optional[Callable[[], None]] = None,
        progress: Optional[Callable[[], dict[str, bool]]] = None,
    ) -> None:
        super().__init__(parent)
        self._on_jump = on_jump_to_tab
        self._progress = progress
        self._idx = 0
        self.setWindowTitle("MWI Lab — Interactive Step-by-Step Tutorial")
        self.resize(640, 440)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        self.lbl_title = QLabel("")
        f = self.lbl_title.font()
        f.setPointSizeF(f.pointSizeF() * 1.15)
        f.setBold(True)
        self.lbl_title.setFont(f)
        root.addWidget(self.lbl_title)

        self.browser = QTextBrowser()
        self.browser.setOpenExternalLinks(True)
        root.addWidget(self.browser, 1)

        nav = QHBoxLayout()
        self.btn_prev = QPushButton("← Previous")
        self.btn_prev.clicked.connect(self._prev)
        self.btn_jump = QPushButton("Open This Tab")
        self.btn_jump.clicked.connect(self._jump)
        self.btn_next = QPushButton("Next →")
        self.btn_next.clicked.connect(self._next)
        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.close)

        nav.addWidget(self.btn_prev)
        nav.addWidget(self.btn_jump)
        self.btn_demo = QPushButton("Load demo scan")
        if on_load_demo is not None:
            self.btn_demo.clicked.connect(lambda *_: on_load_demo())
        self.btn_demo.setEnabled(on_load_demo is not None)
        nav.addWidget(self.btn_demo)
        nav.addStretch(1)
        nav.addWidget(self.btn_next)
        nav.addWidget(self.btn_close)
        root.addLayout(nav)

        self._render_step()

    def _render_step(self) -> None:
        title, tab_key, html = TUTORIAL_STEPS[self._idx]
        self.browser.setHtml(html)
        self.btn_demo.setVisible(self._idx == 0)
        self.refresh_marks()
        self.btn_prev.setEnabled(self._idx > 0)
        self.btn_next.setEnabled(self._idx < len(TUTORIAL_STEPS) - 1)
        self.btn_jump.setVisible(self._on_jump is not None)
        self.btn_jump.setText(f"Open '{tab_key.title()}' Tab")

    def refresh_marks(self) -> None:
        """Show ✓ on the title when the step is really done."""
        title, tab_key, _ = TUTORIAL_STEPS[self._idx]
        done = self._progress is not None and self._progress().get(tab_key, False)
        self.lbl_title.setText(f"✓ {title}" if done else title)

    def event(self, ev: QEvent) -> bool:
        if ev.type() == QEvent.Type.WindowActivate and hasattr(self, "lbl_title"):
            self.refresh_marks()
        return super().event(ev)

    def _prev(self) -> None:
        if self._idx > 0:
            self._idx -= 1
            self._render_step()

    def _next(self) -> None:
        if self._idx < len(TUTORIAL_STEPS) - 1:
            self._idx += 1
            self._render_step()

    def _jump(self) -> None:
        if self._on_jump is not None:
            _, tab_key, _ = TUTORIAL_STEPS[self._idx]
            self._on_jump(tab_key)
