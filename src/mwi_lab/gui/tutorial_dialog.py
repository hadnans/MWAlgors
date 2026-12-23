"""Built-in Step-by-Step Interactive Tutorial Dialog for MWI Lab."""

from __future__ import annotations

from collections.abc import Callable
from typing import Optional

from PySide6.QtCore import Qt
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
          <li><b>Interactive Coordinates:</b> If no coordinates CSV is attached, enter or generate circular/linear antenna positions directly in the dialog.</li>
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
          <li><b>Active Antennas (Illumination):</b> Check/uncheck specific antennas (e.g., Antennas 1, 3, 5, 7) to illuminate the image using only that subset.</li>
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
          <li><b>Empty-Scan Subtraction (S<sub>target</sub> − S<sub>empty</sub>):</b> In <b>Preprocessing → Card 3</b>, click <b>Load Empty Scan (.s2p)...</b> to load your empty-beaker scan, then select <code>empty_reference</code> and apply.</li>
          <li><b>Rotation Subtraction:</b> Choose <code>rotational_differential</code> and set the <b>Rotation Shift</b> (1–64 antennas) to cancel symmetric tank/skin reflections.</li>
          <li><b>Calibration Shortcuts:</b> Clicking <b>Run</b> on <code>SOLT (#20)</code>, <code>TRL (#21)</code>, <code>2x-Thru (#23)</code>, or opening the Calibration dialog also gives you the <b>1-Port SOL</b> tab.</li>
        </ul>""",
    ),
    (
        "Step 4 of 7 — S-Parameters, Time-Domain IFFT & Fidelity Factor",
        "dsp",
        """<h3>4. Inspect S-Parameters, s(t) Pulses & UWB Fidelity</h3>
        <p>Use the <b>S-Parameters</b> and <b>DSP</b> tabs to inspect your signals before imaging:</p>
        <ul>
          <li><b>Floating Legend & Freeze Markers:</b> Click <b>☰</b> on any plot toolbar to float an independent legend window, and click <b>🔒</b> (or press <code>L</code>) to freeze/lock markers while inspecting.</li>
          <li><b>Auto Time-Domain s(t):</b> Compute time-domain pulses from <code>S(f)/Δf</code> via IFFT in one click.</li>
          <li><b>Fidelity Factor Tab:</b> Open the <b>Fidelity</b> sub-tab in DSP to quantify UWB pulse distortion across channels.</li>
          <li><b>↻ Refresh Button:</b> Click <b>↻</b> on any plot toolbar to reload the latest values without re-running long computations.</li>
        </ul>""",
    ),
    (
        "Step 5 of 7 — Run Algorithms, Multi-Window View & 2D/3D Slices",
        "algorithms",
        """<h3>5. Reconstruct, Compare in Multiple Windows & Sweep 3D Slices</h3>
        <p>In the <b>Algorithms</b> tab, filter by workflow stage or input lane and click <b>Run Selected Algorithm</b>:</p>
        <ul>
          <li><b>Multiple Independent Windows:</b> Click <b>Pop Out Window</b> (or enable <b>New window per run</b>) to keep multiple algorithm results open side by side.</li>
          <li><b>2D Slices & Montage:</b> For 3D reconstructions (<code>Nz &gt; 1</code> in Geometry), scrub smoothly across Z, Y, or X slices, or click <b>2D Montage</b> to view 6/9/12 slices in one grid.</li>
          <li><b>3D Interactive Volume:</b> Click <b>3D View (Plotly)</b> to inspect the full 3D volume with spherical ROI in your browser.</li>
        </ul>""",
    ),
    (
        "Step 6 of 7 — Guided Multi-Step Algorithm Chaining",
        "pipelines",
        """<h3>6. Chain Regularization → Beamforming → ML Enhancement</h3>
        <p>Open the <b>Pipelines</b> tab to connect compatible stages in one run:</p>
        <ul>
          <li><b>Stage 1 (Preprocessing):</b> Frequency windowing, IFFT (<code>sparam_to_time</code>), background subtraction, time gating, or SVD clutter removal.</li>
          <li><b>Stage 2 (Regularization &amp; Beamforming):</b> Combine regularized inverse solvers (<code>born_tikhonov</code>, <code>tv_regularization</code>, <code>csi</code>) with beamformers (<code>das</code>, <code>dmas</code>, <code>cf_das</code>) using weighted sum, product, max, or min fusion.</li>
          <li><b>Stage 3 (Post-Processing &amp; ML):</b> Finish with <code>ml_contrast_enhancer</code>, <code>richardson_lucy_clean</code>, <code>adaptive_otsu</code>, or <code>cfar_2d_ca_os</code>.</li>
          <li><b>Live Guidance:</b> The compatibility banner automatically checks whether every stage connects cleanly.</li>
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
    ) -> None:
        super().__init__(parent)
        self._on_jump = on_jump_to_tab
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
        nav.addStretch(1)
        nav.addWidget(self.btn_next)
        nav.addWidget(self.btn_close)
        root.addLayout(nav)

        self._render_step()

    def _render_step(self) -> None:
        title, tab_key, html = TUTORIAL_STEPS[self._idx]
        self.lbl_title.setText(title)
        self.browser.setHtml(html)
        self.btn_prev.setEnabled(self._idx > 0)
        self.btn_next.setEnabled(self._idx < len(TUTORIAL_STEPS) - 1)
        self.btn_jump.setVisible(self._on_jump is not None)
        self.btn_jump.setText(f"Open '{tab_key.title()}' Tab")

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
