"""Machine Learning page: channel check, channel groups, simulated detectability, training on the user's scans."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QSizePolicy,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.algorithms.ml.studies import MODELS, ChannelCheck, ChannelGroups, CrossValidation, Detectability
from mwi_lab.gui.paths import remember_dir, start_dir
from mwi_lab.gui.plotting import CURVE_COLORS, MarkerPlotWidget
from mwi_lab.gui.theme.active import color as role
from mwi_lab.gui.theme.active import readable
from mwi_lab.gui.widgets import (
    FindingsList,
    TileRow,
    make_card,
    make_page_header,
    make_primary_button,
    make_secondary_button,
    right_aligned_row,
)

#: key, name in the task list, what it answers
TASKS = (
    ("check", "Find faulty channels", "Which channels behave unlike their neighbours, and how? Needs no labels."),
    ("groups", "Find channel groups", "Do the channels fall into natural groups? Says so when they do not."),
    ("detect", "Can my setup find a target? (simulated)",
     "Simulates many phantoms with your antennas and band, with and without a target, and tests how often a model tells them apart."),
    ("train", "Train on my scans",
     "Give each scan a label and a phantom. The model is always tested on phantoms it has not seen."),
)


def guess_label(name: str) -> str:
    """Label from a file name: the words before the antenna numbers, as in Phantom_Metal_T1_R2 -> Phantom_Metal."""
    stem = re.sub(r"[_\-\s]*T\d+[_\-\s]*R\d+.*$", "", Path(name).stem, flags=re.IGNORECASE)
    return re.sub(r"[_\-\s]*\d+$", "", stem) or "scan"


def guess_group(name: str) -> str:
    """Phantom from a file name: repeats such as _v2, _rep3 or _run1 belong to the same one."""
    return re.sub(r"[_\-\s]*(v|rep|run|repeat|trial)[_\-\s]*\d+$", "", Path(name).stem, flags=re.IGNORECASE) or Path(name).stem


class MLDLPanel(QWidget):
    """One task at a time: pick a question, run it, read the answer in words, tiles and a plot."""

    def __init__(self, on_run_ml: Callable[[], None], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.dataset_buttons: list[QPushButton] = []
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(8)
        root.addWidget(make_page_header("Machine Learning", "Pick a question. Every answer comes with how far it can be trusted."))

        c_cfg, l_cfg = make_card("Question")
        self.cb_ml_mode = QComboBox()
        for key, name, _text in TASKS:
            self.cb_ml_mode.addItem(name, userData=key)
        self.cb_ml_mode.setMinimumWidth(200)
        self.cb_ml_mode.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.btn_ml = make_primary_button("Run", "Run the selected question.", on_run_ml)
        row = QHBoxLayout()
        row.addWidget(self.cb_ml_mode, 1)
        row.addWidget(self.btn_ml)
        l_cfg.addLayout(row)
        self.lbl_env = QLabel()
        self.lbl_env.setProperty("role", "muted")
        self.lbl_env.setWordWrap(True)
        l_cfg.addWidget(self.lbl_env)

        self.options = QStackedWidget()
        self.options.addWidget(QWidget())
        self.options.addWidget(self._build_detect_options())
        self.options.addWidget(self._build_train_options())
        l_cfg.addWidget(self.options)
        root.addWidget(c_cfg)

        self.tiles = TileRow(["", "", "", ""])
        root.addWidget(self.tiles)

        split = QSplitter(Qt.Orientation.Horizontal)
        c_out, l_out = make_card("Answer")
        self.findings = FindingsList()
        l_out.addWidget(self.findings, 1)
        self.txt_ml_out = QPlainTextEdit()  # the details as text, to copy into a report
        self.txt_ml_out.setReadOnly(True)
        self.txt_ml_out.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.txt_ml_out.setMinimumHeight(90)
        l_out.addWidget(self.txt_ml_out, 1)
        c_plt, l_plt = make_card("Picture")
        self.plot_ml = MarkerPlotWidget(x_label="Channel", y_label="Value")
        self.plot_ml.setMinimumSize(240, 200)
        self.plot_ml.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)  # its natural height would make the page scroll
        self.txt_ml_out.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        l_plt.addWidget(self.plot_ml, 1)
        split.addWidget(c_out)
        split.addWidget(c_plt)
        split.setSizes([460, 620])
        root.addWidget(split, 1)
        self._decor: list[Any] = []
        self._redraw: Callable[[], None] | None = None
        self.cb_ml_mode.currentIndexChanged.connect(self._on_task)
        self._on_task()

    # ---------------------------------------------------------------- options
    def _build_detect_options(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        form.setContentsMargins(0, 4, 0, 0)
        self.cb_clutter = QComboBox()
        for text, db in (("Weak: 20 dB below the target", -20.0), ("Medium: 6 dB below", -6.0), ("Strong: as strong as the target", 0.0)):
            self.cb_clutter.addItem(text, userData=db)
        self.cb_clutter.setCurrentIndex(1)
        self.cb_clutter.setToolTip("Reflections that background subtraction leaves behind. They differ from phantom to phantom.")
        form.addRow("Leftover clutter:", self.cb_clutter)
        return w

    def _build_train_options(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 4, 0, 0)
        lay.setSpacing(6)
        self.tbl_scans = QTableWidget(0, 3)
        self.tbl_scans.setHorizontalHeaderLabels(["Scan file", "Label", "Phantom / session"])
        self.tbl_scans.verticalHeader().setVisible(False)
        self.tbl_scans.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tbl_scans.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_scans.setMinimumHeight(130)
        self.tbl_scans.setToolTip("Double-click a label or phantom to change it. Repeated scans of one phantom must share its name.")
        lay.addWidget(self.tbl_scans)
        self.cb_model = QComboBox()
        for key, name in MODELS.items():
            self.cb_model.addItem(name, userData=key)
        self.cb_model.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        row = QHBoxLayout()
        row.addWidget(self.cb_model, 1)
        row.addLayout(right_aligned_row(
            make_secondary_button("Add scans...", "Add Touchstone or array files, one per scan.", self._pick_scans),
            make_secondary_button("Set for selected...", "Give all selected rows the same label or phantom.", self._set_selected),
            make_secondary_button("Remove", "Remove the selected rows from the list. The files stay where they are.", self._remove_selected),
        ))
        lay.addLayout(row)
        return w

    @property
    def task(self) -> str:
        return self.cb_ml_mode.currentData()

    def _on_task(self, *_args: Any) -> None:
        self.lbl_env.setText(TASKS[self.cb_ml_mode.currentIndex()][2])
        page = {"detect": 1, "train": 2}.get(self.task, 0)
        self.options.setCurrentIndex(page)
        self.options.setVisible(page > 0)
        self.options.setMaximumHeight(self.options.currentWidget().sizeHint().height() + 8)
        self.clear_result()

    def _pick_scans(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Add Scans", start_dir("open"), "Scans (*.s1p *.s2p *.s3p *.s4p *.s8p *.csv *.npz *.mat *.h5 *.hdf5);;All files (*)"
        )
        if paths:
            remember_dir("open", paths[0])
            self.add_scans(paths)

    def add_scans(self, paths: list[str]) -> None:
        """Add files; label and phantom are guessed from the names and can be edited."""
        known = {self.tbl_scans.item(r, 0).data(Qt.ItemDataRole.UserRole) for r in range(self.tbl_scans.rowCount())}
        for p in paths:
            if p in known:
                continue
            r = self.tbl_scans.rowCount()
            self.tbl_scans.insertRow(r)
            first = QTableWidgetItem(Path(p).name)
            first.setData(Qt.ItemDataRole.UserRole, p)
            first.setToolTip(p)
            first.setFlags(first.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.tbl_scans.setItem(r, 0, first)
            self.tbl_scans.setItem(r, 1, QTableWidgetItem(guess_label(p)))
            self.tbl_scans.setItem(r, 2, QTableWidgetItem(guess_group(p)))

    def _remove_selected(self) -> None:
        for r in sorted({i.row() for i in self.tbl_scans.selectedIndexes()}, reverse=True):
            self.tbl_scans.removeRow(r)

    def _set_selected(self) -> None:
        from PySide6.QtWidgets import QInputDialog

        rows = sorted({i.row() for i in self.tbl_scans.selectedIndexes()})
        if not rows:
            return
        column, ok = QInputDialog.getItem(self, "Set for Selected Scans", "Change:", ["Label", "Phantom / session"], 0, False)
        if not ok:
            return
        text, ok = QInputDialog.getText(self, "Set for Selected Scans", f"{column}:")
        if ok and text.strip():
            for r in rows:
                self.tbl_scans.item(r, 1 if column == "Label" else 2).setText(text.strip())

    def scan_table(self) -> tuple[list[str], list[str], list[str]]:
        """Paths, labels and groups as entered."""
        rows = range(self.tbl_scans.rowCount())
        return (
            [self.tbl_scans.item(r, 0).data(Qt.ItemDataRole.UserRole) for r in rows],
            [self.tbl_scans.item(r, 1).text().strip() for r in rows],
            [self.tbl_scans.item(r, 2).text().strip() for r in rows],
        )

    # ---------------------------------------------------------------- results
    def clear_result(self) -> None:
        self._redraw = None
        self._clear_plot()
        self.tiles.hide()
        self.findings.set_items([("note", "Press Run to get the answer.")])
        self.txt_ml_out.clear()
        self.txt_ml_out.hide()

    def show_message(self, kind: str, text: str) -> None:
        """A running note or a reason why there is no answer."""
        self.clear_result()
        self.findings.set_items([(kind, text)])
        self.txt_ml_out.setPlainText(text)

    def _show(self, tiles: list[tuple[str, str, str]], findings: list[tuple[str, str]], text: str, redraw: Callable[[], None]) -> None:
        self.tiles.set_names([name for name, _v, _n in tiles])
        self.tiles.set_values([(v, n) for _name, v, n in tiles])
        self.tiles.show()
        self.findings.set_items(findings)
        self.txt_ml_out.setPlainText(text)
        self.txt_ml_out.show()
        self._redraw = redraw
        redraw()

    def refresh_theme(self) -> None:
        self.findings.set_items(self.findings.items)
        if self._redraw is not None:
            self._redraw()

    def _clear_plot(self) -> None:
        self.plot_ml.clear_curves()
        for item in self._decor:
            self.plot_ml.removeItem(item)
        self._decor = []
        self.plot_ml.getAxis("bottom").setTicks(None)

    def _add(self, item: Any) -> None:
        self.plot_ml.addItem(item)
        self._decor.append(item)

    def _axes(self, x: str, y: str) -> None:
        self.plot_ml.setLabel("bottom", x)
        self.plot_ml.setLabel("left", y)

    def show_check(self, res: ChannelCheck) -> None:
        bad = res.flagged
        findings: list[tuple[str, str]] = []
        for i in sorted(bad, key=lambda i: -res.score[i])[:12]:
            findings.append(("warn", f"{res.names[i]}: {res.reason[i]} compared with similar channels." if np.isfinite(res.score[i])
                             else f"{res.names[i]}: {res.reason[i]}."))
        if not bad.size:
            findings.append(("good", f"All {len(res.names)} channels behave like their neighbours."))
        elif bad.size > len(res.names) / 3:
            findings.append(("note", "More than a third stands out. Then it may be the target or the setup, not faulty channels."))
        findings.append(("note", f"Each channel is compared with {res.compared_with}. A strong target close to one antenna can also make a channel stand out."))
        order = np.argsort(-res.score)
        text = "\n".join(["Channel    Deviation  Largest difference"] + [
            f"{res.names[i]:<10} {res.score[i]:>8.1f}σ  {res.reason[i]}" for i in order])

        def draw() -> None:
            self._clear_plot()
            self._axes("Channel", "Deviation from similar channels (σ)")
            shown = np.where(np.isfinite(res.score), res.score, 1.3 * max(res.limit, np.max(res.score[np.isfinite(res.score)], initial=0.0)))
            brushes = [pg.mkBrush(readable("#EF4444") if i in set(bad) else readable("#38BDF8")) for i in range(shown.size)]
            self._add(pg.BarGraphItem(x=np.arange(1, shown.size + 1), height=shown, width=0.7, brushes=brushes, pen=pg.mkPen(None)))
            self.plot_ml.plot_curve(np.array([0.0, shown.size + 1.0]), np.full(2, res.limit), "limit", color="#F59E0B", width=1.3, style=Qt.PenStyle.DashLine)
            self.plot_ml.setXRange(0, shown.size + 1, padding=0.01)
            self.plot_ml.setYRange(0, 1.1 * max(float(shown.max()), res.limit))

        worst = int(order[0])
        self._show([
            ("Channels", str(len(res.names)), "checked"),
            ("Unusual", str(bad.size), "above the limit"),
            ("Largest deviation", f"{res.score[worst]:.1f}σ" if np.isfinite(res.score[worst]) else "dead", res.names[worst]),
            ("Limit", f"{res.limit:.1f}σ", "chance rarely passes it"),
        ], findings, text, draw)

    def show_groups(self, res: ChannelGroups) -> None:
        best = max(res.silhouettes.values(), default=0.0)
        n_groups = int(res.labels.max()) + 1 if res.clear else 0
        if res.clear:
            findings = [("good", f"The channels fall into {n_groups} clear groups.")] + [("note", d + ".") for d in res.describe]
            findings.append(("note", "In a ring, groups often just follow the distance between the two antennas."))
        else:
            findings = [("note", "There are no clear groups: the channels vary smoothly. Splitting them would be arbitrary.")]
        text = "\n".join(
            [f"Groups tried -> separation (1 = perfect, structureless data reaches {res.chance:.2f}):"]
            + [f"  {k}: {v:.2f}" for k, v in res.silhouettes.items()]
            + ([""] + [f"{n:<10} group {g + 1}" for n, g in zip(res.names, res.labels) if g >= 0] if res.clear else [])
        )

        def draw() -> None:
            self._clear_plot()
            self._axes(f"Component 1 ({100 * res.explained[0]:.0f}% of the variation)", f"Component 2 ({100 * res.explained[1]:.0f}%)")
            for g in range(max(n_groups, 1)):
                mine = res.labels == g
                spots = pg.ScatterPlotItem(
                    x=res.map2d[mine, 0], y=res.map2d[mine, 1], size=11, pen=pg.mkPen(role("plot_bg"), width=1),
                    brush=pg.mkBrush(readable(CURVE_COLORS[g % len(CURVE_COLORS)])), hoverable=True,
                    data=[n for n, m in zip(res.names, mine) if m], tip=lambda x, y, data: str(data),
                    name=f"Group {g + 1}" if res.clear else "channels",
                )
                self._add(spots)
            self.plot_ml.autoRange()

        self._show([
            ("Channels", str(len(res.names)), "compared"),
            ("Groups", str(n_groups) if res.clear else "none", "clear" if res.clear else "no clear split"),
            ("Separation", f"{best:.2f}", "1 is perfect"),
            ("By chance", f"{res.chance:.2f}", "data without groups"),
        ], findings, text, draw)

    def show_detectability(self, res: Detectability) -> None:
        need = res.snr_for(0.9)
        gain = float(np.mean(res.auc_model - res.auc_simple))
        findings: list[tuple[str, str]] = []
        if need is None:
            findings.append(("warn", "Even without much noise the target is not found reliably. The leftover clutter hides it: better background removal matters more than better SNR."))
        else:
            at_least = "or lower " if need <= res.snr_db[0] else ""
            findings.append(("good", f"A target as strong as assumed is found reliably (AUC 0.9) from about {need:.0f} dB SNR {at_least}per frequency point."))
        if gain > 0.03:
            findings.append(("good", f"The model beats simply looking at the brightest image point by {gain:.2f} AUC on average."))
        else:
            findings.append(("note", "The model adds almost nothing over looking at the brightest image point. Learning is not needed for this question."))
        findings.append(("warn", "This is simulated with point targets in a uniform medium. Real phantoms have reflections, antenna effects and "
                                 "tissue layers, so expect worse. Use it to compare setups, not to predict a real hit rate."))
        text = "\n".join(["SNR (dB)   Model AUC   95% range     Brightest point AUC"] + [
            f"{s:>7.0f}   {a:>8.2f}   {lo:.2f} – {hi:.2f}   {b:>8.2f}"
            for s, a, lo, hi, b in zip(res.snr_db, res.auc_model, res.low, res.high, res.auc_simple)])

        def draw() -> None:
            self._clear_plot()
            self._axes("SNR per frequency point (dB)", "AUC (0.5 = guessing, 1 = perfect)")
            fill = pg.mkColor("#38BDF8")
            fill.setAlpha(50)
            low = pg.PlotDataItem(res.snr_db, res.low, pen=pg.mkPen(None))
            high = pg.PlotDataItem(res.snr_db, res.high, pen=pg.mkPen(None))
            for item in (low, high, pg.FillBetweenItem(low, high, brush=pg.mkBrush(fill))):
                self._add(item)
            self.plot_ml.plot_curve(res.snr_db, res.auc_model, "model", color="#38BDF8", width=2.4)
            self.plot_ml.plot_curve(res.snr_db, res.auc_simple, "brightest point", color="#E69F00", width=1.6)
            self.plot_ml.plot_curve(res.snr_db, np.full(res.snr_db.size, 0.5), "guessing", color=role("text_muted"), width=1.0, style=Qt.PenStyle.DashLine)
            self.plot_ml.setYRange(0.3, 1.03)
            self.plot_ml.setXRange(float(res.snr_db[0]), float(res.snr_db[-1]), padding=0.03)

        self._show([
            ("SNR needed", f"{need:.0f} dB" if need is not None else "—", "for AUC 0.9"),
            ("Best AUC", f"{res.auc_model.max():.2f}", f"at {res.snr_db[int(np.argmax(res.auc_model))]:.0f} dB"),
            ("Phantoms", str(res.n_phantoms), "simulated, each twice"),
            ("Channels", str(res.n_channels), f"clutter {res.clutter_db:g} dB"),
        ], findings, text, draw)

    def show_training(self, res: CrossValidation, notes: list[str]) -> None:
        findings = [res.verdict] + [("warn", w) for w in res.warnings] + [("note", n) for n in notes]
        findings.append(("note", f"Tested {res.n_folds} times on phantoms left out of training. Scans that share a phantom name are never split."))
        width = max(len(c) for c in res.classes) + 2
        text = "\n".join(
            ["Rows: true label. Columns: what the model said.", " " * width + "  ".join(f"{c:>{width}}" for c in res.classes)]
            + [f"{c:<{width}}" + "  ".join(f"{v:>{width}d}" for v in r) for c, r in zip(res.classes, res.confusion)]
        )

        def draw() -> None:
            self._clear_plot()
            self._axes("True label", "Recognised correctly (%)")
            share = 100 * np.diag(res.confusion) / np.maximum(res.confusion.sum(axis=1), 1)
            x = np.arange(share.size)
            self._add(pg.BarGraphItem(x=x, height=share, width=0.55, brush=pg.mkBrush(readable("#38BDF8")), pen=pg.mkPen(None)))
            self.plot_ml.plot_curve(np.array([-0.6, share.size - 0.4]), np.full(2, 100 * res.chance), "guessing", color="#F59E0B", width=1.3, style=Qt.PenStyle.DashLine)
            self.plot_ml.getAxis("bottom").setTicks([list(zip(x.tolist(), res.classes))])
            self.plot_ml.setXRange(-0.6, share.size - 0.4, padding=0)
            self.plot_ml.setYRange(0, 105)

        self._show([
            ("Correct", f"{100 * res.balanced_accuracy:.0f}%", f"guessing gives {100 * res.chance:.0f}%"),
            ("95% range", f"{100 * res.interval[0]:.0f}–{100 * res.interval[1]:.0f}%", f"{res.n_groups} phantoms"),
            ("AUC", f"{res.auc:.2f}" if res.auc is not None else "—", "0.5 is guessing" if res.auc is not None else "two labels only"),
            ("Luck", f"p = {res.p_value:.2f}", "with shuffled labels"),
        ], findings, text, draw)
