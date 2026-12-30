"""'Clean and calibrate' tab: what S(f) needs before it is turned into time signals, with a before/after view."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QLabel, QSplitter, QVBoxLayout, QWidget

from mwi_lab.core.dataset import MWIDataset
from mwi_lab.gui.plotting import MarkerPlotWidget
from mwi_lab.gui.theme.active import color as role
from mwi_lab.gui.widgets import FindingsList, TileRow, make_card, make_primary_button, make_scroll_column, make_secondary_button
from mwi_lab.physics.sparam_analysis import to_db
from mwi_lab.preprocessing.conditioning import Suggestion, TimeQuality, time_quality, time_traces
from mwi_lab.preprocessing.reference import has_subtraction, measured_pairs


@dataclass
class ConditioningResult:
    """What the background job hands to the page."""

    steps: list[Suggestion]
    before: MWIDataset
    after: MWIDataset
    errors: list[str]


def _echo_view(ds: MWIDataset, object_only: bool) -> MWIDataset:
    if not object_only or ds.reference_S is None:
        return ds
    out = ds.copy()
    out.S = ds.S - ds.reference_S  # type: ignore[operator]
    return out


class ConditioningView(QWidget):
    """Suggested steps with their reasons, and their effect in frequency and in time."""

    def __init__(
        self,
        on_update: Callable[[MWIDataset, list[Suggestion] | None], None] | None = None,
        on_apply: Callable[[list[Suggestion]], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._on_update, self._on_apply = on_update, on_apply
        self.dataset: MWIDataset | None = None
        self.result: ConditioningResult | None = None
        self._stale = True
        self.checks: list[tuple[QCheckBox, Suggestion]] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 4, 0, 0)
        root.setSpacing(8)
        self.tiles = TileRow(["First echo", "Echo length", "Range resolution", "Late noise"])
        root.addWidget(self.tiles)

        split = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        c_steps, l_steps = make_card("Suggested for this scan")
        self._box = QWidget()
        self._steps = QVBoxLayout(self._box)
        self._steps.setContentsMargins(0, 0, 6, 0)
        self._steps.setSpacing(4)
        l_steps.addWidget(make_scroll_column(self._box, 220, fit=False), 1)
        self.btn_apply = make_primary_button("Apply", "Add the ticked steps to the processing. The loaded scan is kept; Undo takes them back.", self._apply)
        self.btn_check = make_secondary_button("Check again", "Look at the scan again and forget your ticks.", self.recheck)
        row = QHBoxLayout()
        row.addWidget(self.btn_check)
        row.addStretch(1)
        row.addWidget(self.btn_apply)
        l_steps.addLayout(row)
        ll.addWidget(c_steps, 3)
        c_find, l_find = make_card("What changes")
        self.findings = FindingsList()
        self.findings.setMinimumHeight(70)
        l_find.addWidget(self.findings, 1)
        ll.addWidget(c_find, 2)
        split.addWidget(left)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        self.cb_channel = QComboBox()
        self.cb_channel.setToolTip("Channel shown in the plots. The figures above are medians over all channels.")
        self.cb_channel.currentIndexChanged.connect(self._draw)
        self.chk_object = QCheckBox("Object only (scan − empty)")
        self.chk_object.setToolTip("Show the echo of the object instead of the whole signal. This only changes the view.")
        self.chk_object.toggled.connect(self._show)
        bar.addWidget(QLabel("Channel"))
        bar.addWidget(self.cb_channel)
        bar.addStretch(1)
        bar.addWidget(self.chk_object)
        rl.addLayout(bar)
        self.plot_f = MarkerPlotWidget(x_label="Frequency", x_unit="GHz", y_label="Level", y_unit="dB")
        self.plot_t = MarkerPlotWidget(x_label="Time", x_unit="ns", y_label="Echo level", y_unit="dB")
        for p in (self.plot_f, self.plot_t):
            p.setMinimumSize(220, 150)
            rl.addWidget(p, 1)
        split.addWidget(right)
        split.setSizes([400, 640])
        split.setStretchFactor(1, 1)
        root.addWidget(split, 1)
        self._message("Load a scan with S-parameters.")

    # ---------------------------------------------------------------- data
    def set_dataset(self, ds: MWIDataset | None) -> None:
        if ds is self.dataset and self.result is not None:
            self._draw()  # same data: only the theme changed
            return
        new_reference = ds is not None and ds.reference_S is not None and not has_subtraction(ds)
        self.dataset, self.result, self._stale = ds, None, True
        self.chk_object.blockSignals(True)
        self.chk_object.setEnabled(new_reference)
        self.chk_object.setChecked(new_reference)
        self.chk_object.blockSignals(False)
        self.refresh_if_shown()

    def showEvent(self, ev: Any) -> None:  # noqa: N802 - Qt API
        super().showEvent(ev)
        self.refresh_if_shown()

    def refresh_if_shown(self) -> None:
        """The check takes a moment, so it runs only while the tab is open."""
        if self.isVisible() and self._stale:
            self.recheck()

    def recheck(self) -> None:
        self._stale = False
        ds = self.dataset
        if ds is None or ds.S is None or ds.frequencies is None:
            self._message("Load a scan with S-parameters.")
            return
        self._message("Checking the scan...")
        if self._on_update is not None:
            self._on_update(ds, None)

    def chosen(self) -> list[Suggestion]:
        return [s for box, s in self.checks if box.isChecked()]

    def _ticked(self, *_args: Any) -> None:
        for box, s in self.checks:
            s.on = box.isChecked()
        self.btn_apply.setEnabled(False)  # until the preview shows what would be applied
        if self.dataset is not None and self._on_update is not None:
            self._on_update(self.dataset, [s for _box, s in self.checks])

    def _apply(self) -> None:
        if self._on_apply is not None and self.chosen():
            self._on_apply(self.chosen())

    # ---------------------------------------------------------------- show
    def _message(self, text: str) -> None:
        self._set_steps([])
        self.findings.set_items([("note", text)])
        self.tiles.clear()
        self.plot_f.clear_curves()
        self.plot_t.clear_curves()
        self.btn_apply.setEnabled(False)

    def show_error(self, text: str) -> None:
        self._message(text)

    def _set_steps(self, steps: list[Suggestion]) -> None:
        while self._steps.count():
            item = self._steps.takeAt(0)
            if item.widget() is not None:
                item.widget().hide()
                item.widget().deleteLater()
        self.checks = []
        for s in steps:
            box = QCheckBox(s.title)
            box.setChecked(s.on and s.possible)
            box.setEnabled(s.possible)
            box.toggled.connect(self._ticked)
            why = QLabel(s.reason)
            why.setProperty("role", "muted")
            why.setWordWrap(True)
            why.setIndent(26)
            self._steps.addWidget(box)
            self._steps.addWidget(why)
            self.checks.append((box, s))
        self._steps.addStretch(1)

    def show_result(self, res: ConditioningResult) -> None:
        if self.result is None or [s.op for s in self.result.steps] != [s.op for s in res.steps] or not self.checks:
            self._set_steps(res.steps)
        self.result = res
        pairs = measured_pairs(res.before)
        labels = [f"T{t + 1}→R{r + 1}" for t, r in pairs]
        if labels != [self.cb_channel.itemText(i) for i in range(self.cb_channel.count())]:
            self.cb_channel.blockSignals(True)
            self.cb_channel.clear()
            self.cb_channel.addItems(labels)
            self.cb_channel.blockSignals(False)
        self._show()

    def _show(self, *_args: Any) -> None:
        res = self.result
        if res is None:
            return
        only = self.chk_object.isChecked()
        views = [_echo_view(d, only) for d in (res.before, res.after)]
        try:
            q0, q1 = (time_quality(v) for v in views)
        except ValueError as exc:
            self.findings.set_items([("warn", str(exc))])
            return
        v = res.before.propagation_velocity
        self.tiles.set_values([
            (f"{q1.arrival_s * 1e9:.2f} ns", f"was {q0.arrival_s * 1e9:.2f} ns"),
            (f"{q1.ringing_s * 1e9:.2f} ns", f"was {q0.ringing_s * 1e9:.2f} ns, until −20 dB"),
            (f"{q1.resolution_m(v) * 1e3:.0f} mm", f"was {q0.resolution_m(v) * 1e3:.0f} mm"),
            (self._floor(q1), f"was {self._floor(q0)}, outside the echoes"),
        ])
        self.findings.set_items(self._explain(q0, q1, res))
        self.btn_apply.setEnabled(bool(self.chosen()) and not res.errors)
        self._draw()

    @staticmethod
    def _floor(q: TimeQuality) -> str:
        return "below −100 dB" if q.floor_db < -100 else f"{q.floor_db:.0f} dB"

    def _explain(self, a: TimeQuality, b: TimeQuality, res: ConditioningResult) -> list[tuple[str, str]]:
        out = [("warn", e) for e in res.errors]
        if not self.chosen():
            return out + [("note", "Tick a step to see what it does. Nothing is changed until you press Apply.")]
        moved = (a.arrival_s - b.arrival_s) * 1e12
        if abs(moved) > 20:
            out.append(("good", f"Echoes move by {moved:.0f} ps to their true time. Uncorrected, that is an error of about "
                                f"{0.5 * abs(moved) * 1e-12 * res.before.propagation_velocity * 1e3:.0f} mm in depth."))
        if b.ringing_s < 0.85 * a.ringing_s:
            out.append(("good", f"Each echo ends sooner ({a.ringing_s * 1e9:.2f} to {b.ringing_s * 1e9:.2f} ns), so a weak echo behind a strong one is easier to see."))
        elif b.ringing_s > 1.15 * a.ringing_s:
            out.append(("warn", "Echoes get longer. Try without the band limit, or shorten the antenna ringing in the Workbench."))
        if b.pulse_s > 1.1 * a.pulse_s:
            out.append(("note", f"The main peak gets {100 * (b.pulse_s / a.pulse_s - 1):.0f}% wider."))
        if b.floor_db < a.floor_db - 3:
            out.append(("good", "Noise and late cable echoes outside the useful time are gone. Noise between the echoes stays."))
        report = (res.after.metadata or {}).get("system_calibration") or {}
        out += [("warn", w) for w in report.get("warnings", [])]
        if not out:
            out.append(("note", "These steps change little in the time domain for this scan."))
        return out

    def _draw(self, *_args: Any) -> None:
        self.plot_f.clear_curves()
        self.plot_t.clear_curves()
        res = self.result
        i = self.cb_channel.currentIndex()
        if res is None or i < 0:
            return
        only = self.chk_object.isChecked()
        tops, late = [], 1.0
        for ds, name, ink, width in ((res.before, "before", role("text_muted"), 1.3), (res.after, "after", "#38BDF8", 2.0)):
            view = _echo_view(ds, only)
            f = view.frequencies
            t, r = measured_pairs(res.before)[i]
            s = view.S[t, r]  # type: ignore[index]
            if f is None or not np.any(s):
                continue
            level = to_db(s)
            level = level - np.max(level)
            self.plot_f.plot_curve(f / 1e9, np.maximum(level, -80.0), name, color=ink, width=width)
            time, env = time_traces(f, s) if f[-1] > f[0] else time_traces(f[::-1], s[::-1])
            db = to_db(env[0])
            db = db - np.max(db)
            keep = time < 0.9 * time[-1]
            self.plot_t.plot_curve(time[keep] * 1e9, np.maximum(db[keep], -80.0), name, color=ink, width=width)
            tops.append(float(np.min(level)))
            loud = time[keep][db[keep] > -35]
            late = max(late, float(loud[-1]) * 1e9 if loud.size else 1.0)
        if tops:
            self.plot_f.setYRange(min(max(min(tops), -60.0), -10.0) - 3, 3)
            self.plot_f.setXRange(float(res.before.frequencies[0]) / 1e9, float(res.before.frequencies[-1]) / 1e9)  # type: ignore[index]
            self.plot_t.setYRange(-70, 3)
            self.plot_t.setXRange(0, 1.4 * late, padding=0)
