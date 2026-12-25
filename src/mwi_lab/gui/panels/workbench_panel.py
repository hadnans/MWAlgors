"""Workbench: the whole way from scan to image on one screen.

Left ... the recipe: every step from the loaded scan to the image, in order; tick, move, add or remove steps
Centre . the image, or the signals before and after the selected step
Right .. the settings of the selected row

The recipe on screen is always the one the data was made with. The panel only asks for changes through its
callbacks; a change that cannot run is refused with a reason and nothing is changed.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Optional

import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.core.dataset import MWIDataset
from mwi_lab.gui.panels.algorithms_panel import MAIN_PARAMS, PLAIN_LABELS
from mwi_lab.gui.param_form import ParamForm
from mwi_lab.gui.plotting import ImageMarkerWidget, MarkerPlotWidget
from mwi_lab.gui.theme import icon as theme_icon, set_icon
from mwi_lab.gui.widgets import EmptyStateWidget, make_card, make_primary_button, make_secondary_button, safe_text
from mwi_lab.pipelines.recipe import (
    FIXED,
    OpSpec,
    Step,
    first_unlocked,
    insert_position,
    order_notes,
    step_summary,
    step_title,
)

SCAN, STEP, NEW, IMAGE = "scan", "step", "new", "image"
_GROUPS = ("Setup", "Setup", "Background", "Medium", "Frequency signals", "To time signals", "Time signals")
_ROLE = Qt.ItemDataRole.UserRole


class WorkbenchPanel(QWidget):
    def __init__(
        self,
        on_edit: Callable[[list[Step], str], None],
        on_run: Callable[[], None],
        on_cancel: Callable[[], None],
        on_algorithm: Callable[[str], None],
        on_params: Callable[[dict[str, Any]], None],
        on_preview: Callable[[int], None],
        on_load_empty: Callable[[], None],
        on_fix: Callable[[str], None],
        on_go_to_data: Callable[[], None],
        on_live: Callable[[], None],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._on_edit, self._on_algorithm, self._on_params = on_edit, on_algorithm, on_params
        self._on_preview, self._on_load_empty, self._on_fix = on_preview, on_load_empty, on_fix
        self._ops: Mapping[str, OpSpec] = {}
        self._steps: list[Step] = []
        self._ds: Optional[MWIDataset] = None
        self._raw: Optional[MWIDataset] = None
        self._pending: Optional[Step] = None  # a new step whose settings are being filled in
        self._algo: tuple[str, dict[str, Any], list[Any]] = ("", {}, [])
        self._algo_name = ""
        self._image_note = ""
        self._stale = False
        self._fix = ""
        self._busy = False
        self._filling = False
        self._before: Optional[MWIDataset] = None
        self._after: Optional[MWIDataset] = None

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        self.empty = EmptyStateWidget(
            title="Load a scan to start",
            subtitle="Every step from the scan to the image will be listed here, and each one can be changed later.",
            button_text="Go to Data",
            on_action=on_go_to_data,
        )
        root.addWidget(self.empty)
        self.split = QSplitter(Qt.Orientation.Horizontal)
        self.split.setChildrenCollapsible(False)
        root.addWidget(self.split, 1)
        self.split.addWidget(self._build_recipe())
        self.split.addWidget(self._build_centre(on_run, on_cancel))
        self.split.addWidget(self._build_settings())
        self.split.setStretchFactor(1, 1)
        self.split.setSizes([240, 780, 300])
        self.split.setVisible(False)

        self._live = QTimer(self)
        self._live.setSingleShot(True)
        self._live.timeout.connect(on_live)

    # ------------------------------------------------------------------ building
    def _build_recipe(self) -> QWidget:
        box, lay = make_card("Steps")
        box.setMinimumWidth(200)
        self.lst = QListWidget()
        self.lst.setObjectName("RecipeList")
        self.lst.setAccessibleName("Processing steps")
        self.lst.setIconSize(QSize(16, 16))
        self.lst.setWordWrap(True)
        self.lst.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.lst.currentRowChanged.connect(lambda _row: self._on_row_selected())
        self.lst.itemChanged.connect(self._on_item_ticked)
        lay.addWidget(self.lst, 1)
        row = QHBoxLayout()
        row.setSpacing(4)
        self.btn_add = QToolButton()
        self.btn_add.setText("Add step")
        set_icon(self.btn_add, "plus")
        self.btn_add.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.btn_add.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.btn_add.setMenu(QMenu(self.btn_add))
        self.btn_add.setToolTip("Add a processing step. It is put where it normally belongs; you can move it.")
        row.addWidget(self.btn_add)
        row.addStretch(1)
        self.btn_up = self._tool("↑", "Move the step up (it runs earlier).", lambda: self._move(-1))
        self.btn_down = self._tool("↓", "Move the step down (it runs later).", lambda: self._move(1))
        self.btn_remove = self._tool("", "Remove the step. Undo brings it back.", self._remove)
        set_icon(self.btn_remove, "trash-2")
        for b in (self.btn_up, self.btn_down, self.btn_remove):
            row.addWidget(b)
        lay.addLayout(row)
        return box

    def _tool(self, text: str, tip: str, slot: Callable[[], None]) -> QToolButton:
        b = QToolButton()
        b.setText(text)
        b.setToolTip(tip)
        b.setAccessibleName(tip)
        b.clicked.connect(lambda _checked=False: slot())
        return b

    def _build_centre(self, on_run: Callable[[], None], on_cancel: Callable[[], None]) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(4, 0, 4, 0)
        lay.setSpacing(6)
        top = QHBoxLayout()
        self.btn_run = make_primary_button("Make image", "Run all steps and the algorithm (F5).", on_run)
        self.btn_cancel = make_secondary_button("Cancel", "Stop the running calculation.", on_cancel)
        self.btn_cancel.setVisible(False)
        top.addWidget(self.btn_run)
        top.addWidget(self.btn_cancel)
        self.lbl_state = QLabel("")
        self.lbl_state.setMinimumWidth(1)
        self.lbl_state.setProperty("role", "muted")
        top.addWidget(self.lbl_state, 1)
        self.btn_fix = make_secondary_button("", "", lambda: self._on_fix(self._fix))
        self.btn_fix.setVisible(False)
        top.addWidget(self.btn_fix)
        self.chk_live = QCheckBox("Update by itself")
        self.chk_live.setChecked(True)
        self.chk_live.setToolTip(
            "Make the image again after every change. Algorithms that take longer than 10 seconds wait for the button."
        )
        top.addWidget(self.chk_live)
        lay.addLayout(top)

        self.lbl_stale = QLabel("Out of date: something changed after this image was made. Press Make image.")
        self.lbl_stale.setProperty("role", "status_pill")
        self.lbl_stale.setProperty("severity", "Warning")
        self.lbl_stale.setVisible(False)
        lay.addWidget(self.lbl_stale)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        page_img = QWidget()
        l_img = QVBoxLayout(page_img)
        l_img.setContentsMargins(0, 4, 0, 0)
        self.img_view = ImageMarkerWidget()
        self.img_view.show_profiles(False)
        l_img.addWidget(self.img_view, 1)
        low = QHBoxLayout()
        self.lbl_metrics = QLabel("")
        self.lbl_metrics.setMinimumWidth(1)
        low.addWidget(self.lbl_metrics, 1)
        self.sl_slice = QSlider(Qt.Orientation.Horizontal)
        self.sl_slice.setMaximumWidth(180)
        self.sl_slice.setToolTip("Slice of the 3D image.")
        self.lbl_slice = QLabel("")
        low.addWidget(self.lbl_slice)
        low.addWidget(self.sl_slice)
        low.addWidget(QLabel("Weakest shown:"))
        self.sp_floor = QDoubleSpinBox()
        self.sp_floor.setRange(-80.0, -5.0)
        self.sp_floor.setSingleStep(5.0)
        self.sp_floor.setDecimals(0)
        self.sp_floor.setSuffix(" dB")
        self.sp_floor.setValue(-35.0)
        self.sp_floor.setToolTip("Weaker signals than this are drawn as background.")
        low.addWidget(self.sp_floor)
        l_img.addLayout(low)
        self.tabs.addTab(page_img, "Image")

        page_sig = QWidget()
        l_sig = QVBoxLayout(page_sig)
        l_sig.setContentsMargins(0, 4, 0, 0)
        row = QHBoxLayout()
        self.lbl_signal = QLabel("")
        self.lbl_signal.setMinimumWidth(1)
        self.lbl_signal.setProperty("role", "muted")
        row.addWidget(self.lbl_signal, 1)
        row.addWidget(QLabel("Channel:"))
        self.sp_channel = QSpinBox()
        self.sp_channel.setMinimum(1)
        self.sp_channel.valueChanged.connect(lambda _v: self._draw_signal())
        row.addWidget(self.sp_channel)
        l_sig.addLayout(row)
        self.plot = MarkerPlotWidget(title="Signal")
        l_sig.addWidget(self.plot, 1)
        self.tabs.addTab(page_sig, "Signals")
        self.tabs.currentChanged.connect(lambda _i: self.request_preview())
        lay.addWidget(self.tabs, 1)
        return w

    def _build_settings(self) -> QWidget:
        box, lay = make_card("Settings")
        box.setMinimumWidth(280)
        self.lbl_title = QLabel("")
        self.lbl_title.setProperty("role", "section_header")
        self.lbl_title.setWordWrap(True)
        lay.addWidget(self.lbl_title)
        self.lbl_help = QLabel("")
        self.lbl_help.setProperty("role", "muted")
        self.lbl_help.setWordWrap(True)
        lay.addWidget(self.lbl_help)
        self.cb_algo = QComboBox()
        self.cb_algo.setAccessibleName("Imaging algorithm")
        self.cb_algo.setMinimumWidth(1)
        self.cb_algo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cb_algo.currentIndexChanged.connect(self._on_algo_picked)
        lay.addWidget(self.cb_algo)
        self.form = ParamForm()
        self.form.edited.connect(self._on_form_edited)
        lay.addWidget(self.form)
        self.chk_all = QCheckBox("All settings")
        self.chk_all.setToolTip("Also show the settings that rarely need a change.")
        self.chk_all.toggled.connect(lambda _on: self._show_settings())
        lay.addWidget(self.chk_all)
        self.lbl_error = QLabel("")
        self.lbl_error.setProperty("role", "status_pill")
        self.lbl_error.setProperty("severity", "Critical")
        self.lbl_error.setWordWrap(True)
        lay.addWidget(self.lbl_error)
        row = QHBoxLayout()
        row.addStretch(1)
        self.btn_discard = make_secondary_button("Discard", "Forget these edits.", self._discard)
        self.btn_apply = make_primary_button("Apply", "Use these settings and run the later steps again.", self._apply)
        row.addWidget(self.btn_discard)
        row.addWidget(self.btn_apply)
        lay.addLayout(row)
        lay.addStretch(1)
        return box

    # ------------------------------------------------------------------ what the window tells the panel
    def set_ops(self, ops: Mapping[str, OpSpec]) -> None:
        self._ops = ops
        menu = self.btn_add.menu()
        menu.clear()
        groups: dict[str, QMenu] = {}
        addable = [o for o in ops.values() if o.addable]
        for spec in sorted(addable, key=lambda o: o.rank):
            group = _GROUPS[spec.rank]
            if group not in groups:
                groups[group] = menu.addMenu(group)
                if group == "Background":
                    act = groups[group].addAction("Attach empty scan…")
                    act.setToolTip("Load the scan without the object.")
                    act.triggered.connect(lambda _checked=False: self._on_load_empty())
            act = groups[group].addAction(safe_text(spec.title))
            act.triggered.connect(lambda _checked=False, op=spec.id: self.start_new_step(op))

    def set_algorithms(self, entries: Sequence[tuple[str, str]]) -> None:
        """(id, name) of every imaging algorithm."""
        self.cb_algo.blockSignals(True)
        self.cb_algo.clear()
        for aid, name in entries:
            self.cb_algo.addItem(name, userData=aid)
            self.cb_algo.setItemData(self.cb_algo.count() - 1, name, Qt.ItemDataRole.ToolTipRole)
        self.cb_algo.blockSignals(False)

    def refresh(self, ds: Optional[MWIDataset], raw: Optional[MWIDataset], steps: Sequence[Step]) -> None:
        """Show the active data and the recipe it was made with."""
        same_scan = raw is self._raw
        keep = self._selected_key() if same_scan else (IMAGE, "")
        self._ds, self._raw, self._steps, self._pending = ds, raw, list(steps), None
        self.empty.setVisible(ds is None)
        self.split.setVisible(ds is not None)
        if ds is not None:
            self.sp_channel.blockSignals(True)
            self.sp_channel.setMaximum(max(1, ds.n_channels))
            self.sp_channel.blockSignals(False)
        self._fill_list(keep)
        self.set_error("")

    def select_step(self, uid: str) -> None:
        self._fill_list((STEP, uid))

    def set_algorithm(self, aid: str, name: str, params: Mapping[str, Any], specs: Sequence[Any]) -> None:
        """The algorithm and settings of the last row (shared with the Algorithms page)."""
        if (aid, dict(params)) == self._algo[:2]:
            return
        other = aid != self._algo[0]
        self._algo, self._algo_name = (aid, dict(params), list(specs)), name
        self.cb_algo.blockSignals(True)
        self.cb_algo.setCurrentIndex(self.cb_algo.findData(aid))
        self.cb_algo.blockSignals(False)
        self._relabel_image()
        if self._selected_key()[0] == IMAGE and (other or not self.form.is_changed()):  # not while someone types
            self._show_settings()

    def set_run_state(self, text: str, can_run: bool, running: bool, fix: str, fix_text: str) -> None:
        self.lbl_state.setText(text)
        self.lbl_state.setToolTip(text)
        self.btn_run.setEnabled(can_run)
        self.btn_run.setVisible(not running)
        self.btn_cancel.setVisible(running)
        self._fix = fix
        self.btn_fix.setText(safe_text(fix_text))
        self.btn_fix.setVisible(bool(fix))

    def set_busy(self, busy: bool) -> None:
        """No second edit while one is being applied."""
        self._busy = busy
        self.lst.setEnabled(not busy)
        self.btn_add.setEnabled(not busy)
        self._sync_buttons()

    def set_stale(self, stale: bool) -> None:
        self._stale = stale
        self.lbl_stale.setVisible(stale)
        self._relabel_image()

    def set_error(self, text: str) -> None:
        self.lbl_error.setText(text)
        self.lbl_error.setVisible(bool(text))

    def set_note(self, text: str) -> None:
        """Settings from another page that also shape the image."""
        self._image_note = text
        if self._selected_key()[0] == IMAGE:
            self.lbl_help.setText(text)
            self.lbl_help.setVisible(bool(text))

    def show_image(self, args: Optional[tuple[Any, ...]], kwargs: Optional[dict[str, Any]], metrics: str) -> None:
        if args is None:
            self.img_view.clear_image()
        else:
            self.img_view.set_image(*args, **(kwargs or {}))
        self.lbl_metrics.setText(metrics)
        self.lbl_metrics.setToolTip(metrics)

    def set_slices(self, visible: bool, value: int, maximum: int, text: str) -> None:
        self.sl_slice.blockSignals(True)
        self.sl_slice.setMaximum(maximum)
        self.sl_slice.setValue(value)
        self.sl_slice.blockSignals(False)
        self.sl_slice.setVisible(visible)
        self.lbl_slice.setVisible(visible)
        self.lbl_slice.setText(text)

    def show_signals(self, before: Optional[MWIDataset], after: Optional[MWIDataset], text: str) -> None:
        self._before, self._after = before, after
        self.lbl_signal.setText(text)
        self._draw_signal()

    def schedule_run(self, typing: bool) -> None:
        self._live.start(600 if typing else 50)  # wait until the user stops typing

    def stop_scheduled_run(self) -> None:
        self._live.stop()

    # ------------------------------------------------------------------ the list
    def _fill_list(self, keep: tuple[str, str]) -> None:
        self._filling = True
        self.lst.clear()
        if self._raw is not None:
            self._row(SCAN, "", "Scan", self._raw.name, "database")
        notes = order_notes(self._steps, self._ops)
        lock = first_unlocked(self._steps)
        for i, step in enumerate(self._steps):
            title, summary = step_title(step, self._ops), step_summary(step, self._ops)
            if step.op == FIXED:
                summary = "Kept as it is"
            if not step.enabled:
                summary = "Off"
            note = notes.get(i, "")
            it = self._row(STEP, step.uid, title, summary, "alert-triangle" if note else "")
            it.setToolTip(note or ("Locked by a later step that is kept as it is." if i < lock else self._help_of(step)))
            it.setCheckState(Qt.CheckState.Checked if step.enabled else Qt.CheckState.Unchecked)
            if i >= lock:
                it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            else:
                it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
            if self._pending is not None and i + 1 == self._pending_at():
                self._row(NEW, "", f"New: {step_title(self._pending, self._ops)}", "Not added yet", "plus")
        if self._pending is not None and self._pending_at() == 0:
            self.lst.insertItem(1, self._item(NEW, "", f"New: {step_title(self._pending, self._ops)}", "Not added yet", "plus"))
        self._row(IMAGE, "", "Image", self._algo_name, "scan")
        self._filling = False
        self._relabel_image()
        rows = [tuple(self.lst.item(i).data(_ROLE)) for i in range(self.lst.count())]
        self._filling = True
        self.lst.setCurrentRow(rows.index(keep) if keep in rows else self.lst.count() - 1)
        self._filling = False
        self._on_row_selected()

    def _item(self, kind: str, uid: str, title: str, summary: str, icon: str) -> QListWidgetItem:
        it = QListWidgetItem(title + (f"\n{summary}" if summary else ""))
        it.setData(_ROLE, (kind, uid))
        if icon:
            it.setIcon(theme_icon(icon))
        return it

    def _row(self, *args: str) -> QListWidgetItem:
        it = self._item(*args)
        self.lst.addItem(it)
        return it

    def _relabel_image(self) -> None:
        it = self.lst.item(self.lst.count() - 1)
        if it is not None and it.data(_ROLE)[0] == IMAGE:
            self._filling = True
            it.setText(f"Image\n{self._algo_name}" + (" (out of date)" if self._stale else ""))
            self._filling = False

    def _help_of(self, step: Step) -> str:
        spec = self._ops.get(step.op)
        return spec.help if spec is not None else ""

    def _selected_key(self) -> tuple[str, str]:
        it = self.lst.currentItem()
        return tuple(it.data(_ROLE)) if it is not None else (IMAGE, "")  # type: ignore[return-value]

    def _selected_index(self) -> int:
        """Position in the recipe of the selected step, else -1."""
        kind, uid = self._selected_key()
        return next((i for i, s in enumerate(self._steps) if kind == STEP and s.uid == uid), -1)

    def _on_row_selected(self) -> None:
        if self._filling:
            return
        if self._pending is not None and self._selected_key()[0] != NEW:
            self._pending = None
            QTimer.singleShot(0, lambda key=self._selected_key(): self._fill_list(key))  # not inside the list's own signal
            return
        self.set_error("")
        self._show_settings()
        self.request_preview()

    def _on_item_ticked(self, item: QListWidgetItem) -> None:
        kind, uid = item.data(_ROLE)
        if self._filling or kind != STEP:
            return
        on = item.checkState() == Qt.CheckState.Checked
        if any(s.uid == uid and s.enabled != on for s in self._steps):
            self._ask([Step(s.op, s.params, on, s.uid, s.title) if s.uid == uid else s for s in self._steps], uid)

    def _ask(self, steps: list[Step], uid: str) -> None:
        self.set_error("")
        self._on_edit(steps, uid)

    def _can_move(self, i: int, by: int) -> bool:
        j = i + by
        if i < 0 or not 0 <= j < len(self._steps):
            return False
        lock = first_unlocked(self._steps)
        return min(i, j) >= lock and FIXED not in (self._steps[i].op, self._steps[j].op)

    def _move(self, by: int) -> None:
        i = self._selected_index()
        if self._can_move(i, by):
            steps = list(self._steps)
            steps[i], steps[i + by] = steps[i + by], steps[i]
            self._ask(steps, steps[i + by].uid)

    def _remove(self) -> None:
        i = self._selected_index()
        if i >= first_unlocked(self._steps):
            near = self._steps[i + 1].uid if i + 1 < len(self._steps) else ""
            self._ask(self._steps[:i] + self._steps[i + 1:], near)

    def _sync_buttons(self) -> None:
        i = self._selected_index()
        idle = not self._busy
        self.btn_up.setEnabled(idle and self._can_move(i, -1))
        self.btn_down.setEnabled(idle and self._can_move(i, 1))
        self.btn_remove.setEnabled(idle and i >= 0 and i >= first_unlocked(self._steps))
        kind = self._selected_key()[0]
        changed = kind == NEW or (kind == STEP and self.form.is_changed())
        self.btn_apply.setEnabled(idle and changed)
        self.btn_discard.setEnabled(idle and changed)

    # ------------------------------------------------------------------ adding and editing
    def _pending_at(self) -> int:
        assert self._pending is not None
        return insert_position(self._steps, self._pending.op, self._ops)

    def start_new_step(self, op: str) -> None:
        """Show the settings of a new step. It joins the recipe when Add is pressed."""
        self._pending = Step(op, self._ops[op].defaults())
        self._fill_list((NEW, ""))

    def _show_settings(self) -> None:
        kind, _uid = self._selected_key()
        i = self._selected_index()
        step = self._pending if kind == NEW else self._steps[i] if i >= 0 else None
        self.cb_algo.setVisible(kind == IMAGE)
        names: Optional[list[str]] = None
        if kind == IMAGE:
            _aid, params, specs = self._algo
            main = [k for k in params if k in MAIN_PARAMS] or list(params)[:2]
            names = list(params) if self.chk_all.isChecked() else main
            self.lbl_title.setText("Image")
            help_text = self._image_note
            self.form.set_params(params, specs, names, PLAIN_LABELS)
            self.chk_all.setVisible(len(main) < len(params))
        elif step is not None:
            spec = self._ops.get(step.op)
            self.lbl_title.setText(step_title(step, self._ops))
            locked = kind == STEP and i < first_unlocked(self._steps)
            note = "" if kind == NEW else order_notes(self._steps, self._ops).get(i, "")
            help_text = note or (spec.help if spec is not None else "This version does not know this step.")
            if locked:
                help_text = "Locked: a later step is kept as it is. Remove or switch off that step to edit this one."
            values = {**(spec.defaults() if spec is not None else {}), **step.params}
            specs = list(spec.params) if spec is not None else []
            names = [p.name for p in specs]
            self.form.set_params(values, specs, names)
            self.form.setEnabled(not locked)
            if not names and not help_text:
                help_text = "Nothing to set."
            self.chk_all.setVisible(False)
        else:
            self.lbl_title.setText("Scan")
            help_text = self._scan_text()
            self.form.set_params({}, [])
            self.chk_all.setVisible(False)
        if kind == IMAGE:
            self.form.setEnabled(True)
        self.lbl_help.setText(help_text)
        self.lbl_help.setVisible(bool(help_text))
        has_form = kind == NEW or (kind == STEP and bool(names))
        self.btn_apply.setText("Add" if kind == NEW else "Apply")
        self.btn_apply.setVisible(has_form)
        self.btn_discard.setVisible(has_form)
        self._sync_buttons()

    def _scan_text(self) -> str:
        ds = self._raw
        if ds is None:
            return ""
        parts = [f"{ds.n_channels} channels"]
        if ds.frequencies is not None and ds.frequencies.size:
            f = ds.frequencies
            parts.append(f"{f.size} frequencies from {f[0] / 1e9:g} to {f[-1] / 1e9:g} GHz")
        parts.append("antenna positions set" if ds.antenna_positions is not None else "no antenna positions yet (Geometry page)")
        return "The data as it was loaded: " + ", ".join(parts) + ". It is never changed."

    def _on_form_edited(self) -> None:
        if self._selected_key()[0] == IMAGE:
            self._algo = (self._algo[0], self.form.values(), self._algo[2])
            self._on_params(self._algo[1])
        else:
            self._sync_buttons()

    def _on_algo_picked(self) -> None:
        aid = self.cb_algo.currentData()
        if aid:
            self._on_algorithm(str(aid))

    def _apply(self) -> None:
        kind, uid = self._selected_key()
        if kind == NEW and self._pending is not None:
            new = Step(self._pending.op, self.form.values(), uid=self._pending.uid)
            at = self._pending_at()
            self._ask([*self._steps[:at], new, *self._steps[at:]], new.uid)
        elif kind == STEP:
            values = self.form.values()
            self._ask([Step(s.op, values, s.enabled, s.uid, s.title) if s.uid == uid else s for s in self._steps], uid)

    def _discard(self) -> None:
        self.set_error("")
        if self._selected_key()[0] == NEW:
            self._pending = None
            self._fill_list((IMAGE, ""))
        else:
            self._show_settings()

    def revert_ticks(self) -> None:
        """After a refused change: show the recipe as it still is, and keep what was typed."""
        self._filling = True
        for r in range(self.lst.count()):
            kind, uid = self.lst.item(r).data(_ROLE)
            step = next((s for s in self._steps if kind == STEP and s.uid == uid), None)
            if step is not None:
                self.lst.item(r).setCheckState(Qt.CheckState.Checked if step.enabled else Qt.CheckState.Unchecked)
        self._filling = False

    # ------------------------------------------------------------------ signals
    def request_preview(self) -> None:
        """Ask for the data before and after the selected step, only while the Signals tab is open."""
        if self._ds is None or self.tabs.currentIndex() != 1:
            return
        kind = self._selected_key()[0]
        self._on_preview(-1 if kind == SCAN else self._selected_index() if kind == STEP else len(self._steps))

    def _draw_signal(self) -> None:
        self.plot.clear_curves()
        after = self._after
        if after is None:
            return
        ch = self.sp_channel.value() - 1
        in_time = after.time_signals is not None and after.time is not None
        self.plot.x_unit, self.plot.y_unit = ("ns", "") if in_time else ("GHz", "dB")
        self.plot.set_velocity(after.propagation_velocity)
        self.plot.setLabel("bottom", "Time" if in_time else "Frequency", units="ns" if in_time else "GHz")
        self.plot.setLabel("left", "Magnitude" if in_time else "|S| (dB)")
        self.plot.setTitle(f"Channel {ch + 1}")
        for ds, name, color in ((self._before, "Before", "#64748B"), (after, "After" if self._before is not None else "Signal", "#38BDF8")):
            curve = _curve(ds, ch, in_time)
            if curve is not None:
                self.plot.plot_curve(*curve, name, color=color, width=1.5 if name == "Before" else 2.0,
                                     style=Qt.PenStyle.DashLine if name == "Before" else None)
        self.plot.autoRange()


def _curve(ds: Optional[MWIDataset], ch: int, in_time: bool) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """x and y of one channel, or None when `ds` has no signal of that kind."""
    if ds is None:
        return None
    if in_time:
        if ds.time_signals is None or ds.time is None or ch >= ds.time_signals.shape[0]:
            return None
        return ds.time * 1e9, np.abs(ds.time_signals[ch])
    s = ds.get_channel_S()
    if s is None or ds.frequencies is None or ch >= s.shape[0] or ds.time_signals is not None:
        return None
    return ds.frequencies / 1e9, 20.0 * np.log10(np.maximum(np.abs(s[ch]), 1e-12))
