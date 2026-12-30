"""Preprocessing Panel with grouped cards, Calibration hooks, pipeline history Undo/Redo/Reset, and MarkerPlotWidget preview."""

from __future__ import annotations

from typing import Callable, Optional
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QSpinBox,
    QSplitter,
    QToolButton,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.preprocessing.reference import has_subtraction
from mwi_lab.gui.key_combo import KeyCombo
from mwi_lab.pipelines.history_names import friendly_step
from mwi_lab.gui.paths import remember_dir, start_dir
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.gui.panels.conditioning_view import ConditioningView
from mwi_lab.gui.plotting import MarkerPlotWidget
from mwi_lab.gui.theme import set_icon
from mwi_lab.gui.widgets import (
    add_form_row,
    EmptyStateWidget,
    constrain_input,
    make_card,
    make_page_header,
    make_primary_button,
    make_scroll_column,
    make_secondary_button,
    right_aligned_row,
    safe_text,
)


BG_MODES = (
    ("spatial_average", "Average of all channels"),
    ("empty_reference", "Empty scan (target − empty)"),
    ("rotational_differential", "Rotation: one step"),
    ("mean_rotation", "Rotation: mean"),
)


class PreprocessingPanel(QWidget):
    """Modular Preprocessing Lab with 5 core cards, signal conditioning/calibration extras, and Undo/Redo/Reset."""

    properties_changed = Signal()  # ProvidesProperties (the form is static)

    def __init__(
        self,
        on_set_medium: Callable[[], None],
        on_apply_window: Callable[[], None],
        on_bg_sub: Callable[[], None],
        on_freq_to_time: Callable[[], None],
        on_time_gate: Callable[[], None],
        on_undo: Callable[[], None],
        on_reset: Callable[[], None],
        on_redo: Optional[Callable[[], None]] = None,
        on_extra_op: Optional[Callable[[str], None]] = None,
        on_open_calibration: Optional[Callable[[], None]] = None,
        on_load_empty_ref: Optional[Callable[[], None]] = None,
        on_go_to_data: Optional[Callable[[], None]] = None,
        on_conditioning_update: Optional[Callable[..., None]] = None,
        on_conditioning_apply: Optional[Callable[..., None]] = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.dataset_buttons: list[QPushButton] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(8)
        root.addWidget(
            make_page_header(
                "Preprocessing Laboratory",
                "Clean the signals before you make an image.",
            )
        )

        self._body_stack = QStackedWidget()
        self._body_stack.addWidget(
            EmptyStateWidget(
                "Load a dataset to preprocess",
                "All preprocessing steps append to an undoable Pipeline History stack.",
                "Go to Data & Import",
                on_go_to_data,
            )
        )

        main_page = QWidget()
        main_lay = QVBoxLayout(main_page)
        main_lay.setContentsMargins(0, 0, 0, 0)

        # Parameter cards: 5 core cards + Conditioning/Calibration card inside scroll area
        left_inner = QWidget()
        left_lay = QVBoxLayout(left_inner)
        left_lay.setContentsMargins(0, 0, 8, 0)
        left_lay.setSpacing(8)

        # 1. Background card
        c_bg, l_bg = make_card("Background Medium")
        f_bg = QFormLayout()
        f_bg.setSpacing(8)
        f_bg.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.sp_er_bg = QDoubleSpinBox()
        self.sp_er_bg.setRange(1.00, 100.00)
        self.sp_er_bg.setDecimals(2)
        self.sp_er_bg.setSingleStep(0.50)
        self.sp_er_bg.setValue(1.00)
        self.sp_er_bg.setToolTip("Relative permittivity eps_r of the background/coupling medium (sets v = c / sqrt(eps_r)).")
        constrain_input(self.sp_er_bg)
        add_form_row(f_bg, "Background εr", self.sp_er_bg)
        l_bg.addLayout(f_bg)
        self.btn_set_med = make_secondary_button(
            "Apply", "Update dataset background permittivity and phase velocity.", on_set_medium
        )
        l_bg.addLayout(right_aligned_row(self.btn_set_med))

        # 2. Windowing card
        c_win, l_win = make_card("Spectral Windowing")
        f_win = QFormLayout()
        f_win.setSpacing(8)
        f_win.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.cb_win = QComboBox()
        self.cb_win.addItems(["kaiser", "hann", "hamming", "tukey", "blackman", "none"])
        self.cb_win.setToolTip("Spectral taper applied to S(f) before IFFT to suppress range sidelobes.")
        constrain_input(self.cb_win)
        add_form_row(f_win, "Spectral Window", self.cb_win)
        l_win.addLayout(f_win)
        self.btn_win = make_secondary_button(
            "Apply", "Apply the chosen spectral window (guarded against double windowing).", on_apply_window
        )
        l_win.addLayout(right_aligned_row(self.btn_win))

        # 3. Reference Subtraction card
        c_ref, l_ref = make_card("Empty scan")
        f_ref = QFormLayout()
        f_ref.setSpacing(8)
        f_ref.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.cb_bg_mode = QComboBox()
        for name, text in BG_MODES:
            self.cb_bg_mode.addItem(text, name)
        self.cb_bg_mode.setToolTip(
            "Remove static antenna/skin clutter via spatial mean, empty-chamber reference, or rotational difference."
        )
        constrain_input(self.cb_bg_mode)
        self.sp_rot_shift = QSpinBox()
        self.sp_rot_shift.setRange(-64, 64)
        self.sp_rot_shift.setValue(1)
        self.sp_rot_shift.setSuffix(" ant")
        self.sp_rot_shift.setToolTip("Antenna index shift Δ for rotational_differential subtraction (S_k - S_{k+Δ}).")
        constrain_input(self.sp_rot_shift, 80, 120)
        add_form_row(f_ref, "Other method", self.cb_bg_mode)
        add_form_row(f_ref, "Rotation Shift", self.sp_rot_shift)
        self.sp_rot_shift.setEnabled(False)
        self.cb_bg_mode.currentIndexChanged.connect(
            lambda *_: self.sp_rot_shift.setEnabled(self.bg_mode() == "rotational_differential")
        )
        self.lbl_reference = QLabel("Empty scan: none attached")
        self.lbl_reference.setProperty("role", "muted")
        self.lbl_reference.setWordWrap(True)
        l_ref.addWidget(self.lbl_reference)
        self.btn_load_empty = make_secondary_button(
            "Load Empty Scan (.s2p)...",
            "Load an empty-phantom / background .s2p scan as reference_S for Target − Empty subtraction.",
            on_load_empty_ref,
        )
        self.btn_load_empty.setEnabled(on_load_empty_ref is not None)
        self.btn_bg_sub = make_secondary_button(
            "Apply", "Subtract background clutter in the active signal domain.", on_bg_sub
        )
        self.btn_load_empty_folder = make_secondary_button(
            "Empty Folder...", "Load the empty scan from a folder of Touchstone files.",
            (lambda: self._load_empty_folder(on_load_empty_ref)) if on_load_empty_ref else None,
        )
        self.btn_load_empty_folder.setEnabled(on_load_empty_ref is not None)

        def _subtract_empty() -> None:
            self.set_bg_mode("empty_reference")
            on_bg_sub()

        self.btn_sub_empty = make_secondary_button(
            "Subtract Empty", "Target − Empty, using the attached empty scan.", _subtract_empty
        )
        self.btn_sub_empty.setEnabled(False)
        l_ref.addLayout(right_aligned_row(self.btn_load_empty, self.btn_load_empty_folder))
        l_ref.addLayout(right_aligned_row(self.btn_sub_empty))
        l_ref.addLayout(f_ref)
        l_ref.addLayout(right_aligned_row(self.btn_bg_sub))

        # 4. Frequency -> Time card
        c_ft, l_ft = make_card("Frequency -> Time Conversion")
        f_ft = QFormLayout()
        f_ft.setSpacing(8)
        f_ft.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.cb_tmode = KeyCombo()
        self.cb_tmode.addItems(["bandpass", "lowpass_impulse", "lowpass_step", "iczt"])
        self.cb_tmode.setToolTip("Bandpass works on any band; lowpass modes require harmonic grid f_n = n*df; ICZT zooms in time.")
        constrain_input(self.cb_tmode)

        self.sp_pad = QSpinBox()
        self.sp_pad.setRange(1, 32)
        self.sp_pad.setSingleStep(1)
        self.sp_pad.setSuffix("x")
        self.sp_pad.setValue(8)
        self.sp_pad.setToolTip("Zero-padding interpolation factor (interpolates time grid without altering physical resolution v/(2B)).")
        constrain_input(self.sp_pad)

        self.chk_complex = QCheckBox(safe_text("Preserve Complex / RF Phase"))
        self.chk_complex.setChecked(True)
        self.chk_complex.setToolTip("Keep complex analytic phase for coherent algorithms (DMAS, MVDR, BPA); uncheck for envelope-only.")

        add_form_row(f_ft, "Mode", self.cb_tmode)
        add_form_row(f_ft, "Zero-Padding", self.sp_pad)
        f_ft.addRow("", self.chk_complex)
        l_ft.addLayout(f_ft)
        self.btn_ifft = make_primary_button(
            "Convert -> Time", "Transform S(f) into time-domain traces s(t).", on_freq_to_time
        )
        l_ft.addLayout(right_aligned_row(self.btn_ifft))

        # 5. Time Gating card
        c_gate, l_gate = make_card("Time Gating")
        f_gate = QFormLayout()
        f_gate.setSpacing(8)
        f_gate.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.sp_gate0 = QDoubleSpinBox()
        self.sp_gate0.setRange(0.00, 100.00)
        self.sp_gate0.setDecimals(2)
        self.sp_gate0.setSingleStep(0.10)
        self.sp_gate0.setSuffix(" ns")
        self.sp_gate0.setValue(0.50)
        self.sp_gate0.setToolTip("Bandpass time gate start time in nanoseconds.")
        constrain_input(self.sp_gate0)

        self.sp_gate1 = QDoubleSpinBox()
        self.sp_gate1.setRange(0.00, 100.00)
        self.sp_gate1.setDecimals(2)
        self.sp_gate1.setSingleStep(0.10)
        self.sp_gate1.setSuffix(" ns")
        self.sp_gate1.setValue(5.00)
        self.sp_gate1.setToolTip("Bandpass time gate stop time in nanoseconds.")
        constrain_input(self.sp_gate1)

        add_form_row(f_gate, "Gate Start", self.sp_gate0)
        add_form_row(f_gate, "Gate Stop", self.sp_gate1)
        l_gate.addLayout(f_gate)
        self.btn_gate = make_secondary_button(
            "Apply Gate", "Apply smooth Tukey window across [Start, Stop] ns.", on_time_gate
        )
        l_gate.addLayout(right_aligned_row(self.btn_gate))

        # 6. Additional Conditioning & VNA Calibration
        c_ext, l_ext = make_card("Conditioning & VNA Calibration")
        f_ext = QFormLayout()
        f_ext.setSpacing(8)
        f_ext.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.cb_extra_op = QComboBox()
        for label, name, tip in (
            ("Remove spikes", "remove_frequency_outliers", "Replace single frequency points that jump away from their neighbours."),
            ("Even frequency steps", "resample_uniform_frequency", "Needed before the time conversion if the steps are uneven."),
            ("Align echoes to zero", "detrend_linear_phase", "Moves the strongest echo of every channel to time zero. The distances are lost: not before imaging."),
            ("Same level in all channels", "normalize_channel_amplitudes", "Scale every channel to the same strength."),
            ("Echo envelope", "compute_hilbert_envelope", "Time signals: keep the strength, drop the oscillation."),
            ("Pulse compression", "pulse_compression_matched_filter", "Time signals: correlate with the expected pulse."),
            ("Wavelet denoising", "wavelet_denoise_dataset", "Time signals: remove weak random detail."),
        ):
            self.cb_extra_op.addItem(label, name)
            self.cb_extra_op.setItemData(self.cb_extra_op.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)
        self.cb_extra_op.setToolTip("One more step on the signals. Point at an entry in the list to see what it does.")
        constrain_input(self.cb_extra_op, 180, 240)
        add_form_row(f_ext, "Step", self.cb_extra_op)
        l_ext.addLayout(f_ext)
        self.btn_extra_op = make_secondary_button(
            "Apply Step",
            "Apply the chosen step. Undo takes it back.",
            lambda: on_extra_op(self.cb_extra_op.currentData()) if on_extra_op else None,
        )
        self.btn_calibration = make_secondary_button(
            "VNA Calibration...",
            "Open SOLT, TRL, 2x-Thru, AFR, and Reference Plane Extension dialog.",
            on_open_calibration,
        )
        self.btn_calibration.setEnabled(on_open_calibration is not None)
        l_ext.addLayout(right_aligned_row(self.btn_calibration, self.btn_extra_op))
        for card in (c_ref, c_bg, c_ft):
            left_lay.addWidget(card)
        self.btn_advanced = QToolButton()
        self.btn_advanced.setText("More: window, gate, calibration")
        self.btn_advanced.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        set_icon(self.btn_advanced, "chevron-right")
        self.btn_advanced.setCheckable(True)
        self.box_advanced = QWidget()
        advanced_lay = QVBoxLayout(self.box_advanced)
        advanced_lay.setContentsMargins(0, 0, 0, 0)
        advanced_lay.setSpacing(8)
        for card in (c_win, c_gate, c_ext):
            advanced_lay.addWidget(card)
        self.box_advanced.setVisible(False)
        self.btn_advanced.toggled.connect(self._toggle_advanced)
        left_lay.addWidget(self.btn_advanced)
        left_lay.addWidget(self.box_advanced)
        left_lay.addStretch(1)

        self.dataset_buttons.extend(
            [self.btn_set_med, self.btn_win, self.btn_load_empty, self.btn_load_empty_folder, self.btn_bg_sub, self.btn_ifft, self.btn_gate, self.btn_extra_op, self.btn_calibration]
        )

        # Right side: Live Preview Plot + Applied Pipeline History with Undo/Redo/Reset
        right_split = QSplitter(Qt.Orientation.Vertical)

        card_prev, l_prev = make_card("Live Signal Preview (Channel 0)")
        self.plot_preview = MarkerPlotWidget(title="Load a dataset to preview preprocessing effects")
        l_prev.addWidget(self.plot_preview)

        card_hist, l_hist = make_card("Pipeline History")
        self.lst_history = QListWidget()
        self.lst_history.setMaximumHeight(160)
        l_hist.addWidget(self.lst_history)

        self.btn_undo = make_secondary_button("Undo Last Step", "Revert dataset to previous preprocessing state.", on_undo)
        self.btn_redo = make_secondary_button("Redo", "Re-apply undone preprocessing step.", on_redo)
        self.btn_reset = make_secondary_button("Reset to Raw", "Discard all preprocessing steps and restore original loaded dataset.", on_reset)
        self.dataset_buttons.extend([self.btn_undo, self.btn_redo, self.btn_reset])
        hist_row = QHBoxLayout()
        hist_row.addStretch(1)
        hist_row.addWidget(self.btn_undo)
        hist_row.addWidget(self.btn_redo)
        hist_row.addWidget(self.btn_reset)
        l_hist.addLayout(hist_row)

        right_split.addWidget(card_prev)
        right_split.addWidget(card_hist)
        right_split.setSizes([450, 220])

        # Step parameters live in the properties dock; the centre is plot-first.
        self._props = make_scroll_column(left_inner, 320)
        self.center_tabs = QTabWidget()
        self.center_tabs.setDocumentMode(True)
        self.center_tabs.addTab(right_split, "Signal and history")
        self.conditioning = ConditioningView(on_conditioning_update, on_conditioning_apply)
        self.center_tabs.addTab(self.conditioning, "Clean and calibrate")
        self.center_tabs.setCurrentWidget(self.conditioning)
        main_lay.addWidget(self.center_tabs, 1)

        self._body_stack.addWidget(main_page)
        root.addWidget(self._body_stack, 1)

    def properties_widget(self) -> QWidget | None:
        """Step parameter cards for the properties dock."""
        return self._props

    def _load_empty_folder(self, load: Callable[..., None]) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Empty-Scan Folder", start_dir("empty"))
        remember_dir("empty", folder)
        if folder:
            load(folder)

    def _toggle_advanced(self, shown: bool) -> None:
        self.box_advanced.setVisible(shown)
        set_icon(self.btn_advanced, "chevron-down" if shown else "chevron-right")

    def bg_mode(self) -> str:
        """Internal name of the chosen subtraction method."""
        return str(self.cb_bg_mode.currentData())

    def set_bg_mode(self, name: str) -> None:
        index = self.cb_bg_mode.findData(name)
        if index >= 0:
            self.cb_bg_mode.setCurrentIndex(index)

    def refresh(
        self,
        ds: MWIDataset | None,
        raw_ds: MWIDataset | None = None,
        can_undo: bool = False,
        can_redo: bool = False,
    ) -> None:
        info = (ds.metadata or {}).get("reference_info") if ds is not None and ds.reference_S is not None else None
        if info:
            note = " ".join(info.get("warnings", []))
            self.lbl_reference.setText(f"Empty scan: {info['name']} ({info['files']} files). {note}".strip())
        else:
            attached = ds is not None and ds.reference_S is not None
            self.lbl_reference.setText("Empty scan: attached" if attached else "Empty scan: none attached")
        done = ds is not None and has_subtraction(ds)
        if ds is not None and (done or ds.reference_S is not None):
            self.lbl_reference.setText(f"{self.lbl_reference.text().rstrip('.')}. {'Subtracted.' if done else 'Not subtracted yet.'}")
        self.btn_sub_empty.setEnabled(ds is not None and ds.reference_S is not None and not done)
        if ds is not None:
            self.sp_er_bg.blockSignals(True)
            self.sp_er_bg.setValue(float(ds.permittivity_bg))
            self.sp_er_bg.blockSignals(False)
        self.conditioning.set_dataset(ds)
        self.lst_history.clear()
        self.plot_preview.clear_curves()
        self.btn_undo.setEnabled(can_undo)
        self.btn_redo.setEnabled(can_redo)
        self.btn_reset.setEnabled(
            raw_ds is not None and ds is not None and len(ds.processing_history) > len(raw_ds.processing_history)
        )

        if ds is None:
            self._body_stack.setCurrentIndex(0)
            self.plot_preview.setTitle("Load a dataset to preview preprocessing effects")
            return

        self._body_stack.setCurrentIndex(1)
        self.plot_preview.set_velocity(ds.propagation_velocity)
        for step in ds.processing_history:
            self.lst_history.addItem(friendly_step(step))
            self.lst_history.item(self.lst_history.count() - 1).setToolTip(step)

        if ds.time_signals is not None and ds.time is not None and ds.time_signals.shape[0] > 0:
            self.plot_preview.x_unit = "ns"
            self.plot_preview.y_unit = ""
            self.plot_preview.setTitle("Time-Domain Trace |s(t)| — Channel 0")
            self.plot_preview.setLabel("bottom", "Time", units="ns")
            self.plot_preview.setLabel("left", "Magnitude")
            self.plot_preview.plot_curve(ds.time * 1e9, np.abs(ds.time_signals[0]), "Current", color="#14B8A6", width=2.0)
        elif ds.S is not None and ds.frequencies is not None and ds.frequencies.size > 0:
            self.plot_preview.x_unit = "GHz"
            self.plot_preview.y_unit = ""
            self.plot_preview.setTitle("Frequency Spectrum |S(f)| — Channel 0")
            self.plot_preview.setLabel("bottom", "Frequency", units="GHz")
            self.plot_preview.setLabel("left", "|S|")
            if raw_ds is not None and raw_ds.S is not None and raw_ds.frequencies is not None:
                raw_ch = raw_ds.get_channel_S()
                if raw_ch is not None and raw_ch.shape[0] > 0:
                    self.plot_preview.plot_curve(
                        raw_ds.frequencies / 1e9,
                        np.abs(raw_ch[0]),
                        "Raw",
                        color="#64748B",
                        width=1.5,
                        style=Qt.PenStyle.DashLine,
                    )
            ch_S = ds.get_channel_S()
            if ch_S is not None and ch_S.shape[0] > 0:
                self.plot_preview.plot_curve(
                    ds.frequencies / 1e9,
                    np.abs(ch_S[0]),
                    "Current",
                    color="#38BDF8",
                    width=2.0,
                )
