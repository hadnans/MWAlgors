"""Preprocessing Panel with grouped cards, Calibration hooks, pipeline history Undo/Redo/Reset, and MarkerPlotWidget preview."""

from __future__ import annotations

from typing import Callable, Optional
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QListWidget,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.core.dataset import MWIDataset
from mwi_lab.gui.plotting import MarkerPlotWidget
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
                "Configure background medium, spectral windowing, clutter subtraction, calibration, frequency-to-time conversion, and time gating.",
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
        c_bg, l_bg = make_card("1. Background Medium")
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
        add_form_row(f_bg, "Background eps_r", self.sp_er_bg)
        l_bg.addLayout(f_bg)
        self.btn_set_med = make_secondary_button(
            "Apply", "Update dataset background permittivity and phase velocity.", on_set_medium
        )
        l_bg.addLayout(right_aligned_row(self.btn_set_med))
        left_lay.addWidget(c_bg)

        # 2. Windowing card
        c_win, l_win = make_card("2. Spectral Windowing")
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
        left_lay.addWidget(c_win)

        # 3. Reference Subtraction card
        c_ref, l_ref = make_card("3. Reference Subtraction")
        f_ref = QFormLayout()
        f_ref.setSpacing(8)
        f_ref.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.cb_bg_mode = QComboBox()
        self.cb_bg_mode.addItems(["spatial_average", "empty_reference", "rotational_differential"])
        self.cb_bg_mode.setToolTip(
            "Remove static antenna/skin clutter via spatial mean, empty-chamber reference, or rotational difference."
        )
        constrain_input(self.cb_bg_mode)
        self.sp_rot_shift = QSpinBox()
        self.sp_rot_shift.setRange(1, 64)
        self.sp_rot_shift.setValue(1)
        self.sp_rot_shift.setSuffix(" ant")
        self.sp_rot_shift.setToolTip("Antenna index shift Δ for rotational_differential subtraction (S_k - S_{k+Δ}).")
        constrain_input(self.sp_rot_shift, 80, 120)
        add_form_row(f_ref, "Method", self.cb_bg_mode)
        add_form_row(f_ref, "Rotation Shift", self.sp_rot_shift)
        l_ref.addLayout(f_ref)
        self.btn_load_empty = make_secondary_button(
            "Load Empty Scan (.s2p)...",
            "Load an empty-phantom / background .s2p scan as reference_S for Target − Empty subtraction.",
            on_load_empty_ref,
        )
        self.btn_load_empty.setEnabled(on_load_empty_ref is not None)
        self.btn_bg_sub = make_secondary_button(
            "Apply", "Subtract background clutter in the active signal domain.", on_bg_sub
        )
        l_ref.addLayout(right_aligned_row(self.btn_load_empty, self.btn_bg_sub))
        left_lay.addWidget(c_ref)

        # 4. Frequency -> Time card
        c_ft, l_ft = make_card("4. Frequency -> Time Conversion")
        f_ft = QFormLayout()
        f_ft.setSpacing(8)
        f_ft.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.cb_tmode = QComboBox()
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
        left_lay.addWidget(c_ft)

        # 5. Time Gating card
        c_gate, l_gate = make_card("5. Time Gating")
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
        left_lay.addWidget(c_gate)

        # 6. Additional Conditioning & VNA Calibration
        c_ext, l_ext = make_card("Conditioning & VNA Calibration")
        f_ext = QFormLayout()
        f_ext.setSpacing(8)
        f_ext.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.cb_extra_op = QComboBox()
        self.cb_extra_op.addItems([
            "remove_frequency_outliers",
            "resample_uniform_frequency",
            "detrend_linear_phase",
            "normalize_channel_amplitudes",
            "compute_hilbert_envelope",
            "pulse_compression_matched_filter",
            "wavelet_denoise_dataset",
        ])
        self.cb_extra_op.setToolTip("Additional frequency/time signal conditioning operators from the engine.")
        constrain_input(self.cb_extra_op, 180, 240)
        add_form_row(f_ext, "Operator", self.cb_extra_op)
        l_ext.addLayout(f_ext)
        self.btn_extra_op = make_secondary_button(
            "Run Operator",
            "Apply selected conditioning operator as an undoable dataset step.",
            lambda: on_extra_op(self.cb_extra_op.currentText()) if on_extra_op else None,
        )
        self.btn_calibration = make_secondary_button(
            "VNA Calibration / De-embed...",
            "Open SOLT, TRL, 2x-Thru, AFR, and Reference Plane Extension dialog.",
            on_open_calibration,
        )
        self.btn_calibration.setEnabled(on_open_calibration is not None)
        l_ext.addLayout(right_aligned_row(self.btn_calibration, self.btn_extra_op))
        left_lay.addWidget(c_ext)
        left_lay.addStretch(1)

        self.dataset_buttons.extend(
            [self.btn_set_med, self.btn_win, self.btn_load_empty, self.btn_bg_sub, self.btn_ifft, self.btn_gate, self.btn_extra_op, self.btn_calibration]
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
        main_lay.addWidget(right_split, 1)

        self._body_stack.addWidget(main_page)
        root.addWidget(self._body_stack, 1)

    def properties_widget(self) -> QWidget | None:
        """Step parameter cards for the properties dock."""
        return self._props

    def refresh(
        self,
        ds: MWIDataset | None,
        raw_ds: MWIDataset | None = None,
        can_undo: bool = False,
        can_redo: bool = False,
    ) -> None:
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
            self.lst_history.addItem(step)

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
