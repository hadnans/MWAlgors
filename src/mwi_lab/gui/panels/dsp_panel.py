"""Comprehensive Microwave Imaging DSP Toolbox Panel.

Supplies frequency-domain conditioning, spectral windowing, IFFT / ICZT / TDR
reflection & impedance profiling, smooth/hard time gating, DWT wavelet denoising,
self-adaptive NLMS filtering, pulse compression, SVD/RPCA clutter separation,
STFT spectrogram, CWT scalogram, cyclostationarity, and interactive MarkerPlotWidgets.
"""

from __future__ import annotations

from typing import Any, Callable, Optional
import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.algorithms.signal.features import (
    compute_cwt_scalogram,
    compute_stft_spectrogram,
    cyclostationarity_analysis,
    rpca_clutter_separation,
    self_adaptive_wavelet_lms,
    wavelet_denoise_1d,
)
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.gui.plotting import MarkerPlotWidget, make_plot_detachable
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
from mwi_lab.preprocessing.calibration import apply_reference_plane_extension
from mwi_lab.preprocessing.frequency import (
    build_spectral_window,
    crop_frequency_band,
    detrend_linear_phase,
    remove_frequency_outliers,
)
from mwi_lab.preprocessing.time_conversion import (
    check_harmonic_grid,
    compute_group_delay,
    iczt_to_time,
    run_tdr,
    sparam_to_time,
)
from mwi_lab.preprocessing.time_domain import (
    apply_time_gate,
    build_time_gate,
    pulse_compression_matched_filter,
)


class DSPToolboxPanel(QWidget):
    """Interactive Frequency <-> Time, Time-Frequency & Clutter DSP Laboratory."""

    properties_changed = Signal()  # ProvidesProperties (the form is static)

    def __init__(
        self,
        on_apply_to_dataset: Callable[[dict[str, Any]], None],
        on_go_to_data: Optional[Callable[[], None]] = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.dataset: MWIDataset | None = None
        self.on_apply_to_dataset = on_apply_to_dataset
        self.dataset_buttons: list[QPushButton] = []
        self._last_dsp: dict[str, Any] = {}

        # 150 ms debounce timer for live spinbox edits
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(150)
        self._debounce.timeout.connect(self.recompute)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(8)
        root.addWidget(
            make_page_header(
                "DSP Toolbox (MWI Signal Processing)",
                "Windowing, IFFT/ICZT/TDR, gating, phase/RFI conditioning, wavelet/NLMS/SVD/RPCA clutter DSP, and STFT/CWT time-frequency analysis.",
            )
        )

        self._body_stack = QStackedWidget()
        self._body_stack.addWidget(
            EmptyStateWidget(
                "Load a dataset to use the DSP Toolbox",
                "Open a Touchstone (.sXp), CSV, or generate synthetic data to explore frequency/time/wavelet DSP.",
                "Go to Data & Import",
                on_go_to_data,
            )
        )

        main_page = QWidget()
        main_lay = QVBoxLayout(main_page)
        main_lay.setContentsMargins(0, 0, 0, 0)

        # DSP parameter cards
        left_inner = QWidget()
        left_lay = QVBoxLayout(left_inner)
        left_lay.setContentsMargins(0, 0, 8, 0)
        left_lay.setSpacing(8)

        # Card 1: Channel, Crop & Frequency Conditioning
        c_ch, l_ch = make_card("Channel, Band & Conditioning")
        f_ch = QFormLayout()
        f_ch.setSpacing(8)
        f_ch.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.cb_channel = QComboBox()
        self.cb_channel.setToolTip("Select channel / Tx-Rx pair or file entry to analyze.")
        constrain_input(self.cb_channel, 170, 230)
        self.cb_channel.currentIndexChanged.connect(self.recompute)

        self.sp_fmin = QDoubleSpinBox()
        self.sp_fmin.setRange(0.00, 100.00)
        self.sp_fmin.setDecimals(3)
        self.sp_fmin.setSingleStep(0.10)
        self.sp_fmin.setSuffix(" GHz")
        self.sp_fmin.setValue(0.00)
        self.sp_fmin.setToolTip("Lower frequency crop bound (0.00 = use dataset f_min).")
        constrain_input(self.sp_fmin)
        self.sp_fmin.valueChanged.connect(self._schedule_recompute)

        self.sp_fmax = QDoubleSpinBox()
        self.sp_fmax.setRange(0.00, 100.00)
        self.sp_fmax.setDecimals(3)
        self.sp_fmax.setSingleStep(0.10)
        self.sp_fmax.setSuffix(" GHz")
        self.sp_fmax.setValue(0.00)
        self.sp_fmax.setToolTip("Upper frequency crop bound (0.00 = use dataset f_max).")
        constrain_input(self.sp_fmax)
        self.sp_fmax.valueChanged.connect(self._schedule_recompute)

        self.chk_rfi = QCheckBox("Remove RFI Outliers")
        self.chk_rfi.setToolTip("Replace narrowband spikes in S(f) using median/MAD interpolation.")
        self.chk_rfi.stateChanged.connect(self.recompute)

        self.chk_detrend = QCheckBox("Detrend Linear Phase")
        self.chk_detrend.setToolTip("Remove average linear phase slope exp(-j*slope*f) to center delay.")
        self.chk_detrend.stateChanged.connect(self.recompute)

        self.sp_delay_ps = QDoubleSpinBox()
        self.sp_delay_ps.setRange(-5000.0, 5000.0)
        self.sp_delay_ps.setDecimals(1)
        self.sp_delay_ps.setSingleStep(10.0)
        self.sp_delay_ps.setSuffix(" ps")
        self.sp_delay_ps.setValue(0.0)
        self.sp_delay_ps.setToolTip("Reference-plane electrical delay extension (positive removes cable delay).")
        constrain_input(self.sp_delay_ps)
        self.sp_delay_ps.valueChanged.connect(self._schedule_recompute)

        add_form_row(f_ch, "Channel / Pair", self.cb_channel)
        add_form_row(f_ch, "Crop f_min", self.sp_fmin)
        add_form_row(f_ch, "Crop f_max", self.sp_fmax)
        add_form_row(f_ch, "Ref Plane Shift", self.sp_delay_ps)
        f_ch.addRow("", self.chk_rfi)
        f_ch.addRow("", self.chk_detrend)
        l_ch.addLayout(f_ch)
        left_lay.addWidget(c_ch)

        # Card 2: Spectral Windowing
        c_win, l_win = make_card("Spectral Windowing")
        f_win = QFormLayout()
        f_win.setSpacing(8)
        f_win.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.cb_window = QComboBox()
        self.cb_window.addItems(["kaiser", "hann", "hamming", "tukey", "blackman", "none"])
        self.cb_window.setToolTip("Taper applied to S(f) before IFFT to control range sidelobes.")
        constrain_input(self.cb_window)
        self.cb_window.currentIndexChanged.connect(self.recompute)

        self.sp_beta = QDoubleSpinBox()
        self.sp_beta.setRange(0.00, 14.00)
        self.sp_beta.setDecimals(2)
        self.sp_beta.setSingleStep(0.50)
        self.sp_beta.setValue(6.00)
        self.sp_beta.setToolTip("Kaiser beta parameter (higher = lower sidelobes, wider mainlobe).")
        constrain_input(self.sp_beta)
        self.sp_beta.valueChanged.connect(self._schedule_recompute)

        self.chk_overlay_nowin = QCheckBox("Overlay Sinc Reference")
        self.chk_overlay_nowin.setChecked(True)
        self.chk_overlay_nowin.setToolTip("Show rectangular (unwindowed) time pulse dashed for sidelobe comparison.")
        self.chk_overlay_nowin.stateChanged.connect(self.recompute)

        add_form_row(f_win, "Window", self.cb_window)
        add_form_row(f_win, "Kaiser Beta", self.sp_beta)
        f_win.addRow("", self.chk_overlay_nowin)
        l_win.addLayout(f_win)
        left_lay.addWidget(c_win)

        # Card 3: IFFT / ICZT / TDR & Resolution
        c_tx, l_tx = make_card("IFFT / ICZT / TDR Transform")
        f_tx = QFormLayout()
        f_tx.setSpacing(8)
        f_tx.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.cb_mode = QComboBox()
        self.cb_mode.addItems(["bandpass", "lowpass_impulse", "lowpass_step", "iczt", "tdr_impulse", "tdr_step"])
        self.cb_mode.setToolTip("Bandpass works on any band; lowpass/tdr_step require harmonic grid f_n = n*df; ICZT zooms.")
        constrain_input(self.cb_mode)
        self.cb_mode.currentIndexChanged.connect(self.recompute)

        self.sp_pad = QSpinBox()
        self.sp_pad.setRange(1, 32)
        self.sp_pad.setSingleStep(1)
        self.sp_pad.setSuffix("x")
        self.sp_pad.setValue(8)
        self.sp_pad.setToolTip("Zero-padding interpolation factor (does NOT change physical range resolution v/(2B)).")
        constrain_input(self.sp_pad)
        self.sp_pad.valueChanged.connect(self._schedule_recompute)

        self.cb_ty_mode = QComboBox()
        self.cb_ty_mode.addItems([
            "Envelope (dB)",
            "Envelope (Linear)",
            "Real RF Re{s(t)}",
            "TDR vs Distance (m)",
            "TDR Impedance Z(d) (Ohm)",
        ])
        self.cb_ty_mode.setToolTip("Time-domain display representation (dB, linear, real RF, TDR distance, or impedance profile).")
        constrain_input(self.cb_ty_mode)
        self.cb_ty_mode.currentIndexChanged.connect(self.recompute)

        self.lbl_harmonic = QLabel("Harmonic Grid: -")
        self.lbl_harmonic.setProperty("role", "status_pill")
        self.lbl_harmonic.setWordWrap(True)

        self.lbl_res_info = QLabel("Native dt: - | Range Res: -")
        self.lbl_res_info.setProperty("role", "muted")
        self.lbl_res_info.setWordWrap(True)

        add_form_row(f_tx, "Mode", self.cb_mode)
        add_form_row(f_tx, "Zero-Pad", self.sp_pad)
        add_form_row(f_tx, "Time Y-Axis", self.cb_ty_mode)
        add_form_row(f_tx, "Grid Check", self.lbl_harmonic)
        l_tx.addLayout(f_tx)
        l_tx.addWidget(self.lbl_res_info)
        left_lay.addWidget(c_tx)

        # Card 4: Time Gate, Denoising & Clutter Filter
        c_gt, l_gt = make_card("Time Gate, Denoising & Clutter DSP")
        f_gt = QFormLayout()
        f_gt.setSpacing(8)
        f_gt.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.chk_gate = QCheckBox(safe_text("Preview Time Gate"))
        self.chk_gate.setChecked(False)
        self.chk_gate.stateChanged.connect(self.recompute)

        self.cb_gate_type = QComboBox()
        self.cb_gate_type.addItems(["bandpass", "notch"])
        constrain_input(self.cb_gate_type)
        self.cb_gate_type.currentIndexChanged.connect(self.recompute)

        self.cb_gate_shape = QComboBox()
        self.cb_gate_shape.addItems(["tukey", "hard"])
        constrain_input(self.cb_gate_shape)
        self.cb_gate_shape.currentIndexChanged.connect(self.recompute)

        self.sp_gt0 = QDoubleSpinBox()
        self.sp_gt0.setRange(0.00, 100.00)
        self.sp_gt0.setDecimals(2)
        self.sp_gt0.setSingleStep(0.10)
        self.sp_gt0.setSuffix(" ns")
        self.sp_gt0.setValue(0.50)
        constrain_input(self.sp_gt0)
        self.sp_gt0.valueChanged.connect(self._schedule_recompute)

        self.sp_gt1 = QDoubleSpinBox()
        self.sp_gt1.setRange(0.00, 100.00)
        self.sp_gt1.setDecimals(2)
        self.sp_gt1.setSingleStep(0.10)
        self.sp_gt1.setSuffix(" ns")
        self.sp_gt1.setValue(4.00)
        constrain_input(self.sp_gt1)
        self.sp_gt1.valueChanged.connect(self._schedule_recompute)

        self.cb_post_dsp = QComboBox()
        self.cb_post_dsp.addItems([
            "none",
            "DWT Wavelet Denoise (#27)",
            "Self-Adaptive Wavelet+NLMS (#39)",
            "Pulse Compression Matched Filter (#19)",
            "SVD Clutter Removal (Rank-1)",
            "RPCA Low-Rank Clutter Separation",
        ])
        self.cb_post_dsp.setToolTip("Optional denoising, pulse compression, or matrix clutter separation applied to time traces.")
        constrain_input(self.cb_post_dsp, 170, 240)
        self.cb_post_dsp.currentIndexChanged.connect(self.recompute)

        f_gt.addRow("", self.chk_gate)
        add_form_row(f_gt, "Gate Type", self.cb_gate_type)
        add_form_row(f_gt, "Gate Shape", self.cb_gate_shape)
        add_form_row(f_gt, "Gate Start", self.sp_gt0)
        add_form_row(f_gt, "Gate Stop", self.sp_gt1)
        add_form_row(f_gt, "Signal Filter", self.cb_post_dsp)
        l_gt.addLayout(f_gt)

        self.btn_export_dsp = make_secondary_button(
            "Export DSP CSV...", "Save frequency + IFFT time traces to CSV.", self._on_export_dsp_csv
        )
        self.btn_apply_ds = make_primary_button(
            "Apply to Active Dataset",
            "Commit this conditioning + window + IFFT (+ gate/filter) to the workspace dataset.",
            self._on_commit,
        )
        self.dataset_buttons.extend([self.btn_export_dsp, self.btn_apply_ds])
        l_gt.addLayout(right_aligned_row(self.btn_export_dsp, self.btn_apply_ds))
        left_lay.addWidget(c_gt)
        left_lay.addStretch(1)

        # Right column: Tabs for Freq/Time+TDR vs Time-Frequency (STFT/CWT/Cyclo)
        self.right_tabs = QTabWidget()

        tab_ft = QWidget()
        ft_lay = QVBoxLayout(tab_ft)
        ft_lay.setContentsMargins(4, 4, 4, 4)
        ft_lay.setSpacing(6)

        # Quick DSP Marker & Region Toolbar
        tb_row = QHBoxLayout()
        self.lbl_dsp_metrics = QLabel("DSP Metrics: -")
        self.lbl_dsp_metrics.setProperty("role", "status_pill")
        self.btn_pk_time = make_secondary_button("Peak", "Drop marker at time-domain peak.", lambda: self.plot_time.auto_peak_search(1))
        self.btn_first_arr = make_secondary_button("1st Arrival", "Detect first echo arrival.", lambda: self.plot_time.auto_first_arrival())
        self.btn_bw3 = make_secondary_button("-3 dB Width", "Measure -3 dB pulse width.", lambda: self.plot_time.auto_3db_bandwidth())
        self.btn_region = make_secondary_button("Region Gate", "Toggle shaded region selector on time plot.", lambda: self.plot_time.enable_region_selection(self.plot_time._region is None))
        tb_row.addWidget(self.lbl_dsp_metrics, 1)
        for b in (self.btn_pk_time, self.btn_first_arr, self.btn_bw3, self.btn_region):
            tb_row.addWidget(b)
        ft_lay.addLayout(tb_row)

        right_split = QSplitter(Qt.Orientation.Vertical)

        c_freq, l_freq = make_card("Frequency Domain S(f) & Spectral Window")
        self.plot_freq = MarkerPlotWidget(title="Frequency Domain", x_label="Frequency", x_unit="GHz", y_label="Magnitude", y_unit="dB")
        self.plot_freq.setMinimumHeight(180)
        self.plot_freq.region_action_requested.connect(self._on_region_action)
        l_freq.addWidget(self.plot_freq)

        c_time, l_time = make_card("Time Domain s(t) = IFFT{W(f) S(f)} / TDR")
        self.plot_time = MarkerPlotWidget(title="Time Domain", x_label="Time", x_unit="ns", y_label="Amplitude")
        self.plot_time.setMinimumHeight(180)
        self.plot_time.region_action_requested.connect(self._on_region_action)
        l_time.addWidget(self.plot_time)

        right_split.addWidget(c_freq)
        right_split.addWidget(c_time)
        right_split.setSizes([310, 380])
        ft_lay.addWidget(right_split, 1)

        # Tab 2: Time-Frequency & Spectral Analysis
        tab_tf = QWidget()
        tf_lay = QVBoxLayout(tab_tf)
        tf_lay.setContentsMargins(6, 6, 6, 6)
        tf_bar = QHBoxLayout()
        tf_bar.addWidget(QLabel("Analysis:"))
        self.cb_tf_mode = QComboBox()
        self.cb_tf_mode.addItems([
            "STFT Spectrogram",
            "CWT Scalogram (Morlet)",
            "Cyclostationarity Profile (#28)",
            "Group Delay tau_g(f)",
        ])
        constrain_input(self.cb_tf_mode, 210, 270)
        self.cb_tf_mode.currentIndexChanged.connect(self._recompute_tf)
        self.btn_tf_run = make_secondary_button("Compute T-F", "Compute time-frequency or phase-delay diagnostic.", self._recompute_tf)
        tf_bar.addWidget(self.cb_tf_mode)
        tf_bar.addWidget(self.btn_tf_run)
        tf_bar.addStretch(1)
        tf_lay.addLayout(tf_bar)

        self._tf_stack = QStackedWidget()
        self.plot_tf_map = pg.PlotWidget(title="Time-Frequency Map")
        self.img_tf = pg.ImageItem()
        self.plot_tf_map.addItem(self.img_tf)
        make_plot_detachable(self.plot_tf_map, "Time-Frequency Spectrogram / Scalogram")
        self.plot_tf_1d = MarkerPlotWidget(title="1D Spectral / Delay Diagnostic")
        self._tf_stack.addWidget(self.plot_tf_map)
        self._tf_stack.addWidget(self.plot_tf_1d)
        tf_lay.addWidget(self._tf_stack, 1)

        self.right_tabs.addTab(tab_ft, safe_text("Frequency & Time / TDR"))
        self.right_tabs.addTab(tab_tf, safe_text("Time-Frequency & Delay"))

        # Operator parameters live in the properties dock; the centre is plot-first.
        self._props = make_scroll_column(left_inner, 320)
        main_lay.addWidget(self.right_tabs, 1)

        self._body_stack.addWidget(main_page)
        root.addWidget(self._body_stack, 1)

    def properties_widget(self) -> QWidget | None:
        """Operator parameter cards for the properties dock."""
        return self._props

    def _schedule_recompute(self) -> None:
        self._debounce.start()

    def _on_region_action(self, kind: str, x0: float, x1: float) -> None:
        lo, hi = min(x0, x1), max(x0, x1)
        if kind == "gate":
            self.chk_gate.setChecked(True)
            self.sp_gt0.setValue(max(0.0, lo))
            self.sp_gt1.setValue(max(lo + 0.05, hi))
            self.recompute()
        elif kind == "crop":
            self.sp_fmin.setValue(max(0.0, lo))
            self.sp_fmax.setValue(max(lo + 0.01, hi))
            self.recompute()

    def refresh(self, ds: MWIDataset | None) -> None:
        self.dataset = ds
        self.cb_channel.blockSignals(True)
        self.cb_channel.clear()
        if ds is None or (ds.S is None and ds.time_signals is None):
            self.cb_channel.blockSignals(False)
            self.plot_freq.clear_curves()
            self.plot_time.clear_curves()
            self._last_dsp = {}
            self._body_stack.setCurrentIndex(0)
            return

        self._body_stack.setCurrentIndex(1)
        self.plot_freq.set_velocity(ds.propagation_velocity)
        self.plot_time.set_velocity(ds.propagation_velocity)

        if ds.S is not None:
            pairs = (
                ds.tx_rx_pairs
                if ds.tx_rx_pairs is not None
                else np.array([(i, j) for i in range(ds.n_tx) for j in range(ds.n_rx)], dtype=np.int64)
            )
            file_recs = (ds.metadata or {}).get("file_records")
            for idx, (tx, rx) in enumerate(pairs[:256]):
                lbl = f"Ch {idx} (Tx {tx} -> Rx {rx})"
                if isinstance(file_recs, list) and idx < len(file_recs):
                    lbl = f"{file_recs[idx]['filename']} ({tx}->{rx})"
                self.cb_channel.addItem(lbl, userData=idx)
            if ds.frequencies is not None and ds.frequencies.size >= 2:
                self.sp_fmin.blockSignals(True)
                self.sp_fmax.blockSignals(True)
                self.sp_fmin.setValue(0.0)
                self.sp_fmax.setValue(0.0)
                self.sp_fmin.blockSignals(False)
                self.sp_fmax.blockSignals(False)
        elif ds.time_signals is not None:
            for idx in range(min(ds.time_signals.shape[0], 256)):
                self.cb_channel.addItem(f"Time Channel {idx}", userData=idx)
        self.cb_channel.blockSignals(False)
        self.recompute()

    def recompute(self) -> None:
        self.plot_freq.clear_curves()
        self.plot_time.clear_curves()
        self._last_dsp = {}

        if self.dataset is None:
            self.lbl_harmonic.setText("Harmonic Grid: Load a dataset")
            self.lbl_res_info.setText("Native dt: - | Range Res: -")
            self.lbl_dsp_metrics.setText("DSP Metrics: -")
            return

        # Handle time-only datasets cleanly
        if self.dataset.S is None or self.dataset.frequencies is None:
            if self.dataset.time_signals is not None and self.dataset.time is not None:
                ch_idx = min(max(0, self.cb_channel.currentIndex()), self.dataset.time_signals.shape[0] - 1)
                t = self.dataset.time
                sig = self.dataset.time_signals[ch_idx]
                self.lbl_harmonic.setText(f"Time-only dataset ({self.dataset.time_signal_kind})")
                self.lbl_res_info.setText(f"N_time={t.size}, dt={(t[1]-t[0])*1e12 if t.size>1 else 0:.2f} ps")
                self.plot_time.x_unit = "ns"
                self.plot_time.plot_curve(t * 1e9, np.abs(sig), "Time trace |s(t)|", color="#14B8A6", width=2.0)
                self._last_dsp = {"time_s": t, "s_time": sig, "params": {"mode": "time_only"}}
            return

        if self.dataset.frequencies.size < 2:
            self.lbl_harmonic.setText("Single-frequency point: IFFT/ICZT disabled")
            self.lbl_res_info.setText("Need >= 2 frequency points for time-domain transform.")
            return

        ch_idx = max(0, self.cb_channel.currentIndex())
        ch_S = self.dataset.get_channel_S()
        if ch_S is None or ch_idx >= ch_S.shape[0]:
            return

        # Preserve all channels when SVD/RPCA is chosen, else slice 1 channel for instant feedback
        post_op = self.cb_post_dsp.currentText()
        if "SVD" in post_op or "RPCA" in post_op:
            sub = self.dataset.copy()
        else:
            sub = MWIDataset(
                name=self.dataset.name,
                S=ch_S[ch_idx : ch_idx + 1, :].reshape(1, 1, -1),
                frequencies=self.dataset.frequencies.copy(),
                propagation_velocity=self.dataset.propagation_velocity,
                permittivity_bg=self.dataset.permittivity_bg,
            )

        fmin = self.sp_fmin.value() * 1e9 if self.sp_fmin.value() > 0.0 else None
        fmax = self.sp_fmax.value() * 1e9 if self.sp_fmax.value() > 0.0 else None
        if fmin is not None or fmax is not None:
            try:
                sub = crop_frequency_band(sub, f_min_hz=fmin, f_max_hz=fmax)
            except Exception as exc:  # noqa: BLE001
                self.lbl_harmonic.setText(f"Crop Error: {exc}")
                return

        if self.chk_rfi.isChecked():
            sub = remove_frequency_outliers(sub)
        if self.chk_detrend.isChecked():
            sub = detrend_linear_phase(sub)
        delay_ps = self.sp_delay_ps.value()
        if abs(delay_ps) > 1e-6:
            sub = apply_reference_plane_extension(sub, delay_ps * 1e-12)

        assert sub.frequencies is not None and sub.S is not None
        f = sub.frequencies
        is_harm, df = check_harmonic_grid(f)
        self.lbl_harmonic.setText(
            f"Harmonic: {'YES (lowpass OK)' if is_harm else 'NO (use bandpass/iczt)'} | df={df/1e6:.2f} MHz"
        )

        bw = float(f[-1] - f[0]) if f.size >= 2 else 0.0
        v = sub.propagation_velocity
        native_dt = (1.0 / bw) if bw > 0 else float("inf")
        range_res = (v / (2.0 * bw)) if bw > 0 else float("inf")
        r_max = (v / (2.0 * df)) if df > 0 else float("inf")

        win_name = self.cb_window.currentText()
        beta = self.sp_beta.value()
        pad = self.sp_pad.value()
        mode = self.cb_mode.currentText()

        sub_ch_S = sub.get_channel_S()
        assert sub_ch_S is not None
        row_in_sub = ch_idx if ("SVD" in post_op or "RPCA" in post_op) and ch_idx < sub_ch_S.shape[0] else 0
        s_raw = sub_ch_S[row_in_sub, :]
        if not np.all(np.isfinite(s_raw)):
            self.lbl_res_info.setText("Dataset contains NaN/Inf values; clean or crop invalid samples before IFFT.")
            s_clean = np.where(np.isfinite(s_raw), s_raw, 0.0 + 0.0j)
            self.plot_freq.plot_curve(
                f / 1e9, 20.0 * np.log10(np.maximum(np.abs(s_clean), 1e-15)), "|S_raw| (sanitized dB)", color="#94A3B8"
            )
            return
        w = build_spectral_window(f.size, window=win_name, beta=beta)  # type: ignore[arg-type]
        s_win = s_raw * w
        f_ghz = f / 1e9
        self.plot_freq.plot_curve(
            f_ghz, 20.0 * np.log10(np.maximum(np.abs(s_raw), 1e-15)), "|S_raw| (dB)", color="#94A3B8", width=1.4, style=Qt.PenStyle.DashLine
        )
        self.plot_freq.plot_curve(
            f_ghz, 20.0 * np.log10(np.maximum(np.abs(s_win), 1e-15)), "|W*S| (dB)", color="#38BDF8", width=2.0
        )
        self.plot_freq.setLabel("bottom", "Frequency", units="GHz")
        self.plot_freq.setLabel("left", "Magnitude", units="dB")

        # Execute IFFT / ICZT / TDR
        try:
            if mode == "iczt":
                t0_ns, t1_ns = self.sp_gt0.value(), max(self.sp_gt0.value() + 0.5, self.sp_gt1.value())
                t_ds = iczt_to_time(sub, t0_ns * 1e-9, t1_ns * 1e-9, n_time=512, window=win_name, beta=beta)  # type: ignore[arg-type]
                t_nowin = iczt_to_time(sub, t0_ns * 1e-9, t1_ns * 1e-9, n_time=512, window="none") if self.chk_overlay_nowin.isChecked() else None
            elif mode in ("tdr_impulse", "tdr_step"):
                tdr_out = run_tdr(sub, step_mode=(mode == "tdr_step"), pad_factor=pad, window=win_name)  # type: ignore[arg-type]
                t_ds = sparam_to_time(
                    sub,
                    mode="lowpass_step" if mode == "tdr_step" else ("lowpass_impulse" if is_harm else "bandpass"),
                    pad_factor=pad,
                    window=win_name,
                    beta=beta,
                    keep_complex=True,
                )
                t_ds.metadata["tdr_rho"] = tdr_out["reflection_profile"]
                t_nowin = None
            else:
                t_ds = sparam_to_time(sub, mode=mode, pad_factor=pad, window=win_name, beta=beta, keep_complex=True)  # type: ignore[arg-type]
                t_nowin = sparam_to_time(sub, mode=mode, pad_factor=pad, window="none", keep_complex=True) if self.chk_overlay_nowin.isChecked() else None  # type: ignore[arg-type]
        except Exception as exc:  # noqa: BLE001
            self.lbl_res_info.setText(f"Transform blocked: {exc}")
            return

        assert t_ds.time is not None and t_ds.time_signals is not None
        t = t_ds.time

        # Apply optional time-domain denoising / clutter DSP
        if post_op == "DWT Wavelet Denoise (#27)":
            sig_all = t_ds.time_signals.copy()
            s0 = sig_all[row_in_sub]
            if np.iscomplexobj(s0):
                sig_plot = wavelet_denoise_1d(s0.real) + 1j * wavelet_denoise_1d(s0.imag)
            else:
                sig_plot = wavelet_denoise_1d(s0)
        elif post_op == "Self-Adaptive Wavelet+NLMS (#39)":
            s0 = np.abs(t_ds.time_signals[row_in_sub])
            sig_plot = self_adaptive_wavelet_lms(s0)["filtered"]
        elif post_op == "Pulse Compression Matched Filter (#19)":
            pc_ds = pulse_compression_matched_filter(t_ds)
            sig_plot = pc_ds.time_signals[row_in_sub]  # type: ignore[index]
        elif post_op == "SVD Clutter Removal (Rank-1)":
            X = t_ds.time_signals
            U, sv, Vh = np.linalg.svd(X, full_matrices=False)
            X_clean = X - np.outer(U[:, 0], sv[0] * Vh[0, :])
            sig_plot = X_clean[row_in_sub]
        elif post_op == "RPCA Low-Rank Clutter Separation":
            _, sparse = rpca_clutter_separation(t_ds.time_signals, max_iter=50)
            sig_plot = sparse[row_in_sub]
        else:
            sig_plot = t_ds.time_signals[row_in_sub]

        interp_dt = float(t[1] - t[0]) if t.size > 1 else 0.0
        self.lbl_res_info.setText(
            f"Native dt={native_dt*1e12:.1f} ps (dR={range_res*1e3:.2f} mm) | "
            f"Interp dt={interp_dt*1e12:.2f} ps | R_max={r_max:.2f} m | v={v/1e8:.3f}e8 m/s"
        )

        # Optional time gating preview
        gate_curve = None
        if self.chk_gate.isChecked():
            gtype = self.cb_gate_type.currentText()
            gshape = self.cb_gate_shape.currentText()
            gate_curve = build_time_gate(t, self.sp_gt0.value() * 1e-9, self.sp_gt1.value() * 1e-9, gate_type=gtype, shape=gshape)  # type: ignore[arg-type]
            t_gated = apply_time_gate(
                t_ds,
                self.sp_gt0.value() * 1e-9,
                self.sp_gt1.value() * 1e-9,
                gate_type=gtype,  # type: ignore[arg-type]
                shape=gshape,  # type: ignore[arg-type]
                return_gated_S=True,
            )
            if t_gated.S is not None and row_in_sub < t_gated.S.shape[0]:
                g_ch = t_gated.get_channel_S()
                if g_ch is not None:
                    self.plot_freq.plot_curve(
                        f_ghz,
                        20.0 * np.log10(np.maximum(np.abs(g_ch[row_in_sub]), 1e-15)),
                        "|S_gated| (dB)",
                        color="#E69F00",
                        width=2.0,
                    )
            sig_plot = sig_plot * gate_curve

        ty_mode = self.cb_ty_mode.currentText()
        is_dist = ty_mode in ("TDR vs Distance (m)", "TDR Impedance Z(d) (Ohm)")
        x_axis = (0.5 * v * t) if is_dist else (t * 1e9)
        x_unit = "m" if is_dist else "ns"
        x_label = "Distance d = vt/2" if is_dist else "Time"
        self.plot_time.x_unit = x_unit

        def _fmt_y(arr: np.ndarray) -> tuple[np.ndarray, str]:
            if ty_mode == "Envelope (dB)":
                pk = max(float(np.max(np.abs(arr))), 1e-15)
                return np.clip(20.0 * np.log10(np.maximum(np.abs(arr) / pk, 1e-6)), -60.0, 0.0), "dB"
            if ty_mode == "Real RF Re{s(t)}":
                return np.real(arr), ""
            if ty_mode == "TDR Impedance Z(d) (Ohm)":
                rho = np.clip(np.real(arr), -0.98, 0.98)
                return 50.0 * (1.0 + rho) / (1.0 - rho), "Ohm"
            return np.abs(arr), ""

        y_main, y_u = _fmt_y(sig_plot)
        self.plot_time.y_unit = y_u
        if t_nowin is not None and t_nowin.time_signals is not None:
            y_ref, _ = _fmt_y(t_nowin.time_signals[row_in_sub])
            self.plot_time.plot_curve(
                x_axis, y_ref, "Unwindowed", color="#94A3B8", width=1.2, style=Qt.PenStyle.DashLine
            )
        self.plot_time.plot_curve(x_axis, y_main, "Processed s(t)", color="#009E73", width=2.0)

        if gate_curve is not None and y_main.size > 0:
            y_min, y_max = float(np.nanmin(y_main)), float(np.nanmax(y_main))
            g_scaled = y_min + gate_curve * max(y_max - y_min, 1e-6)
            self.plot_time.plot_curve(x_axis, g_scaled, "Time Gate g(t)", color="#E69F00", width=1.5, style=Qt.PenStyle.DotLine)

        # Peak + Noise-floor SNR readout
        mag = np.abs(sig_plot)
        pk_i = int(np.argmax(mag))
        tail = mag[max(0, int(0.8 * mag.size)) :]
        noise_rms = float(np.sqrt(np.mean(tail ** 2))) if tail.size else 1e-15
        snr_est = 20.0 * np.log10((float(mag[pk_i]) + 1e-15) / (noise_rms + 1e-15))
        self.lbl_dsp_metrics.setText(
            f"Peak @ t={t[pk_i]*1e9:.3f} ns (d={0.5*v*t[pk_i]*1e3:.1f} mm) | Est SNR={snr_est:.1f} dB"
        )
        self.plot_time.setTitle(f"Time Domain (Peak @ t={t[pk_i]*1e9:.3f} ns, d={0.5*v*t[pk_i]*1e3:.1f} mm)")
        self.plot_time.setLabel("bottom", x_label, units=x_unit)
        self.plot_time.setLabel("left", ty_mode, units=y_u or None)

        self._last_dsp = {
            "freq_hz": f,
            "s_raw": s_raw,
            "s_win": s_win,
            "time_s": t,
            "s_time": sig_plot,
            "params": {
                "fmin_hz": fmin,
                "fmax_hz": fmax,
                "remove_rfi": self.chk_rfi.isChecked(),
                "detrend_phase": self.chk_detrend.isChecked(),
                "delay_ps": delay_ps,
                "window": win_name,
                "beta": beta,
                "mode": mode,
                "pad_factor": pad,
                "apply_gate": self.chk_gate.isChecked(),
                "gate_type": self.cb_gate_type.currentText(),
                "gate_shape": self.cb_gate_shape.currentText(),
                "gate_start_s": self.sp_gt0.value() * 1e-9,
                "gate_stop_s": self.sp_gt1.value() * 1e-9,
                "post_dsp": post_op,
            },
        }
        if self.right_tabs.currentIndex() == 1:
            self._recompute_tf()

    def _recompute_tf(self) -> None:
        if not self._last_dsp or "s_time" not in self._last_dsp:
            return
        t = self._last_dsp["time_s"]
        sig = np.abs(self._last_dsp["s_time"])
        dt = float(t[1] - t[0]) if t.size > 1 else 1e-11
        fs = 1.0 / max(dt, 1e-15)
        mode = self.cb_tf_mode.currentText()

        if mode == "STFT Spectrogram":
            self._tf_stack.setCurrentIndex(0)
            out = compute_stft_spectrogram(sig, fs_hz=fs, nperseg=max(16, min(64, sig.size // 4)))
            pwr = 10.0 * np.log10(np.maximum(out["power"], 1e-15))
            self.img_tf.setImage(pwr.T, autoLevels=True)
            self.plot_tf_map.setTitle("STFT Power Spectrogram (dB)")
            self.plot_tf_map.setLabel("bottom", "Frame Index")
            self.plot_tf_map.setLabel("left", "Frequency Bin")
        elif mode == "CWT Scalogram (Morlet)":
            self._tf_stack.setCurrentIndex(0)
            out = compute_cwt_scalogram(sig, dt_s=dt, n_scales=32)
            sc = 10.0 * np.log10(np.maximum(out["scalogram"], 1e-15))
            self.img_tf.setImage(sc.T, autoLevels=True)
            self.plot_tf_map.setTitle("CWT Scalogram (dB)")
            self.plot_tf_map.setLabel("bottom", "Time Sample")
            self.plot_tf_map.setLabel("left", "Scale Index")
        elif mode == "Cyclostationarity Profile (#28)":
            self._tf_stack.setCurrentIndex(1)
            self.plot_tf_1d.clear_curves()
            cyc = cyclostationarity_analysis(sig[: min(512, sig.size)], fs_hz=fs, max_lag=16, n_alpha=32)
            self.plot_tf_1d.x_unit = "GHz"
            self.plot_tf_1d.y_unit = ""
            self.plot_tf_1d.setTitle("Cyclic-Domain Profile (#28)")
            self.plot_tf_1d.setLabel("bottom", "Cycle Frequency alpha", units="GHz")
            self.plot_tf_1d.setLabel("left", "Cyclic Correlation Magnitude")
            self.plot_tf_1d.plot_curve(cyc["cycle_frequencies_hz"] / 1e9, cyc["cyclic_profile"], "Cyclic Profile")
        else:
            self._tf_stack.setCurrentIndex(1)
            self.plot_tf_1d.clear_curves()
            f = self._last_dsp.get("freq_hz")
            s_raw = self._last_dsp.get("s_raw")
            if f is not None and s_raw is not None and f.size >= 2:
                gd = compute_group_delay(f, s_raw) * 1e9
                self.plot_tf_1d.x_unit = "GHz"
                self.plot_tf_1d.y_unit = "ns"
                self.plot_tf_1d.setTitle("Group Delay tau_g(f)")
                self.plot_tf_1d.setLabel("bottom", "Frequency", units="GHz")
                self.plot_tf_1d.setLabel("left", "Group Delay", units="ns")
                self.plot_tf_1d.plot_curve(f / 1e9, gd, "Group Delay")

    def _on_commit(self) -> None:
        if self.dataset is None or not self._last_dsp:
            return
        self.on_apply_to_dataset(self._last_dsp["params"])

    def _on_export_dsp_csv(self) -> None:
        if not self._last_dsp or "time_s" not in self._last_dsp:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export DSP Time & Freq Traces", "dsp_ifft_output.csv", "CSV (*.csv)")
        if not path:
            return
        t = self._last_dsp["time_s"]
        s_t = self._last_dsp["s_time"]
        df = pd.DataFrame(
            {
                "time_s": t,
                "time_ns": t * 1e9,
                "s_real": np.real(s_t),
                "s_imag": np.imag(s_t) if np.iscomplexobj(s_t) else 0.0,
                "envelope": np.abs(s_t),
            }
        )
        df.to_csv(path, index=False)
        QMessageBox.information(self, "Exported", f"Saved DSP time-domain trace to:\n{path}")
