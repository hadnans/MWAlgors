"""Suite status bar (GUI Redesign Phase 8): state LED, dataset pill, cursor,
backend, optional libraries and a task progress bar showing the real percentage."""

from __future__ import annotations

from PySide6.QtWidgets import QLabel, QProgressBar, QStatusBar, QWidget

from mwi_lab import HAS_TORCH, HAS_XGBOOST

LED_STATES = ("ready", "busy", "error")


def detect_backend() -> str:
    """'CUDA' when torch sees a GPU, else 'CPU'."""
    if HAS_TORCH:
        try:
            import torch

            if torch.cuda.is_available():
                return "CUDA"
        except Exception:  # noqa: BLE001
            pass
    return "CPU"


class SuiteStatusBar(QStatusBar):
    """Keeps the historical attribute names (`lbl_status_msg`, `lbl_sb_*`, `progress_bar`)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.led = QLabel()
        self.led.setObjectName("StatusLed")
        self.led.setProperty("role", "led")
        self.led.setFixedSize(12, 12)
        self.set_state("ready")

        self.lbl_status_msg = QLabel("Ready")
        self.lbl_status_msg.setProperty("role", "muted")

        def pill(text: str) -> QLabel:
            lbl = QLabel(text)
            lbl.setProperty("role", "status_pill")
            return lbl

        self.lbl_sb_cursor = pill("Cursor: -")
        self.lbl_sb_dataset = pill("Dataset: None")
        self.lbl_sb_ports = pill("Channels: - | Pts: -")
        self.lbl_sb_freq = pill("Freq: -")
        self.lbl_sb_compute = pill(f"Compute: {detect_backend()}")
        self.lbl_sb_ml = pill(f"PyTorch: {'Yes' if HAS_TORCH else 'No'} | XGBoost: {'Yes' if HAS_XGBOOST else 'No'}")

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("%p%")
        self.progress_bar.setVisible(False)
        self.progress_bar.setFixedWidth(150)

        self.addWidget(self.led)
        self.addWidget(self.lbl_status_msg, 1)
        self.addPermanentWidget(self.progress_bar)
        for w in (self.lbl_sb_cursor, self.lbl_sb_dataset, self.lbl_sb_ports,
                  self.lbl_sb_freq, self.lbl_sb_compute):
            self.addPermanentWidget(w)
        self.lbl_sb_ml.setParent(self)
        self.lbl_sb_ml.hide()  # optional packages are listed under About

    def set_state(self, state: str) -> None:
        """LED: ready (green) / busy (amber) / error (red); styled by the theme."""
        if state not in LED_STATES:
            state = "ready"
        self.led.setProperty("state", state)
        self.led.setToolTip(state.capitalize())
        style = self.led.style()
        style.unpolish(self.led)
        style.polish(self.led)

    def set_progress(self, percent: int) -> None:
        self.progress_bar.setValue(max(0, min(100, int(percent))))
