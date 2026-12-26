"""Two-handle frequency bar: which part of the measured band the image is made from."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QCheckBox, QDoubleSpinBox, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

MIN_POINTS = 8


class RangeSlider(QWidget):
    """Handles at fractions lo < hi of the bar; drag a handle, or the middle to move both."""

    moved = Signal(float, float)
    released = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.lo, self.hi = 0.0, 1.0
        self.min_gap = 0.02
        self._drag: Optional[str] = None
        self._grab = (0.0, 0.0, 0.0)
        self.setMinimumSize(160, 24)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_values(self, lo: float, hi: float) -> None:
        self.lo, self.hi = lo, hi
        self.update()

    def _frac(self, x: float) -> float:
        return (x - 9.0) / max(self.width() - 18.0, 1.0)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pal = self.palette()
        w, y = self.width() - 18.0, self.height() / 2.0
        x0, x1 = 9.0 + self.lo * w, 9.0 + self.hi * w
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(pal.mid())
        p.drawRoundedRect(QRectF(9.0, y - 3, w, 6), 3, 3)
        p.setBrush(pal.highlight() if self.isEnabled() else pal.mid())
        p.drawRect(QRectF(x0, y - 3, x1 - x0, 6))
        for x in (x0, x1):
            p.drawEllipse(QRectF(x - 8, y - 8, 16, 16))

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            return
        v = self._frac(event.position().x())
        reach = 12.0 / max(self.width() - 18.0, 1.0)
        if self.lo + reach < v < self.hi - reach and (self.lo > 0 or self.hi < 1):
            self._drag = "both"
        else:
            self._drag = "lo" if abs(v - self.lo) < abs(v - self.hi) else "hi"
        self._grab = (v, self.lo, self.hi)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag is None:
            return
        v = self._frac(event.position().x())
        if self._drag == "lo":
            self.lo = min(max(v, 0.0), self.hi - self.min_gap)
        elif self._drag == "hi":
            self.hi = max(min(v, 1.0), self.lo + self.min_gap)
        else:
            v0, lo, hi = self._grab
            d = min(max(v - v0, -lo), 1.0 - hi)
            self.lo, self.hi = lo + d, hi + d
        self.update()
        self.moved.emit(self.lo, self.hi)

    def mouseReleaseEvent(self, _event) -> None:  # noqa: N802
        if self._drag is not None:
            self._drag = None
            self.released.emit()


class BandwidthBar(QFrame):
    """Bar + exact values. ``band()`` is None while the whole measured band is used."""

    band_changed = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("run_bar")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self._f: Optional[np.ndarray] = None
        self._v = 3e8
        self.slider = RangeSlider()
        self.slider.setToolTip("Drag an end to change the band, or the middle to slide it.")
        self.sp_lo, self.sp_hi = QDoubleSpinBox(), QDoubleSpinBox()
        for sp, name in ((self.sp_lo, "Lowest frequency"), (self.sp_hi, "Highest frequency")):
            sp.setDecimals(3)
            sp.setSingleStep(0.1)
            sp.setSuffix(" GHz")
            sp.setKeyboardTracking(False)
            sp.setAccessibleName(name)
            sp.setToolTip(name + " used for the image.")
            sp.valueChanged.connect(self._from_spins)
        self.btn_full = QPushButton("Full band")
        self.btn_full.clicked.connect(self.reset)
        self.chk_live = QCheckBox("Update image")
        self.chk_live.setChecked(True)
        self.chk_live.setToolTip("After a first image exists, run the algorithm again when the band changes.")
        self.chk_dispersion = QCheckBox("Correct dispersion")
        self.chk_dispersion.toggled.connect(self.band_changed)
        self.lbl = QLabel("")
        self.lbl.setProperty("role", "muted")
        self.lbl.setWordWrap(True)
        self.setToolTip("Frequencies used by Run for imaging algorithms. The loaded data is not changed.")
        row, ends, more = QHBoxLayout(), QHBoxLayout(), QHBoxLayout()  # short rows: it stands in a narrow column
        row.addWidget(QLabel("Bandwidth"))
        row.addWidget(self.slider, 1)
        ends.addWidget(self.sp_lo, 1)
        ends.addWidget(self.sp_hi, 1)
        more.addWidget(self.btn_full)
        more.addWidget(self.chk_live)
        more.addStretch(1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 4, 8, 4)
        lay.setSpacing(2)
        lay.addLayout(row)
        lay.addLayout(ends)
        lay.addLayout(more)
        low = QHBoxLayout()
        low.addWidget(self.lbl, 1)
        low.addWidget(self.chk_dispersion)
        lay.addLayout(low)
        self.slider.moved.connect(self._from_slider)
        self.slider.released.connect(self.band_changed)
        self.set_data(None)
        self.set_dispersion("", "Load a dataset first.")

    def set_data(self, f: Optional[np.ndarray], velocity: float = 3e8) -> None:
        """Follow the dataset. The chosen band is kept while the measured band stays the same."""
        self._v = velocity
        ok = f is not None and f.size > MIN_POINTS and float(np.ptp(f)) > 0
        self.setEnabled(ok)
        if not ok:
            self._f = None
            self.lbl.setText(
                "Load a frequency sweep to choose the bandwidth." if f is None
                else f"This sweep has only {f.size} frequency points, too few to narrow."
            )
            return
        assert f is not None
        f = np.sort(f)
        same = self._f is not None and self._f.size == f.size and np.allclose(self._f, f)
        self._f = f
        self.slider.min_gap = min(1.0, MIN_POINTS / (f.size - 1))
        if same:
            self._describe()
        else:
            self._set(0.0, 1.0)

    def set_dispersion(self, medium: str, problem: str) -> None:
        """Offer the correction with ``medium``, or say in the tooltip why it is not available."""
        self.chk_dispersion.setEnabled(not problem)
        self.chk_dispersion.setText(f"Correct dispersion ({medium})" if medium else "Correct dispersion")
        self.chk_dispersion.setToolTip(problem or (
            "Before every imaging algorithm, undo the frequency-dependent delay and loss of this medium. "
            "The loaded data is not changed. The loss limit is \"Max loss gain\" in Tissue & Physics."))

    def dispersion_on(self) -> bool:
        return self.chk_dispersion.isChecked() and self.chk_dispersion.isEnabled()

    def band(self) -> Optional[tuple[float, float]]:
        if self._f is None or (self.slider.lo <= 1e-9 and self.slider.hi >= 1 - 1e-9):
            return None
        f0, span = self._f[0], self._f[-1] - self._f[0]
        return float(f0 + self.slider.lo * span), float(f0 + self.slider.hi * span)

    def set_band(self, lo_hz: float, hi_hz: float) -> None:
        if self._f is None:
            return
        f0, span = self._f[0], self._f[-1] - self._f[0]
        gap = self.slider.min_gap
        lo = min(max((lo_hz - f0) / span, 0.0), 1.0 - gap)
        self._set(lo, max(min((hi_hz - f0) / span, 1.0), lo + gap))

    def reset(self) -> None:
        changed = self.band() is not None
        self._set(0.0, 1.0)
        if changed:
            self.band_changed.emit()

    def _set(self, lo: float, hi: float) -> None:
        self.slider.set_values(lo, hi)
        assert self._f is not None
        f0, f1 = self._f[0] / 1e9, self._f[-1] / 1e9
        for sp, frac in ((self.sp_lo, lo), (self.sp_hi, hi)):
            sp.blockSignals(True)
            sp.setRange(f0, f1)
            sp.setValue(f0 + frac * (f1 - f0))
            sp.blockSignals(False)
        self._describe()

    def _from_slider(self, lo: float, hi: float) -> None:
        self._set(lo, hi)

    def _from_spins(self) -> None:
        self.set_band(self.sp_lo.value() * 1e9, self.sp_hi.value() * 1e9)
        self.band_changed.emit()

    def _describe(self) -> None:
        assert self._f is not None
        lo, hi = self.band() or (float(self._f[0]), float(self._f[-1]))
        n = int(np.count_nonzero((self._f >= lo) & (self._f <= hi)))
        self.lbl.setText(
            f"{(hi - lo) / 1e9:.2f} GHz wide, {n} of {self._f.size} points. "
            f"Range resolution about {self._v / (2 * (hi - lo)) * 1e3:.1f} mm in the background medium."
        )
