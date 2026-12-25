"""What S11 and S21 say about an antenna or sensor: resonances, bandwidth, Q, impedance, link quality.

Definitions (Gamma = S11, reference impedance Z0):
- return loss = -20 log10 |Gamma|;  VSWR = (1 + |Gamma|) / (1 - |Gamma|);  Z = Z0 (1 + Gamma) / (1 - Gamma)
- accepted power = 1 - |Gamma|^2
- resonance = dip of |Gamma|, located between samples with a parabola through the dip
- loaded / unloaded Q from the reflection circle (Kajfez):  Gamma = (a1 t + a2) / (a3 t + 1),
  t = 2 (f - f0) / f0,  Q_L = Im a3,  circle diameter d = |a2 - a1/a3|,  kappa = d / (2 - d),  Q0 = Q_L (1 + kappa)
- Q from the matched bandwidth of an antenna (Yaghjian & Best):  Q = (s - 1) / (sqrt(s) FBW)

Dips at equal steps in frequency are not resonances: they come from a second reflection at a distance, usually
the cable or the fixture. They are recognised by their equal spacing df, which gives the round-trip delay 1/df.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import find_peaks

from mwi_lab import C0

_TINY = 1e-15


# ---------------------------------------------------------------- basic quantities
def to_db(s: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(s), _TINY))


def vswr(s11: np.ndarray) -> np.ndarray:
    """Voltage standing-wave ratio; infinite where all power (or more) comes back."""
    mag = np.abs(s11)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(mag < 1.0, (1.0 + mag) / np.maximum(1.0 - mag, _TINY), np.inf)


def input_impedance(s11: np.ndarray, z0: float = 50.0) -> np.ndarray:
    s = np.asarray(s11, dtype=np.complex128)
    gap = 1.0 - s
    return z0 * (1.0 + s) / np.where(np.abs(gap) < _TINY, _TINY, gap)


# ---------------------------------------------------------------- results
@dataclass
class QFit:
    q_loaded: float
    q_unloaded: float
    coupling: float  # kappa: 1 = critical, below 1 under-coupled, above 1 over-coupled
    error: float  # rms misfit relative to the circle's diameter


@dataclass
class Resonance:
    f0: float
    depth_db: float
    prominence_db: float
    z: complex
    vswr: float
    band: tuple[float, float] | None = None  # around this dip, below the chosen level
    band_cut: bool = False  # the band runs to the edge of the sweep, so it is wider than measured
    q_fit: QFit | None = None
    q_match: float | None = None  # from the matched bandwidth
    harmonic: str = ""

    @property
    def bandwidth(self) -> float:
        return self.band[1] - self.band[0] if self.band else float("nan")

    @property
    def fractional_bandwidth(self) -> float:
        return self.bandwidth / (0.5 * (self.band[0] + self.band[1])) if self.band else float("nan")


@dataclass
class Ripple:
    """Equally spaced dips from a second reflection."""

    spacing_hz: float
    n_dips: int

    @property
    def round_trip_s(self) -> float:
        return 1.0 / self.spacing_hz

    def length_m(self, velocity_factor: float = 0.7) -> float:
        """One-way length to the second reflection for a cable of this velocity factor."""
        return 0.5 * velocity_factor * C0 * self.round_trip_s


@dataclass
class ReflectionAnalysis:
    f: np.ndarray
    s11: np.ndarray  # as measured
    clean: np.ndarray  # with the ripple gated out, or the same as s11
    level_db: float
    z0: float
    resonances: list[Resonance] = field(default_factory=list)
    bands: list[tuple[float, float]] = field(default_factory=list)
    ripple: Ripple | None = None
    findings: list[tuple[str, str]] = field(default_factory=list)  # (good | note | warn, sentence)

    @property
    def main(self) -> Resonance | None:
        """The deepest resonance."""
        return min(self.resonances, key=lambda r: r.depth_db) if self.resonances else None

    @property
    def matched_fraction(self) -> float:
        """Share of the sweep below the chosen level."""
        return sum(b - a for a, b in self.bands) / max(float(self.f[-1] - self.f[0]), _TINY)


@dataclass
class TransmissionAnalysis:
    f: np.ndarray
    s21: np.ndarray
    peak_f: float
    peak_db: float
    median_db: float
    band: tuple[float, float]  # -3 dB around the peak
    delay_s: float  # energy-weighted group delay over the band
    path_m: float
    noise_db: float | None  # None: the sweep is too coarse to tell noise from signal
    snr_db: float | None
    notches: list[tuple[float, float]] = field(default_factory=list)  # (Hz, dB)
    findings: list[tuple[str, str]] = field(default_factory=list)


# ---------------------------------------------------------------- helpers
def _clean_input(f: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f = np.asarray(f, dtype=np.float64).ravel()
    s = np.asarray(s, dtype=np.complex128).ravel()
    if f.size != s.size:
        raise ValueError(f"{f.size} frequencies but {s.size} S-parameter samples.")
    ok = np.isfinite(f) & np.isfinite(s)
    f, s = f[ok], s[ok]
    f, first = np.unique(f, return_index=True)
    if f.size < 8:
        raise ValueError("At least 8 frequency points are needed for an S-parameter analysis.")
    return f, s[first]


def _crossing(f: np.ndarray, y: np.ndarray, a: int, b: int, level: float) -> float:
    """Frequency between samples a and b where y passes ``level``."""
    if y[a] == y[b]:
        return float(f[a])
    return float(f[a] + (level - y[a]) / (y[b] - y[a]) * (f[b] - f[a]))


def bands_below(f: np.ndarray, y_db: np.ndarray, level_db: float) -> list[tuple[float, float]]:
    """Frequency ranges where ``y_db`` stays at or below ``level_db``, with interpolated edges."""
    below = np.concatenate([[False], y_db <= level_db, [False]])
    edges = np.flatnonzero(np.diff(below.astype(int)))
    out = []
    for start, stop in zip(edges[::2], edges[1::2] - 1):
        lo = _crossing(f, y_db, start - 1, start, level_db) if start > 0 else float(f[0])
        hi = _crossing(f, y_db, stop, stop + 1, level_db) if stop < f.size - 1 else float(f[-1])
        out.append((lo, hi))
    return out


def _dip_frequency(f: np.ndarray, s: np.ndarray, i: int) -> float:
    """Dip position between samples: vertex of the parabola through |S|^2 at three samples."""
    if i == 0 or i == f.size - 1:
        return float(f[i])
    p = np.abs(s[i - 1 : i + 2]) ** 2
    curve, slope, _ = np.polyfit(f[i - 1 : i + 2] - f[i], p, 2)
    if curve <= 0:
        return float(f[i])
    return float(f[i] + np.clip(-slope / (2.0 * curve), f[i - 1] - f[i], f[i + 1] - f[i]))


def fit_q(f: np.ndarray, s11: np.ndarray, f0: float, half_width: float) -> QFit | None:
    """Loaded and unloaded Q from the reflection circle around ``f0``; None if the data is no resonance circle."""
    centre, span = float(f0), float(half_width)
    a = None
    use = np.zeros(f.size, dtype=bool)
    for _ in range(4):
        use = np.abs(f - centre) <= span
        if np.count_nonzero(use) < 7:
            return None
        t = 2.0 * (f[use] - centre) / centre
        g = s11[use]
        lhs = np.column_stack([t, np.ones_like(t), -t * g]).astype(np.complex128)
        a, *_ = np.linalg.lstsq(lhs, g, rcond=None)
        if a[2].imag <= 0:
            return None
        centre *= 1.0 - 0.5 * a[2].real / abs(a[2]) ** 2  # where |a3 t + 1| is smallest
        if not f[0] <= centre <= f[-1]:
            return None
        span = min(half_width, 1.5 * centre / a[2].imag)
    t = 2.0 * (f[use] - centre) / centre
    lhs = np.column_stack([t, np.ones_like(t), -t * s11[use]]).astype(np.complex128)
    a, *_ = np.linalg.lstsq(lhs, s11[use], rcond=None)
    q_loaded = float(a[2].imag)
    diameter = float(abs(a[1] - a[0] / a[2]))
    if q_loaded <= 0 or not 1e-3 < diameter < 1.999:
        return None
    model = (a[0] * t + a[1]) / (a[2] * t + 1.0)
    error = float(np.sqrt(np.mean(np.abs(model - s11[use]) ** 2)) / diameter)
    kappa = diameter / (2.0 - diameter)
    return QFit(q_loaded, q_loaded * (1.0 + kappa), kappa, error)


def find_ripple(f: np.ndarray, s11: np.ndarray, prominence_db: float = 1.0) -> Ripple | None:
    """Dips at equal steps over a good part of the sweep; None if there is no such pattern."""
    dips, _ = find_peaks(-to_db(s11), prominence=prominence_db)
    if dips.size < 5:
        return None
    pos = np.array([_dip_frequency(f, s11, i) for i in dips])
    steps = np.diff(pos)
    step = float(np.median(steps))
    regular = np.abs(steps - step) <= 0.18 * step
    # the longest run of regular steps
    best = run = 0
    for ok in regular:
        run = run + 1 if ok else 0
        best = max(best, run)
    if best < 4 or np.mean(regular) < 0.6:
        return None
    return Ripple(float(np.mean(steps[regular])), int(dips.size))


def gate_ripple(f: np.ndarray, s11: np.ndarray, ripple: Ripple) -> np.ndarray:
    """S11 with reflections at and beyond the ripple's delay removed (smooth gate in the time domain)."""
    grid = np.linspace(f[0], f[-1], f.size)
    s = np.interp(grid, f, s11.real) + 1j * np.interp(grid, f, s11.imag)
    n = s.size
    mirrored = np.concatenate([s, s[::-1]])  # no jump at the ends of the sweep
    delay = np.abs(np.fft.fftfreq(2 * n, d=grid[1] - grid[0]))
    cut = ripple.round_trip_s
    gate = 0.5 * (1.0 + np.cos(np.pi * np.clip((delay - 0.45 * cut) / (0.35 * cut), 0.0, 1.0)))
    out = np.fft.ifft(np.fft.fft(mirrored) * gate)[:n]
    return np.interp(f, grid, out.real) + 1j * np.interp(f, grid, out.imag)


def noise_level(s: np.ndarray) -> float | None:
    """Rms noise of a sweep from its high-order differences; None if signal and noise cannot be told apart.

    A smooth response nearly vanishes in high differences while white noise grows by a known factor, so two
    orders must give the same answer before it is believed.
    """
    if s.size < 24:
        return None
    levels = [
        float(np.sqrt(np.median(np.abs(np.diff(s, order)) ** 2) / (np.log(2.0) * gain)))
        for order, gain in ((4, 70.0), (6, 924.0))
    ]
    rest = np.diff(s, 6)
    power = float(np.sum(np.abs(rest) ** 2))
    if power <= 0.0:
        return None
    link = np.sum(rest[1:] * np.conj(rest[:-1])) / power
    if abs(link + 792.0 / 924.0) > 0.15:  # white noise gives exactly this; an under-sampled echo does not
        return None
    low, high = min(levels), max(levels)
    return levels[1] if low > 0 and high < 1.35 * low else None


# ---------------------------------------------------------------- S11
def analyze_reflection(
    freqs: np.ndarray,
    s11: np.ndarray,
    level_db: float = -10.0,
    prominence_db: float = 3.0,
    z0: float = 50.0,
    remove_ripple: bool = True,
) -> ReflectionAnalysis:
    """Resonances, matched bands, impedance and Q of one reflection sweep."""
    f, s = _clean_input(freqs, s11)
    ripple = find_ripple(f, s)
    clean = gate_ripple(f, s, ripple) if ripple is not None and remove_ripple else s
    y = to_db(clean)
    out = ReflectionAnalysis(f, s, clean, float(level_db), float(z0), ripple=ripple)
    out.bands = bands_below(f, y, level_db)

    dips, info = find_peaks(-y, prominence=prominence_db, width=2)
    for i, prom, left, right in zip(dips, info["prominences"], info["left_ips"], info["right_ips"]):
        f0 = _dip_frequency(f, clean, int(i))
        s0 = complex(np.interp(f0, f, clean.real), np.interp(f0, f, clean.imag))
        depth = min(float(y[i]), float(to_db(np.array([s0]))[0]))
        res = Resonance(
            f0=f0, depth_db=depth, prominence_db=float(prom),
            z=complex(input_impedance(np.array([s0]), z0)[0]), vswr=float(vswr(np.array([s0]))[0]),
        )
        res.band = next(((a, b) for a, b in out.bands if a <= f0 <= b), None)
        if res.band is not None:
            res.band_cut = res.band[0] <= f[0] or res.band[1] >= f[-1]
            shared = sum(1 for j in dips if res.band[0] <= f[j] <= res.band[1])
            if not res.band_cut and shared == 1:  # one resonance only, otherwise the band says nothing about its Q
                edge = 10.0 ** (level_db / 20.0)
                ratio = (1.0 + edge) / (1.0 - edge)
                q = (ratio - 1.0) / (np.sqrt(ratio) * res.fractional_bandwidth)
                res.q_match = q if q >= 2.0 else None  # the formula assumes a narrow band; Q has no meaning below that
        half = float(np.interp(right, np.arange(f.size), f) - np.interp(left, np.arange(f.size), f))
        fit = fit_q(f, clean, f0, max(half, 5.0 * float(np.median(np.diff(f)))))
        # A circle can always be drawn through a short arc: trust it only for a real, narrow resonance.
        if fit is not None and fit.error < 0.03 and fit.q_loaded > 8.0:
            res.q_fit = fit
        out.resonances.append(res)
    _name_harmonics(out.resonances)
    out.findings = _reflection_findings(out)
    return out


def _name_harmonics(res: list[Resonance]) -> None:
    """Mark dips near 2x, 3x ... the lowest one. A hint only: 3 % tolerance."""
    if len(res) < 2:
        return
    base = res[0].f0
    for r in res[1:]:
        n = round(r.f0 / base)
        if n >= 2 and abs(r.f0 / base - n) < 0.03 * n:
            r.harmonic = f"{n}×"


def _ghz(v: float) -> str:
    return f"{v / 1e9:.3f} GHz"


def _reflection_findings(a: ReflectionAnalysis) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    peak = float(np.max(np.abs(a.s11)))
    if peak > 1.02:
        out.append(("warn", f"|S11| reaches {peak:.2f}. A passive antenna cannot return more than it gets, so check the calibration."))
    if a.ripple is not None:
        r = a.ripple
        out.append((
            "warn",
            f"The dips repeat every {r.spacing_hz / 1e6:.0f} MHz. That is a standing wave from a second reflection "
            f"{r.round_trip_s * 1e9:.1f} ns away and back (about {r.length_m() * 100:.0f} cm of cable), not a row of resonances. "
            + ("It is removed before the resonances are read." if a.clean is not a.s11 else "Turn on ripple removal to see the antenna alone."),
        ))
    m = a.main
    if m is None:
        out.append(("note", "No clear resonance in this sweep."))
    else:
        lost = 100.0 * 10.0 ** (m.depth_db / 10.0)
        out.append(("good" if m.depth_db <= a.level_db else "note",
                    f"Main resonance at {_ghz(m.f0)}, {m.depth_db:.1f} dB deep: {100.0 - lost:.1f}% of the power is accepted there."))
        if m.band is not None:
            more = "at least " if m.band_cut else ""
            out.append(("good", f"Matched below {a.level_db:g} dB from {_ghz(m.band[0])} to {_ghz(m.band[1])}: "
                                f"{more}{m.bandwidth / 1e6:.0f} MHz, {100 * m.fractional_bandwidth:.0f}% bandwidth."))
        else:
            out.append(("note", f"The dip does not reach {a.level_db:g} dB, so the antenna is not matched to {a.z0:g} Ω at its resonance."))
        z = m.z
        if m.depth_db > -20.0:
            side = "inductive" if z.imag > 0 else "capacitive"
            hint = []
            if abs(z.real - a.z0) > 0.2 * a.z0:
                hint.append(f"resistance {'above' if z.real > a.z0 else 'below'} {a.z0:g} Ω")
            if abs(z.imag) > 0.15 * a.z0:
                hint.append(f"{side} by {abs(z.imag):.0f} Ω")
            if hint:
                out.append(("note", f"To match it better: impedance is {z.real:.0f} {'+' if z.imag >= 0 else '−'} j{abs(z.imag):.0f} Ω ({', '.join(hint)})."))
        if m.q_fit is not None:
            k = m.q_fit.coupling
            word = "critically coupled" if 0.9 <= k <= 1.1 else ("under-coupled" if k < 1 else "over-coupled")
            out.append(("note", f"Narrow resonator: loaded Q {m.q_fit.q_loaded:.0f}, own Q {m.q_fit.q_unloaded:.0f}, {word}."))
    if a.matched_fraction < 0.2:
        out.append(("warn", f"Only {100 * a.matched_fraction:.0f}% of the sweep is matched below {a.level_db:g} dB. Outside it most power never leaves the antenna."))
    elif a.matched_fraction > 0.6:
        out.append(("good", f"{100 * a.matched_fraction:.0f}% of the sweep is matched below {a.level_db:g} dB: good for imaging, which needs a wide band."))
    return out


# ---------------------------------------------------------------- S21
def analyze_transmission(freqs: np.ndarray, s21: np.ndarray, velocity_m_s: float = C0) -> TransmissionAnalysis:
    """Strongest band, delay, path length, notches and signal-to-noise of one transmission sweep."""
    f, s = _clean_input(freqs, s21)
    y = to_db(s)
    i = int(np.argmax(y))
    band = next(b for b in bands_below(f, -y, -(float(y[i]) - 3.0)) if b[0] <= f[i] <= b[1])
    # Group delay from the phase step between neighbours, weighted by energy, so weak noisy samples count little.
    turn = s[1:] * np.conj(s[:-1])
    steps = np.diff(f)
    delay = float(np.sum(np.abs(turn) * -np.angle(turn) / (2 * np.pi * steps)) / max(float(np.sum(np.abs(turn))), 1e-300))
    noise = noise_level(s)
    signal = float(np.sqrt(np.mean(np.abs(s) ** 2)))
    noise_db = None if noise is None else 20.0 * np.log10(max(noise, _TINY))
    snr = None
    if noise is not None:
        clean_power = max(signal**2 - noise**2, 1e-3 * noise**2)
        snr = 10.0 * np.log10(clean_power / noise**2)
    dips, _ = find_peaks(-y, prominence=10.0, width=2)
    if snr is not None and snr < 10.0:
        dips = dips[:0]  # dips of noise mean nothing
    out = TransmissionAnalysis(
        f, s, float(f[i]), float(y[i]), float(np.median(y)), band, delay, delay * velocity_m_s, noise_db, snr,
        [(_dip_frequency(f, s, int(j)), float(y[j])) for j in dips],
    )
    out.findings = _transmission_findings(out)
    return out


def _transmission_findings(a: TransmissionAnalysis) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if a.peak_db > 0.2:
        out.append(("warn", f"S21 reaches {a.peak_db:+.1f} dB. A passive link cannot amplify, so check the calibration."))
    if a.snr_db is not None and a.snr_db < 6.0:
        out.append(("warn", f"S21 is mostly noise (level {a.median_db:.0f} dB). No usable signal crosses between these antennas."))
        return out
    out.append(("good", f"Strongest transmission at {_ghz(a.peak_f)}: {a.peak_db:.1f} dB."))
    if a.snr_db is not None:
        word = "clean" if a.snr_db >= 25 else "usable, more averaging would help"
        out.append(("good" if a.snr_db >= 25 else "note", f"Signal is {a.snr_db:.0f} dB above the noise: {word}."))
    if a.delay_s > 0:
        out.append(("note", f"Average delay {a.delay_s * 1e9:.2f} ns, a path of {a.path_m * 100:.1f} cm in the current medium (cables included unless calibrated out)."))
    if a.notches:
        where = ", ".join(_ghz(x) for x, _ in a.notches[:4])
        out.append(("note", f"Deep notches at {where}: two paths cancel there, so these frequencies carry little information."))
    return out


def resonance_shift(f_ref: float, f_new: float) -> dict[str, float]:
    """Shift of a resonance and the change of effective permittivity it means (f ~ 1/sqrt(eps_eff))."""
    return {"shift_hz": f_new - f_ref, "relative": f_new / f_ref - 1.0, "eps_eff_ratio": (f_ref / f_new) ** 2}


__all__ = [
    "QFit", "ReflectionAnalysis", "Resonance", "Ripple", "TransmissionAnalysis", "analyze_reflection", "analyze_transmission",
    "bands_below", "find_ripple", "fit_q", "gate_ripple", "input_impedance", "noise_level", "resonance_shift", "to_db", "vswr",
]
