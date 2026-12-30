"""Clean and calibrate S(f) so that the time signals made from it are short, correctly placed and quiet.

- `remove_spikes`: single bad frequency points, judged against their neighbours (not against the whole band)
- `resample_trace`: new frequency grid without weakening late echoes
- `keep_delays`: everything outside the useful delays is removed (noise, late cable echoes)
- `calibrate_system`: divides out the antennas and cables, measured from the empty scan
- `common_delay`: the delay all channels share (cables, antenna feed)
- `to_harmonic_grid`: f_n = n df down to DC, which the low-pass and step (TDR) modes need
- `time_quality`: pulse width, ringing and floor, to compare before and after
- `suggest_steps`: which of these a scan needs, and why

All of them are linear in S apart from `remove_spikes`, so calibration may come before or after the subtraction
of the empty scan. What is done to S is done to the attached empty scan too, so the two stay comparable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import median_filter
from scipy.signal.windows import dpss

from mwi_lab.core.dataset import MWIDataset
from mwi_lab.preprocessing.reference import has_subtraction, measured_pairs
from mwi_lab.preprocessing.time_conversion import check_sweep

_TINY = 1e-300


# ---------------------------------------------------------------- traces [C, F]
def trace_delays(f: np.ndarray, s: np.ndarray, pad: int = 16) -> np.ndarray:
    """Arrival time of the strongest echo of each trace. The late end of the record counts as negative time."""
    df = check_sweep(f)
    s = np.atleast_2d(s)
    n = pad * f.size
    env = np.abs(np.fft.ifft(s * np.hanning(f.size + 2)[1:-1], n=n, axis=1))
    i = np.argmax(env, axis=1)
    row = np.arange(s.shape[0])
    a, b, c = env[row, i - 1], env[row, i], env[row, (i + 1) % n]
    curve = a - 2 * b + c
    shift = np.where(np.abs(curve) > _TINY, 0.5 * (a - c) / np.where(np.abs(curve) > _TINY, curve, 1.0), 0.0)
    t = (i + np.clip(shift, -0.5, 0.5)) / (n * df)
    return np.where(t > 0.9 / df, t - 1.0 / df, t)


def _turn(f: np.ndarray, tau: Any) -> np.ndarray:
    """Phase factor that moves echoes earlier by ``tau`` (one value or one per trace)."""
    return np.exp(2j * np.pi * np.atleast_1d(np.asarray(tau, dtype=np.float64))[:, None] * f[None, :])


def _jump(x: np.ndarray) -> np.ndarray:
    """Distance of each point from the cubic through its four nearest neighbours.

    The two points at each end have neighbours on one side mostly, which makes the prediction less certain; they are
    scaled so that plain noise gives the same size everywhere.
    """
    out = np.empty(x.size)
    out[2:-2] = np.abs(x[2:-2] - (4.0 * (x[1:-3] + x[3:-1]) - x[:-4] - x[4:]) / 6.0)
    for y, a, b in ((x[:5], 0, 1), (x[:-6:-1], -1, -2)):
        out[a] = abs(y[0] - (4 * y[1] - 6 * y[2] + 4 * y[3] - y[4])) * 1.394 / 8.367
        out[b] = abs(y[1] - (0.25 * y[0] + 1.5 * y[2] - y[3] + 0.25 * y[4])) * 1.394 / 2.092
    return out


def remove_spikes(f: np.ndarray, s: np.ndarray, z: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    """Replace points that jump away from their neighbours. Returns the traces and the mask of changed points.

    The bulk delay is taken out first, so the trace turns slowly and its neighbours predict each point. A strong
    or weak part of the band is not a spike: a jump counts only if it is ``z`` times the scatter around it and
    more than 5% of the level around it. The worst point is mended first, because it also spoils the prediction
    of its neighbours.
    """
    s = np.atleast_2d(np.asarray(s, dtype=np.complex128))
    out, bad = s.copy(), np.zeros(s.shape, dtype=bool)
    if f.size < 15:
        return out, bad
    index = np.arange(f.size)
    wide = min(61, (f.size - 1) // 2 * 2 - 1)
    most = max(3, f.size // 20)
    for row in np.flatnonzero(np.any(np.abs(s) > 0, axis=1)):
        turn = _turn(f, trace_delays(f, s[row]))[0]
        raw = s[row] * turn
        x = raw.copy()
        # 1.177: Rayleigh median -> sigma. The prediction adds its own noise, which the scatter contains already.
        dev = _jump(x)
        limit = np.maximum(z * median_filter(dev, size=wide, mode="nearest") / 1.177,
                           0.05 * median_filter(np.abs(x), size=min(15, wide), mode="nearest"))
        limit = np.maximum(limit, 1e-9 * np.max(np.abs(x)))
        hit = np.zeros(f.size, dtype=bool)
        while np.count_nonzero(hit) <= most:
            over = np.where(hit, 0.0, dev / limit)
            i = int(np.argmax(over))
            if over[i] <= 1.0:
                break
            hit[i] = True
            good = ~hit
            near = np.abs(index - i) <= 6
            x[hit] = CubicSpline(index[good], x[good])(index[hit])
            dev[near] = _jump(x)[near]
        if not hit.any() or np.count_nonzero(hit) > most:  # too many: a different kind of signal, not a few bad points
            continue
        for i in np.flatnonzero(hit):  # a point next to a spike may have been blamed for it: judge it again
            trial = x.copy()
            trial[i] = raw[i]
            if _jump(trial)[i] <= limit[i]:
                hit[i], x[i] = False, raw[i]
        out[row, hit] = x[hit] * np.conj(turn[hit])
        bad[row] = hit
    return out, bad


def resample_trace(f_new: np.ndarray, f: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Cubic interpolation of complex traces after taking out their delay; outside the band the edge value stays."""
    s = np.atleast_2d(np.asarray(s, dtype=np.complex128))
    if f.size < 4:
        return np.stack([np.interp(f_new, f, r.real) + 1j * np.interp(f_new, f, r.imag) for r in s])
    try:
        tau = trace_delays(f, s)
    except ValueError:  # uneven steps: a plain grid is good enough to find the delay
        even = np.linspace(f[0], f[-1], f.size)
        tau = trace_delays(even, np.stack([np.interp(even, f, r.real) + 1j * np.interp(even, f, r.imag) for r in s]))
    inside = np.clip(f_new, f[0], f[-1])
    return CubicSpline(f, s * _turn(f, tau), axis=1)(inside) * np.conj(_turn(f_new, tau))


def limit_delays(f: np.ndarray, s: np.ndarray, t_start: Any, t_stop: float, extra: int = 12) -> np.ndarray:
    """Part of each trace whose echoes arrive between ``t_start`` (one value or per trace) and ``t_start + length``.

    ``t_stop`` is the length of the interval if ``t_start`` is an array, else its end. The traces are projected on
    the sequences best concentrated in that delay interval (Slepian), which has no ringing at the band edges,
    unlike a gate in the time domain. ``extra`` sequences beyond the interval's own number make the result exact up
    to the ends of the band; fewer reject more of what lies just outside the interval.
    """
    df = check_sweep(f)
    start = np.asarray(t_start, dtype=np.float64)
    length = float(t_stop) if start.ndim else float(t_stop) - float(start)
    if length <= 0:
        raise ValueError("The delays must end later than they start.")
    nw = 0.5 * length * df * f.size
    k = int(np.ceil(2 * nw)) + extra
    if k >= 0.9 * f.size:
        return np.atleast_2d(s).copy()  # the interval is as long as the record: nothing to remove
    basis = dpss(f.size, nw, k)
    turn = _turn(f, start + 0.5 * length)
    return ((np.atleast_2d(s) * turn) @ basis.T) @ basis * np.conj(turn)


# ---------------------------------------------------------------- data sets
def _need_s(ds: MWIDataset) -> tuple[np.ndarray, np.ndarray]:
    if ds.S is None or ds.frequencies is None:
        raise ValueError("This needs S-parameters.")
    pairs = measured_pairs(ds)
    if not pairs.size:
        raise ValueError("The scan has no measured channels.")
    if not np.all(np.isfinite(ds.S[pairs[:, 0], pairs[:, 1]])):
        raise ValueError("Some S-parameters are not numbers (NaN). Remove or repair these channels first.")
    return ds.frequencies, pairs


def _apply(ds: MWIDataset, note: str, fn: Any) -> MWIDataset:
    """Run ``fn(traces)`` on S and on the empty scan."""
    _f, pairs = _need_s(ds)
    out = ds.copy()
    t, r = pairs[:, 0], pairs[:, 1]
    for name in ("S", "reference_S"):
        cube = getattr(out, name)
        if cube is not None:
            cube[t, r] = fn(cube[t, r])
    out.provenance = "derived"
    out.processing_history.append(note)
    return out


def _bistatic(ds: MWIDataset, pairs: np.ndarray) -> np.ndarray:
    """Straight Tx-Rx distance per pair."""
    pos = ds.antenna_positions
    assert pos is not None
    return np.linalg.norm(pos[pairs[:, 0]] - pos[pairs[:, 1]], axis=1)


def useful_delays(ds: MWIDataset) -> tuple[float, float]:
    """Delays that can hold an echo from inside the array: from just before the first arrival to the longest path."""
    f, pairs = _need_s(ds)
    df = check_sweep(f)
    band = float(f[-1] - f[0])
    raw = ds.reference_S if ds.reference_S is not None else ds.S
    assert raw is not None
    s = raw[pairs[:, 0], pairs[:, 1]]
    record = 1.0 / df
    if ds.antenna_positions is not None and len(ds.antenna_positions) > pairs.max():
        pos = ds.antenna_positions
        size = float(np.max(np.linalg.norm(pos[:, None] - pos[None], axis=2)))
        offset = common_delay(ds)[0] if np.any(pairs[:, 0] != pairs[:, 1]) else 0.0
        first = offset if np.isfinite(offset) else 0.0
        start, stop = first - 4.0 / band, first + 2.5 * size / ds.propagation_velocity + 10.0 / band
    else:  # unknown geometry: the part of the average echo profile that rises above its floor
        n = 4 * f.size
        power = np.mean(np.abs(np.fft.ifft(s * np.hanning(f.size + 2)[1:-1], n=n, axis=1)) ** 2, axis=0)
        t = np.arange(n) / (n * df)
        above = t[power > max(20.0 * float(np.median(power)), 1e-5 * float(power.max()))]
        above = above[above < 0.9 * record]
        start, stop = float(above.min()) - 4.0 / band, float(above.max()) + 10.0 / band
    return start, min(stop, start + record)


def keep_delays(ds: MWIDataset, t_start_s: float | None = None, t_stop_s: float | None = None) -> MWIDataset:
    """Remove everything outside a delay interval from S(f); None picks the interval from the scan."""
    f, _pairs = _need_s(ds)
    auto = useful_delays(ds) if t_start_s is None or t_stop_s is None else (0.0, 0.0)
    a = auto[0] if t_start_s is None else float(t_start_s)
    b = auto[1] if t_stop_s is None else float(t_stop_s)
    return _apply(ds, f"keep_delays([{a * 1e9:.2f}, {b * 1e9:.2f}] ns)", lambda s: limit_delays(f, s, a, b))


def common_delay(ds: MWIDataset) -> tuple[float, float]:
    """Delay shared by all channels and its scatter, from the direct signal between the antennas (NaN if unknown)."""
    f, pairs = _need_s(ds)
    raw = ds.reference_S if ds.reference_S is not None else (None if has_subtraction(ds) else ds.S)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    if raw is None or ds.antenna_positions is None or pairs.shape[0] < 3 or len(ds.antenna_positions) <= pairs.max():
        return float("nan"), float("nan")
    extra = trace_delays(f, raw[pairs[:, 0], pairs[:, 1]]) - _bistatic(ds, pairs) / ds.propagation_velocity
    mid = float(np.median(extra))
    return mid, float(1.4826 * np.median(np.abs(extra - mid)))


CAL_MODES = ("antenna", "pair", "common")


def calibrate_system(ds: MWIDataset, mode: str = "antenna", gate_ns: float = 4.0, noise_db: float = -25.0) -> MWIDataset:
    """Divide out antennas and cables, measured from the direct signals of the empty scan.

    For each pair the empty scan is compared with a free wave exp(-jkd)/d over the known distance d; what is left
    is the response of transmitter, receiver and cables. ``mode``:
    - ``antenna``: one shared response, plus a gain and a delay for every antenna. Averages over all pairs.
    - ``pair``: each pair gets its own response. Corrects more, but needs a clean direct signal in every pair.
    - ``common``: one response for all.
    ``gate_ns`` is how long the antennas may ring; later signals in the empty scan are reflections, not
    antenna. Reflections that differ from pair to pair also average out, except in ``pair`` mode.
    Where the antennas are weaker than ``noise_db`` below their best, noise is not raised (Wiener inverse).

    The direct signal leaves an antenna in another direction than the signal to the object, so the pattern of the
    antennas is corrected only as far as it is the same in both directions.
    """
    if mode not in CAL_MODES:
        raise ValueError(f"Unknown calibration mode: {mode}")
    if ds.reference_S is None:
        raise ValueError("Attach an empty scan first: the antennas are measured from its direct signals.")
    if ds.antenna_positions is None:
        raise ValueError("Set the antenna positions first: the calibration needs the true distances.")
    if any(h.startswith("calibrate_system") for h in ds.processing_history):
        raise ValueError("The antennas and cables are already calibrated.")
    f, pairs = _need_s(ds)
    if len(ds.antenna_positions) <= pairs.max():
        raise ValueError("There are fewer antenna positions than antennas in the scan.")
    direct = pairs[pairs[:, 0] != pairs[:, 1]]
    direct = direct[np.any(np.abs(ds.reference_S[direct[:, 0], direct[:, 1]]) > 0, axis=1)]
    if direct.shape[0] < 3:
        raise ValueError("The calibration needs direct signals between at least 3 antenna pairs.")
    d = np.maximum(_bistatic(ds, direct), 1e-3)
    free = ds.reference_S[direct[:, 0], direct[:, 1]] * d[:, None] * _turn(f, d / ds.propagation_velocity)
    tau = trace_delays(f, free)
    ring = float(gate_ns) * 1e-9
    lead = 3.0 / float(f[-1] - f[0])
    response = limit_delays(f, free, tau - lead, lead + ring, extra=6)

    # Gains and delays that belong to the antennas: log|R_ij| = t_i + r_j, tau_ij = u_i + w_j.
    n = int(max(pairs.max() + 1, len(ds.antenna_positions)))
    rms = np.sqrt(np.mean(np.abs(response) ** 2, axis=1))
    level = np.log(np.maximum(rms, _TINY))
    design = np.zeros((direct.shape[0], 2 * n))
    design[np.arange(direct.shape[0]), direct[:, 0]] = 1.0
    design[np.arange(direct.shape[0]), n + direct[:, 1]] = 1.0
    per_antenna = mode != "common" and direct.shape[0] >= 2 * np.unique(direct).size
    if per_antenna:
        weight = _robust_weights(design, tau)
        base = float(np.median(tau))
        gain = np.linalg.lstsq(design * weight[:, None], level * weight, rcond=None)[0]
        late = np.linalg.lstsq(design * weight[:, None], (tau - base) * weight, rcond=None)[0]
    else:
        base = float(np.median(tau))
        gain = np.concatenate([np.full(n, float(np.median(level))), np.zeros(n)])
        late = np.zeros(2 * n)
    fit_level, fit_tau = design @ gain, base + design @ late
    aligned = response * _turn(f, fit_tau) / np.exp(fit_level)[:, None]
    shape = np.median(aligned.real, axis=0) + 1j * np.median(aligned.imag, axis=0)

    # Response of every measured pair, also of Tx = Rx, which has no direct signal of its own.
    t, r = pairs[:, 0], pairs[:, 1]
    h = shape[None, :] * np.exp(gain[t] + gain[n + r])[:, None] * np.conj(_turn(f, base + late[t] + late[n + r]))
    if mode == "pair":
        own = {(int(a), int(b)): i for i, (a, b) in enumerate(direct)}
        for row, (a, b) in enumerate(pairs):
            if (int(a), int(b)) in own:
                h[row] = response[own[(int(a), int(b))]]
    power = np.abs(h) ** 2
    inverse = np.conj(h) / (power + 10.0 ** (noise_db / 10.0) * np.max(power, axis=1, keepdims=True))

    cube = ds.S[t, r]
    scale = np.linalg.norm(cube) / max(float(np.linalg.norm(cube * inverse)), _TINY)  # keep the overall level
    out = _apply(ds, f"calibrate_system({mode}, ring={gate_ns:g} ns, noise={noise_db:g} dB)", lambda s: s * inverse * scale)
    misfit = tau - fit_tau
    pair_delay = base + late[direct[:, 0]] + late[n + direct[:, 1]]
    report = {
        "mode": mode if per_antenna or mode != "antenna" else "common", "pairs": int(direct.shape[0]), "delay_s": float(np.median(tau)),
        "delay_spread_s": float(np.ptp(pair_delay)),
        "gain_spread_db": float(20 / np.log(10) * np.ptp(fit_level)),
        "misfit_s": float(1.4826 * np.median(np.abs(misfit - np.median(misfit)))), "warnings": [],
    }
    if mode == "antenna" and not per_antenna:
        report["warnings"].append("Too few pairs to separate the antennas, so all share one correction.")
    if report["misfit_s"] > 0.25 / float(np.mean(f)):  # more than a quarter period
        report["warnings"].append(
            f"The direct signals do not match the antenna distances ({report['misfit_s'] * 1e12:.0f} ps off). Check the positions, "
            "the Tx/Rx mapping and the medium."
        )
    out.metadata = {**out.metadata, "system_calibration": report}
    out.calibration_status = "antenna_and_cable_response"
    return out


def _robust_weights(design: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Weights that ignore pairs whose direct signal was not the strongest one."""
    w = np.ones(y.size)
    for _ in range(6):
        fit = design @ np.linalg.lstsq(design * w[:, None], (y - np.median(y)) * w, rcond=None)[0] + np.median(y)
        res = np.abs(y - fit)
        s = max(1.4826 * float(np.median(res)), 1e-15)
        w = np.sqrt(1.0 / np.maximum(1.0, res / (2.0 * s)))
    return w


def to_harmonic_grid(ds: MWIDataset) -> MWIDataset:
    """Frequencies f_n = n df from DC on. The missing low end is predicted from the measured part.

    Linear prediction continues a sum of echoes. It is only believable over a short gap, so more than a quarter of
    the sweep is refused.
    """
    f, pairs = _need_s(ds)
    df = check_sweep(f)
    if f[-1] < f[0]:
        raise ValueError("The sweep runs downwards: use Even frequency steps first.")
    n0, n1 = int(np.ceil(f[0] / df - 1e-6)), int(np.floor(f[-1] / df + 1e-6))
    grid = np.arange(n0, n1 + 1) * df
    if n0 > 0.25 * grid.size:
        raise ValueError(f"The sweep starts at {f[0] / 1e9:.2f} GHz, too far from zero to predict the missing part.")

    def extend(s: np.ndarray) -> np.ndarray:
        s = resample_trace(grid, f, s)
        if n0 == 0:
            return s
        order = min(grid.size // 3, 120)
        out = np.zeros((s.shape[0], n1 + 1), dtype=np.complex128)
        out[:, n0:] = s
        rows = np.arange(grid.size - order)
        for i, x in enumerate(s):
            if not np.any(x):
                continue
            a = np.stack([x[rows + 1 + k] for k in range(order)], axis=1)  # x[n] from the points above it
            gram = a.conj().T @ a
            gram[np.diag_indices(order)] += 1e-6 * np.trace(gram).real / order
            c = np.linalg.solve(gram, a.conj().T @ x[rows])
            limit = 1.5 * float(np.max(np.abs(x)))
            for m in range(n0 - 1, -1, -1):
                v = out[i, m + 1 : m + 1 + order] @ c
                out[i, m] = v if abs(v) <= limit else v * limit / abs(v)
            out[i, 0] = out[i, 0].real
        return out

    out = ds.copy()
    out.frequencies = np.arange(n1 + 1) * df
    t, r = pairs[:, 0], pairs[:, 1]
    for name in ("S", "reference_S"):
        cube = getattr(ds, name)
        if cube is not None:
            new = np.zeros((*cube.shape[:2], n1 + 1), dtype=np.complex128)
            new[t, r] = extend(cube[t, r])
            setattr(out, name, new)
    out.provenance = "derived"
    out.processing_history.append(f"to_harmonic_grid(predicted={n0})")
    return out


# ---------------------------------------------------------------- judging and suggesting
@dataclass
class TimeQuality:
    """Medians over the channels, for a Hann window."""

    pulse_s: float  # -3 dB width of the strongest echo
    ringing_s: float  # from the strongest echo until the trace stays 20 dB below it
    floor_db: float  # median level of the last half of the record, against the strongest echo
    arrival_s: float

    def resolution_m(self, velocity: float) -> float:
        return 0.5 * velocity * self.pulse_s


def time_traces(f: np.ndarray, s: np.ndarray, pad: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Echo envelopes on t = 0 ... 1/df, Hann window."""
    df = check_sweep(f)
    n = pad * f.size
    return np.arange(n) / (n * df), np.abs(np.fft.ifft(np.atleast_2d(s) * np.hanning(f.size + 2)[1:-1], n=n, axis=1)) * pad


def time_quality(ds: MWIDataset, use_empty: bool = False) -> TimeQuality:
    f, pairs = _need_s(ds)
    cube = ds.reference_S if use_empty and ds.reference_S is not None else ds.S
    assert cube is not None
    t, env = time_traces(f, cube[pairs[:, 0], pairs[:, 1]])
    n = t.size
    rows = []
    for e in env:
        i = int(np.argmax(e))
        if e[i] <= 0:
            continue
        x = np.roll(e, n // 4 - i) / e[i]  # strongest echo at a quarter of the record
        c = n // 4
        a = c
        while a > 0 and x[a - 1] >= 2**-0.5:
            a -= 1
        b = c
        while b < n - 1 and x[b + 1] >= 2**-0.5:
            b += 1
        left = a - (x[a] - 2**-0.5) / max(x[a] - x[a - 1], 1e-12)
        right = b + (x[b] - 2**-0.5) / max(x[b] - x[min(b + 1, n - 1)], 1e-12)
        loud = np.flatnonzero(x[c : 3 * n // 4] > 0.1)
        rows.append((right - left, loud[-1] if loud.size else 0, 20 * np.log10(np.median(x[n // 2 :]) + 1e-12), i))
    if not rows:
        raise ValueError("The scan has no signal.")
    m = np.median(np.asarray(rows, dtype=np.float64), axis=0)
    dt = float(t[1])
    return TimeQuality(m[0] * dt, m[1] * dt, float(m[2]), m[3] * dt)


def usable_band(ds: MWIDataset) -> tuple[float, float, str]:
    """Longest part of the sweep where the antennas accept power and the signal is above the noise."""
    from mwi_lab.physics.sparam_analysis import noise_level

    f, pairs = _need_s(ds)
    ok = np.ones(f.size, dtype=bool)
    why = []
    s11 = (ds.metadata or {}).get("S11_matrix")
    if s11 is not None and np.shape(s11)[-1] == f.size:
        refl = np.abs(np.asarray(s11)[pairs[:, 0], pairs[:, 1]])
        refl = refl[np.any(refl > 0, axis=1)]
        if refl.size:
            accepts = np.median(refl, axis=0) < 2**-0.5
            if not accepts.all():
                why.append("the antennas reflect more than half of the power")
            ok &= accepts
    s = ds.S[pairs[:, 0], pairs[:, 1]]  # type: ignore[index]
    noise = [noise_level(x) for x in s]
    if any(v is not None for v in noise):
        known = np.array([v is not None for v in noise])
        level = np.abs(s[known]) / np.array([v for v in noise if v is not None])[:, None]
        clear = median_filter(np.median(level, axis=0), size=max(5, f.size // 50), mode="nearest") > 3.2  # 10 dB
        if not clear.all():
            why.append("the signal is within 10 dB of the noise")
        ok &= clear
    ok = median_filter(ok.astype(np.uint8), size=2 * (f.size // 60) + 1, mode="nearest") > 0  # ignore short breaks
    edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(int), [0]])))
    if not edges.size:
        return float(f[0]), float(f[-1]), ""
    k = int(np.argmax(edges[1::2] - edges[::2]))
    return float(f[edges[2 * k]]), float(f[edges[2 * k + 1] - 1]), " and ".join(why)


@dataclass
class Suggestion:
    op: str  # recipe operation
    title: str
    reason: str
    params: dict[str, Any] = field(default_factory=dict)
    on: bool = True
    possible: bool = True


def suggest_steps(ds: MWIDataset) -> list[Suggestion]:
    """The cleaning and calibration this scan needs, in order, with the reason for each."""
    f, pairs = _need_s(ds)
    done = " ".join(ds.processing_history)
    out: list[Suggestion] = []
    even = True
    try:
        check_sweep(f)
    except ValueError:
        even = False
    if not even or f[-1] < f[0]:
        out.append(Suggestion("resample", "Even frequency steps", "The steps are uneven or run downwards. The time conversion needs an even upward sweep."))
        if not even:
            return out  # everything else needs the even grid: ask again afterwards
        f = f[::-1]
        ds = _flip(ds)
    s = ds.S[pairs[:, 0], pairs[:, 1]]  # type: ignore[index]
    n_bad = int(np.count_nonzero(remove_spikes(f, s)[1]))
    share = n_bad / s.size
    out.append(Suggestion("outliers", "Remove spikes", f"{n_bad} points ({100 * share:.2f}%) jump away from their neighbours." if n_bad else "No spikes found.", on=share > 3e-4))

    lo, hi, why = usable_band(ds)
    cut = 1.0 - (hi - lo) / float(f[-1] - f[0])
    if 0.03 < cut < 0.8:
        out.append(Suggestion("crop", "Use the good part of the band", f"Outside {lo / 1e9:.2f} to {hi / 1e9:.2f} GHz {why}. A narrower band also makes pulses wider, so compare.",
                              {"f_min_ghz": round(lo / 1e9, 4), "f_max_ghz": round(hi / 1e9, 4)}, on=cut < 0.25))

    ready = ds.reference_S is not None and ds.antenna_positions is not None and "calibrate_system" not in done
    missing = [] if ds.reference_S is not None else ["an empty scan"]
    if ds.antenna_positions is None:
        missing.append("the antenna positions")
    offset, scatter = common_delay(ds)
    if ready:
        try:
            report = calibrate_system(ds).metadata["system_calibration"]
            text = (f"Antennas and cables add {report['delay_s'] * 1e9:.2f} ns and differ by up to {report['delay_spread_s'] * 1e12:.0f} ps "
                    f"and {report['gain_spread_db']:.1f} dB. Measured from {report['pairs']} direct signals of the empty scan.")
            out.append(Suggestion("system_cal", "Calibrate antennas and cables", " ".join([text, *report["warnings"]]), on=not report["warnings"]))
        except ValueError as exc:
            out.append(Suggestion("system_cal", "Calibrate antennas and cables", str(exc), on=False, possible=False))
    elif "calibrate_system" in done:
        out.append(Suggestion("system_cal", "Calibrate antennas and cables", "Already done.", on=False, possible=False))
    else:
        out.append(Suggestion("system_cal", "Calibrate antennas and cables", f"Needs {' and '.join(missing)}. It gives the largest gain in the time domain.",
                              on=False, possible=False))
        if np.isfinite(offset) and "reference_plane_extension" not in done:
            worth = abs(offset) > 30e-12 and scatter < 0.25 / float(np.mean(f)) and abs(offset) > 2 * scatter
            out.append(Suggestion("ref_plane", "Remove the common cable delay",
                                  f"Direct signals arrive {offset * 1e12:.0f} ps later than the distances say (scatter {scatter * 1e12:.0f} ps).",
                                  {"delay_ps": round(offset * 1e12, 1)}, on=worth))

    if "keep_delays" not in done:
        a, b = useful_delays(ds)
        record = (f.size - 1) / float(f[-1] - f[0])
        gain = 10 * np.log10(record / max(b - a, 1e-15))
        out.append(Suggestion("keep_delays", "Keep only possible echoes",
                              f"The sweep covers {record * 1e9:.0f} ns, but echoes from the object arrive between {a * 1e9:.1f} and {b * 1e9:.1f} ns. "
                              f"Removing the rest lowers the noise in S(f) by about {max(gain, 0):.0f} dB. Noise that arrives together with the echoes stays.",
                              on=bool(gain > 1.0), possible=bool(gain > 1.0)))
    return out


def _flip(ds: MWIDataset) -> MWIDataset:
    out = ds.copy()
    out.frequencies = ds.frequencies[::-1].copy()  # type: ignore[index]
    out.S = ds.S[..., ::-1].copy()  # type: ignore[index]
    if ds.reference_S is not None:
        out.reference_S = ds.reference_S[..., ::-1].copy()
    return out


__all__ = [
    "CAL_MODES", "Suggestion", "TimeQuality", "calibrate_system", "common_delay", "keep_delays", "limit_delays", "remove_spikes",
    "resample_trace", "suggest_steps", "time_quality", "time_traces", "to_harmonic_grid", "trace_delays", "usable_band", "useful_delays",
]
