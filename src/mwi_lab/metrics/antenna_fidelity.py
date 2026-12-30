"""Compare the antennas of a scan or of single-antenna files (Qt-free). Antenna numbers count from 0 inside."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import skrf as rf
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import nnls
from scipy.spatial.distance import squareform

from mwi_lab.metrics.fidelity import delay_spread, fidelity_matrix, spectral_fidelity
from mwi_lab.preprocessing.frequency import build_spectral_window


CLEAR_DB = 8.0                    # first wave must be this much stronger than all the rest


@dataclass
class AntennaFidelity:
    kind: str                     # "transmission" or "reflection"
    labels: list
    pairs: np.ndarray             # (curves, 2) antenna numbers from 0
    matrix: np.ndarray            # F of every curve with every curve
    to_typical: np.ndarray        # F with the most typical curve at the same distance (nan: too few)
    to_ideal: np.ndarray          # F with a perfect pulse
    delay_std_s: np.ndarray
    antenna_score: np.ndarray     # one value per antenna (nan: cannot be told)
    families: np.ndarray          # family number per curve, from 1
    notes: list = field(default_factory=list)
    spectra: np.ndarray = None    # the curves that were compared, (curves, frequencies)
    freqs: np.ndarray = None


def find_families(matrix, limit=0.08):
    """Curves whose average difference 1 - F stays below the limit belong to one family."""
    d = 1 - (matrix + matrix.T) / 2
    np.fill_diagonal(d, 0.0)
    found = fcluster(linkage(squareform(np.maximum(d, 0), checks=False), "average"), limit, "distance")
    _, first, member = np.unique(found, return_index=True, return_inverse=True)
    return np.argsort(np.argsort(first))[member] + 1      # family 1 holds the first curve


def keep_first_wave(X, f, width=1.0e-9):
    """Keep only the time around each curve's strongest arrival (echoes from walls go out)."""
    n = 8 * f.size
    t = np.arange(n) / (n * (f[1] - f[0]))
    w = np.hanning(f.size + 2)[1:-1]
    t0 = t[np.argmax(np.abs(np.fft.ifft(X * w, n, axis=1)), axis=1)]
    span = 1 / (f[1] - f[0])
    d = np.abs((t[None] - t0[:, None] + span / 2) % span - span / 2)
    g = np.where(d < width / 2, 1.0, np.where(d < width, 0.5 * (1 + np.cos(np.pi * (d - width / 2) / (width / 2))), 0.0))
    return np.fft.fft(np.fft.ifft(X, n, axis=1) * g, axis=1)[:, :f.size]


def _reflections(ds, S):
    found = {}
    for i in range(min(S.shape[:2])):
        if np.any(np.abs(S[i, i]) > 0):
            found.setdefault(i, []).append(S[i, i])
    if not found:                                   # two-port files keep S11 and S22 beside the scan
        for key, side in (("S11_matrix", 0), ("S22_matrix", 1)):
            m = ds.metadata.get(key)
            if m is not None:
                for i, j in np.argwhere(np.any(np.abs(m) > 0, axis=2)):
                    if side == 0 or i != j:
                        found.setdefault(int((i, j)[side]), []).append(m[i, j])
    if not found:
        raise ValueError("No reflections (S11 or S22) in this scan.")
    ants = sorted(found)
    return np.array([np.mean(found[a], axis=0) for a in ants]), np.array([(a, a) for a in ants]), [f"Antenna {a + 1}" for a in ants]


def compare_antennas(ds, kind="transmission", window="hann", gate=True):
    if ds.S is None or ds.frequencies is None or ds.frequencies.size < 8:
        raise ValueError("The antenna comparison needs S-parameters with at least 8 frequencies.")
    f = ds.frequencies
    if np.ptp(np.diff(f)) > 1e-3 * np.mean(np.diff(f)):
        raise ValueError("The antenna comparison needs evenly spaced frequencies.")
    S = ds.S if ds.reference_S is None else ds.reference_S
    notes = ["Measured on the empty scan." if ds.reference_S is not None
             else "No empty scan: the object in the middle changes the values."]
    n = max(S.shape[0], S.shape[1])
    if kind == "reflection":
        X, pairs, labels = _reflections(ds, S)
    else:
        pairs = ds.tx_rx_pairs if ds.tx_rx_pairs is not None else np.array([(i, j) for i in range(S.shape[0]) for j in range(S.shape[1])])
        pairs = np.array([p for p in pairs if p[0] != p[1]]).reshape(-1, 2)
        if not len(pairs):
            raise ValueError("This scan has reflections only. Choose Reflection.")
        X, labels = S[pairs[:, 0], pairs[:, 1]], [f"{i + 1} → {j + 1}" for i, j in pairs]
    ok = np.all(np.isfinite(X), axis=1) & (np.linalg.norm(X, axis=1) > 0)
    if not ok.all():
        notes.append("Left out (no signal): " + ", ".join(l for l, good in zip(labels, ok) if not good) + ".")
    X, pairs, labels = X[ok], pairs[ok], [l for l, good in zip(labels, ok) if good]
    if len(X) < 2:
        raise ValueError("At least two curves with signal are needed.")
    clear = np.ones(len(X), bool)
    if gate and kind == "transmission":
        first = keep_first_wave(X, f)
        rest = np.maximum(np.sum(np.abs(X - first) ** 2, axis=1), 1e-300)
        clear = 10 * np.log10(np.sum(np.abs(first) ** 2, axis=1) / rest) >= CLEAR_DB
        X = first
        if not clear.all():
            notes.append(f"{int((~clear).sum())} of {len(X)} curves are too weak or covered by echoes. They do not count for the antennas.")
    w = build_spectral_window(f.size, window=window)
    M = fidelity_matrix(X, f, w)
    group = np.zeros(len(X), dtype=int)             # only equal Tx-Rx distances (within 1 mm) are compared
    if kind == "transmission" and ds.antenna_positions is not None:
        d = np.linalg.norm(ds.antenna_positions[pairs[:, 0]] - ds.antenna_positions[pairs[:, 1]], axis=1)
        order = np.argsort(d)
        group[order] = np.concatenate([[0], np.cumsum(np.diff(d[order]) > 1e-3)])
    typical = np.full(len(X), np.nan)
    for g in np.unique(group):
        m = np.flatnonzero((group == g) & clear)
        if len(m) >= 3:
            part = M[np.ix_(m, m)]
            typical[m] = part[int(np.argmax(part.sum(1)))]
    alone = np.isnan(typical) & clear
    if alone.any():
        notes.append(f"{int(alone.sum())} of {len(X)} curves have fewer than two others at the same distance, "
                     "so they are compared with the ideal pulse only.")
    score = np.full(n, np.nan)
    if kind == "reflection":
        score[pairs[:, 0]] = typical
    else:                                           # split 1 - F of each pair into one share per antenna
        use = np.isfinite(typical)
        A = np.zeros((int(use.sum()), n))
        rows = np.arange(len(A))
        A[rows, pairs[use, 0]] = 1
        A[rows, pairs[use, 1]] = 1
        enough = A.sum(0) >= 2
        if enough.any() and np.linalg.matrix_rank(A[:, A.any(0)]) == int(A.any(0).sum()):
            score[enough] = 1 - nnls(A, 1 - typical[use])[0][enough]
    return AntennaFidelity(kind, labels, pairs, M, typical, spectral_fidelity(np.ones(f.size), X, f, w)[0],
                           delay_spread(X, f)[1], score, find_families(M), notes, X, f)


def load_antenna_files(paths, points=1101):
    """(labels, kinds, frequencies, S11, notes) on one common, even frequency grid."""
    items, notes = [], []
    for p in map(Path, paths):
        net = rf.Network(str(p))
        f, first = np.unique(net.f, return_index=True)
        number = re.search(r"(?:reflection|ant(?:enna)?)[ _-]?(\d+)", p.stem, re.I)
        repeat = re.search(r"_v(\d+)$|repeat", p.stem, re.I)
        text = (p.parent.name + " " + p.stem).lower()
        kind = "circular" if "circ" in text else "linear" if "lin" in text else "antenna"
        label = (f"Antenna {number.group(1)}" if number else p.stem) + (" repeat" if repeat else "")
        items.append((int(number.group(1)) if number else 10**6, label, kind, f, net.s[first, 0, 0], p.stem))
    if len(items) < 2:
        raise ValueError("Choose at least two antenna files.")
    items.sort(key=lambda it: (it[2], it[0], it[1]))
    lo, hi = max(it[3][0] for it in items), min(it[3][-1] for it in items)
    if hi <= lo:
        raise ValueError("These files have no common frequency range.")
    if len({it[3].size for it in items}) > 1:
        notes.append("The files have different numbers of points. All were put on one grid.")
    f = np.linspace(lo, hi, points)
    s11 = np.array([np.interp(f, it[3], it[4].real) + 1j * np.interp(f, it[3], it[4].imag) for it in items])
    names = [it[1] for it in items]
    names = [f"{n} ({it[5]})" if names.count(n) > 1 else n for n, it in zip(names, items)]
    return names, [it[2] for it in items], f, s11, notes


def compare_reflections(labels, freqs, s11, band=None, window="hann"):
    """Same result type as compare_antennas, for single-antenna files."""
    use = np.ones(freqs.size, bool) if band is None else (freqs >= band[0]) & (freqs <= band[1])
    if use.sum() < 8:
        raise ValueError("The chosen band holds fewer than 8 frequencies.")
    f, X = freqs[use], np.atleast_2d(s11)[:, use]
    w = build_spectral_window(f.size, window=window)
    M = fidelity_matrix(X, f, w)
    fam = find_families(M)
    typical = M[int(np.argmax(M.sum(1)))]
    notes = [] if fam.max() == 1 else ["The antennas form %d families: %s." % (
        fam.max(), "; ".join(", ".join(l for l, k in zip(labels, fam) if k == g) for g in range(1, fam.max() + 1)))]
    pairs = np.array([(i, i) for i in range(len(X))])
    return AntennaFidelity("reflection", list(labels), pairs, M, typical, spectral_fidelity(np.ones(f.size), X, f, w)[0],
                           delay_spread(X, f)[1], typical.copy(), fam, notes, X, f)


def typical_fidelity(ds, window="hann"):
    """{(tx, rx): (F with the most typical curve, F_envelope, that curve's spectrum, own spectrum, frequencies)}.

    Transmissions are compared at equal distance, reflections among themselves. F is nan without a partner.
    """
    found = {}
    for kind in ("transmission", "reflection"):
        try:
            r = compare_antennas(ds, kind, window)
        except ValueError:
            continue
        w = build_spectral_window(r.freqs.size, window=window)
        for i, (a, b) in enumerate(r.pairs):
            value, partner, envelope = float(r.to_typical[i]), None, float("nan")
            if np.isfinite(value):
                partner = r.spectra[int(np.argmin(np.abs(r.matrix[:, i] - value)))]
                envelope = float(spectral_fidelity(partner, r.spectra[i], r.freqs, w)[1][0])
            found[(int(a), int(b))] = (value, envelope, partner, r.spectra[i], r.freqs)
    return found
