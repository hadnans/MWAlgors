"""Plain-words check of a loaded scan: can it make a trustworthy image? (Qt-free)"""

from __future__ import annotations

import numpy as np
from scipy.fft import next_fast_len

from mwi_lab.core.dataset import MWIDataset

FEW_PATHS = 10  # below this a picture of the inside is mostly guesswork
SAME_DELAY_S = 0.15e-9
BIG_CHANGE = 0.3


def signal_paths(ds: MWIDataset) -> list[tuple[int, int]]:
    """Measured antenna pairs, Tx->Rx and Rx->Tx counted once (reciprocal, so no new information)."""
    from mwi_lab.preprocessing.reference import measured_pairs

    return sorted({(min(int(a), int(b)), max(int(a), int(b))) for a, b in measured_pairs(ds)})


def _peaks(x: np.ndarray, df: float, within_db: float = 15.0, t_max: float = 15e-9) -> np.ndarray:
    """Arrival times of the local maxima within ``within_db`` of the strongest one."""
    n = next_fast_len(8 * x.size)
    e = np.abs(np.fft.ifft(x * np.hanning(x.size + 2)[1:-1], n=n))
    k = np.arange(1, min(n - 1, int(t_max * n * df)))
    if k.size == 0:
        return np.zeros(0)
    top = (e[k] > e[k - 1]) & (e[k] >= e[k + 1]) & (e[k] > e[k].max() * 10 ** (-within_db / 20))
    return k[top] / (n * df)


def common_arrival(ds: MWIDataset) -> float | None:
    """Delay (s) of a late signal found at the same time on every transmission path, or None."""
    pairs = [(a, b) for a, b in signal_paths(ds) if a != b]
    if ds.S is None or ds.frequencies is None or len(pairs) < 3 or ds.frequencies.size < 32:
        return None
    f = ds.frequencies
    df = float(np.median(np.abs(np.diff(f))))
    lists = []
    for a, b in pairs:
        x = ds.S[a, b] if np.any(ds.S[a, b]) else ds.S[b, a]
        lists.append(_peaks(x if f[-1] > f[0] else x[::-1], df))
    if any(p.size == 0 for p in lists):
        return None
    earliest = min(float(p.min()) for p in lists)
    for t in sorted(lists[0], reverse=True):
        near = [p[np.argmin(np.abs(p - t))] for p in lists]
        if t > earliest + 1e-9 and np.ptp(near) <= SAME_DELAY_S:
            return float(np.mean(near))
    return None


def check_scan(ds: MWIDataset) -> list[tuple[str, str]]:
    """[(level, sentence)], level 'ok' | 'warn' | 'bad'."""
    if ds.S is None or ds.frequencies is None:
        return []
    out: list[tuple[str, str]] = []
    paths = signal_paths(ds)
    n_ant = len({a for p in paths for a in p})
    if len(paths) < FEW_PATHS:
        out.append(("bad", f"Only {len(paths)} signal path{'s' if len(paths) != 1 else ''}: too few to locate an object. "
                    f"Measure every pair ({n_ant * (n_ant - 1) // 2} for {n_ant} antennas, 28 for 8)."))
    else:
        out.append(("ok", f"{len(paths)} signal paths from {n_ant} antennas."))
    if ds.antenna_positions is None:
        out.append(("bad", "No antenna positions: set them in Geometry before imaging."))
    if ds.reference_S is None:
        from mwi_lab.preprocessing.reference import has_subtraction

        if not has_subtraction(ds):
            out.append(("warn", "No reference scan: attach the same phantom without the object, then subtract it."))
    else:
        num = np.linalg.norm([ds.S[a, b] - ds.reference_S[a, b] for a, b in paths])
        den = np.linalg.norm([ds.reference_S[a, b] for a, b in paths])
        change = float(num / den) if den > 0 else 0.0
        if change > BIG_CHANGE:
            out.append(("warn", f"The signals differ from the reference by {change * 100:.0f} %. That is a lot for a small object: "
                        "the antennas or cables may have moved, or the reference is a different phantom."))
        else:
            out.append(("ok", f"The signals differ from the reference by {change * 100:.0f} %."))
    t = common_arrival(ds)
    if t is not None:
        out.append(("warn", f"Every path has a strong signal at about {t * 1e9:.1f} ns, whatever its length. It is probably cables or "
                    "room reflections, not the phantom. A time gate that ends before it removes it."))
    return out
