"""Fast frequency-domain back-projection.

B[p, c] = sum_f X[c, f] exp(+j 2 pi f tau[p, c])

On an even frequency grid the sum over f is an inverse FFT of the channel, read out at the delay of every pixel.
The band centre is taken out first, so the read-out only has to follow the slow envelope: four-point interpolation at
16 times oversampling stays below 0.01 % of the peak. An uneven grid falls back to the direct sum.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

_OVERSAMPLING = 16
_CHANNELS_PER_BLOCK = 32


def is_even_grid(freqs: np.ndarray) -> bool:
    """Whether the frequencies are equally spaced (the FFT needs that)."""
    if freqs.size < 3:
        return False
    steps = np.diff(freqs)
    return bool(steps[0] > 0 and np.max(np.abs(steps - steps.mean())) <= 1e-6 * steps.mean())


def _blocks(signals: np.ndarray, freqs: np.ndarray, delays: np.ndarray) -> Iterator[tuple[slice, np.ndarray]]:
    """(channels, picture of each of them [pixels, channels in the block])"""
    n_ch, n_f = signals.shape
    even = is_even_grid(freqs)
    for start in range(0, n_ch, _CHANNELS_PER_BLOCK):
        part = slice(start, min(start + _CHANNELS_PER_BLOCK, n_ch))
        x, tau = signals[part], delays[:, part]
        if not even:
            out = np.empty(tau.shape, dtype=np.complex128)
            for c in range(x.shape[0]):
                for first in range(0, tau.shape[0], 4096):  # keeps the phase table small
                    t = tau[first : first + 4096, c]
                    out[first : first + 4096, c] = np.exp(2j * np.pi * t[:, None] * freqs[None, :]) @ x[c]
            yield part, out
            continue
        df, mid = float(freqs[1] - freqs[0]), n_f // 2
        n = 1 << int(np.ceil(np.log2(_OVERSAMPLING * n_f)))
        padded = np.zeros((x.shape[0], n), dtype=np.complex128)
        padded[:, : n_f - mid] = x[:, mid:]
        if mid:
            padded[:, -mid:] = x[:, :mid]
        envelope = np.fft.ifft(padded, axis=1) * n
        u = tau * (df * n)
        i0 = np.floor(u).astype(np.int64)
        a = u - i0
        c = np.arange(x.shape[0])[None, :]
        out = (
            envelope[c, (i0 - 1) % n] * (-a * (a - 1) * (a - 2) / 6)
            + envelope[c, i0 % n] * ((a + 1) * (a - 1) * (a - 2) / 2)
            + envelope[c, (i0 + 1) % n] * (-(a + 1) * a * (a - 2) / 2)
            + envelope[c, (i0 + 2) % n] * ((a + 1) * a * (a - 1) / 6)
        )
        out *= np.exp(2j * np.pi * freqs[mid] * tau)
        yield part, out


def _checked(signals: np.ndarray, freqs: np.ndarray, delays: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    signals, freqs, delays = np.asarray(signals), np.asarray(freqs, dtype=np.float64), np.asarray(delays, dtype=np.float64)
    if signals.ndim != 2 or signals.shape[1] != freqs.size:
        raise ValueError(f"signals must be [channels, {freqs.size} frequencies], got {signals.shape}.")
    if delays.ndim != 2 or delays.shape[1] != signals.shape[0]:
        raise ValueError(f"delays must be [pixels, {signals.shape[0]} channels], got {delays.shape}.")
    return signals, freqs, delays


def backproject_channels(signals: np.ndarray, freqs: np.ndarray, delays: np.ndarray) -> np.ndarray:
    """One complex picture per channel, [pixels, channels]. `delays` is the travel time Tx-pixel-Rx in seconds."""
    signals, freqs, delays = _checked(signals, freqs, delays)
    out = np.empty(delays.shape, dtype=np.complex128)
    for part, block in _blocks(signals, freqs, delays):
        out[:, part] = block
    return out


def backproject(signals: np.ndarray, freqs: np.ndarray, delays: np.ndarray) -> np.ndarray:
    """The complex picture, summed over the channels, [pixels]."""
    signals, freqs, delays = _checked(signals, freqs, delays)
    out = np.zeros(delays.shape[0], dtype=np.complex128)
    for _part, block in _blocks(signals, freqs, delays):
        out += block.sum(axis=1)
    return out


def path_delays(points: np.ndarray, tx: np.ndarray, rx: np.ndarray, velocity: float) -> np.ndarray:
    """Travel time Tx-pixel-Rx [pixels, channels] in seconds; each antenna's distances are computed once."""
    antennas, index = np.unique(np.vstack([tx, rx]), axis=0, return_inverse=True)
    index = np.asarray(index).ravel()
    dist = np.linalg.norm(points[:, None, :] - antennas[None, :, :], axis=-1)
    n = len(tx)
    return (dist[:, index[:n]] + dist[:, index[n:]]) / float(velocity)
