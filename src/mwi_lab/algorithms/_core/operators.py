"""Forward-operator access for the inverse-scattering algorithms.

``extract_data_and_operator`` returns one frequency's 2D TM operator and scattered data.
``build_linear_system`` stacks several frequencies into one linear system A chi = d so the
linear/regularized solvers can use the whole band (Qwen PART 3: low f for shape, high f for detail).
"""

from __future__ import annotations

import numpy as np

from mwi_lab.core.dataset import MWIDataset
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.synthetic.forward_2d import Forward2DTMOperator


def extract_data_and_operator(
    ds: MWIDataset,
    domain: ImagingDomain,
    freq_index: int = 0,
) -> tuple[Forward2DTMOperator, np.ndarray, np.ndarray]:
    """Build the 2D TM forward operator and the scattered data matrix F [M_rx, M_tx] at one frequency."""
    if ds.S is None or ds.frequencies is None or ds.antenna_positions is None:
        raise ValueError("Inverse scattering solvers require multistatic S, frequencies, and antenna_positions.")
    if not ds.is_multistatic:
        raise ValueError("Inverse scattering solvers require multistatic S[n_tx, n_rx, n_freq].")
    fi = int(freq_index)
    if fi < 0:
        fi = ds.n_freq + fi
    fi = min(max(0, fi), ds.n_freq - 1)
    freq = float(ds.frequencies[fi])
    op = Forward2DTMOperator(
        domain=domain,
        sensor_positions=ds.antenna_positions,
        frequency_hz=freq,
        permittivity_bg=ds.permittivity_bg,
    )
    # Dataset stores S[tx, rx, f]; operator expects F[rx, tx]
    F = ds.S[:, :, fi].T.astype(np.complex128)
    d = F.T.ravel()  # ordered by tx j outer, rx i inner matching op.born_linear_matrix()
    return op, F, d


def select_frequency_indices(ds: MWIDataset, freq_index: int = 0, n_freqs: int = 1) -> list[int]:
    """`n_freqs == 1` -> [freq_index]; otherwise `n_freqs` indices evenly spread over the band."""
    nf = max(1, int(ds.n_freq))
    if n_freqs <= 1:
        fi = freq_index if freq_index >= 0 else nf + freq_index
        return [min(max(0, fi), nf - 1)]
    n = min(int(n_freqs), nf)
    return sorted(set(int(i) for i in np.linspace(0, nf - 1, n).round()))


def build_linear_system(
    ds: MWIDataset,
    domain: ImagingDomain,
    freq_index: int = 0,
    n_freqs: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the (possibly multi-frequency) stacked Born system A [sum_f M^2, P], d [sum_f M^2].

    Each frequency block is normalized by its Frobenius norm so no single frequency dominates.
    """
    blocks_a: list[np.ndarray] = []
    blocks_d: list[np.ndarray] = []
    indices = select_frequency_indices(ds, freq_index, n_freqs)
    for fi in indices:
        op, _, d = extract_data_and_operator(ds, domain, freq_index=fi)
        A = op.born_linear_matrix()
        if len(indices) > 1:
            s = float(np.linalg.norm(A)) + 1e-18
            A, d = A / s, d / s
        blocks_a.append(A)
        blocks_d.append(d)
    return np.vstack(blocks_a), np.concatenate(blocks_d)
