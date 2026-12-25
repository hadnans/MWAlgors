"""Forward-operator access for the inverse-scattering algorithms.

``extract_data_and_operator`` returns one frequency's 2D TM operator and scattered data.
``build_linear_system`` stacks several frequencies into one linear system A chi = d so the
linear/regularized solvers can use the whole band (Qwen PART 3: low f for shape, high f for detail).
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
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


def require_2d(domain: ImagingDomain, name: str) -> None:
    if domain.nz > 1:
        raise ValueError(f"{name} solves a 2D cross-section. Set Nz = 1 in Geometry, or use a beamforming method for 3D.")


def match_data_scale(ds: MWIDataset, op: Forward2DTMOperator, F: np.ndarray) -> tuple[np.ndarray, str | None]:
    """Bring data without an absolute calibration to a scale the nonlinear 2D solvers can work with.

    A quick linear inversion gives the peak contrast the data would imply. If that is physically
    impossible (huge, negative permittivity, or gain in a lossless background), the amplitude and phase
    reference of S are not those of the 2D model. The data are then rescaled to a weak contrast and
    a warning text is returned: the shape and position mean something, the contrast values do not.
    """
    rows = measured_mask(ds).T.ravel()
    chi = tikhonov_solve(op.born_linear_matrix()[rows], F.T.ravel()[rows], 0.05)
    c = complex(chi[int(np.argmax(np.abs(chi)))])
    gain = float(ds.conductivity_bg) == 0.0 and c.imag > 0.5 * abs(c)
    if abs(c) == 0.0 or not (abs(c) > 10.0 or c.real < -1.0 or gain):
        return F, None
    return F * (0.3 / c), (
        "The S-parameters are not on the absolute scale of the 2D field model, so they were rescaled. "
        "Use the position and shape; the permittivity values are only relative."
    )


def measured_mask(ds: MWIDataset) -> np.ndarray:
    """Boolean [M_rx, M_tx]: True where the antenna pair was measured.

    Unmeasured pairs are stored as zeros in ``S``. They are not readings of a zero field, so the
    solvers must leave them out of the data misfit.
    """
    if ds.S is None:
        raise ValueError("Inverse scattering solvers need the complex S-parameters S(f); this dataset only has time traces.")
    if ds.tx_rx_pairs is None:
        return np.ones(ds.S.shape[:2], dtype=bool).T
    mask = np.zeros(ds.S.shape[:2], dtype=bool)
    mask[ds.tx_rx_pairs[:, 0], ds.tx_rx_pairs[:, 1]] = True
    return mask.T


def select_frequency_indices(ds: MWIDataset, freq_index: int = 0, n_freqs: int = 1) -> list[int]:
    """`n_freqs == 1` -> [freq_index] (negative counts from the end); otherwise `n_freqs` indices evenly spread over the band."""
    nf = max(1, int(ds.n_freq))
    if n_freqs <= 1:
        fi = freq_index if freq_index >= 0 else nf + freq_index
        return [min(max(0, fi), nf - 1)]
    n = min(int(n_freqs), nf)
    return sorted(set(int(i) for i in np.linspace(0, nf - 1, n).round()))


def tikhonov_solve(A: np.ndarray, d: np.ndarray, reg_lambda: float) -> np.ndarray:
    """Solve (A^H A + lam I) chi = A^H d with lam = reg_lambda * trace(A^H A) / P.

    With fewer data than pixels the identical solution A^H (A A^H + lam I)^-1 d is used, which
    needs a system the size of the data instead of the size of the image.
    """
    n_data, n_px = A.shape
    Ah = A.conj().T
    lam = reg_lambda * float(np.sum(np.abs(A) ** 2)) / max(1, n_px)
    if n_data < n_px and lam > 0:
        return Ah @ np.linalg.solve(A @ Ah + lam * np.eye(n_data), d)
    return np.linalg.solve(Ah @ A + lam * np.eye(n_px), Ah @ d)


def difference_operators(ny: int, nx: int) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Sparse forward differences (Dx, Dy) of a row-major [ny, nx] image; zero at the far edge."""

    def forward(n: int) -> sparse.csr_matrix:
        main = -np.ones(n)
        main[-1] = 0.0
        return sparse.diags([main, np.ones(n - 1)], [0, 1], format="csr")

    return sparse.kron(sparse.eye(ny), forward(nx), "csr"), sparse.kron(forward(ny), sparse.eye(nx), "csr")


def weighted_smoothing(Dx: sparse.csr_matrix, Dy: sparse.csr_matrix, w: np.ndarray) -> sparse.csr_matrix:
    """Sparse Dx^T diag(w) Dx + Dy^T diag(w) Dy."""
    W = sparse.diags(w)
    return Dx.T @ W @ Dx + Dy.T @ W @ Dy


def solve_data_plus_sparse(A: np.ndarray, R: sparse.spmatrix, b: np.ndarray) -> np.ndarray:
    """Solve (A^H A + R) x = b for a sparse, positive definite R.

    With fewer data than pixels this uses the Woodbury identity: one sparse factorisation and a
    system the size of the data, instead of a dense system the size of the image.
    """
    n_data, n_px = A.shape
    Ah = A.conj().T
    if n_data >= n_px:
        return np.linalg.solve(Ah @ A + R.toarray(), b)
    lu = splu(R.tocsc().astype(np.complex128))
    x0 = lu.solve(b.astype(np.complex128))
    RiAh = lu.solve(np.ascontiguousarray(Ah).astype(np.complex128))
    return x0 - RiAh @ np.linalg.solve(np.eye(n_data) + A @ RiAh, A @ x0)


def build_linear_system(
    ds: MWIDataset,
    domain: ImagingDomain,
    freq_index: int = 0,
    n_freqs: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the (possibly multi-frequency) stacked Born system A [sum_f K, P], d [sum_f K].

    K is the number of measured antenna pairs (M^2 for a full matrix).
    Each frequency block is normalized by its Frobenius norm so no single frequency dominates.
    """
    blocks_a: list[np.ndarray] = []
    blocks_d: list[np.ndarray] = []
    indices = select_frequency_indices(ds, freq_index, n_freqs)
    rows = measured_mask(ds).T.ravel()  # tx outer, rx inner, like d
    for fi in indices:
        op, _, d = extract_data_and_operator(ds, domain, freq_index=fi)
        A, d = op.born_linear_matrix()[rows], d[rows]
        if len(indices) > 1:
            s = float(np.linalg.norm(A)) + 1e-18
            A, d = A / s, d / s
        blocks_a.append(A)
        blocks_d.append(d)
    return np.vstack(blocks_a), np.concatenate(blocks_d)


MAX_UNEXPLAINED = 0.6  # practice scans: see tests/test_no_silent_failure.py


def unexplained_share(ds: MWIDataset, domain: ImagingDomain, chi: np.ndarray, used: list[int]) -> float | None:
    """What the contrast `chi` cannot explain at a frequency that was not `used` to find it: 0 = nothing, 1 = all.

    At the fitted frequencies a solver with many unknowns explains almost any data, even those of an empty scan. The
    strength and the common phase are left free, because the data are often not calibrated. None: no other frequency.
    """
    n = int(ds.n_freq)
    check = (used[0] + used[1]) // 2 if len(used) > 1 else used[-1] - max(1, n // 10)
    if not 0 <= check < n or check in used:
        return None
    op, data, _ = extract_data_and_operator(ds, domain, freq_index=check)
    field = np.linalg.solve(np.eye(op.n_cells, dtype=np.complex128) - op.G_D * chi[None, :], op.E_inc)
    mask = measured_mask(ds)
    sim, data = mask * (op.G_S @ (chi[:, None] * field)), mask * data
    power = float(np.sum(np.abs(sim) ** 2)) * float(np.sum(np.abs(data) ** 2))
    return 1.0 if power <= 0.0 else float(1.0 - abs(np.vdot(sim, data)) ** 2 / power)


def warn_if_unexplained(result: ReconstructionResult, name: str, share: float | None) -> None:
    """Say so when the picture does not fit the scan it was made from."""
    result.metadata["unexplained"] = share
    if share is not None and share > MAX_UNEXPLAINED:
        reason = f"{name} explains only {100.0 * (1.0 - share):.0f} % of the scan at a frequency it was not fitted to. Do not trust its spots."
        result.metadata["failed_reason"] = reason
        result.warnings.append(reason)
