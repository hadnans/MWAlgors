"""Phase 3 Inverse Scattering, Quantitative Tomography & Sparse Regularized Solvers.

Implements:
- #6 Born & Rytov Approximations
- #7 Contrast Source Inversion (CSI)
- #8 Multiplicative Regularized Gauss-Newton Inversion (MR-GNI)
- #9 Level Set Method
- #14 Direct Inversion (Adjoint Operator)
- #16 Truncated Singular-Value Decomposition (TSVD)
- Additions: Tikhonov, L1/ISTA/FISTA, TV Regularization, OMP, Wiener Deconvolution
"""

from __future__ import annotations

from typing import Any, Optional
import numpy as np
from scipy.ndimage import distance_transform_edt

from mwi_lab.algorithms.beamforming.core_beamformers import _make_result
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.synthetic.forward_2d import Forward2DTMOperator


def _extract_data_and_operator(
    ds: MWIDataset,
    domain: ImagingDomain,
    freq_index: int = 0,
) -> tuple[Forward2DTMOperator, np.ndarray, np.ndarray]:
    """Build 2D TM Forward operator and extract complex scattered data matrix F [M_rx, M_tx]."""
    if ds.S is None or ds.frequencies is None or ds.antenna_positions is None:
        raise ValueError("Inverse scattering solvers require multistatic S, frequencies, and antenna_positions.")
    if not ds.is_multistatic:
        raise ValueError("Inverse scattering solvers require multistatic S[n_tx, n_rx, n_freq].")
    fi = min(max(0, freq_index), ds.n_freq - 1)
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


def _finalize_chi_result(
    algo_id: str,
    algo_name: str,
    chi_vec: np.ndarray,
    ds: MWIDataset,
    domain: ImagingDomain,
    config: dict[str, Any],
    history: Optional[list[float]] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> ReconstructionResult:
    chi_map = chi_vec.reshape(domain.grid_shape)
    er_map = ds.permittivity_bg * (1.0 + chi_map.real)
    # Under exp(+jwt): eps_tilde = eps_bg*(1+chi) = eps' - j*(sigma / (omega*eps0))
    res = ReconstructionResult(
        algorithm_id=algo_id,
        algorithm_name=algo_name,
        image_shape=domain.grid_shape,
        grid_x=domain.x,
        grid_y=domain.y,
        complex_image=chi_map,
        magnitude=np.abs(chi_map),
        intensity=np.abs(chi_map) ** 2,
        permittivity_map=er_map,
        conductivity_map=-chi_map.imag * ds.permittivity_bg,
        config=config,
        convergence_history=history or [],
        processing_history=list(ds.processing_history) + [f"run({algo_id})"],
        metadata=metadata or {},
    )
    res.finalize_representations()
    return res


def run_adjoint_inversion(ds: MWIDataset, domain: ImagingDomain, freq_index: int = 0) -> ReconstructionResult:
    """Algorithm #14: Direct Inversion via Adjoint Operator chi_hat = A^H d."""
    op, _, d = _extract_data_and_operator(ds, domain, freq_index=freq_index)
    A = op.born_linear_matrix()
    chi = A.conj().T @ d
    # Scale lightly by Fro norm squared for stable display
    scale = float(np.sum(np.abs(A) ** 2) / max(1, A.shape[1])) + 1e-18
    return _finalize_chi_result("adjoint", "Direct Adjoint Inversion (A^H d)", chi / scale, ds, domain, {"freq_index": freq_index})


def run_tsvd(
    ds: MWIDataset,
    domain: ImagingDomain,
    n_modes: Optional[int] = None,
    energy_ratio: float = 0.99,
    freq_index: int = 0,
) -> ReconstructionResult:
    """Algorithm #16: Truncated Singular-Value Decomposition (TSVD) & DoF Analysis."""
    op, _, d = _extract_data_and_operator(ds, domain, freq_index=freq_index)
    A = op.born_linear_matrix()
    U, svals, Vh = np.linalg.svd(A, full_matrices=False)
    if n_modes is None:
        cum = np.cumsum(svals ** 2) / (np.sum(svals ** 2) + 1e-18)
        nt = min(int(np.searchsorted(cum, energy_ratio)) + 1, svals.size)
    else:
        nt = min(max(1, n_modes), svals.size)

    coeffs = (U[:, :nt].conj().T @ d) / np.maximum(svals[:nt], 1e-15)
    chi = Vh[:nt, :].conj().T @ coeffs
    return _finalize_chi_result(
        "tsvd",
        "Truncated SVD (TSVD)",
        chi,
        ds,
        domain,
        {"n_modes": nt, "freq_index": freq_index},
        metadata={"singular_values": svals, "dof_retained": nt},
    )


def run_born_tikhonov(
    ds: MWIDataset,
    domain: ImagingDomain,
    reg_lambda: float = 1e-2,
    freq_index: int = 0,
) -> ReconstructionResult:
    """Algorithm #6a: Born Approximation with Tikhonov Regularization (A^H A + lam I)^(-1) A^H d."""
    op, _, d = _extract_data_and_operator(ds, domain, freq_index=freq_index)
    A = op.born_linear_matrix()
    AHA = A.conj().T @ A
    scale = float(np.trace(AHA).real / max(1, AHA.shape[0]))
    lam = reg_lambda * scale
    rhs = A.conj().T @ d
    chi = np.linalg.solve(AHA + lam * np.eye(AHA.shape[0], dtype=np.complex128), rhs)
    return _finalize_chi_result(
        "born_tikhonov",
        "Born Approximation + Tikhonov",
        chi,
        ds,
        domain,
        {"reg_lambda": reg_lambda, "freq_index": freq_index},
    )


def run_rytov(
    ds: MWIDataset,
    domain: ImagingDomain,
    reg_lambda: float = 1e-2,
    freq_index: int = 0,
) -> ReconstructionResult:
    """Algorithm #6b: Rytov Approximation (log-phase scattered transformation + Tikhonov)."""
    op, F_scat, _ = _extract_data_and_operator(ds, domain, freq_index=freq_index)
    # Incident field on sensor surface S: E_inc_S[rx, tx]
    diff_s = op.pts_s[:, None, :] - op.pts_s[None, :, :]
    dist_s = np.maximum(np.linalg.norm(diff_s, axis=-1), 1e-4)
    from scipy.special import hankel2
    E_inc_S = (-1j / 4.0) * hankel2(0, op.k_b * dist_s)
    E_tot_S = E_inc_S + F_scat
    # Rytov data transformation: phi_scat * E_inc_S = log(E_tot_S / E_inc_S) * E_inc_S
    ratio = E_tot_S / np.where(np.abs(E_inc_S) > 1e-12, E_inc_S, 1e-12)
    phi_scat = np.log(np.maximum(np.abs(ratio), 1e-12)) + 1j * np.angle(ratio)
    F_rytov = phi_scat * E_inc_S
    d_rytov = F_rytov.T.ravel()

    A = op.born_linear_matrix()
    AHA = A.conj().T @ A
    scale = float(np.trace(AHA).real / max(1, AHA.shape[0]))
    chi = np.linalg.solve(AHA + reg_lambda * scale * np.eye(AHA.shape[0], dtype=np.complex128), A.conj().T @ d_rytov)
    return _finalize_chi_result(
        "rytov",
        "Rytov Approximation",
        chi,
        ds,
        domain,
        {"reg_lambda": reg_lambda, "freq_index": freq_index},
    )


def run_fista_l1(
    ds: MWIDataset,
    domain: ImagingDomain,
    reg_lambda: float = 0.05,
    n_iter: int = 80,
    use_nesterov: bool = True,
    freq_index: int = 0,
) -> ReconstructionResult:
    """Sparse Recovery via ISTA / FISTA (L1 regularization)."""
    op, _, d = _extract_data_and_operator(ds, domain, freq_index=freq_index)
    A = op.born_linear_matrix()
    # Lipschitz constant L = ||A||_2^2 via power iteration
    v = np.ones(A.shape[1], dtype=np.complex128)
    v /= np.linalg.norm(v)
    for _ in range(15):
        v = A.conj().T @ (A @ v)
        norm_v = np.linalg.norm(v)
        if norm_v > 0:
            v /= norm_v
    L = float(np.linalg.norm(A @ v) ** 2) + 1e-12
    step = 1.0 / L
    lam_eff = reg_lambda * float(np.max(np.abs(A.conj().T @ d)))

    x = np.zeros(A.shape[1], dtype=np.complex128)
    y = x.copy()
    t_k = 1.0
    hist: list[float] = []

    for _ in range(n_iter):
        grad = A.conj().T @ (A @ y - d)
        z = y - step * grad
        mag = np.abs(z)
        shrink = np.maximum(1.0 - (step * lam_eff) / np.maximum(mag, 1e-18), 0.0)
        x_next = z * shrink
        if use_nesterov:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_k ** 2))
            y = x_next + ((t_k - 1.0) / t_next) * (x_next - x)
            t_k = t_next
        else:
            y = x_next
        x = x_next
        hist.append(float(np.linalg.norm(A @ x - d)))

    algo_id = "fista" if use_nesterov else "ista"
    algo_name = "FISTA (L1 Sparse Recovery)" if use_nesterov else "ISTA (L1 Sparse Recovery)"
    return _finalize_chi_result(
        algo_id,
        algo_name,
        x,
        ds,
        domain,
        {"reg_lambda": reg_lambda, "n_iter": n_iter, "freq_index": freq_index},
        history=hist,
    )


def run_omp(
    ds: MWIDataset,
    domain: ImagingDomain,
    sparsity_k: int = 5,
    freq_index: int = 0,
) -> ReconstructionResult:
    """Orthogonal Matching Pursuit (OMP) greedy sparse reconstruction."""
    op, _, d = _extract_data_and_operator(ds, domain, freq_index=freq_index)
    A = op.born_linear_matrix()
    col_norms = np.linalg.norm(A, axis=0) + 1e-18
    A_norm = A / col_norms[None, :]
    residual = d.copy()
    support: list[int] = []
    hist: list[float] = []

    for _ in range(min(sparsity_k, A.shape[1])):
        corr = np.abs(A_norm.conj().T @ residual)
        for idx in support:
            corr[idx] = -1.0
        best = int(np.argmax(corr))
        support.append(best)
        A_sub = A[:, support]
        coef, *_ = np.linalg.lstsq(A_sub, d, rcond=None)
        residual = d - A_sub @ coef
        hist.append(float(np.linalg.norm(residual)))

    chi = np.zeros(A.shape[1], dtype=np.complex128)
    if support:
        A_sub = A[:, support]
        coef, *_ = np.linalg.lstsq(A_sub, d, rcond=None)
        chi[support] = coef
    return _finalize_chi_result("omp", "Orthogonal Matching Pursuit (OMP)", chi, ds, domain, {"sparsity_k": sparsity_k}, history=hist)


def run_tv_regularization(
    ds: MWIDataset,
    domain: ImagingDomain,
    reg_lambda: float = 0.02,
    n_iter: int = 12,
    freq_index: int = 0,
) -> ReconstructionResult:
    """2D Total Variation (TV) Regularization via Iteratively Reweighted Least Squares (IRLS)."""
    op, _, d = _extract_data_and_operator(ds, domain, freq_index=freq_index)
    A = op.born_linear_matrix()
    ny, nx = domain.grid_shape[:2]
    n_cells = ny * nx

    # Build 2D finite difference operators Dx, Dy
    Dx = np.zeros((n_cells, n_cells), dtype=np.complex128)
    Dy = np.zeros((n_cells, n_cells), dtype=np.complex128)
    for y in range(ny):
        for x in range(nx):
            idx = y * nx + x
            if x + 1 < nx:
                Dx[idx, idx] = -1.0
                Dx[idx, idx + 1] = 1.0
            if y + 1 < ny:
                Dy[idx, idx] = -1.0
                Dy[idx, idx + nx] = 1.0

    AHA = A.conj().T @ A
    ATd = A.conj().T @ d
    scale = float(np.trace(AHA).real / max(1, n_cells))
    lam = reg_lambda * scale
    chi = np.linalg.solve(AHA + lam * np.eye(n_cells, dtype=np.complex128), ATd)
    eps = 1e-3
    hist: list[float] = []

    for _ in range(n_iter):
        gx = Dx @ chi
        gy = Dy @ chi
        w = 1.0 / np.sqrt(np.abs(gx) ** 2 + np.abs(gy) ** 2 + eps ** 2)
        L_tv = Dx.conj().T @ (w[:, None] * Dx) + Dy.conj().T @ (w[:, None] * Dy)
        chi = np.linalg.solve(AHA + lam * L_tv, ATd)
        hist.append(float(np.linalg.norm(A @ chi - d)))

    return _finalize_chi_result(
        "tv_regularization",
        "Total Variation (TV) Regularization",
        chi,
        ds,
        domain,
        {"reg_lambda": reg_lambda, "n_iter": n_iter},
        history=hist,
    )


def run_wiener_deconvolution(
    ds: MWIDataset,
    domain: ImagingDomain,
    noise_to_signal: float = 0.05,
    freq_index: int = 0,
) -> ReconstructionResult:
    """Wiener Deconvolution of the Born Gram operator: (A^H A + nsr*I)^(-1) A^H d."""
    return run_born_tikhonov(ds, domain, reg_lambda=noise_to_signal, freq_index=freq_index)


def run_csi(
    ds: MWIDataset,
    domain: ImagingDomain,
    n_iter: int = 25,
    freq_index: int = -1,
) -> ReconstructionResult:
    """Algorithm #7: Contrast Source Inversion (CSI) with Polak-Ribiere CG updates.

    Alternates between updating contrast source w_j (via conjugate gradient)
    and closed-form contrast chi = sum_j(w_j * conj(E_j)) / sum_j(|E_j|^2).
    """
    fi = freq_index if freq_index >= 0 else ds.n_freq // 2
    op, F_mat, _ = _extract_data_and_operator(ds, domain, freq_index=fi)
    G_S, G_D, E_inc = op.G_S, op.G_D, op.E_inc
    norm_f = float(np.sum(np.abs(F_mat) ** 2)) + 1e-18

    # Initial backpropagation guess for w_j
    g_0 = G_S.conj().T @ F_mat
    denom_0 = float(np.sum(np.abs(G_S @ g_0) ** 2)) + 1e-18
    alpha_0 = float(np.sum(np.abs(g_0) ** 2)) / denom_0
    w = alpha_0 * g_0
    E = E_inc + G_D @ w
    chi = np.sum(w * np.conj(E), axis=1) / (np.sum(np.abs(E) ** 2, axis=1) + 1e-18)

    v_dir = np.zeros_like(w)
    g_prev = np.zeros_like(w)
    hist: list[float] = []

    for it in range(max(1, n_iter)):
        rho = F_mat - G_S @ w
        r = chi[:, None] * E - w
        norm_d = float(np.sum(np.abs(chi[:, None] * E_inc) ** 2)) + 1e-18
        cost = float(np.sum(np.abs(rho) ** 2)) / norm_f + float(np.sum(np.abs(r) ** 2)) / norm_d
        hist.append(cost)

        # Gradient w.r.t. w
        g = -(G_S.conj().T @ rho) / norm_f - (r - G_D.conj().T @ (np.conj(chi)[:, None] * r)) / norm_d

        if it == 0:
            v_dir = -g
        else:
            num_beta = float(np.real(np.sum(g * np.conj(g - g_prev))))
            den_beta = float(np.sum(np.abs(g_prev) ** 2)) + 1e-18
            beta = max(0.0, num_beta / den_beta)
            v_dir = -g + beta * v_dir
        g_prev = g

        # Exact quadratic step length along v_dir
        Gsv = G_S @ v_dir
        Gdv = v_dir - chi[:, None] * (G_D @ v_dir)
        num_a = float(np.real(np.sum(rho * np.conj(Gsv)))) / norm_f - float(np.real(np.sum(r * np.conj(Gdv)))) / norm_d
        den_a = float(np.sum(np.abs(Gsv) ** 2)) / norm_f + float(np.sum(np.abs(Gdv) ** 2)) / norm_d + 1e-18
        alpha = num_a / den_a

        w = w + alpha * v_dir
        E = E_inc + G_D @ w
        chi = np.sum(w * np.conj(E), axis=1) / (np.sum(np.abs(E) ** 2, axis=1) + 1e-18)
        # Enforce physical passive bounds (chi.real >= -0.9, chi.imag <= 0 for exp(+jwt))
        chi = np.maximum(chi.real, -0.9) + 1j * np.minimum(chi.imag, 0.0)

    return _finalize_chi_result(
        "csi",
        "Contrast Source Inversion (CSI)",
        chi,
        ds,
        domain,
        {"n_iter": n_iter, "freq_index": fi},
        history=hist,
    )


def run_mr_gni(
    ds: MWIDataset,
    domain: ImagingDomain,
    n_iter: int = 8,
    freq_index: int = -1,
) -> ReconstructionResult:
    """Algorithm #8: Multiplicative Regularized Gauss-Newton Inversion (MR-GNI)."""
    fi = freq_index if freq_index >= 0 else ds.n_freq // 2
    op, F_mat, _ = _extract_data_and_operator(ds, domain, freq_index=fi)
    ny, nx = domain.grid_shape[:2]
    n_cells = op.n_cells
    d_vec = F_mat.T.ravel()
    norm_d = float(np.sum(np.abs(d_vec) ** 2)) + 1e-18

    # Build 2D discrete gradient L
    Dx = np.zeros((n_cells, n_cells), dtype=np.complex128)
    Dy = np.zeros((n_cells, n_cells), dtype=np.complex128)
    for y in range(ny):
        for x in range(nx):
            idx = y * nx + x
            if x + 1 < nx:
                Dx[idx, idx] = -1.0; Dx[idx, idx + 1] = 1.0
            if y + 1 < ny:
                Dy[idx, idx] = -1.0; Dy[idx, idx + nx] = 1.0

    # Initialize from weak Born estimate
    A0 = op.born_linear_matrix()
    chi = np.linalg.solve(
        A0.conj().T @ A0 + 0.05 * float(np.trace(A0.conj().T @ A0).real / n_cells) * np.eye(n_cells),
        A0.conj().T @ d_vec,
    )
    delta_area = max(domain.dx * domain.dy, 1e-8)
    hist: list[float] = []

    for _ in range(max(1, n_iter)):
        E_tot, F_sim = op.forward_exact(chi)
        r_vec = (F_sim - F_mat).T.ravel()
        f_data = float(np.sum(np.abs(r_vec) ** 2)) / norm_d
        hist.append(f_data)

        # Adjoint-based Jacobian assembly: J[(j*M+i), n] = G_S_tot[i, n] * E_tot[n, j]
        # where G_S_tot = G_S @ (I - diag(chi) G_D)^(-1)
        I_mat = np.eye(n_cells, dtype=np.complex128)
        sys_mat = I_mat - op.G_D * chi[None, :]
        # Solve sys_mat^T X^T = G_S^T -> G_S_tot = G_S @ inv(sys_mat)
        G_S_tot = np.linalg.solve(sys_mat.T, op.G_S.T).T
        M = op.n_sensors
        J = np.empty((M * M, n_cells), dtype=np.complex128)
        for j in range(M):
            J[j * M : (j + 1) * M, :] = G_S_tot * E_tot[:, j][None, :]

        # Multiplicative regularization weights
        gx = Dx @ chi
        gy = Dy @ chi
        delta_sq = max(f_data / (delta_area * 1e4), 1e-6)
        b_w = 1.0 / (np.abs(gx) ** 2 + np.abs(gy) ** 2 + delta_sq)
        L_reg = Dx.conj().T @ (b_w[:, None] * Dx) + Dy.conj().T @ (b_w[:, None] * Dy)
        lam = max(f_data * delta_sq, 1e-4)

        JHJ = J.conj().T @ J
        rhs = -(J.conj().T @ r_vec) - lam * (L_reg @ chi)
        d_chi = np.linalg.solve(JHJ + lam * L_reg + 1e-6 * np.eye(n_cells), rhs)
        chi = chi + 0.7 * d_chi
        chi = np.maximum(chi.real, -0.9) + 1j * np.minimum(chi.imag, 0.0)

    return _finalize_chi_result(
        "mr_gni",
        "Multiplicative Regularized Gauss-Newton (MR-GNI)",
        chi,
        ds,
        domain,
        {"n_iter": n_iter, "freq_index": fi},
        history=hist,
    )


def run_level_set(
    ds: MWIDataset,
    domain: ImagingDomain,
    chi_in: complex = 0.8 - 0.1j,
    chi_out: complex = 0.0 + 0.0j,
    n_iter: int = 20,
    step_size: float = 0.4,
    freq_index: int = -1,
) -> ReconstructionResult:
    """Algorithm #9: Level Set Shape Reconstruction for piecewise-homogeneous contrast."""
    fi = freq_index if freq_index >= 0 else ds.n_freq // 2
    op, F_mat, _ = _extract_data_and_operator(ds, domain, freq_index=fi)
    ny, nx = domain.grid_shape[:2]

    # Initialize level-set SDF phi from qualitative adjoint peak
    A0 = op.born_linear_matrix()
    chi_init = np.abs(A0.conj().T @ F_mat.T.ravel()).reshape(ny, nx)
    thr = 0.5 * float(np.max(chi_init))
    mask0 = chi_init >= thr
    if not np.any(mask0):
        mask0[ny // 2, nx // 2] = True
    phi = distance_transform_edt(mask0) - distance_transform_edt(~mask0)
    phi = phi * domain.dx
    hist: list[float] = []

    for it in range(max(1, n_iter)):
        H = (phi >= 0.0).astype(np.float64)
        chi = chi_in * H + chi_out * (1.0 - H)
        E_tot, F_sim = op.forward_exact(chi.ravel())
        resid = F_sim - F_mat  # [M_rx, M_tx]
        hist.append(float(np.linalg.norm(resid)))

        # Adjoint field: E_adj = (I - G_D^H diag(conj(chi)))^(-1) (G_S^H resid)
        I_mat = np.eye(op.n_cells, dtype=np.complex128)
        adj_sys = I_mat - op.G_D.conj().T * np.conj(chi.ravel())[:, None]
        E_adj = np.linalg.solve(adj_sys, op.G_S.conj().T @ resid)

        # Normal velocity v_n = -Re((chi_in - chi_out) * sum_j E_j * conj(E_adj_j))
        vn = -np.real((chi_in - chi_out) * np.sum(E_tot * np.conj(E_adj), axis=1)).reshape(ny, nx)
        vn_norm = vn / (float(np.max(np.abs(vn))) + 1e-18)
        phi = phi + step_size * domain.dx * vn_norm

        if (it + 1) % 5 == 0:
            inside = phi >= 0.0
            if np.any(inside) and np.any(~inside):
                phi = (distance_transform_edt(inside) - distance_transform_edt(~inside)) * domain.dx

    H = (phi >= 0.0).astype(np.float64)
    chi_final = (chi_in * H + chi_out * (1.0 - H)).ravel()
    return _finalize_chi_result(
        "level_set",
        "Level Set Shape Reconstruction",
        chi_final,
        ds,
        domain,
        {"chi_in": str(chi_in), "chi_out": str(chi_out), "n_iter": n_iter},
        history=hist,
        metadata={"phi": phi},
    )
