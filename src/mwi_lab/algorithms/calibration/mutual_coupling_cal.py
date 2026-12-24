"""In-Situ Self-Calibration & Antenna Mutual Coupling Compensation. Lane: multistatic_K | Role: calibration | Output: processed_signal. Principle: K_cal = C^-1 (K - K_direct) C^-T with per-port gain/phase."""
from __future__ import annotations

from typing import Any

import numpy as np

from mwi_lab.algorithms._core.spec import AlgorithmManifest, ParamSpec
from mwi_lab.core.dataset import MWIDataset

KIND = "transform"
SPEC = AlgorithmManifest(
    algorithm_id="insitu_mutual_coupling_cal", name="In-Situ Self-Calibration & Antenna Mutual Coupling Compensation",
    original_number=None, category="D", implementation_status="implemented",
    requires_domain="multistatic", input_lane="multistatic_K", role="calibration", output_kind="processed_signal",
    regularizer="tikhonov", regularization_param="reg_lambda", psf_kind="none",
    principle="K_cal(f) = C_tx^-1 (K_meas(f) - K_coup(f)) C_rx^-1, jointly estimating gain/phase errors and coupling",
    requires_complex_phase=True, min_ports=4, compute_cost="medium",
    documentation={
        "physical_intuition": "Estimates per-port gain/phase errors and adjacent-port coupling directly from the data using a low-rank scene model, then inverts them.",
        "math_summary": "K = G C K_true C^T G + K_direct. Alternate: K_true fitted to steering atoms from ds.antenna_positions (SVD low-rank fallback); Tikhonov LS for g_m (prior g=1) and banded coupling c_k via K-T ~ dC T + T dC^T.",
        "symbols": "G=diag(g_m e^{j phi_m}); C banded Toeplitz coupling; K_direct: empty-chamber response (ds.metadata['empty_S']).",
        "assumptions": "Square symmetric K; scene rank much smaller than M; gains normalized to mean|g|=1, phase of port 0 = 0.",
        "pros_cons": "Pros: needs no calibration target. Cons: scale/rotation ambiguity fixed by normalization; rank choice matters.",
        "complexity": "O(I * F * M^3)",
        "failure_modes": "Scale/rotation ambiguity without at least one reference constraint; ill-conditioned if C has near-zero singular values.",
    },
)
PARAMS = [
    ParamSpec("mode", "choice", "gain_phase_only", choices=("gain_phase_only", "coupling_matrix", "joint_alternating"),
              help="gain_phase_only | coupling_matrix | joint_alternating"),
    ParamSpec("coupling_bandwidth", "int", 2, min=0, max=6, unit="ports", help="Adjacent neighbors in Toeplitz coupling model"),
    ParamSpec("reg_lambda", "float", 1e-2, min=1e-6, max=1.0, help="Tikhonov regularization stabilizing inversion", log_scale=True),
    ParamSpec("max_iters", "int", 10, min=1, max=50, help="Alternating calibration iterations"),
]


def _steering(X: np.ndarray, pts: np.ndarray, k: np.ndarray) -> np.ndarray:
    """One-way fields [F, M, P] at antennas ``X`` from points ``pts`` (same spreading as the scene model)."""
    r = np.maximum(np.linalg.norm(X[:, None] - pts[None], axis=2), 1e-6)  # [M, P]
    return np.exp(-1j * k[:, None, None] * r[None]) / np.sqrt(r)[None]


def _focus(K: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Energy of K [F, M, M] explained by each steering atom of A [F, M, P], summed over frequency."""
    num = np.abs(np.sum(np.conj(A) * (K @ np.conj(A)), axis=1)) ** 2
    return np.sum(num / np.sum(np.abs(A) ** 2, axis=1) ** 2, axis=0)


def _strongest_point(K: np.ndarray, X: np.ndarray, k: np.ndarray, n: int = 31) -> np.ndarray:
    """Position of the strongest scatterer: a grid over the array area, then three finer local grids."""
    c, h = (X.max(0) + X.min(0)) / 2, 0.45 * (X.max(0) - X.min(0))
    h = np.maximum(h, 0.45 * h.max())  # a linear array still needs some depth
    unit = np.stack([g.ravel() for g in np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))], 1)
    pts = c + unit * h
    best = pts[int(np.argmax(_focus(K, _steering(X, pts, k))))]
    step = 2 * h / (n - 1)
    fine = np.stack([g.ravel() for g in np.meshgrid(np.linspace(-1, 1, 7), np.linspace(-1, 1, 7))], 1)
    for _ in range(3):
        pts = best + fine * step
        best = pts[int(np.argmax(_focus(K, _steering(X, pts, k))))]
        step = step / 3
    return best


def _fit_points(K: np.ndarray, X: np.ndarray, k: np.ndarray, pts: list[np.ndarray]) -> np.ndarray:
    """Least-squares fields [F, M, M, Q] of point scatterers at ``pts``, amplitude free per frequency."""
    A = _steering(X, np.array(pts), k)
    atoms = np.einsum("fmq,fnq->fmnq", A, A).reshape(K.shape[0], -1, len(pts))
    sigma = np.linalg.pinv(atoms) @ K.reshape(K.shape[0], -1, 1)
    return (atoms * np.swapaxes(sigma, 1, 2)).reshape(*K.shape, len(pts))


def _model_T(K: np.ndarray, X: np.ndarray, k: np.ndarray, max_targets: int = 4) -> np.ndarray:
    """Scene model T(f) = sum_q sigma_q(f) a_q a_q^T with a few point scatterers found greedily."""
    pts: list[np.ndarray] = []
    T, resid = np.zeros_like(K), K
    energy = float(np.sum(np.abs(K) ** 2))
    left = energy
    for _ in range(max_targets):
        pts.append(_strongest_point(resid, X, k))
        parts = _fit_points(K, X, k, pts)
        for _sweep in range(2 if len(pts) > 1 else 0):  # each point again, with the others removed
            for q in range(len(pts)):
                pts[q] = _strongest_point(K - parts.sum(-1) + parts[..., q], X, k)
                parts = _fit_points(K, X, k, pts)
        T_new = parts.sum(-1)
        new_left = float(np.sum(np.abs(K - T_new) ** 2))
        if len(pts) > 1 and left - new_left < 0.02 * energy:  # the extra point explains almost nothing
            break
        T, resid, left = T_new, K - T_new, new_left
        if left < 1e-3 * energy:
            break
    return T


def _bands(M: int, bw: int) -> np.ndarray:
    return np.stack([np.eye(M, k=k) for k in range(-bw, bw + 1) if k != 0]) if bw > 0 else np.zeros((0, M, M))


def apply(ds: MWIDataset, **params: Any) -> MWIDataset:
    """Self-calibrate gains/phases and/or banded mutual coupling of a square multistatic K(f)."""
    if ds.S is None:
        raise ValueError("S-parameters required: load a multistatic frequency-domain dataset first.")
    if ds.S.shape[0] != ds.S.shape[1] or ds.S.shape[0] < 4:
        raise ValueError("needs square S with >= 4 ports (n_tx == n_rx).")
    p = {s.name: s.default for s in PARAMS} | params
    lam, M = float(p["reg_lambda"]), ds.S.shape[0]
    K = np.moveaxis(np.asarray(ds.S, complex), 2, 0).copy()  # [F,M,M]
    E = (ds.metadata or {}).get("empty_S")
    if E is not None:
        K = K - np.moveaxis(np.asarray(E, complex), 2, 0)
    if ds.antenna_positions is None or len(ds.antenna_positions) != M or ds.frequencies is None:
        raise ValueError("needs antenna positions and frequencies: set them in Geometry first.")
    X = np.asarray(ds.antenna_positions, float)[:, :2]
    k = 2 * np.pi * np.asarray(ds.frequencies, float) / float(ds.propagation_velocity)
    do_g = p["mode"] in ("gain_phase_only", "joint_alternating")
    do_c = p["mode"] in ("coupling_matrix", "joint_alternating") and p["coupling_bandwidth"] > 0
    B = _bands(M, int(p["coupling_bandwidth"])) if do_c else None
    # One gain per antenna for the whole band. A gain per frequency could imitate the target itself.
    g = np.ones(M, complex)
    C = np.broadcast_to(np.eye(M, dtype=complex), K.shape).copy()
    Kc = K
    for _ in range(int(p["max_iters"])):
        T = _model_T(Kc, X, k)
        if do_g:  # K ~ diag(g) T_c diag(g): least squares per antenna, others fixed, prior g = 1
            T_c = C @ T @ np.swapaxes(C, 1, 2)
            weight = lam * float(np.mean(np.sum(np.abs(T_c) ** 2, axis=(0, 2))))
            for _m in range(5):
                A = g[None, None, :] * T_c  # a_mn = g_n T_mn
                target = (np.sum(np.conj(A) * K, axis=(0, 2)) + weight) / (np.sum(np.abs(A) ** 2, axis=(0, 2)) + weight)
                g = 0.5 * (g + target)  # damped: the full step oscillates because g enters twice
            g = g / np.mean(np.abs(g))
            g = g * np.exp(-1j * np.angle(np.sum(g)))
        Kg = K / (g[None, :, None] * g[None, None, :])
        if do_c:  # K_g ~ (I+dC) T (I+dC)^T -> linear in c_k
            Acols = np.einsum("kab,fbc->fkac", B, T) + np.einsum("fab,kcb->fkac", T, B)  # [F,nb,M,M]
            Af = Acols.reshape(*Acols.shape[:2], -1)
            r = (Kg - T).reshape(Kg.shape[0], -1)
            AhA = np.einsum("fkn,fln->fkl", np.conj(Af), Af)
            scale = np.real(np.trace(AhA, axis1=1, axis2=2)) / len(B)
            c = np.linalg.solve(AhA + lam * scale[:, None, None] * np.eye(len(B)),
                                np.einsum("fkn,fn->fk", np.conj(Af), r)[..., None])[..., 0]
            C = np.eye(M) + np.einsum("fk,kab->fab", c, B)
            Kc = np.linalg.solve(C, Kg)
            Kc = np.swapaxes(np.linalg.solve(C, np.swapaxes(Kc, 1, 2)), 1, 2)
        else:
            Kc = Kg
    out = ds.copy()
    out.S = np.moveaxis(Kc, 0, 2)
    out.provenance = "derived"
    out.calibration_info = {**(ds.calibration_info or {}), "insitu_gain": np.broadcast_to(g, (K.shape[0], M)).copy(), "insitu_coupling": C}
    out.processing_history.append(f"insitu_mutual_coupling_cal({p['mode']}, bw={p['coupling_bandwidth']})")
    return out
