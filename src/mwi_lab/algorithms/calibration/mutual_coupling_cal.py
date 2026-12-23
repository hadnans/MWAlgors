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


def _lowrank(K: np.ndarray, rank_frac: float = 0.1) -> np.ndarray:
    """Per-frequency SVD truncation; K [F,M,M]. Keeps singular values >= rank_frac * sigma_max."""
    U, s, Vh = np.linalg.svd(K)
    s = np.where(s >= rank_frac * s[:, :1], s, 0.0)
    return (U * s[:, None, :]) @ Vh


def _dictionary(ds: MWIDataset, n: int = 21) -> np.ndarray | None:
    """Steering atoms [F,M,P] on a grid inside the antenna bounding box (None without geometry)."""
    X = getattr(ds, "antenna_positions", None)
    if X is None or ds.frequencies is None or len(X) != ds.S.shape[0]:
        return None
    X = np.asarray(X, float)[:, :2]
    c, h = X.mean(0), 0.8 * (X.max(0) - X.min(0)) / 2
    gx, gy = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
    pts = c + np.stack([gx.ravel() * h[0], gy.ravel() * h[1]], 1)
    r = np.maximum(np.linalg.norm(X[:, None] - pts[None], axis=2), 1e-6)  # [M,P]
    k = 2 * np.pi * np.asarray(ds.frequencies, float) / float(getattr(ds, "propagation_velocity", None) or 299792458.0)
    return np.exp(-1j * k[:, None, None] * r[None]) / np.sqrt(r)[None]


def _model_T(K: np.ndarray, D: np.ndarray | None, max_rank: int = 4) -> np.ndarray:
    """Scene model T=D_sel S D_sel^T: dominant subspace matched to steering atoms (low-rank fallback)."""
    if D is None:
        return _lowrank(K)
    T = np.zeros_like(K)
    for i in range(K.shape[0]):
        U, s, _ = np.linalg.svd(K[i])
        r = int(min(max_rank, np.sum(s >= 0.1 * s[0])))
        idx = np.unique(np.argmax(np.abs(D[i].conj().T @ U[:, :r]), axis=0))
        Pi = np.linalg.pinv(D[i][:, idx])
        T[i] = D[i][:, idx] @ (Pi @ K[i] @ Pi.T) @ D[i][:, idx].T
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
    do_g = p["mode"] in ("gain_phase_only", "joint_alternating")
    do_c = p["mode"] in ("coupling_matrix", "joint_alternating") and p["coupling_bandwidth"] > 0
    B = _bands(M, int(p["coupling_bandwidth"])) if do_c else None
    g = np.ones((K.shape[0], M), complex)
    C = np.broadcast_to(np.eye(M, dtype=complex), K.shape).copy()
    Kc, D = K, _dictionary(ds)
    for _ in range(int(p["max_iters"])):
        T = _model_T(Kc, D)
        if do_g:  # K ~ diag(g) T diag(g): per-port LS with prior g=1, others fixed
            for _m in range(2):
                A = g[:, None, :] * T  # a_mn = g_n T_mn
                num = np.sum(np.conj(A) * K_g(K, C), axis=2) + lam
                g = num / (np.sum(np.abs(A) ** 2, axis=2) + lam)
            g = g / np.mean(np.abs(g), axis=1, keepdims=True)
            g = g * np.exp(-1j * np.angle(g[:, :1]))
        if do_c:  # K_g ~ (I+dC) T (I+dC)^T -> linear in c_k
            Kg = K_g_only(K, g)
            Acols = np.einsum("kab,fbc->fkac", B, T) + np.einsum("fab,kcb->fkac", T, B)  # [F,nb,M,M]
            Af = Acols.reshape(*Acols.shape[:2], -1)
            r = (Kg - T).reshape(Kg.shape[0], -1)
            AhA = np.einsum("fkn,fln->fkl", np.conj(Af), Af) + lam * np.mean(np.abs(T) ** 2, axis=(1, 2))[:, None, None] * np.eye(len(B))
            c = np.linalg.solve(AhA, np.einsum("fkn,fn->fk", np.conj(Af), r)[..., None])[..., 0]
            C = np.eye(M) + np.einsum("fk,kab->fab", c, B)
        Kc = np.linalg.solve(C, K_g_only(K, g)) if do_c else K_g_only(K, g)
        if do_c:
            Kc = np.swapaxes(np.linalg.solve(C, np.swapaxes(Kc, 1, 2)), 1, 2)
    out = ds.copy()
    out.S = np.moveaxis(Kc, 0, 2)
    out.provenance = "derived"
    out.calibration_info = {**(ds.calibration_info or {}), "insitu_gain": g, "insitu_coupling": C}
    out.processing_history.append(f"insitu_mutual_coupling_cal({p['mode']}, bw={p['coupling_bandwidth']})")
    return out


def K_g_only(K: np.ndarray, g: np.ndarray) -> np.ndarray:
    """G^-1 K G^-1 for diagonal G given as [F,M]."""
    return K / (g[:, :, None] * g[:, None, :])


def K_g(K: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Coupling-corrected K used as the target in the gain LS (C^-1 K C^-T)."""
    X = np.linalg.solve(C, K)
    return np.swapaxes(np.linalg.solve(C, np.swapaxes(X, 1, 2)), 1, 2)
