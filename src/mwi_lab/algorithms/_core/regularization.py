"""Automatic regularization-parameter choice for linear inverses  x_λ = argmin ||A x - d||² + λ ||x||².

All rules work on one SVD  A = U Σ Vᴴ  so a whole λ path costs O(n) after the decomposition:

    filter factors  F_n(λ) = σ_n² / (σ_n² + λ)
    residual        ||A x_λ - d||² = Σ ((1 - F_n) β_n)² + ||d_⊥||²       β = Uᴴ d
    solution        ||x_λ||²       = Σ (F_n β_n / σ_n)²

Rules
-----
- ``l_curve``      : corner (maximum curvature) of (log ||r||, log ||x||)            [Hansen 1992]
- ``gcv``          : minimise  ||r||² / (m - Σ F_n)²                                 [Golub et al. 1979]
- ``upre``         : minimise ||r||² + 2σ²ΣF - mσ², σ² = (noise_level·||d||)²/m        [Mallows 1973]
- ``discrepancy``  : largest λ with ||r|| <= τ · δ, δ = noise_level · ||d||          [Morozov 1966]

λ is returned *relative* to the operator scale  tr(AᴴA)/n = Σσ²/n, the same convention as the
``reg_lambda`` parameter of the Born-Tikhonov / Wiener / TSVD algorithm files.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

LAMBDA_RULES = ("manual", "l_curve", "gcv", "discrepancy", "upre")


@dataclass
class LambdaChoice:
    rule: str
    lam_rel: float                    # chosen λ relative to tr(AᴴA)/n
    lam_abs: float
    lambdas_rel: np.ndarray = field(default_factory=lambda: np.zeros(0))
    residual_norm: np.ndarray = field(default_factory=lambda: np.zeros(0))
    solution_norm: np.ndarray = field(default_factory=lambda: np.zeros(0))
    criterion: np.ndarray = field(default_factory=lambda: np.zeros(0))  # curvature / GCV / ||r|| - τδ

    def as_dict(self) -> dict[str, object]:
        return {"rule": self.rule, "lambda_rel": self.lam_rel, "lambda_abs": self.lam_abs}


def svd_path(
    s: np.ndarray, beta: np.ndarray, d_perp2: float, lams: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Residual norm, solution norm and Σ F_n for every λ in ``lams`` (absolute)."""
    s2 = s[None, :] ** 2
    F = s2 / (s2 + lams[:, None])
    res2 = np.sum(np.abs((1.0 - F) * beta[None, :]) ** 2, axis=1) + d_perp2
    sol2 = np.sum(np.abs(F * beta[None, :] / np.maximum(s[None, :], 1e-300)) ** 2, axis=1)
    return np.sqrt(res2), np.sqrt(sol2), np.sum(F, axis=1)


def _curvature(lr: np.ndarray, lx: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Signed curvature of the parametric curve (lr(t), lx(t))."""
    dr, dx = np.gradient(lr, t), np.gradient(lx, t)
    ddr, ddx = np.gradient(dr, t), np.gradient(dx, t)
    return (dr * ddx - ddr * dx) / np.maximum((dr ** 2 + dx ** 2) ** 1.5, 1e-300)


def choose_lambda(
    A: np.ndarray,
    d: np.ndarray,
    rule: str = "gcv",
    noise_level: float | None = None,
    tau: float = 1.02,
    n_lambdas: int = 60,
    lam_range_rel: tuple[float, float] = (1e-8, 1e2),
) -> LambdaChoice:
    """Pick λ for Tikhonov with ``rule`` (see module docstring). Returns the chosen λ and the full path."""
    if rule not in LAMBDA_RULES or rule == "manual":
        raise ValueError(f"rule must be one of {LAMBDA_RULES[1:]}, got {rule!r}")
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    beta = U.conj().T @ d
    d_perp2 = max(float(np.vdot(d, d).real - np.vdot(beta, beta).real), 0.0)
    scale = float(np.sum(s ** 2) / max(1, A.shape[1]))
    lams_rel = np.logspace(np.log10(lam_range_rel[0]), np.log10(lam_range_rel[1]), n_lambdas)
    lams = lams_rel * scale
    rn, xn, dof = svd_path(s, beta, d_perp2, lams)

    if rule == "l_curve":
        t = np.log(lams)
        crit = _curvature(np.log(rn + 1e-300), np.log(xn + 1e-300), t)
        inner = slice(2, -2) if crit.size > 6 else slice(None)
        k = int(np.argmax(crit[inner])) + (inner.start or 0)
    elif rule == "gcv":
        m = A.shape[0]
        crit = rn ** 2 / np.maximum(m - dof, 1e-12) ** 2
        k = int(np.argmin(crit))
    elif rule == "upre":
        if noise_level is None or noise_level <= 0:
            raise ValueError("UPRE needs noise_level > 0 (relative noise ||n|| / ||d||).")
        m = A.shape[0]
        sig2 = (noise_level * float(np.linalg.norm(d))) ** 2 / m
        crit = rn ** 2 + 2 * sig2 * dof - m * sig2
        k = int(np.argmin(crit))
    else:  # discrepancy
        if noise_level is None or noise_level <= 0:
            raise ValueError("The discrepancy principle needs noise_level > 0 (relative noise ||n|| / ||d||).")
        target = tau * noise_level * float(np.linalg.norm(d))
        crit = rn - target
        ok = np.nonzero(crit <= 0)[0]
        k = int(ok[-1]) if ok.size else 0  # largest λ that still fits the data to the noise level
    return LambdaChoice(rule, float(lams_rel[k]), float(lams[k]), lams_rel, rn, xn, crit)


__all__ = ["LAMBDA_RULES", "LambdaChoice", "choose_lambda", "svd_path"]
