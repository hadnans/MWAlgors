"""2D TM Electromagnetic Forward Operator (Method of Moments / Green's Function).

Uses the 2D scalar Helmholtz Green's function under the exp(+jwt) convention:
    G(r, r') = (-j / 4) * H0^(2)(k_b * |r - r'|)

Used both for generating physically consistent nonlinear multiple-scattering
datasets and as the forward solver for Born, Rytov, TSVD, CSI, MR-GNI, and
Level-Set reconstructions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Literal, Optional, Sequence
import numpy as np
from scipy.special import hankel2, j0, y0

from mwi_lab import C0
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.geometry.arrays import make_circular_array
from mwi_lab.geometry.grid import ImagingDomain


def hankel2_0(x: np.ndarray) -> np.ndarray:
    """H0^(2)(x). For real x this is J0 - j Y0, which is many times faster than the complex routine."""
    return hankel2(0, x) if np.iscomplexobj(x) else j0(x) - 1j * y0(x)


@dataclass
class Forward2DTMOperator:
    """Discretized 2D TM Integral Equation Operator for domain D and sensors S."""

    domain: ImagingDomain
    sensor_positions: np.ndarray  # [M, 3]
    frequency_hz: float
    permittivity_bg: complex = 1.0  # real (lossless) or complex eps* (lossy, exp(+jwt): Im <= 0)

    def __post_init__(self) -> None:
        self.pts_d = self.domain.points[:, :2]  # [N_cells, 2]
        self.pts_s = self.sensor_positions[:, :2]  # [M, 2]
        self.n_cells = self.pts_d.shape[0]
        self.n_sensors = self.pts_s.shape[0]
        self.cell_area = max(self.domain.dx * self.domain.dy, 1e-10)
        self.a_eq = float(np.sqrt(self.cell_area / np.pi))  # Richmond equivalent cell radius
        eps_bg = complex(self.permittivity_bg)
        if eps_bg.imag == 0.0:
            self.k_b = float(2.0 * np.pi * self.frequency_hz * np.sqrt(eps_bg.real) / C0)
        else:
            # Lossy background: principal sqrt gives Im(k_b) < 0 -> H0^(2)(k_b rho) decays.
            self.k_b = complex(2.0 * np.pi * self.frequency_hz * np.sqrt(eps_bg) / C0)

        self.G_S = self._build_gs()
        self.E_inc = self._build_einc()

    @cached_property
    def G_D(self) -> np.ndarray:
        """Domain-to-domain Green's matrix, built on first use: only the nonlinear solvers need it."""
        return self._build_gd()

    def _build_gd(self) -> np.ndarray:
        """Build domain-to-domain Green's matrix G_D [N_cells, N_cells] with Richmond self-term.

        On a regular grid the value depends only on the row and column offsets, so the Hankel
        function is evaluated once per offset instead of once per pair of cells.
        """
        ix = np.unique(self.pts_d[:, 0], return_inverse=True)[1]
        iy = np.unique(self.pts_d[:, 1], return_inverse=True)[1]
        dx = self.domain.dx * np.arange(ix.max() + 1)
        dy = self.domain.dy * np.arange(iy.max() + 1)
        dist = np.hypot(dy[:, None], dx[None, :])
        dist[0, 0] = 1.0  # temporary non-zero for Hankel; replaced by the self term below
        table = (-1j / 4.0) * (self.k_b ** 2) * self.cell_area * hankel2_0(self.k_b * dist)
        G = table[np.abs(iy[:, None] - iy[None, :]), np.abs(ix[:, None] - ix[None, :])]
        # Richmond self-cell analytic integral for circular cell of radius a_eq
        self_val = (-1j / 2.0) * (np.pi * self.k_b * self.a_eq * hankel2(1, self.k_b * self.a_eq) - 2j)
        np.fill_diagonal(G, self_val)
        return G.astype(np.complex128)

    def _build_gs(self) -> np.ndarray:
        """Build domain-to-sensor Green's matrix G_S [M, N_cells]."""
        diff = self.pts_s[:, None, :] - self.pts_d[None, :, :]
        dist = np.maximum(np.linalg.norm(diff, axis=-1), 1e-5)
        return ((-1j / 4.0) * (self.k_b ** 2) * self.cell_area * hankel2_0(self.k_b * dist)).astype(
            np.complex128
        )

    def _build_einc(self) -> np.ndarray:
        """Incident electric field E_inc [N_cells, M] from unit line sources at each sensor."""
        diff = self.pts_d[:, None, :] - self.pts_s[None, :, :]
        dist = np.maximum(np.linalg.norm(diff, axis=-1), 1e-5)
        return ((-1j / 4.0) * hankel2_0(self.k_b * dist)).astype(np.complex128)

    def forward_born(self, chi: np.ndarray) -> np.ndarray:
        """Linearized Born scattered field matrix F [M_rx, M_tx]."""
        chi_vec = chi.ravel()
        W = chi_vec[:, None] * self.E_inc
        return self.G_S @ W

    def forward_exact(self, chi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Full nonlinear MoM solve: (I - G_D diag(chi)) E = E_inc -> F = G_S diag(chi) E.

        Returns (E_total [N_cells, M_tx], F_scat [M_rx, M_tx]).
        """
        chi_vec = chi.ravel()
        A = np.eye(self.n_cells, dtype=np.complex128) - self.G_D * chi_vec[None, :]
        E_total = np.linalg.solve(A, self.E_inc)
        W = chi_vec[:, None] * E_total
        F_scat = self.G_S @ W
        return E_total, F_scat

    def born_linear_matrix(self) -> np.ndarray:
        """Assemble explicit linear Born sensitivity matrix A [(M*M), N_cells] so d = A @ chi."""
        # For each tx j, rx i: A[(j*M + i), n] = G_S[i, n] * E_inc[n, j]
        M = self.n_sensors
        N = self.n_cells
        A = np.empty((M * M, N), dtype=np.complex128)
        for j in range(M):
            A[j * M : (j + 1) * M, :] = self.G_S * self.E_inc[:, j][None, :]
        return A


def simulate_2d_dielectric_phantom(
    domain: Optional[ImagingDomain] = None,
    n_antennas: int = 16,
    radius_m: float = 0.08,
    frequencies_hz: Optional[np.ndarray] = None,
    permittivity_bg: float = 1.0,
    inclusion_center: tuple[float, float] = (0.015, -0.01),
    inclusion_radius_m: float = 0.012,
    inclusion_chi: complex = 0.8 - 0.1j,
    snr_db: Optional[float] = 35.0,
    seed: int = 42,
) -> tuple[MWIDataset, np.ndarray, list[Forward2DTMOperator]]:
    """Generate an exact MoM 2D TM multistatic scattered-field dataset + ground-truth chi map."""
    rng = np.random.default_rng(seed)
    if domain is None:
        domain = ImagingDomain(x_range=(-0.04, 0.04), y_range=(-0.04, 0.04), nx=17, ny=17)
    if frequencies_hz is None:
        frequencies_hz = np.array([2.0e9, 3.0e9, 4.0e9], dtype=np.float64)

    ant_pos = make_circular_array(n_antennas, radius_m)
    X = domain.points[:, 0].reshape(domain.grid_shape)
    Y = domain.points[:, 1].reshape(domain.grid_shape)
    chi_true = np.zeros(domain.grid_shape, dtype=np.complex128)
    mask = ((X - inclusion_center[0]) ** 2 + (Y - inclusion_center[1]) ** 2) <= inclusion_radius_m ** 2
    chi_true[mask] = inclusion_chi

    S = np.zeros((n_antennas, n_antennas, frequencies_hz.size), dtype=np.complex128)
    ops: list[Forward2DTMOperator] = []
    for fi, f in enumerate(frequencies_hz):
        op = Forward2DTMOperator(domain=domain, sensor_positions=ant_pos, frequency_hz=float(f), permittivity_bg=permittivity_bg)
        ops.append(op)
        _, F = op.forward_exact(chi_true)  # [M_rx, M_tx]
        # Store in MWIDataset convention S[tx, rx, f] = F[rx, tx]
        S[:, :, fi] = F.T

    if snr_db is not None:
        sig_pow = float(np.mean(np.abs(S) ** 2))
        if sig_pow > 0:
            sigma = np.sqrt((sig_pow / (10.0 ** (snr_db / 10.0))) / 2.0)
            S = S + sigma * (rng.standard_normal(S.shape) + 1j * rng.standard_normal(S.shape))

    pairs = np.array([(i, j) for i in range(n_antennas) for j in range(n_antennas)], dtype=np.int64)
    ds = MWIDataset(
        name="synthetic_2d_dielectric_tm",
        S=S,
        frequencies=frequencies_hz,
        antenna_positions=ant_pos,
        tx_rx_pairs=pairs,
        measurement_mode="multistatic",
        propagation_velocity=C0 / float(np.sqrt(permittivity_bg)),
        permittivity_bg=permittivity_bg,
        calibration_status="ideal_simulated_scattered",
        ground_truth={
            "chi_true": chi_true,
            "permittivity_map": permittivity_bg * (1.0 + chi_true.real),
            "targets": [{"x": inclusion_center[0], "y": inclusion_center[1], "z": 0.0, "radius_m": inclusion_radius_m}],
        },
        provenance="simulated",
        processing_history=["simulate_2d_dielectric_phantom(MoM)"],
        metadata={
            "seed": seed,
            "physical_assumptions": "2D TM full-wave Method of Moments (MoM) with Richmond cell regularization, exp(+jwt).",
        },
    )
    return ds, chi_true, ops


# ---------------------------------------------------------------------------
# Tissue phantoms with frequency-dependent permittivity per region (Feature 1)
# ---------------------------------------------------------------------------
@dataclass
class TissueRegion:
    """A region painted with a named tissue. Regions are painted in list order (later wins)."""

    tissue: str
    shape: Literal["circle", "ellipse", "ring"] = "circle"
    center: tuple[float, float] = (0.0, 0.0)
    radius_m: float = 0.01  # circle radius / ring outer radius / ellipse semi-axis x
    radius_y_m: Optional[float] = None  # ellipse semi-axis y
    inner_radius_m: float = 0.0  # ring inner radius

    def mask(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        dx, dy = X - self.center[0], Y - self.center[1]
        if self.shape == "circle":
            return dx ** 2 + dy ** 2 <= self.radius_m ** 2
        if self.shape == "ellipse":
            ry = self.radius_y_m or self.radius_m
            return (dx / self.radius_m) ** 2 + (dy / ry) ** 2 <= 1.0
        if self.shape == "ring":
            r2 = dx ** 2 + dy ** 2
            return (r2 <= self.radius_m ** 2) & (r2 >= self.inner_radius_m ** 2)
        raise ValueError(f"Unknown region shape: {self.shape}")


def breast_phantom_regions(tumor_center: tuple[float, float] = (0.012, -0.008), tumor_radius_m: float = 0.005) -> list[TissueRegion]:
    """Simple 2D breast cross-section: skin ring, adipose bulk, glandular ellipse, tumour."""
    return [
        TissueRegion("skin_wet", "ring", (0.0, 0.0), 0.034, inner_radius_m=0.032),
        TissueRegion("breast_adipose", "circle", (0.0, 0.0), 0.032),
        TissueRegion("breast_glandular", "ellipse", (-0.006, 0.004), 0.014, radius_y_m=0.009),
        TissueRegion("breast_tumor", "circle", tumor_center, tumor_radius_m),
    ]


def simulate_tissue_phantom(
    background: str = "breast_adipose",
    regions: Optional[Sequence[TissueRegion]] = None,
    domain: Optional[ImagingDomain] = None,
    n_antennas: int = 16,
    radius_m: float = 0.06,
    frequencies_hz: Optional[np.ndarray] = None,
    lossy_background: bool = True,
    snr_db: Optional[float] = 40.0,
    seed: int = 42,
) -> tuple[MWIDataset, list[np.ndarray], list[Forward2DTMOperator]]:
    """Exact 2D TM MoM data for a phantom whose regions are named tissues.

    For each frequency f: eps_r(x, f) from each region's Cole-Cole model, background eps_b(f),
    contrast chi(x, f) = eps_r(x, f) / eps_b(f) - 1, then (I - G_D chi) E = E_inc, F = G_S chi E.
    Returns (dataset, chi maps per frequency, operators).
    """
    from mwi_lab.physics.tissue import get_tissue

    rng = np.random.default_rng(seed)
    if domain is None:
        domain = ImagingDomain(x_range=(-0.04, 0.04), y_range=(-0.04, 0.04), nx=25, ny=25)
    if frequencies_hz is None:
        frequencies_hz = np.array([1.0e9, 1.5e9, 2.0e9], dtype=np.float64)
    regions = list(regions) if regions is not None else breast_phantom_regions()
    f = np.asarray(frequencies_hz, dtype=np.float64)
    X = domain.points[:, 0].reshape(domain.grid_shape)
    Y = domain.points[:, 1].reshape(domain.grid_shape)
    eps_bg = get_tissue(background).complex_permittivity(f)
    eps_maps = np.repeat(eps_bg[:, None, None], 1, axis=1) * np.ones((f.size,) + domain.grid_shape)
    label = np.full(domain.grid_shape, background, dtype=object)
    for reg in regions:
        m = reg.mask(X, Y)
        eps_maps[:, m] = get_tissue(reg.tissue).complex_permittivity(f)[:, None]
        label[m] = reg.tissue

    ant_pos = make_circular_array(n_antennas, radius_m)
    S = np.zeros((n_antennas, n_antennas, f.size), dtype=np.complex128)
    ops: list[Forward2DTMOperator] = []
    chis: list[np.ndarray] = []
    for fi, fr in enumerate(f):
        eb = complex(eps_bg[fi]) if lossy_background else float(eps_bg[fi].real)
        chi = eps_maps[fi] / eb - 1.0
        op = Forward2DTMOperator(domain=domain, sensor_positions=ant_pos, frequency_hz=float(fr), permittivity_bg=eb)
        _, F = op.forward_exact(chi)
        S[:, :, fi] = F.T
        ops.append(op)
        chis.append(chi)
    if snr_db is not None:
        pw = float(np.mean(np.abs(S) ** 2))
        if pw > 0:
            sd = np.sqrt((pw / 10.0 ** (snr_db / 10.0)) / 2.0)
            S = S + sd * (rng.standard_normal(S.shape) + 1j * rng.standard_normal(S.shape))
    fc = int(f.size // 2)
    eps_c = eps_maps[fc]
    from mwi_lab import EPS0

    pairs = np.array([(i, j) for i in range(n_antennas) for j in range(n_antennas)], dtype=np.int64)
    targets = [
        {"x": r.center[0], "y": r.center[1], "z": 0.0, "radius_m": r.radius_m, "tissue": r.tissue}
        for r in regions if "tumor" in r.tissue
    ]
    eb_c = eps_bg[fc]
    ds = MWIDataset(
        name=f"tissue_phantom_{background}",
        S=S,
        frequencies=f,
        antenna_positions=ant_pos,
        tx_rx_pairs=pairs,
        measurement_mode="multistatic",
        propagation_velocity=C0 / float(np.sqrt(eb_c.real)),
        permittivity_bg=float(eb_c.real),
        conductivity_bg=float(-eb_c.imag * 2 * np.pi * f[fc] * EPS0),
        calibration_status="ideal_simulated_scattered",
        ground_truth={
            "chi_true": chis[fc],
            "chi_per_freq": chis,
            "permittivity_map": eps_c.real,
            "conductivity_map": -eps_c.imag * 2.0 * np.pi * f[fc] * EPS0,
            "tissue_labels": label,
            "targets": targets,
        },
        provenance="simulated",
        processing_history=[f"simulate_tissue_phantom(bg={background}, regions={[r.tissue for r in regions]})"],
        metadata={
            "seed": seed,
            "background_medium": {"name": background, "f_ref_hz": float(f[fc]), "eps_r": float(eb_c.real),
                                  "sigma_s_m": float(-eb_c.imag * 2 * np.pi * f[fc] * EPS0),
                                  "velocity_m_s": C0 / float(np.sqrt(eb_c.real))},
            "background_eps_per_freq": eps_bg,
            "physical_assumptions": (
                "2D TM full-wave MoM, exp(+jwt), frequency-dependent eps*(f) per tissue region (Cole-Cole). "
                f"Background {'lossy complex' if lossy_background else 'real (loss ignored)'} eps_b(f). "
                "NOTE: built-in inverse solvers assume one real background permittivity (ds.permittivity_bg at the "
                "centre frequency); this mismatch is intentional realism, not a bug."
            ),
        },
    )
    return ds, chis, ops
