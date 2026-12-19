"""Point-spread-function (PSF) harness: the image of a point target, linked back to t and f.

Basis (Qwen §0.6): S(f) --IFFT--> s(t) --beamform--> I(r); image a point -> PSF.
- Axial mainlobe  ~ pulse duration ~ k_w / B  ->  delta_R = k_w v / (2 B)
- Cross-range     ~ aperture: delta_x ~ lambda_c R / (2 L)
- Sidelobes       ~ spectral window W(f) + aperture apodization
- Grating lobes   ~ element spacing > lambda_min / 2
- Unambiguous range R_max = v / (2 delta_f)

What "PSF" means depends on the algorithm (``SPEC.psf_kind``):
- ``linear``            true, shift-variant PSF (DAS, BPA, RMA, Huygens, adjoint)
- ``effective``         data-dependent response to ONE point target (DMAS, CF, MVDR, itDAS, MUSIC, CLEAN, l1/TV)
- ``resolution_kernel`` row of the model-resolution matrix V F V^H at r0 (Tikhonov, TSVD, Wiener)
- ``none``              no meaningful PSF (nonlinear / learned / preprocessing)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.signal import hilbert

from mwi_lab import C0
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain

#: -3 dB (half-power) mainlobe width of each window, in units of 1/B (amplitude response).
WINDOW_BROADENING: dict[str, float] = {
    "none": 0.886,
    "tukey": 1.0,
    "hamming": 1.30,
    "hann": 1.44,
    "kaiser": 1.30,  # beta ~ 6
    "blackman": 1.68,
}

#: Expected peak sidelobe level of each window [dB] (pulse / axial cut).
WINDOW_PSL_DB: dict[str, float] = {
    "none": -13.3, "tukey": -15.0, "hamming": -42.7, "hann": -31.5, "kaiser": -44.0, "blackman": -58.1,
}


@dataclass
class PSFResult:
    algorithm_id: str
    psf_kind: str
    r0: tuple[float, float]
    window: str
    image_db: np.ndarray                 # [ny, nx] normalized dB
    grid_x: np.ndarray
    grid_y: np.ndarray
    axial_dir: tuple[float, float]       # unit vector of the range (axial) direction
    cut_s: np.ndarray                    # distance along a cut [m], 0 at the peak
    axial_cut_db: np.ndarray
    cross_cut_db: np.ndarray
    freqs: np.ndarray = field(default_factory=lambda: np.zeros(0))
    spectrum_mag: np.ndarray = field(default_factory=lambda: np.zeros(0))
    window_curve: np.ndarray = field(default_factory=lambda: np.zeros(0))
    t: np.ndarray = field(default_factory=lambda: np.zeros(0))
    pulse_rf: np.ndarray = field(default_factory=lambda: np.zeros(0))
    pulse_env: np.ndarray = field(default_factory=lambda: np.zeros(0))
    measured: dict[str, float] = field(default_factory=dict)
    theory: dict[str, float] = field(default_factory=dict)
    filter_factors: dict[str, np.ndarray] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def comparison_rows(self) -> list[tuple[str, float, float, str]]:
        """(quantity, theory, measured, unit) rows for the numbers table."""
        rows = [
            ("Axial FWHM", self.theory.get("axial_fwhm_m", np.nan), self.measured.get("axial_fwhm_m", np.nan), "m"),
            ("Cross-range FWHM", self.theory.get("cross_fwhm_m", np.nan), self.measured.get("cross_fwhm_m", np.nan), "m"),
            ("Peak sidelobe (axial)", self.theory.get("psl_db", np.nan), self.measured.get("psl_axial_db", np.nan), "dB"),
            ("Pulse width (-3 dB)", self.theory.get("pulse_width_s", np.nan), self.measured.get("pulse_width_s", np.nan), "s"),
            ("Peak position error", 0.0, self.measured.get("peak_error_m", np.nan), "m"),
            ("Unambiguous range", self.theory.get("r_max_m", np.nan), np.nan, "m"),
        ]
        return rows


# ----------------------------------------------------------------------------- helpers
def _fwhm(s: np.ndarray, y_db: np.ndarray) -> float:
    """Width of the mainlobe around s=0 where the level is >= -3 dB (half power)."""
    if s.size < 3:
        return float("nan")
    i0 = int(np.argmin(np.abs(s)))
    lin = 10.0 ** (y_db / 10.0)
    peak = lin[i0]
    if peak <= 0:
        return float("nan")
    half = 0.5 * peak
    i = i0
    while i > 0 and lin[i] >= half:
        i -= 1
    j = i0
    while j < lin.size - 1 and lin[j] >= half:
        j += 1
    if i == 0 or j == lin.size - 1:
        return float("nan")  # mainlobe wider than the cut

    def cross(a: int, b: int) -> float:
        ya, yb = lin[a], lin[b]
        f = (half - ya) / (yb - ya) if yb != ya else 0.0
        return float(s[a] + f * (s[b] - s[a]))

    return cross(j - 1, j) - cross(i, i + 1)


def _psl_db(s: np.ndarray, y_db: np.ndarray) -> float:
    """Highest sidelobe [dB] outside the mainlobe.

    The mainlobe runs from the peak down to the first local minimum that lies below -6 dB, so small
    ripples on top of a broad (or interpolated) peak are not mistaken for sidelobes.
    """
    i0 = int(np.argmin(np.abs(s)))
    ref = y_db[i0]
    i = i0
    while i > 0 and (y_db[i - 1] < y_db[i] or y_db[i] - ref > -6.0):
        i -= 1
    j = i0
    while j < y_db.size - 1 and (y_db[j + 1] < y_db[j] or y_db[j] - ref > -6.0):
        j += 1
    side = np.concatenate([y_db[:i], y_db[j + 1:]])
    return float(np.max(side) - ref) if side.size else float("nan")


def _sample_cut(img_db: np.ndarray, domain: ImagingDomain, p0: np.ndarray, u: np.ndarray, half_len: float, n: int = 241) -> tuple[np.ndarray, np.ndarray]:
    s = np.linspace(-half_len, half_len, n)
    pts = p0[None, :] + s[:, None] * u[None, :]
    col = (pts[:, 0] - domain.x[0]) / (domain.x[1] - domain.x[0])
    row = (pts[:, 1] - domain.y[0]) / (domain.y[1] - domain.y[0])
    vals = map_coordinates(img_db, [row, col], order=1, mode="nearest")
    return s, vals


def _axial_direction(ant: np.ndarray, r0: np.ndarray) -> np.ndarray:
    """Range direction = from the nearest antenna towards r0 (monostatic radial direction)."""
    d = r0[None, :2] - ant[:, :2]
    k = int(np.argmin(np.linalg.norm(d, axis=1)))
    u = d[k] / (np.linalg.norm(d[k]) + 1e-18)
    return u


def theory_values(ds: MWIDataset, r0: tuple[float, float], window: str) -> dict[str, float]:
    """Closed-form PSF expectations from the RF sweep (B, delta_f) and geometry (L, R, spacing)."""
    out: dict[str, float] = {}
    v = float(ds.propagation_velocity)
    f = ds.frequencies if ds.frequencies is not None else np.zeros(0)
    if f.size >= 2:
        bw = float(f[-1] - f[0])
        df = float(np.median(np.diff(f)))
        fc = 0.5 * (f[0] + f[-1])
        kw = WINDOW_BROADENING.get(window, 1.0)
        out.update(
            bandwidth_hz=bw,
            center_freq_hz=fc,
            pulse_width_s=kw / bw,
            axial_fwhm_m=kw * v / (2.0 * bw),
            r_max_m=v / (2.0 * df),
            lambda_min_m=v / float(f[-1]),
            lambda_c_m=v / fc,
            psl_db=WINDOW_PSL_DB.get(window, np.nan),
        )
    if ds.antenna_positions is not None and ds.antenna_positions.shape[0] >= 2 and f.size >= 2:
        ant = ds.antenna_positions
        p0 = np.array([r0[0], r0[1]])
        u = _axial_direction(ant, np.array([r0[0], r0[1], 0.0]))
        perp = np.array([-u[1], u[0]])
        proj = (ant[:, :2] - p0[None, :]) @ perp
        L = float(np.ptp(proj))
        R = float(np.min(np.linalg.norm(ant[:, :2] - p0[None, :], axis=1)))
        out["aperture_m"] = L
        out["range_m"] = R
        if L > 0:
            out["cross_fwhm_m"] = 0.886 * out["lambda_c_m"] * R / (2.0 * L)
        spacing = np.sort(np.linalg.norm(np.diff(ant[:, :2], axis=0), axis=1))
        out["max_spacing_m"] = float(spacing[-1]) if spacing.size else np.nan
        ang = np.unwrap(np.sort(np.arctan2(ant[:, 1] - p0[1], ant[:, 0] - p0[0])))
        gaps = np.diff(np.concatenate([ang, ang[:1] + 2 * np.pi]))
        out["angular_coverage_deg"] = float(np.degrees(2 * np.pi - np.max(gaps)))
    return out


# ----------------------------------------------------------------------------- point-target data
def point_target_dataset(template: MWIDataset | None, r0: tuple[float, float], n_freq: int | None = None) -> MWIDataset:
    """Synthetic point target with the template's geometry, frequency grid, medium and mode."""
    from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers

    kw: dict[str, Any] = {}
    if template is not None and template.antenna_positions is not None:
        kw["antenna_positions"] = template.antenna_positions
    if template is not None and template.frequencies is not None and template.frequencies.size >= 2:
        kw.update(f_min_hz=float(template.frequencies[0]), f_max_hz=float(template.frequencies[-1]),
                  n_freq=int(n_freq or template.frequencies.size))
        kw["permittivity_bg"] = float(template.permittivity_bg)
        kw["measurement_mode"] = "multistatic" if template.is_multistatic else "monostatic"
    return simulate_point_scatterers([PointScatterer(float(r0[0]), float(r0[1]))], **kw)


def born_point_dataset(template: MWIDataset, domain: ImagingDomain, r0: tuple[float, float], freq_indices: list[int]) -> MWIDataset:
    """Multistatic Born data of a single-pixel contrast at r0 (exactly the inverse solvers' model)."""
    from mwi_lab.algorithms._core.operators import extract_data_and_operator

    pix = int(np.argmin(np.linalg.norm(domain.points[:, :2] - np.array(r0)[None, :], axis=1)))
    out = template.copy()
    S = np.zeros_like(template.S)
    m = template.S.shape[0]
    for fi in freq_indices:
        op, _, _ = extract_data_and_operator(template, domain, freq_index=fi)
        A = op.born_linear_matrix()
        S[:, :, fi] = A[:, pix].reshape(m, m)
    out.S = S
    out.provenance = "simulated"
    out.processing_history = ["born_point_target(PSF)"]
    return out


# ----------------------------------------------------------------------------- main entry
def compute_psf(
    registry: dict[str, Any],
    algorithm_id: str,
    domain: ImagingDomain,
    template: MWIDataset | None = None,
    r0: tuple[float, float] = (0.0, 0.0),
    window: str = "hann",
    beta: float = 6.0,
    params: dict[str, Any] | None = None,
) -> PSFResult:
    """Image a point target at ``r0`` with ``algorithm_id`` and measure the PSF vs theory."""
    from mwi_lab.algorithms.registry import execute_algorithm
    from mwi_lab.preprocessing.frequency import apply_frequency_window, build_spectral_window
    from mwi_lab.preprocessing.time_conversion import sparam_to_time

    entry = registry[algorithm_id]
    m = entry.manifest
    notes: list[str] = []
    if m.psf_kind == "none" or entry.kind != "image":
        raise ValueError(
            f"'{algorithm_id}' has no meaningful PSF (psf_kind={m.psf_kind!r}, kind={entry.kind!r}). "
            "Nonlinear / learned / preprocessing methods: inspect a point-target reconstruction instead."
        )

    filter_factors: dict[str, np.ndarray] = {}
    if m.input_lane == "multistatic_K":
        if template is None or not template.is_multistatic:
            from mwi_lab.synthetic.forward_2d import simulate_2d_dielectric_phantom

            template, _, _ = simulate_2d_dielectric_phantom(domain=domain, n_antennas=12, snr_db=None)
            notes.append("No multistatic dataset loaded: used a 12-antenna circular 2D TM template.")
        from mwi_lab.algorithms._core.operators import select_frequency_indices

        p_all = {**entry.default_params, **(params or {})}
        fidx = select_frequency_indices(template, int(p_all.get("freq_index", 0)), int(p_all.get("n_freqs", 1)))
        ds_run = born_point_dataset(template, domain, r0, fidx)
        ds_spec = ds_run
        if m.psf_kind == "resolution_kernel":
            filter_factors = _filter_factors(template, domain, entry, p_all)
            notes.append("Regularized inverse: the PSF is the model-resolution kernel R = V F V^H at r0.")
    else:
        ds_pt = point_target_dataset(template, r0)
        ds_w = apply_frequency_window(ds_pt, window=window, beta=beta) if window != "none" else ds_pt  # type: ignore[arg-type]
        if m.input_lane == "time_traces":
            ds_run = sparam_to_time(ds_pt, mode="bandpass", window=window, beta=beta, keep_complex=True)  # type: ignore[arg-type]
        else:
            ds_run = ds_w
        ds_spec = ds_pt
    if m.psf_kind == "effective":
        notes.append("Effective PSF: this algorithm is nonlinear / data-adaptive, so its response depends on the data (not a true convolution kernel).")

    res: ReconstructionResult = execute_algorithm(registry, algorithm_id, ds_run, domain, params)
    inten = np.asarray(res.intensity, dtype=np.float64)
    if inten.ndim != 2:
        raise ValueError("PSF analysis supports 2D imaging domains only.")
    norm = inten / (np.max(inten) + 1e-300)
    img_db = 10.0 * np.log10(np.maximum(norm, 1e-6))

    iy, ix = np.unravel_index(int(np.argmax(norm)), norm.shape)
    peak = np.array([domain.x[ix], domain.y[iy]])
    ant = ds_spec.antenna_positions if ds_spec.antenna_positions is not None else np.array([[0.0, -1.0, 0.0]])
    u = _axial_direction(ant, np.array([r0[0], r0[1], 0.0]))
    perp = np.array([-u[1], u[0]])
    half = 0.5 * min(float(np.ptp(domain.x)), float(np.ptp(domain.y)))
    s, ax_db = _sample_cut(img_db, domain, peak, u, half)
    _, cr_db = _sample_cut(img_db, domain, peak, perp, half)

    measured = {
        "axial_fwhm_m": _fwhm(s, ax_db),
        "cross_fwhm_m": _fwhm(s, cr_db),
        "psl_axial_db": _psl_db(s, ax_db),
        "psl_cross_db": _psl_db(s, cr_db),
        "peak_error_m": float(np.hypot(peak[0] - r0[0], peak[1] - r0[1])),
        "islr_db": float(10 * np.log10((np.sum(norm) - np.sum(norm[norm >= 0.5])) / (np.sum(norm[norm >= 0.5]) + 1e-300) + 1e-300)),
    }
    theory = theory_values(ds_spec, r0, window)
    if entry.psf_theory is not None:  # optional per-algorithm override in the algorithm file
        theory.update(entry.psf_theory(ds_spec, domain, **{**entry.default_params, **(params or {})}))
    if theory.get("angular_coverage_deg", 0.0) >= 180.0:
        notes.append(
            "Full-view aperture (>180 deg around r0): resolution is set by the wavelength, not only by the bandwidth, "
            "so the axial FWHM can be smaller than v/(2B)."
        )
    if theory.get("max_spacing_m", 0.0) > 0.5 * theory.get("lambda_min_m", np.inf):
        notes.append("Element spacing exceeds lambda_min/2: grating lobes are possible.")

    # f and t views of the point target (nearest-antenna channel)
    freqs = ds_spec.frequencies if ds_spec.frequencies is not None else np.zeros(0)
    spec_mag = np.zeros(0)
    w_curve = np.zeros(0)
    t = np.zeros(0)
    rf = np.zeros(0)
    env = np.zeros(0)
    ch_S = ds_spec.get_channel_S()
    if ch_S is not None and freqs.size:
        try:
            tx_pos, _ = ds_spec.get_tx_rx_positions()
        except ValueError:
            tx_pos = None
        k = 0
        if tx_pos is not None and tx_pos.shape[0] == ch_S.shape[0]:
            k = int(np.argmin(np.linalg.norm(tx_pos[:, :2] - np.array(r0)[None, :], axis=1)))
        spec_mag = np.abs(ch_S[k])
        w_curve = build_spectral_window(freqs.size, window=window, beta=beta)  # type: ignore[arg-type]
        try:
            ds_t = sparam_to_time(ds_spec, mode="bandpass", window=window, beta=beta, keep_complex=True)  # type: ignore[arg-type]
            t = np.asarray(ds_t.time)
            tr = np.asarray(ds_t.time_signals)[min(k, ds_t.time_signals.shape[0] - 1)]
            rf = np.real(tr) if np.iscomplexobj(tr) else tr
            env = np.abs(tr) if np.iscomplexobj(tr) else np.abs(hilbert(tr))
            if env.size:
                i0 = int(np.argmax(env))
                half_e = env[i0] / np.sqrt(2.0)
                i, j = i0, i0
                while i > 0 and env[i] >= half_e:
                    i -= 1
                while j < env.size - 1 and env[j] >= half_e:
                    j += 1
                measured["pulse_width_s"] = float(t[j] - t[i])
        except Exception as exc:  # noqa: BLE001 - t view is informative only
            notes.append(f"Time view unavailable: {exc}")

    return PSFResult(
        algorithm_id=algorithm_id,
        psf_kind=m.psf_kind,
        r0=(float(r0[0]), float(r0[1])),
        window=window,
        image_db=img_db,
        grid_x=domain.x,
        grid_y=domain.y,
        axial_dir=(float(u[0]), float(u[1])),
        cut_s=s,
        axial_cut_db=ax_db,
        cross_cut_db=cr_db,
        freqs=freqs,
        spectrum_mag=spec_mag,
        window_curve=w_curve,
        t=t,
        pulse_rf=rf,
        pulse_env=env,
        measured=measured,
        theory=theory,
        filter_factors=filter_factors,
        notes=notes,
    )


def _filter_factors(template: MWIDataset, domain: ImagingDomain, entry: Any, p: dict[str, Any]) -> dict[str, np.ndarray]:
    """Singular values sigma_n of A and the regularizer's filter factors F_n (Qwen §0.7)."""
    from mwi_lab.algorithms._core.operators import build_linear_system

    A, _ = build_linear_system(template, domain, int(p.get("freq_index", 0)), int(p.get("n_freqs", 1)))
    sv = np.linalg.svd(A, compute_uv=False)
    reg = entry.manifest.regularizer
    if reg == "tsvd":
        k = p.get("n_modes")
        if k is None:
            cum = np.cumsum(sv ** 2) / (np.sum(sv ** 2) + 1e-18)
            k = int(np.searchsorted(cum, float(p.get("energy_ratio", 0.99)))) + 1
        ff = (np.arange(sv.size) < int(k)).astype(np.float64)
    else:
        lam_rel = float(p.get("reg_lambda", p.get("noise_to_signal", 1e-2)))
        if p.get("lambda_rule", "manual") != "manual":
            from mwi_lab.algorithms._core.regularization import choose_lambda

            _, d = build_linear_system(template, domain, int(p.get("freq_index", 0)), int(p.get("n_freqs", 1)))
            lam_rel = choose_lambda(A, d, rule=p["lambda_rule"], noise_level=p.get("noise_level")).lam_rel
        lam = lam_rel * float(np.sum(sv ** 2) / max(1, A.shape[1]))  # same scaling as the solvers
        ff = sv ** 2 / (sv ** 2 + lam)
    return {"singular_values": sv, "filter_factors": ff}


def psf_vs_depth(
    registry: dict[str, Any],
    algorithm_id: str,
    domain: ImagingDomain,
    template: MWIDataset | None,
    positions: list[tuple[float, float]],
    window: str = "hann",
    params: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Axial / cross FWHM at several target positions (the PSF is shift-variant in real media)."""
    ax, cr = [], []
    for r in positions:
        res = compute_psf(registry, algorithm_id, domain, template, r, window=window, params=params)
        ax.append(res.measured["axial_fwhm_m"])
        cr.append(res.measured["cross_fwhm_m"])
    return {"positions": np.asarray(positions), "axial_fwhm_m": np.asarray(ax), "cross_fwhm_m": np.asarray(cr)}


__all__ = ["PSFResult", "compute_psf", "psf_vs_depth", "theory_values", "WINDOW_BROADENING", "C0"]
