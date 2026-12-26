"""Point-spread-function (PSF) harness: the image of a point target, linked back to t and f.

Basis (Qwen §0.6): S(f) --IFFT--> s(t) --beamform--> I(r); image a point -> PSF.
- Both widths follow from where the antennas are and which frequencies are used. `ideal_width` adds up the waves
  of all channels as perfect focusing would, for the real positions. Two limits have a formula:
  straight array far away: range k_w v / (2 B), cross-range 0.886 lambda_c R / (2 L);
  full ring: about 0.17 lambda_c if every antenna hears itself, 0.25 lambda_c with all pairs.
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

import time

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.signal import hilbert

from mwi_lab import C0
from mwi_lab.core.dataset import MWIDataset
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
    zoom_db: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))  # fine image around the target
    zoom_x: np.ndarray = field(default_factory=lambda: np.zeros(0))
    zoom_y: np.ndarray = field(default_factory=lambda: np.zeros(0))
    sidelobe_xy: tuple[float, float] | None = None  # strongest false echo in the image
    ideal_axial_db: np.ndarray = field(default_factory=lambda: np.zeros(0))  # perfect focusing, on cut_s
    ideal_cross_db: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def comparison_rows(self) -> list[tuple[str, float, float, str]]:
        """(quantity, possible, measured, unit) rows for the numbers table; NaN: there is no such value."""
        th, me = self.theory.get, self.measured.get
        return [
            ("Range width", th("axial_fwhm_m", np.nan), me("axial_fwhm_m", np.nan), "m"),
            ("Cross-range width", th("cross_fwhm_m", np.nan), me("cross_fwhm_m", np.nan), "m"),
            ("Strongest false echo", np.nan, me("sidelobe_db", np.nan), "dB"),
            ("False echo across", np.nan, me("psl_cross_db", np.nan), "dB"),
            ("Energy outside the spot", np.nan, me("islr_db", np.nan), "dB"),
            ("Position error", np.nan, me("peak_error_m", np.nan), "m"),
            ("Computing time", np.nan, me("time_s", np.nan), "s"),
        ]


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


def _dense_ends(values: np.ndarray, most: int) -> np.ndarray:
    """At most ``most`` evenly spread indices."""
    return np.unique(np.linspace(0, values.size - 1, min(most, values.size)).round().astype(int))


def ideal_width(ds: MWIDataset, r0: tuple[float, float], window: str, directions: np.ndarray, beta: float = 6.0,
                most_channels: int = 200, most_freqs: int = 48) -> np.ndarray:
    """-3 dB width of perfect focusing at ``r0`` along each unit vector, for the antennas and sweep of ``ds``.

    |sum over channels and frequencies of W(f) exp(-jk (path(r) - path(r0)))|^2. NaN if the spot is wider than 1.5 m.
    """
    from mwi_lab.preprocessing.frequency import build_spectral_window

    f = ds.frequencies
    if f is None or f.size < 2 or ds.antenna_positions is None:
        return np.full(len(directions), np.nan)
    tx, rx = ds.get_tx_rx_positions()
    ch = _dense_ends(np.arange(tx.shape[0]), most_channels)
    tx, rx = tx[ch], rx[ch]
    w = build_spectral_window(f.size, window=window, beta=beta)  # type: ignore[arg-type]
    pick = _dense_ends(f, most_freqs)  # the paths differ by centimetres, so few frequencies are enough
    k, w = 2 * np.pi * f[pick] / float(ds.propagation_velocity), w[pick]
    p0 = np.array([r0[0], r0[1], 0.0])
    path0 = np.linalg.norm(tx - p0, axis=1) + np.linalg.norm(rx - p0, axis=1)

    def level(points: np.ndarray) -> np.ndarray:
        extra = np.linalg.norm(points[:, None] - tx, axis=2) + np.linalg.norm(points[:, None] - rx, axis=2) - path0
        return np.abs(np.einsum("f,pcf->p", w, np.exp(-1j * extra[:, :, None] * k))) ** 2

    out = np.full(len(directions), np.nan)
    for i, u in enumerate(np.asarray(directions, dtype=np.float64)):
        half = 0.5 * float(ds.propagation_velocity) / float(np.mean(f))
        for _ in range(6):
            s = np.linspace(-half, half, 41)
            y = level(p0 + s[:, None] * np.array([u[0], u[1], 0.0]))
            width = _fwhm(s, 10 * np.log10(y / y[20] + 1e-12))
            if np.isfinite(width) and width > 0.25 * half:
                break
            half = 2.0 * half if not np.isfinite(width) else 1.5 * width
        out[i] = width if half < 1.5 else np.nan
    return out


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
            band_fwhm_m=kw * v / (2.0 * bw),
            r_max_m=v / (2.0 * df),
            lambda_min_m=v / float(f[-1]),
            lambda_c_m=v / fc,
            psl_db=WINDOW_PSL_DB.get(window, np.nan),
        )
    if ds.antenna_positions is not None and ds.antenna_positions.shape[0] >= 2 and f.size >= 2:
        ant = ds.antenna_positions
        r0 = (float(r0[0]), float(r0[1]))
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
        for name, width in zip(("axial_fwhm_m", "cross_fwhm_m"), ideal_width(ds, r0, window, np.stack([u, perp]))):
            if np.isfinite(width):
                out[name] = float(width)
        out["angular_coverage_deg"] = float(np.degrees(2 * np.pi - np.max(gaps)))
    return out


# ----------------------------------------------------------------------------- point-target data
def antenna_response(ds: MWIDataset | None) -> np.ndarray | None:
    """Mean first wave of the empty scan's transmissions, delays taken out, strongest value 1."""
    from mwi_lab.metrics.antenna_fidelity import keep_first_wave
    from mwi_lab.metrics.fidelity import spectral_fidelity

    if ds is None or ds.S is None or ds.frequencies is None or ds.frequencies.size < 8:
        return None
    S = ds.S if ds.reference_S is None else ds.reference_S
    f = ds.frequencies
    X = np.array([S[i, j] for i in range(S.shape[0]) for j in range(S.shape[1]) if i != j and np.any(S[i, j])])
    if not len(X):
        return None
    X = keep_first_wave(X, f)
    delay = spectral_fidelity(np.ones(f.size), X, f)[2]
    mean = np.mean(X * np.exp(2j * np.pi * f[None] * delay[:, None]), axis=0)
    return mean / max(float(np.abs(mean).max()), 1e-300)


def point_target_dataset(template: MWIDataset | None, r0: tuple[float, float], n_freq: int | None = None,
                         tissue: str | None = None, lossy: bool = True) -> MWIDataset:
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
    if tissue is None:
        return simulate_point_scatterers([PointScatterer(float(r0[0]), float(r0[1]))], **kw)
    # The wave travels in the tissue; the algorithm keeps one velocity, the tissue's at the band centre.
    from mwi_lab.physics.tissue import complex_wavenumber, resolve_model

    f = np.linspace(kw.get("f_min_hz", 1e9), kw.get("f_max_hz", 6e9), kw.get("n_freq", 101))
    model = resolve_model(tissue)
    middle = np.array([0.5 * (f[0] + f[-1])])
    velocity = float(2 * np.pi * middle[0] / complex_wavenumber(middle, model.complex_permittivity(middle))[0].real)
    kw["permittivity_bg"] = float((299792458.0 / velocity) ** 2)
    ds = simulate_point_scatterers([PointScatterer(float(r0[0]), float(r0[1]))], **kw)
    if lossy:
        k = complex_wavenumber(ds.frequencies, model.complex_permittivity(ds.frequencies))
        far = np.linalg.norm(ds.antenna_positions[:, :2] - np.array(r0, dtype=np.float64)[None], axis=1)
        length = far[:, None] + far[None, :]
        S = ds.S * np.exp(-1j * (k - 2 * np.pi * ds.frequencies / ds.propagation_velocity)[None, None, :] * length[:, :, None])
        ds.S = S / max(float(np.abs(S).max()), 1e-300) * float(np.abs(ds.S).max())
    return ds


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
def ideal_cut(ds, r0, window, direction, s, beta=6.0):
    """dB curve of perfect focusing along a line through r0. direction: unit vector (x, y); s: offsets in m."""
    from mwi_lab.preprocessing.frequency import build_spectral_window     # inside, like ideal_width does

    f = ds.frequencies
    tx, rx = ds.get_tx_rx_positions()
    ch = np.unique(np.linspace(0, len(tx) - 1, min(200, len(tx))).round().astype(int))
    pick = np.unique(np.linspace(0, f.size - 1, min(48, f.size)).round().astype(int))
    k = 2 * np.pi * f[pick] / float(ds.propagation_velocity)
    w = build_spectral_window(f.size, window=window, beta=beta)[pick]
    p0 = np.array([r0[0], r0[1], 0.0])
    pts = p0 + np.asarray(s)[:, None] * np.array([direction[0], direction[1], 0.0])

    def path(p):
        return np.linalg.norm(p[:, None] - tx[ch], axis=2) + np.linalg.norm(p[:, None] - rx[ch], axis=2)

    extra = path(pts) - path(p0[None])
    y = np.abs(np.einsum("f,pcf->p", w, np.exp(-1j * extra[:, :, None] * k))) ** 2
    return 10 * np.log10(np.maximum(y / (w.sum() * len(ch)) ** 2, 1e-6))


def _image(registry: dict[str, Any], algorithm_id: str, ds: MWIDataset, domain: ImagingDomain, params: dict[str, Any] | None) -> np.ndarray:
    from mwi_lab.algorithms.registry import execute_algorithm

    inten = np.asarray(execute_algorithm(registry, algorithm_id, ds, domain, params).intensity, dtype=np.float64)
    if inten.ndim != 2:
        raise ValueError("PSF analysis supports 2D imaging domains only.")
    return inten


def _zoom_domain(center: tuple[float, float], half: float, n: int = 61) -> ImagingDomain:
    x, y = float(center[0]), float(center[1])
    return ImagingDomain(x_range=(x - half, x + half), y_range=(y - half, y + half), nx=n, ny=n)


def _prepare(entry: Any, ds: MWIDataset, window: str, beta: float) -> MWIDataset:
    """Point-target data in the form the algorithm reads (not for the matrix inverses)."""
    from mwi_lab.preprocessing.frequency import apply_frequency_window
    from mwi_lab.preprocessing.time_conversion import sparam_to_time

    if entry.manifest.input_lane == "time_traces":
        return sparam_to_time(ds, mode="bandpass", window=window, beta=beta, keep_complex=True)  # type: ignore[arg-type]
    return apply_frequency_window(ds, window=window, beta=beta) if window != "none" else ds  # type: ignore[arg-type]


def compute_psf(
    registry: dict[str, Any],
    algorithm_id: str,
    domain: ImagingDomain,
    template: MWIDataset | None = None,
    r0: tuple[float, float] = (0.0, 0.0),
    window: str = "hann",
    beta: float = 6.0,
    params: dict[str, Any] | None = None,
    tissue: str | None = None,
    tissue_lossy: bool = True,
    response: np.ndarray | None = None,
) -> PSFResult:
    """Image a point target at ``r0`` with ``algorithm_id`` and measure the PSF vs theory."""
    from mwi_lab.preprocessing.frequency import build_spectral_window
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
        ds_pt = point_target_dataset(template, r0, tissue=tissue, lossy=tissue_lossy)
        if response is not None and ds_pt.frequencies is not None and response.size == ds_pt.frequencies.size:
            ds_pt.S = ds_pt.S * response[None, None, :]
        ds_run = _prepare(entry, ds_pt, window, beta)
        ds_spec = ds_pt
    if m.psf_kind == "effective":
        notes.append("Effective PSF: this algorithm is nonlinear / data-adaptive, so its response depends on the data (not a true convolution kernel).")

    started = time.perf_counter()
    inten = _image(registry, algorithm_id, ds_run, domain, params)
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
    zoom, zx, zy = np.zeros((0, 0)), np.zeros(0), np.zeros(0)
    widths = [theory.get(q, np.nan) for q in ("axial_fwhm_m", "cross_fwhm_m")]
    if m.input_lane != "multistatic_K" and np.any(np.isfinite(widths)):  # the inverses are tied to their own grid
        # The picture's pixels are too coarse to measure a spot of a few pixels, so image its surroundings again.
        spot = float(np.nanmax(widths))
        for _ in range(2):
            fine = _zoom_domain(r0, min(3.0 * spot, 0.5 * max(float(np.ptp(domain.x)), float(np.ptp(domain.y)))))
            began = time.perf_counter()
            z = _image(registry, algorithm_id, ds_run, fine, params)
            fine_s = time.perf_counter() - began
            zy_i, zx_i = np.unravel_index(int(np.argmax(z)), z.shape)
            top = np.array([fine.x[zx_i], fine.y[zy_i]])
            z_db = 10.0 * np.log10(np.maximum(z / (np.max(z) + 1e-300), 1e-6))
            zs, z_ax = _sample_cut(z_db, fine, top, u, 0.5 * float(np.ptp(fine.x)))
            _, z_cr = _sample_cut(z_db, fine, top, perp, 0.5 * float(np.ptp(fine.x)))
            got = _fwhm(zs, z_ax), _fwhm(zs, z_cr)
            if not (np.all(np.isfinite(got)) and max(got) < 0.2 * spot):
                break
            spot = 2.0 * max(got)  # an adaptive method: a much smaller spot, look closer
        reach = 0.5 * float(np.ptp(fine.x))
        if np.max(np.abs(peak - top)) <= reach + max(domain.dx, domain.dy):  # else the highest point is a false echo
            peak = top
            measured.update(axial_fwhm_m=got[0], cross_fwhm_m=got[1], peak_error_m=float(np.hypot(*(top - np.array(r0)))))
            inside = np.abs(s) <= reach * 0.99
            _, wide_ax = _sample_cut(img_db, domain, peak, u, half)
            _, wide_cr = _sample_cut(img_db, domain, peak, perp, half)
            mid = s.size // 2
            merged = np.unique(np.concatenate([s[~inside], zs]))
            ax_db = np.where(np.abs(merged) <= reach, np.interp(merged, zs, z_ax), np.interp(merged, s, wide_ax - wide_ax[mid]))
            cr_db = np.where(np.abs(merged) <= reach, np.interp(merged, zs, z_cr), np.interp(merged, s, wide_cr - wide_cr[mid]))
            s = merged
            zoom, zx, zy = z_db, fine.x, fine.y
            if fine_s < 1.0:  # quick enough for a finer picture; the numbers stay from the measuring grid
                finer = _zoom_domain(r0, reach, n=121)
                zz = _image(registry, algorithm_id, ds_run, finer, params)
                zoom, zx, zy = 10.0 * np.log10(np.maximum(zz / (np.max(zz) + 1e-300), 1e-6)), finer.x, finer.y
        else:
            notes.append(f"The strongest point lies {1e3 * measured['peak_error_m']:.0f} mm from the target: this image would mislead.")
    side_xy = None
    a_w, c_w = measured["axial_fwhm_m"], measured["cross_fwhm_m"]
    if np.isfinite(a_w) and np.isfinite(c_w):
        gx, gy = np.meshgrid(domain.x - peak[0], domain.y - peak[1])
        along, across = gx * u[0] + gy * u[1], gx * perp[0] + gy * perp[1]
        # 1.5 widths is just outside the first zero for every window; one pixel more for the picture's own coarseness.
        pixel = max(domain.dx, domain.dy)
        outside = (along / (1.5 * a_w + pixel)) ** 2 + (across / (1.5 * c_w + pixel)) ** 2 > 1.0
        if outside.any():
            j = int(np.argmax(np.where(outside, img_db, -np.inf)))
            measured["sidelobe_db"] = float(img_db.flat[j])
            side_xy = (float(peak[0] + gx.flat[j]), float(peak[1] + gy.flat[j]))
    if entry.psf_theory is not None:  # optional per-algorithm override in the algorithm file
        theory.update(entry.psf_theory(ds_spec, domain, **{**entry.default_params, **(params or {})}))
    if theory.get("angular_coverage_deg", 0.0) >= 180.0:
        notes.append(
            "The antennas surround the target, so the wavelength sets the resolution and not only the bandwidth: "
            "the range width can be smaller than v/(2B)."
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
                measured["pulse_width_s"] = _fwhm(t - t[i0], 20.0 * np.log10(env / (env[i0] + 1e-300) + 1e-9))
        except Exception as exc:  # noqa: BLE001 - t view is informative only
            notes.append(f"Time view unavailable: {exc}")

    measured["time_s"] = time.perf_counter() - started
    ideal_ax, ideal_cr = np.zeros(0), np.zeros(0)
    if m.input_lane != "multistatic_K" and ds_spec.antenna_positions is not None and freqs.size >= 2:
        ideal_ax = ideal_cut(ds_spec, r0, window, u, s, beta)
        ideal_cr = ideal_cut(ds_spec, r0, window, perp, s, beta)

    return PSFResult(
        ideal_axial_db=ideal_ax,
        ideal_cross_db=ideal_cr,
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
        zoom_db=zoom,
        zoom_x=zx,
        zoom_y=zy,
        sidelobe_xy=side_xy,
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


@dataclass
class SeparationResult:
    """Two equal targets at growing distance, along the range (or cross-range) direction."""

    separations_m: np.ndarray
    dip_db: np.ndarray  # how far the level between them falls below the weaker one
    smallest_m: float  # two peaks from here on (NaN: never)
    profiles: list[tuple[np.ndarray, np.ndarray]]  # (offset, dB) along the line through both
    direction: tuple[float, float]


def separate_two_targets(
    registry: dict[str, Any], algorithm_id: str, template: MWIDataset | None, r0: tuple[float, float] = (0.0, 0.0),
    direction: str = "range", window: str = "hann", params: dict[str, Any] | None = None, n: int = 9, dip_db: float = 3.0,
) -> SeparationResult:
    """Smallest distance at which two equal point targets show as two, with ``dip_db`` between them.

    A spot width alone does not tell: the echoes of the two add up as waves, and an adaptive method answers two
    targets differently from one.
    """
    from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers

    entry = registry[algorithm_id]
    if entry.manifest.input_lane == "multistatic_K" or entry.kind != "image" or entry.manifest.psf_kind == "none":
        raise ValueError("The two-target test is for methods that focus time signals or S-parameters directly.")
    base = point_target_dataset(template, r0)
    u = _axial_direction(base.antenna_positions, np.array([r0[0], r0[1], 0.0]))  # type: ignore[arg-type]
    if direction != "range":
        u = np.array([-u[1], u[0]])
    width = float(ideal_width(base, r0, window, u[None])[0])
    if not np.isfinite(width):
        raise ValueError("The antennas cannot focus in this direction.")
    f = base.frequencies
    assert f is not None
    gaps = width * np.linspace(0.6, 2.6, n)
    dips, profiles = [], []
    fine = _zoom_domain(r0, 2.6 * width, 73)
    for gap in gaps:
        ends = [np.array(r0) - 0.5 * gap * u, np.array(r0) + 0.5 * gap * u]
        ds = simulate_point_scatterers(
            [PointScatterer(float(p[0]), float(p[1])) for p in ends], antenna_positions=base.antenna_positions,
            f_min_hz=float(f[0]), f_max_hz=float(f[-1]), n_freq=f.size, permittivity_bg=float(base.permittivity_bg),
            measurement_mode="multistatic" if base.is_multistatic else "monostatic",
        )
        img = _image(registry, algorithm_id, _prepare(entry, ds, window, 6.0), fine, params)
        db = 10.0 * np.log10(np.maximum(img / (np.max(img) + 1e-300), 1e-6))
        s, y = _sample_cut(db, fine, np.array(r0, dtype=np.float64), u, 2.5 * width)
        near = [y[np.abs(s - sign * 0.5 * gap) <= 0.35 * gap] for sign in (-1, 1)]
        between = y[np.abs(s) <= 0.25 * gap]
        dips.append(float(min(np.max(v) for v in near) - np.min(between)))
        profiles.append((s, y))
    ok = np.asarray(dips) >= dip_db
    first = next((i for i in range(n) if ok[i:].all()), None)
    return SeparationResult(gaps, np.asarray(dips), float(gaps[first]) if first is not None else float("nan"), profiles, (float(u[0]), float(u[1])))


def resolution_map(
    ds: MWIDataset, domain: ImagingDomain, window: str = "hann", n: int = 11,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(x, y, width [ny, nx]): the widest -3 dB width over all directions, for perfect focusing."""
    x, y = np.linspace(domain.x[0], domain.x[-1], n), np.linspace(domain.y[0], domain.y[-1], n)
    ang = np.arange(4) * np.pi / 4
    dirs = np.column_stack([np.cos(ang), np.sin(ang)])
    out = np.full((n, n), np.nan)
    for i, yy in enumerate(y):
        for j, xx in enumerate(x):
            w = ideal_width(ds, (float(xx), float(yy)), window, dirs, most_channels=100, most_freqs=20)
            out[i, j] = np.nan if np.any(~np.isfinite(w)) else float(np.max(w))
    return x, y, out


__all__ = [
    "C0", "PSFResult", "SeparationResult", "WINDOW_BROADENING", "compute_psf", "ideal_width", "psf_vs_depth", "resolution_map",
    "separate_two_targets", "theory_values",
]
