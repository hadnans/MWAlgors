"""Tissue dielectric library and dispersion-aware wave physics.

Convention: time-harmonic exp(+jwt). Complex relative permittivity is

    eps*(w) = eps'(w) - j eps''(w),   eps'' >= 0 for passive media,

and the complex wavenumber k = (w/c0) sqrt(eps*) = beta - j alpha has Im(k) <= 0,
so a plane wave exp(j(wt - k z)) decays as exp(-alpha z).

Models
------
* 4-term Cole-Cole (Gabriel et al. 1996):

      eps*(w) = eps_inf + sum_n  d_eps_n / (1 + (j w tau_n)^(1 - alpha_n))  +  sigma_i / (j w eps0)

  Gabriel S., Lau R.W., Gabriel C., "The dielectric properties of biological tissues:
  III. Parametric models for the dielectric spectrum of tissues", Phys. Med. Biol. 41
  (1996) 2271-2293.
* 1-pole Cole-Cole fits of breast tissue, 0.5-20 GHz (Lazebnik et al. 2007):
  Lazebnik M. et al., "A large-scale study of the ultrawideband microwave dielectric
  properties of normal, benign and malignant breast tissues obtained from cancer
  surgeries", Phys. Med. Biol. 52 (2007) 6093-6115 (median fits).
* Debye water: Kaatze U., "Complex permittivity of water as a function of frequency
  and temperature", J. Chem. Eng. Data 34 (1989) 371-374.

All table values are transcribed; see docs/REFERENCE_AUDIT.md (Feature 1) for the
verification status of each table.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, Protocol, Sequence, runtime_checkable
import numpy as np

from mwi_lab import C0, EPS0, MU0

ETA0: float = float(np.sqrt(MU0 / EPS0))  # free-space wave impedance (ohm)
NEPER_TO_DB: float = 20.0 / np.log(10.0)  # 8.6859 dB/Np


def _omega(f: np.ndarray | float) -> np.ndarray:
    f_arr = np.atleast_1d(np.asarray(f, dtype=np.float64))
    if np.any(f_arr <= 0.0):
        raise ValueError("Frequencies must be strictly positive (Hz).")
    return 2.0 * np.pi * f_arr


@runtime_checkable
class DielectricModel(Protocol):
    """Anything that returns eps*(f) (exp(+jwt), eps'' >= 0 as -Im)."""

    name: str

    def complex_permittivity(self, f_hz: np.ndarray | float) -> np.ndarray: ...


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ColeColeTerm:
    """One dispersion: d_eps / (1 + (j w tau)^(1 - alpha))."""

    delta_eps: float
    tau_s: float
    alpha: float = 0.0


@dataclass(frozen=True)
class ColeColeModel:
    """Multi-pole Cole-Cole model with static ionic conductivity (Gabriel 1996 eq. 3).

    eps*(w) = eps_inf + sum_n d_eps_n / (1 + (j w tau_n)^(1-alpha_n)) + sigma_i / (j w eps0)
    Debye is the special case alpha_n = 0.
    """

    name: str
    eps_inf: float
    terms: tuple[ColeColeTerm, ...]
    sigma_i: float = 0.0
    citation: str = ""
    valid_range_hz: tuple[float, float] = (10.0, 100e9)
    description: str = ""

    def complex_permittivity(self, f_hz: np.ndarray | float) -> np.ndarray:
        w = _omega(f_hz)
        eps = np.full(w.shape, self.eps_inf, dtype=np.complex128)
        for t in self.terms:
            if t.delta_eps == 0.0:
                continue
            eps += t.delta_eps / (1.0 + (1j * w * t.tau_s) ** (1.0 - t.alpha))
        if self.sigma_i:
            eps += self.sigma_i / (1j * w * EPS0)
        return eps


@dataclass(frozen=True)
class ConstantModel:
    """Frequency-flat eps' with constant conductivity: eps* = eps_r - j sigma/(w eps0)."""

    name: str
    eps_r: float
    sigma_s_m: float = 0.0
    citation: str = "user-defined"
    valid_range_hz: tuple[float, float] = (1.0, 1e12)
    description: str = ""

    def complex_permittivity(self, f_hz: np.ndarray | float) -> np.ndarray:
        w = _omega(f_hz)
        return self.eps_r - 1j * self.sigma_s_m / (w * EPS0)


@dataclass(frozen=True)
class TabulatedModel:
    """Measured eps*(f) table, interpolated linearly in log-frequency. NaN outside the table."""

    name: str
    f_hz: np.ndarray
    eps_real: np.ndarray
    eps_imag: np.ndarray  # eps'' >= 0
    citation: str = "measured (CSV import)"
    description: str = ""

    @property
    def valid_range_hz(self) -> tuple[float, float]:
        return float(np.min(self.f_hz)), float(np.max(self.f_hz))

    def complex_permittivity(self, f_hz: np.ndarray | float) -> np.ndarray:
        f = np.atleast_1d(np.asarray(f_hz, dtype=np.float64))
        lf, lt = np.log(f), np.log(self.f_hz)
        re = np.interp(lf, lt, self.eps_real, left=np.nan, right=np.nan)
        im = np.interp(lf, lt, self.eps_imag, left=np.nan, right=np.nan)
        return re - 1j * im


MixRule = Literal["maxwell_garnett", "bruggeman"]


@dataclass(frozen=True)
class MixtureModel:
    """Two-phase mixture of spherical inclusions (volume fraction ``fraction``) in a host."""

    name: str
    host: DielectricModel
    inclusion: DielectricModel
    fraction: float
    rule: MixRule = "maxwell_garnett"
    citation: str = "Sihvola, Electromagnetic Mixing Formulas and Applications, IEE 1999"
    description: str = ""

    @property
    def valid_range_hz(self) -> tuple[float, float]:
        a = getattr(self.host, "valid_range_hz", (0.0, np.inf))
        b = getattr(self.inclusion, "valid_range_hz", (0.0, np.inf))
        return max(a[0], b[0]), min(a[1], b[1])

    def complex_permittivity(self, f_hz: np.ndarray | float) -> np.ndarray:
        eh = self.host.complex_permittivity(f_hz)
        ei = self.inclusion.complex_permittivity(f_hz)
        if self.rule == "maxwell_garnett":
            return maxwell_garnett(eh, ei, self.fraction)
        if self.rule == "bruggeman":
            return bruggeman(eh, ei, self.fraction)
        raise ValueError(f"Unknown mixing rule: {self.rule}")


@dataclass(frozen=True)
class TemperatureAdjustedModel:
    """Linear temperature hook around a reference temperature T0.

    eps'(T) = eps'(T0) * (1 + c_eps * (T - T0)),  sigma(T) = sigma(T0) * (1 + c_sigma * (T - T0))

    The coefficients are user inputs (per kelvin). No tissue-specific defaults are shipped
    because published coefficients vary by tissue and band (see REFERENCE_AUDIT.md).
    """

    name: str
    base: DielectricModel
    temperature_c: float
    reference_temperature_c: float = 37.0
    c_eps_per_k: float = 0.0
    c_sigma_per_k: float = 0.0
    citation: str = "linear temperature hook (user coefficients)"
    description: str = ""

    @property
    def valid_range_hz(self) -> tuple[float, float]:
        return getattr(self.base, "valid_range_hz", (0.0, np.inf))

    def complex_permittivity(self, f_hz: np.ndarray | float) -> np.ndarray:
        eps = self.base.complex_permittivity(f_hz)
        dt = self.temperature_c - self.reference_temperature_c
        return eps.real * (1.0 + self.c_eps_per_k * dt) + 1j * eps.imag * (1.0 + self.c_sigma_per_k * dt)


# ---------------------------------------------------------------------------
# Library
# ---------------------------------------------------------------------------
_GABRIEL = "Gabriel, Lau & Gabriel, Phys. Med. Biol. 41 (1996) 2271, Table 1"
_LAZEBNIK = "Lazebnik et al., Phys. Med. Biol. 52 (2007) 6093, median Cole-Cole fit (0.5-20 GHz)"
_PS, _NS, _US, _MS = 1e-12, 1e-9, 1e-6, 1e-3


def _gabriel(name: str, ef: float, p1: tuple[float, float, float], p2: tuple[float, float, float],
             sig: float, p3: tuple[float, float, float], p4: tuple[float, float, float], desc: str) -> ColeColeModel:
    """Build a 4-term Gabriel model; taus given in ps, ns, us, ms respectively."""
    return ColeColeModel(
        name=name,
        eps_inf=ef,
        terms=(
            ColeColeTerm(p1[0], p1[1] * _PS, p1[2]),
            ColeColeTerm(p2[0], p2[1] * _NS, p2[2]),
            ColeColeTerm(p3[0], p3[1] * _US, p3[2]),
            ColeColeTerm(p4[0], p4[1] * _MS, p4[2]),
        ),
        sigma_i=sig,
        citation=_GABRIEL,
        valid_range_hz=(10.0, 100e9),
        description=desc,
    )


def _lazebnik(name: str, ef: float, de: float, tau_ps: float, alpha: float, sig: float, desc: str) -> ColeColeModel:
    return ColeColeModel(
        name=name, eps_inf=ef, terms=(ColeColeTerm(de, tau_ps * _PS, alpha),), sigma_i=sig,
        citation=_LAZEBNIK, valid_range_hz=(0.5e9, 20e9), description=desc,
    )


def _build_library() -> dict[str, DielectricModel]:
    lib: dict[str, DielectricModel] = {}
    # --- Gabriel 1996 four-term Cole-Cole parameters ---
    #            ef     (de1, tau1 ps, a1)      (de2, tau2 ns, a2)       sig      (de3, tau3 us, a3)        (de4, tau4 ms, a4)
    rows = [
        ("skin_dry", 4.0, (32.0, 7.234, 0.00), (1100.0, 32.481, 0.20), 0.0002, (0.0, 159.155, 0.20), (0.0, 15.915, 0.20), "Skin, dry (stratum corneum dominated)"),
        ("skin_wet", 4.0, (39.0, 7.958, 0.10), (280.0, 79.577, 0.00), 0.0004, (3.0e4, 1.592, 0.16), (3.0e4, 1.592, 0.20), "Skin, wet"),
        ("fat", 2.5, (3.0, 7.958, 0.20), (15.0, 15.915, 0.10), 0.010, (3.3e4, 159.155, 0.05), (1.0e7, 7.958, 0.01), "Fat (not infiltrated)"),
        ("muscle", 4.0, (50.0, 7.234, 0.10), (7000.0, 353.678, 0.10), 0.200, (1.2e6, 318.310, 0.10), (2.5e7, 2.274, 0.00), "Muscle"),
        ("blood", 4.0, (56.0, 8.377, 0.10), (5200.0, 132.629, 0.10), 0.700, (0.0, 159.155, 0.20), (0.0, 15.915, 0.00), "Blood"),
        ("bone_cortical", 2.5, (10.0, 13.263, 0.20), (180.0, 79.577, 0.20), 0.020, (5.0e3, 159.155, 0.20), (1.0e5, 15.915, 0.00), "Bone, cortical"),
        ("bone_cancellous", 2.5, (18.0, 13.263, 0.22), (300.0, 79.577, 0.25), 0.070, (2.0e4, 159.155, 0.20), (2.0e7, 15.915, 0.00), "Bone, cancellous"),
        ("brain_grey", 4.0, (45.0, 7.958, 0.10), (400.0, 15.915, 0.15), 0.020, (2.0e5, 106.103, 0.22), (4.5e7, 5.305, 0.00), "Brain, grey matter"),
        ("brain_white", 4.0, (32.0, 7.958, 0.10), (100.0, 7.958, 0.10), 0.020, (4.0e4, 53.052, 0.30), (3.5e7, 7.958, 0.02), "Brain, white matter"),
        ("liver", 4.0, (39.0, 8.842, 0.10), (6000.0, 530.516, 0.20), 0.020, (5.0e4, 22.736, 0.20), (3.0e7, 15.915, 0.05), "Liver"),
        ("lung_inflated", 2.5, (18.0, 7.958, 0.10), (500.0, 63.662, 0.10), 0.030, (2.5e5, 159.155, 0.20), (4.0e7, 7.958, 0.00), "Lung, inflated"),
        ("breast_fat", 2.5, (3.0, 17.680, 0.10), (15.0, 63.660, 0.10), 0.010, (5.0e4, 454.700, 0.10), (2.0e7, 13.260, 0.00), "Breast fat (Gabriel)"),
    ]
    for name, ef, p1, p2, sig, p3, p4, desc in rows:
        lib[name] = _gabriel(name, ef, p1, p2, sig, p3, p4, desc)
    # --- Lazebnik 2007 single-pole medians (0.5-20 GHz) ---
    lib["breast_adipose"] = _lazebnik("breast_adipose", 3.140, 1.708, 14.65, 0.233, 0.036, "Breast, 85-100 % adipose (Lazebnik group 1 median)")
    lib["breast_glandular"] = _lazebnik("breast_glandular", 7.821, 41.48, 10.66, 0.047, 0.713, "Breast, 0-30 % adipose / fibroglandular (Lazebnik group 3 median)")
    lib["breast_tumor"] = _lazebnik("breast_tumor", 6.749, 50.09, 10.50, 0.051, 0.794, "Breast, malignant (Lazebnik median)")
    # --- coupling media ---
    lib["water_25C"] = ColeColeModel(
        "water_25C", eps_inf=5.2, terms=(ColeColeTerm(78.36 - 5.2, 8.27 * _PS, 0.0),), sigma_i=0.0,
        citation="Kaatze, J. Chem. Eng. Data 34 (1989) 371 (single Debye, 25 C)", valid_range_hz=(1e6, 50e9),
        description="Pure water, Debye, 25 C (coupling medium)",
    )
    # --- container walls: typical handbook values near 3 GHz, not measured ones ---
    for name, er, sig, desc in (
        ("glass_borosilicate", 4.6, 0.004, "Borosilicate (lab) glass, typical value"),
        ("glass_soda_lime", 6.9, 0.014, "Soda-lime (window) glass, typical value"),
        ("acrylic", 2.6, 0.003, "Acrylic / PMMA, typical value"),
    ):
        lib[name] = ConstantModel(name, er, sig, citation="typical value, unverified: measure your own part", description=desc)
    lib["air"] = ConstantModel("air", 1.0, 0.0, citation="vacuum approximation", description="Air / vacuum")
    return lib


TISSUE_LIBRARY: dict[str, DielectricModel] = _build_library()
_USER_TISSUES: dict[str, DielectricModel] = {}


def list_tissues() -> list[str]:
    """Names of built-in plus user-registered tissues."""
    return sorted(set(TISSUE_LIBRARY) | set(_USER_TISSUES))


def get_tissue(name: str) -> DielectricModel:
    if name in _USER_TISSUES:
        return _USER_TISSUES[name]
    if name in TISSUE_LIBRARY:
        return TISSUE_LIBRARY[name]
    raise KeyError(f"Unknown tissue '{name}'. Available: {', '.join(list_tissues())}")


def register_tissue(model: DielectricModel, overwrite: bool = False) -> DielectricModel:
    """Add a custom/imported/mixture tissue to the session library."""
    if model.name in TISSUE_LIBRARY and not overwrite:
        raise ValueError(f"'{model.name}' is a built-in tissue; choose another name.")
    _USER_TISSUES[model.name] = model
    return model


def resolve_model(model_or_name: DielectricModel | str) -> DielectricModel:
    return get_tissue(model_or_name) if isinstance(model_or_name, str) else model_or_name


def _column_kind(label: str) -> str:
    """'f', 're', 'im', 'sigma', 'tand' or '' for one header cell."""
    t = label.lower().replace("\u03b5", "e").replace("\u03c3", "sigma").replace("\u03b4", "d")
    for a in ("\u2032\u2032", "\u2033", "\u2019\u2019", '"'):
        t = t.replace(a, "''")
    t = t.replace("\u2032", "'").replace("\u2019", "'").strip()
    base = re.split(r"[\[(/]", t)[0].strip() if not t.startswith("tan") else t
    if not base.startswith("tan") and re.search(r"\bstd|\bunc|error|delta|target", t):
        return ""
    if base.startswith(("freq", "f_", "f ")) or base in ("f", "fghz", "fmhz"):
        return "f"
    if base.startswith(("sigma", "cond")):
        return "sigma"
    if base.startswith("tan") or "loss tan" in base:
        return "tand"
    if "''" in base or base in ("epsi", "ei", "loss") or re.search(r"imag|loss factor", base):
        return "im"
    if base.startswith(("eps", "er", "e'", "e_r", "perm", "rel", "real", "dielectric")) or base == "e":
        return "re"
    return ""


def _read_dielectric_table(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Return (f [Hz], eps', eps'', note) from a delimited text export."""
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = raw.decode("utf-16")
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1252", errors="replace")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    def split(line: str) -> list[str]:
        for sep in ("\t", ";", ","):
            if sep in line:
                cells = line.split(sep)
                break
        else:
            cells = re.sub(r"\s+([\[(])", r"\1", line).split()
        while cells and not cells[-1].strip():
            cells.pop()
        return [c.strip() for c in cells]

    def number(cell: str) -> float:
        try:
            return float(cell.replace(",", "."))
        except ValueError:
            return float("nan")

    header: list[str] = []
    rows: list[list[float]] = []
    for ln in lines:
        cells = split(ln.lstrip("#!% "))
        kinds = [_column_kind(c) for c in cells]
        if not rows and "f" in kinds and "re" in kinds:
            header = cells
            continue
        vals = [number(c) for c in cells]
        if len(vals) >= 3 and np.isfinite(vals[0]) and (not header or len(vals) >= len(header)):
            rows.append(vals)
    note = ""
    kinds = [_column_kind(c) for c in header]
    if not header:
        kinds, note = ["f", "re", "im"], " (no header: read as frequency, eps', eps'')"
    third = next((k for k in ("im", "sigma", "tand") if k in kinds), None)
    if not rows or third is None:
        raise ValueError(
            "No permittivity table found. The file needs frequency, eps' and one of eps'', sigma or tan delta "
            f"columns; found {header or 'no header'}."
        )
    width = max(kinds.index(k) for k in ("f", "re", third)) + 1
    arr = np.array([r[:width] for r in rows if len(r) >= width], dtype=np.float64)
    arr = arr[np.all(np.isfinite(arr[:, [kinds.index(k) for k in ("f", "re", third)]]), axis=1)]
    if not arr.size:
        raise ValueError("The permittivity table has no complete rows.")
    f, er, x = (arr[:, kinds.index(k)] for k in ("f", "re", third))
    fl = header[kinds.index("f")].lower() if header else ""
    scale = 1e9 if "ghz" in fl else 1e6 if "mhz" in fl else 1e3 if "khz" in fl else 0.0
    if not scale:  # no unit written: a microwave table cannot be below 1 MHz
        top = float(np.max(f))
        scale = 1.0 if "hz" in fl or top >= 1e6 else 1e9 if top <= 200 else 1e6
        if scale != 1.0:
            note += f" (frequency read as {'GHz' if scale == 1e9 else 'MHz'})"
    f = f * scale
    if third == "im":
        ei = np.abs(x)
    elif third == "tand":
        ei = np.abs(x) * er
    else:
        ei = x / (2.0 * np.pi * f * EPS0)
    return f, er, ei, note


def load_dielectric_csv(path: str | Path, name: Optional[str] = None, register: bool = True) -> TabulatedModel:
    """Import measured dielectric data.

    Accepted headers (case-insensitive): a frequency column (``f``/``freq``/``frequency``,
    unit inferred from a ``ghz``/``mhz``/``hz`` suffix, default Hz) and either
    ``eps_real``/``eps'`` + ``eps_imag``/``eps''`` or ``eps_real`` + ``sigma`` (S/m).
    Probe-kit exports (DAK and similar) also work: text above the table, tab / semicolon / space
    separators, decimal commas, loss tangent, or no header (frequency, eps', eps'').
    """
    f, er, ei, note = _read_dielectric_table(Path(path))
    order = np.argsort(f)
    f, er, ei = f[order], er[order], ei[order]
    if np.any(f <= 0) or np.any(np.diff(f) <= 0):
        raise ValueError("Frequencies must be positive and unique.")
    model = TabulatedModel(name=name or Path(path).stem, f_hz=f, eps_real=er, eps_imag=ei,
                           description=f"Imported from {Path(path).name}{note}")
    if register:
        register_tissue(model, overwrite=True)
    return model


# ---------------------------------------------------------------------------
# Mixing rules
# ---------------------------------------------------------------------------
def maxwell_garnett(eps_host: np.ndarray, eps_incl: np.ndarray, fraction: float) -> np.ndarray:
    """Maxwell Garnett rule for dilute spherical inclusions (Sihvola 1999, eq. 3.27).

    eps_eff = eps_h * (1 + 2 f beta) / (1 - f beta),  beta = (eps_i - eps_h) / (eps_i + 2 eps_h)
    """
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("Volume fraction must be in [0, 1].")
    eh = np.asarray(eps_host, dtype=np.complex128)
    ei = np.asarray(eps_incl, dtype=np.complex128)
    beta = (ei - eh) / (ei + 2.0 * eh)
    return eh * (1.0 + 2.0 * fraction * beta) / (1.0 - fraction * beta)


def bruggeman(eps_host: np.ndarray, eps_incl: np.ndarray, fraction: float) -> np.ndarray:
    """Symmetric Bruggeman effective-medium rule for spheres (Sihvola 1999, eq. 9.7).

    f (eps_i - e)/(eps_i + 2e) + (1 - f)(eps_h - e)/(eps_h + 2e) = 0
    => 2 e^2 - b e - eps_i eps_h = 0,  b = (3f - 1) eps_i + (2 - 3f) eps_h.
    The passive root (Re e > 0, Im e <= 0 for exp(+jwt)) is returned.
    """
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("Volume fraction must be in [0, 1].")
    eh = np.asarray(eps_host, dtype=np.complex128)
    ei = np.asarray(eps_incl, dtype=np.complex128)
    b = (3.0 * fraction - 1.0) * ei + (2.0 - 3.0 * fraction) * eh
    disc = np.sqrt(b * b + 8.0 * ei * eh)
    r1, r2 = (b + disc) / 4.0, (b - disc) / 4.0
    tol = 1e-9 * (np.abs(r1) + np.abs(r2) + 1.0)
    ok1 = (r1.real > 0) & (r1.imag <= tol)
    return np.where(ok1, r1, r2)


# ---------------------------------------------------------------------------
# Derived wave quantities
# ---------------------------------------------------------------------------
def complex_wavenumber(f_hz: np.ndarray | float, eps: np.ndarray | complex) -> np.ndarray:
    """k = (w / c0) sqrt(eps*) with the branch Im(k) <= 0 (decaying for exp(+jwt))."""
    # Principal sqrt: for passive media (Im eps <= 0) it already yields Re k >= 0, Im k <= 0.
    w = _omega(f_hz)
    with np.errstate(invalid="ignore"):  # NaN eps (tabulated data outside its range) -> NaN k
        return (w / C0) * np.sqrt(np.asarray(eps, dtype=np.complex128))


def conductivity_from_permittivity(f_hz: np.ndarray | float, eps: np.ndarray) -> np.ndarray:
    """Effective conductivity sigma = w eps0 eps'' (S/m), eps'' = -Im(eps*)."""
    return _omega(f_hz) * EPS0 * (-np.asarray(eps).imag)


@dataclass
class TissueProperties:
    """Frequency-resolved derived quantities for one medium."""

    name: str
    f_hz: np.ndarray
    eps_complex: np.ndarray
    eps_real: np.ndarray
    eps_imag: np.ndarray  # eps'' (positive)
    sigma_s_m: np.ndarray
    loss_tangent: np.ndarray
    beta_rad_m: np.ndarray
    alpha_np_m: np.ndarray
    phase_velocity_m_s: np.ndarray
    wavelength_m: np.ndarray
    attenuation_db_cm: np.ndarray
    penetration_depth_m: np.ndarray  # 1/alpha: field falls to 1/e (power: 1/(2 alpha))
    impedance_ohm: np.ndarray
    warnings: list[str] = field(default_factory=list)


def tissue_properties(model: DielectricModel | str, f_hz: np.ndarray | float) -> TissueProperties:
    """Compute eps', eps'', sigma, tan(delta), k = beta - j alpha, v_p, lambda, dB/cm, 1/alpha, eta.

    v_p = w / beta, lambda = 2 pi / beta, attenuation = 8.686 alpha (dB/m), eta = eta0 / sqrt(eps*).
    """
    m = resolve_model(model)
    f = np.atleast_1d(np.asarray(f_hz, dtype=np.float64))
    eps = m.complex_permittivity(f)
    k = complex_wavenumber(f, eps)
    beta, alpha = k.real, -k.imag
    warns: list[str] = []
    rng = getattr(m, "valid_range_hz", None)
    if rng is not None and (f.min() < rng[0] or f.max() > rng[1]):
        warns.append(f"{m.name}: model fitted for {rng[0]/1e9:.3g}-{rng[1]/1e9:.3g} GHz; values outside are extrapolated.")
    with np.errstate(divide="ignore", invalid="ignore"):
        return TissueProperties(
            name=m.name,
            f_hz=f,
            eps_complex=eps,
            eps_real=eps.real,
            eps_imag=-eps.imag,
            sigma_s_m=conductivity_from_permittivity(f, eps),
            loss_tangent=-eps.imag / eps.real,
            beta_rad_m=beta,
            alpha_np_m=alpha,
            phase_velocity_m_s=2.0 * np.pi * f / beta,
            wavelength_m=2.0 * np.pi / beta,
            attenuation_db_cm=NEPER_TO_DB * alpha / 100.0,
            penetration_depth_m=np.where(alpha > 0, 1.0 / alpha, np.inf),
            impedance_ohm=ETA0 / np.sqrt(eps),
            warnings=warns,
        )


# ---------------------------------------------------------------------------
# Interfaces and planar multilayers
# ---------------------------------------------------------------------------
Polarization = Literal["TE", "TM"]


def _kz(k: np.ndarray, kx: np.ndarray | complex) -> np.ndarray:
    kz = np.sqrt(np.asarray(k, dtype=np.complex128) ** 2 - np.asarray(kx, dtype=np.complex128) ** 2)
    return np.where(kz.imag > 0, -kz, kz)


def _wave_impedance(f: np.ndarray, eps: np.ndarray, kz: np.ndarray, pol: Polarization) -> np.ndarray:
    w = 2.0 * np.pi * f
    if pol == "TE":
        return w * MU0 / kz
    if pol == "TM":
        return kz / (w * EPS0 * eps)
    raise ValueError("Polarization must be 'TE' or 'TM'.")


def fresnel_coefficients(
    eps1: np.ndarray | complex,
    eps2: np.ndarray | complex,
    f_hz: np.ndarray | float,
    theta_inc_rad: float = 0.0,
    polarization: Polarization = "TE",
) -> tuple[np.ndarray, np.ndarray]:
    """Reflection / transmission of the tangential E-field at a planar interface 1 -> 2.

    Gamma = (Z2 - Z1) / (Z2 + Z1),  T = 1 + Gamma,  Z_TE = w mu0 / kz,  Z_TM = kz / (w eps0 eps).
    At normal incidence Gamma = (n1 - n2) / (n1 + n2) for both polarizations
    (Balanis, Advanced Engineering Electromagnetics, 2nd ed., ch. 5).
    """
    f = np.atleast_1d(np.asarray(f_hz, dtype=np.float64))
    e1 = np.broadcast_to(np.asarray(eps1, dtype=np.complex128), f.shape)
    e2 = np.broadcast_to(np.asarray(eps2, dtype=np.complex128), f.shape)
    k1, k2 = complex_wavenumber(f, e1), complex_wavenumber(f, e2)
    kx = k1 * np.sin(theta_inc_rad)
    z1 = _wave_impedance(f, e1, _kz(k1, kx), polarization)
    z2 = _wave_impedance(f, e2, _kz(k2, kx), polarization)
    gamma = (z2 - z1) / (z2 + z1)
    return gamma, 1.0 + gamma


@dataclass(frozen=True)
class Layer:
    """A planar slab of ``medium`` with thickness ``thickness_m`` (> 0)."""

    medium: str | DielectricModel
    thickness_m: float


def multilayer_reflection(
    incident: str | DielectricModel,
    layers: Sequence[Layer],
    substrate: str | DielectricModel,
    f_hz: np.ndarray | float,
    theta_inc_rad: float = 0.0,
    polarization: Polarization = "TE",
) -> np.ndarray:
    """Reflection coefficient of a planar multilayer by transmission-line impedance recursion.

    Z_in,i = Z_i (Z_in,i+1 + Z_i tanh(j kz_i d_i)) / (Z_i + Z_in,i+1 tanh(j kz_i d_i)),
    Gamma = (Z_in,1 - Z_0) / (Z_in,1 + Z_0); kz from phase matching kx = k_0 sin(theta).
    exp(+jwt) convention (Orfanidis, Electromagnetic Waves and Antennas, ch. 6-7).
    """
    f = np.atleast_1d(np.asarray(f_hz, dtype=np.float64))
    inc = resolve_model(incident)
    eps0_ = inc.complex_permittivity(f)
    k0_ = complex_wavenumber(f, eps0_)
    kx = k0_ * np.sin(theta_inc_rad)
    sub = resolve_model(substrate)
    eps_s = sub.complex_permittivity(f)
    z_load = _wave_impedance(f, eps_s, _kz(complex_wavenumber(f, eps_s), kx), polarization)
    for layer in reversed(list(layers)):
        if layer.thickness_m < 0:
            raise ValueError("Layer thickness must be >= 0.")
        m = resolve_model(layer.medium)
        eps_l = m.complex_permittivity(f)
        kz = _kz(complex_wavenumber(f, eps_l), kx)
        z_l = _wave_impedance(f, eps_l, kz, polarization)
        t = np.tanh(1j * kz * layer.thickness_m)
        z_load = z_l * (z_load + z_l * t) / (z_l + z_load * t)
    z0 = _wave_impedance(f, eps0_, _kz(k0_, kx), polarization)
    return (z_load - z0) / (z_load + z0)


def predict_layer_echoes(
    incident: str | DielectricModel,
    layers: Sequence[Layer],
    substrate: str | DielectricModel,
    f_ref_hz: float,
) -> list[dict[str, float | str]]:
    """First-order (single-bounce) echo table at normal incidence, evaluated at ``f_ref_hz``.

    Echo q arrives at t_q = 2 sum_{j<=q} d_j / v_j with amplitude
    A_q = Gamma_q * prod_{j<q}(T_j T'_j) * exp(-2 sum_{j<=q} alpha_j d_j) (multiple reflections ignored).
    """
    media = [resolve_model(incident)] + [resolve_model(l.medium) for l in layers] + [resolve_model(substrate)]
    thick = [0.0] + [l.thickness_m for l in layers]
    f = np.array([f_ref_hz])
    eps = [m.complex_permittivity(f)[0] for m in media]
    props = [tissue_properties(m, f) for m in media]
    rows: list[dict[str, float | str]] = []
    t_acc, amp_acc, loss_np = 0.0, 1.0 + 0j, 0.0
    for q in range(len(media) - 1):
        if q > 0:
            v = float(props[q].phase_velocity_m_s[0])
            t_acc += 2.0 * thick[q] / v
            loss_np += 2.0 * float(props[q].alpha_np_m[0]) * thick[q]
        g, _ = fresnel_coefficients(eps[q], eps[q + 1], f)
        amp = complex(amp_acc * g[0]) * np.exp(-loss_np)
        rows.append({
            "interface": f"{media[q].name} | {media[q + 1].name}",
            "time_s": t_acc,
            "gamma_local": float(abs(g[0])),
            "amplitude": float(abs(amp)),
            "amplitude_db": float(20.0 * np.log10(max(abs(amp), 1e-30))),
        })
        g_fwd, t_fwd = fresnel_coefficients(eps[q], eps[q + 1], f)
        _, t_back = fresnel_coefficients(eps[q + 1], eps[q], f)
        amp_acc = amp_acc * t_fwd[0] * t_back[0]
    return rows


def layered_impulse_response(
    incident: str | DielectricModel,
    layers: Sequence[Layer],
    substrate: str | DielectricModel,
    f_min_hz: float,
    f_max_hz: float,
    n_time: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Time-domain echo prediction: real band-limited reflection response at normal incidence.

    The spectrum Gamma(f) is shaped by a Hann window over [f_min, f_max] (zero elsewhere)
    on a uniform grid 0..f_s/2 and inverted with a real IFFT (exp(+jwt): x(t) = IFFT{X}).
    Returns (t [s], r(t) normalised to unit peak of the windowed incident pulse).
    """
    if not 0 < f_min_hz < f_max_hz:
        raise ValueError("Need 0 < f_min < f_max.")
    n_f = n_time // 2 + 1
    fs = 4.0 * f_max_hz
    f = np.linspace(0.0, fs / 2.0, n_f)
    band = (f >= f_min_hz) & (f <= f_max_hz)
    win = np.zeros(n_f)
    win[band] = np.hanning(int(band.sum()) + 2)[1:-1]
    spec = np.zeros(n_f, dtype=np.complex128)
    spec[band] = win[band] * multilayer_reflection(incident, layers, substrate, f[band])
    r = np.fft.irfft(spec, n=n_time)
    pulse = np.fft.irfft(win.astype(np.complex128), n=n_time)
    scale = float(np.max(np.abs(pulse))) or 1.0
    t = np.arange(n_time) / fs
    return t, r / scale
