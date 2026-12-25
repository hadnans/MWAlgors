"""Propagation velocity, effective permittivity, Debye dispersion, and SAR autofocus."""

from __future__ import annotations

from dataclasses import replace
from typing import Callable
import numpy as np

from mwi_lab import C0, EPS0
from mwi_lab.core.dataset import MWIDataset


def velocity_from_permittivity(er_real: float) -> float:
    """Compute low-loss phase velocity v = c0 / sqrt(er_real)."""
    if er_real < 1.0:
        raise ValueError(f"Relative permittivity must be >= 1.0, got {er_real}.")
    return C0 / float(np.sqrt(er_real))


def debye_permittivity(
    frequencies: np.ndarray,
    eps_inf: float,
    delta_eps: float,
    tau_s: float,
    sigma_s_m: float = 0.0,
) -> np.ndarray:
    """Single-pole Debye dispersive complex relative permittivity (exp(+jwt) convention)."""
    omega = 2.0 * np.pi * frequencies
    eps_complex = eps_inf + delta_eps / (1.0 + 1j * omega * tau_s)
    if sigma_s_m > 0.0:
        eps_complex = eps_complex - 1j * (sigma_s_m / (omega * EPS0 + 1e-30))
    return eps_complex


def complex_wavenumber(
    frequencies: np.ndarray,
    eps_r_complex: np.ndarray | float,
) -> np.ndarray:
    """Compute complex wavenumber k(f) = (2*pi*f / c0) * sqrt(eps_r_complex)."""
    return (2.0 * np.pi * frequencies / C0) * np.sqrt(np.asarray(eps_r_complex, dtype=np.complex128))


def set_medium(ds: MWIDataset, permittivity: float, confirmed: bool) -> None:
    """Give a freshly loaded dataset its medium, in place. `confirmed`: the user said so, it was not guessed."""
    ds.permittivity_bg = float(permittivity)
    ds.propagation_velocity = velocity_from_permittivity(permittivity)
    ds.metadata["eps_confirmed"] = bool(confirmed)


def set_propagation_medium(
    ds: MWIDataset,
    permittivity_bg: float = 1.0,
    conductivity_bg: float = 0.0,
) -> MWIDataset:
    """Update dataset background permittivity and phase velocity explicitly."""
    out = ds.copy()
    out.permittivity_bg = float(permittivity_bg)
    out.conductivity_bg = float(conductivity_bg)
    out.propagation_velocity = velocity_from_permittivity(permittivity_bg)
    out.processing_history.append(
        f"set_propagation_medium(er={permittivity_bg:.2f}, v={out.propagation_velocity/1e8:.3f}e8 m/s)"
    )
    return out


def autofocus_velocity_sweep(
    ds: MWIDataset,
    reconstruct_fn: Callable[[MWIDataset], np.ndarray],
    velocities_m_s: np.ndarray,
    criterion: str = "min_entropy",
) -> dict[str, object]:
    """SAR autofocus: sweep candidate propagation velocities and optimize sharpness."""
    scores: list[float] = []
    for v in velocities_m_s:
        trial = ds.copy()
        trial.propagation_velocity = float(v)
        img = np.asarray(reconstruct_fn(trial), dtype=np.float64)
        img = np.maximum(img, 0.0)
        total = float(np.sum(img))
        if total <= 0.0:
            scores.append(float("inf") if criterion == "min_entropy" else 0.0)
            continue
        if criterion == "min_entropy":
            p = img.ravel() / total
            p = p[p > 1e-15]
            scores.append(float(-np.sum(p * np.log(p))))
        elif criterion in ("max_peak", "coherent_peak"):
            scores.append(float(np.max(img)))
        else:
            raise ValueError(f"Unknown autofocus criterion: {criterion}")

    arr = np.asarray(scores, dtype=np.float64)
    best_idx = int(np.argmin(arr)) if criterion == "min_entropy" else int(np.argmax(arr))
    warnings: list[str] = []
    if arr.size >= 3 and best_idx in (0, arr.size - 1):
        warnings.append("Best velocity lies at the edge of the search range; consider widening the range.")
    finite = arr[np.isfinite(arr)]
    if finite.size >= 2:
        span = float(np.max(finite) - np.min(finite))
        scale = max(abs(float(np.max(finite))), 1e-30)
        if span / scale < 0.05:
            warnings.append("Autofocus curve is nearly flat; the velocity is poorly constrained by the data.")
    return {
        "best_velocity_m_s": float(velocities_m_s[best_idx]),
        "best_permittivity_eff": float((C0 / velocities_m_s[best_idx]) ** 2),
        "velocities_m_s": velocities_m_s,
        "scores": arr,
        "criterion": criterion,
        "warnings": warnings,
    }


def autofocus_eps_r(
    ds: MWIDataset,
    domain: "object",
    eps_confidence: str = "unsure",
    n_steps: int = 17,
) -> dict[str, object]:
    """Search relative permittivity using the strongest coherent peak on equal-energy channels (5.2)."""
    from mwi_lab.algorithms._core.backprojection import backproject_channels, path_delays

    stated = max(float(ds.permittivity_bg), 1.0)
    if eps_confidence == "confirmed":
        eps_vals = np.array([stated], dtype=np.float64)
    elif eps_confidence == "list":
        eps_vals = np.linspace(max(1.0, 0.75 * stated), 1.25 * stated, max(3, int(n_steps)))
    else:
        eps_vals = np.geomspace(max(1.0, 0.5 * stated), 2.0 * stated, max(3, int(n_steps)))

    sig = ds.get_channel_S()
    if sig is None or ds.frequencies is None:
        raise ValueError("autofocus_eps_r requires frequency-domain S-parameters.")
    tx, rx = ds.get_tx_rx_positions()
    energy = np.sqrt(np.mean(np.abs(sig) ** 2, axis=1, keepdims=True))
    alive = np.isfinite(energy[:, 0]) & (energy[:, 0] > 0)
    if not np.any(alive):
        raise ValueError("No valid non-zero channels for εr search.")
    sig_n = sig[alive] / energy[alive]
    tx, rx = tx[alive], rx[alive]
    freqs = np.asarray(ds.frequencies, dtype=np.float64)
    pts = domain.points[domain.get_phantom_mask().ravel()]  # type: ignore[attr-defined]

    scores = np.empty(eps_vals.size, dtype=np.float64)
    for i, e in enumerate(eps_vals):
        vel = float(ds.propagation_velocity) * float(np.sqrt(stated / float(e)))
        bp = backproject_channels(sig_n, freqs, path_delays(pts, tx, rx, vel))
        scores[i] = float(np.max(np.abs(bp.sum(axis=1)) ** 2))

    best_idx = int(np.argmax(scores))
    warnings: list[str] = []
    if eps_vals.size >= 3 and best_idx in (0, eps_vals.size - 1):
        warnings.append("Best εr lies at the edge of the search range; consider widening the range.")
    if scores.size >= 2 and float(np.max(scores)) > 0.0:
        if (float(np.max(scores)) - float(np.min(scores))) / float(np.max(scores)) < 0.05:
            warnings.append("εr search curve is nearly flat; permittivity is poorly constrained.")
    return {
        "best_eps_r": float(eps_vals[best_idx]),
        "eps_values": eps_vals,
        "scores": scores,
        "eps_confidence": eps_confidence,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Tissue-aware (dispersive, lossy) background medium  -- Feature 1
# ---------------------------------------------------------------------------
def _band_centre(ds: MWIDataset, default_hz: float = 3.0e9) -> float:
    if ds.frequencies is not None and ds.frequencies.size:
        return float(0.5 * (ds.frequencies[0] + ds.frequencies[-1]))
    return default_hz


def medium_permittivity(model: "object", frequencies: np.ndarray) -> np.ndarray:
    """eps*(f), refusing a measured table that does not cover the band (it would blank the image)."""
    eps = model.complex_permittivity(frequencies)  # type: ignore[attr-defined]
    if not np.all(np.isfinite(eps)):
        lo, hi = model.valid_range_hz  # type: ignore[attr-defined]
        raise ValueError(
            f"{getattr(model, 'name', 'The medium')} was measured from {lo/1e9:.3g} to {hi/1e9:.3g} GHz, but the data uses "
            f"{np.min(frequencies)/1e9:.3g} to {np.max(frequencies)/1e9:.3g} GHz. Narrow the bandwidth or load a wider file."
        )
    return eps


def set_propagation_medium_from_tissue(
    ds: MWIDataset,
    medium: "str | object",
    f_ref_hz: float | None = None,
) -> MWIDataset:
    """Set the background medium from a tissue / coupling-liquid model.

    The scalar fields used by non-dispersive algorithms are evaluated at f_ref
    (default: band centre): permittivity_bg = eps'(f_ref), conductivity_bg = w eps0 eps''(f_ref),
    propagation_velocity = phase velocity w / beta(f_ref). The full model name is stored in
    ``metadata["background_medium"]`` so dispersion-aware steps can recover eps*(f).
    """
    from mwi_lab.physics.tissue import TISSUE_LIBRARY, resolve_model, tissue_properties

    model = resolve_model(medium)  # type: ignore[arg-type]
    f_ref = float(f_ref_hz) if f_ref_hz else _band_centre(ds)
    medium_permittivity(model, np.array([f_ref]))
    p = tissue_properties(model, f_ref)
    out = ds.copy()
    out.permittivity_bg = float(p.eps_real[0])
    out.conductivity_bg = float(p.sigma_s_m[0])
    out.propagation_velocity = float(p.phase_velocity_m_s[0])
    out.metadata["background_medium"] = {
        "name": model.name,
        "f_ref_hz": f_ref,
        "eps_r": out.permittivity_bg,
        "sigma_s_m": out.conductivity_bg,
        "velocity_m_s": out.propagation_velocity,
        "citation": getattr(model, "citation", ""),
    }
    if ds.frequencies is not None and model.name not in TISSUE_LIBRARY:
        # Typed and imported media live only in this run of the app: keep eps*(f) with the data.
        eps = model.complex_permittivity(ds.frequencies)
        ok = np.isfinite(eps)
        out.metadata["background_medium"]["table"] = {
            "f_hz": ds.frequencies[ok].tolist(), "eps_real": eps[ok].real.tolist(), "eps_imag": (-eps[ok].imag).tolist(),
        }
    out.processing_history.append(
        f"set_propagation_medium_from_tissue({model.name}, f_ref={f_ref/1e9:.3f} GHz, "
        f"er={out.permittivity_bg:.2f}, sigma={out.conductivity_bg:.3f} S/m, v={out.propagation_velocity/1e8:.3f}e8 m/s)"
    )
    return out


def background_model_of(ds: MWIDataset) -> "object | None":
    """Return the dielectric model recorded by set_propagation_medium_from_tissue (or None)."""
    from mwi_lab.physics.tissue import TabulatedModel, get_tissue

    info = ds.metadata.get("background_medium")
    if not info:
        return None
    try:
        return get_tissue(str(info["name"]))
    except KeyError:
        table = info.get("table")
        if not table or not table["f_hz"]:
            return None
        f, er, ei = (np.asarray(table[k], dtype=np.float64) for k in ("f_hz", "eps_real", "eps_imag"))
        o = np.argsort(f)
        return TabulatedModel(str(info["name"]), f[o], er[o], ei[o])


def default_reference_path(ds: MWIDataset, centre: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> float:
    """Mean round-trip distance R_tx + R_rx from the antennas to ``centre`` (m)."""
    tx, rx = ds.get_tx_rx_positions()
    c = np.asarray(centre, dtype=np.float64)
    return float(np.mean(np.linalg.norm(tx - c, axis=1) + np.linalg.norm(rx - c, axis=1)))


def dispersion_compensation_filter(
    frequencies: np.ndarray,
    medium: "str | object",
    ref_path_m: float,
    v_ref_m_s: float,
    compensate_loss: bool = True,
    max_gain_db: float = 40.0,
) -> np.ndarray:
    """H(f) mapping propagation through the dispersive medium onto a non-dispersive one.

    Measured: S ~ exp(-j k(f) L), k = beta - j alpha. Beamformers assume exp(-j w L / v_ref).
    H(f) = exp(+j (beta(f) - w / v_ref) L_ref) * [exp(+alpha(f) L_ref), capped at max_gain_db],
    exact for paths L = L_ref and first-order accurate nearby (reference-range compensation,
    cf. Bond et al., IEEE TAP 51(8) 2003 for the frequency-dependent path-loss correction).
    """
    from mwi_lab.physics.tissue import complex_wavenumber, resolve_model

    f = np.asarray(frequencies, dtype=np.float64)
    model = resolve_model(medium)  # type: ignore[arg-type]
    k = complex_wavenumber(f, medium_permittivity(model, f))
    beta, alpha = k.real, -k.imag
    h = np.exp(1j * (beta - 2.0 * np.pi * f / v_ref_m_s) * ref_path_m)
    if compensate_loss:
        gain_db = np.minimum(20.0 * np.log10(np.e) * alpha * ref_path_m, max_gain_db)
        h = h * 10.0 ** (gain_db / 20.0)
    return h


def compensate_dispersion(
    ds: MWIDataset,
    medium: "str | object | None" = None,
    ref_path_m: float | None = None,
    compensate_loss: bool = True,
    max_gain_db: float = 40.0,
) -> MWIDataset:
    """Dispersion-aware delay and amplitude correction applied to S(f) before any beamformer.

    Uses :func:`dispersion_compensation_filter` with v_ref = ds.propagation_velocity. Must run on
    frequency-domain data (before frequency-to-time conversion) so that every time-domain
    beamformer (DAS, DMAS, CF, MVDR, ...) benefits. Also applied to ``reference_S``.
    """
    if ds.S is None or ds.frequencies is None:
        raise ValueError("Dispersion compensation needs frequency-domain S-parameters.")
    if ds.time_signals is not None:
        raise ValueError("Apply dispersion compensation before frequency-to-time conversion.")
    model = medium if medium is not None else background_model_of(ds)
    if model is None:
        raise ValueError("No dispersive background medium set. Choose one in Tissue & Physics first.")
    L = float(ref_path_m) if ref_path_m is not None else default_reference_path(ds)
    h = dispersion_compensation_filter(ds.frequencies, model, L, ds.propagation_velocity, compensate_loss, max_gain_db)
    out = ds.copy()
    out.S = ds.S * h[None, None, :]
    if out.reference_S is not None:
        out.reference_S = out.reference_S * h[None, None, :]
    name = getattr(model, "name", str(model))
    out.metadata["dispersion_compensation"] = {"medium": name, "ref_path_m": L, "loss": compensate_loss, "max_gain_db": max_gain_db}
    out.processing_history.append(
        f"compensate_dispersion({name}, L_ref={L*100:.1f} cm, loss={'on' if compensate_loss else 'off'}, cap={max_gain_db:.0f} dB)"
    )
    return out


#: Algorithms that use eps*(f) themselves; correcting their input too would count it twice.
MODELS_DISPERSION = frozenset({"bpa_dispersive"})


def check_dispersion(ds: MWIDataset) -> str:
    """Name of the medium whose curve can be applied to ``ds``; ValueError says what is missing."""
    model = background_model_of(ds)
    if ds.S is None or ds.frequencies is None:
        raise ValueError("Dispersion correction needs frequency-domain S-parameters.")
    if model is None:
        raise ValueError("Set the medium first: Tissue & Physics, My Setup, Apply to data.")
    medium_permittivity(model, ds.frequencies)
    if ds.time_signals is not None and "to_time(" not in (ds.processing_history or [""])[-1]:
        raise ValueError(
            "The time signals were edited after the conversion (gate, filter…), and dispersion must be corrected before that. "
            "Undo those time steps, or switch the correction off."
        )
    return str(getattr(model, "name", "medium"))


def is_dispersion_corrected(ds: MWIDataset) -> bool:
    return any(h.startswith(("compensate_dispersion(", "remap_dispersion(")) for h in ds.processing_history)


def remap_dispersion(ds: MWIDataset, max_gain_db: float = 40.0) -> MWIDataset:
    """Turn S(f) measured in a dispersive medium into the S(f') of a loss-free one with velocity v.

    With f' = v beta(f) / 2 pi, exp(-j beta(f) L) = exp(-j 2 pi f' L / v) for every path L, so the delay is
    right at every pixel (compensate_dispersion is exact only at one reference path). S is interpolated onto
    a uniform f' grid after removing the phase of the mean path. The loss gain exp(alpha L_ref), capped at
    ``max_gain_db``, still uses that mean path: it flattens the spectrum but not the depth dependence.
    """
    from scipy.interpolate import CubicSpline

    from mwi_lab.physics.tissue import complex_wavenumber

    model = background_model_of(ds)
    if model is None or ds.S is None or ds.frequencies is None:
        raise ValueError("Dispersion correction needs S-parameters and a medium.")
    order = np.argsort(ds.frequencies)
    f = ds.frequencies[order]
    k = complex_wavenumber(f, medium_permittivity(model, f))
    beta, alpha = k.real, -k.imag
    v = ds.propagation_velocity
    if f.size < 4 or np.any(np.diff(beta) <= 0):
        raise ValueError("The permittivity curve is too noisy to correct with: smooth the file or use fewer points.")
    L = default_reference_path(ds)
    f_new = np.linspace(v * beta[0], v * beta[-1], f.size) / (2.0 * np.pi)
    k_new = 2.0 * np.pi * f_new / v
    gain_db = np.minimum(20.0 * np.log10(np.e) * alpha * L, max_gain_db)
    flat = 10.0 ** (gain_db / 20.0) * np.exp(1j * beta * L)

    def remap(S: np.ndarray) -> np.ndarray:
        return CubicSpline(beta, S[..., order] * flat, axis=-1)(k_new) * np.exp(-1j * k_new * L)

    out = ds.copy()
    out.S, out.frequencies = remap(ds.S), f_new
    if ds.reference_S is not None:
        out.reference_S = remap(ds.reference_S)
    name = getattr(model, "name", "medium")
    out.metadata["dispersion_compensation"] = {"medium": name, "ref_path_m": L, "max_gain_db": max_gain_db, "method": "remap"}
    out.processing_history.append(f"remap_dispersion({name}, L_ref={L*100:.1f} cm, cap={max_gain_db:.0f} dB)")
    return out


def dispersion_input(ds: MWIDataset, algorithm_id: str, max_gain_db: float = 40.0) -> MWIDataset:
    """What ``algorithm_id`` should read when automatic dispersion correction is on. ``ds`` is not changed."""
    from mwi_lab.preprocessing.time_conversion import remake_time_signals

    if algorithm_id in MODELS_DISPERSION or is_dispersion_corrected(ds):
        return ds
    check_dispersion(ds)
    plain = replace(ds, time_signals=None, time=None, time_signal_kind="none", reference_time_signals=None)
    return remake_time_signals(remap_dispersion(plain, max_gain_db), ds)
