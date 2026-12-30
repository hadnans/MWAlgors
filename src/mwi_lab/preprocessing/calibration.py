"""Calibration (#20 SOLT, #21 TRL/Multiline-TRL) and De-embedding (#23 2x-Thru, #24 AFR) modules.

Strictly refuses to simulate or fake calibration when required physical standards
are not supplied. Powered by scikit-rf where measured standards exist.
"""

from __future__ import annotations

from typing import Callable, Optional
import numpy as np
import skrf as rf
from skrf.calibration import SOLT, TRL, NISTMultilineTRL
from skrf.calibration.deembedding import IEEEP370_SE_NZC_2xThru

from mwi_lab import C0
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.core.setup_ops import clear_time_data
from mwi_lab.preprocessing.conditioning import resample_trace
from mwi_lab.preprocessing.reference import SUBTRACTION_MARKS
from mwi_lab.preprocessing.time_domain import apply_time_gate
from mwi_lab.preprocessing.time_conversion import check_harmonic_grid, sparam_to_time


def standard_on_grid(ntwk: rf.Network, frequencies: np.ndarray) -> rf.Network:
    """A measured standard at the frequencies of the scan, which it must cover; the same object if they are equal."""
    f, fs = np.asarray(frequencies, dtype=np.float64), np.asarray(ntwk.f, dtype=np.float64)
    if fs.shape == f.shape and np.allclose(fs, f, rtol=1e-9, atol=1.0):
        return ntwk
    tol = 1e-6 * max(float(f[-1]), 1.0)
    if fs[0] > f[0] + tol or fs[-1] < f[-1] - tol:
        raise ValueError(
            f"This standard covers {fs[0]/1e9:.4g} to {fs[-1]/1e9:.4g} GHz, "
            f"the scan needs {f[0]/1e9:.4g} to {f[-1]/1e9:.4g} GHz."
        )
    s = np.asarray(ntwk.s, dtype=np.complex128)
    traces = resample_trace(f, fs, s.reshape(fs.size, -1).T)
    return rf.Network(f=f, s=traces.T.reshape(f.size, *s.shape[1:]), z0=ntwk.z0[0], f_unit="hz", name=ntwk.name)


def _dataset_to_2port_network(ds: MWIDataset) -> rf.Network:
    if ds.S is None or ds.frequencies is None:
        raise ValueError("Dataset requires S and frequencies.")
    if ds.S.shape[0] != 2 or ds.S.shape[1] != 2:
        raise ValueError(f"2-port calibration/de-embedding requires 2x2 S-matrix, got {ds.S.shape[:2]}.")
    # Convert from S[tx, rx, f] -> skrf s[f, rx, tx]
    s_skrf = np.transpose(ds.S, (2, 1, 0))
    return rf.Network(f=ds.frequencies, s=s_skrf, f_unit="hz")


def _network_to_dataset(ntwk: rf.Network, template: MWIDataset, tag: str) -> MWIDataset:
    out = template.copy()
    out.S = np.transpose(np.asarray(ntwk.s, dtype=np.complex128), (2, 1, 0)).copy()
    out.frequencies = np.asarray(ntwk.f, dtype=np.float64)
    out.calibration_status = tag
    out.provenance = "derived"
    out.processing_history.append(tag)
    return out


_REFLECTION_KEYS = ("S11_matrix", "S21_matrix", "S12_matrix", "S22_matrix")


def _is_assembled_scan(ds: MWIDataset) -> bool:
    return (
        ds.S is not None
        and max(ds.S.shape[:2]) > 2
        and all(ds.metadata.get(k) is not None for k in _REFLECTION_KEYS)
        and bool(ds.metadata.get("file_records"))
    )


def calibrate_file_pairs(ds: MWIDataset, fn: Callable[[MWIDataset], MWIDataset]) -> MWIDataset:
    """Calibrate an assembled scan one file at a time: each Tx != Rx file is a 2-port measurement."""
    if any(k in h.lower() for h in ds.processing_history for k in SUBTRACTION_MARKS):
        raise ValueError("Calibrate the raw data first: a background or rotation subtraction is already applied.")
    out = ds.copy()
    matrices = [np.asarray(out.metadata[k], dtype=np.complex128).copy() for k in _REFLECTION_KEYS]
    s11, s21, s12, s22 = matrices
    primary = str(out.metadata.get("primary_transmission", "S21"))
    tag = ""
    done = 0
    for rec in out.metadata.get("file_records") or []:
        t, r = int(rec["tx_idx"]), int(rec["rx_idx"])
        if t == r:
            continue
        two = np.stack([np.stack([s11[t, r], s21[t, r]]), np.stack([s12[t, r], s22[t, r]])])
        cal = fn(MWIDataset(name=ds.name, S=two, frequencies=out.frequencies.copy(), measurement_mode="multistatic"))
        if cal.S is None or cal.S.shape != two.shape or not np.allclose(cal.frequencies, out.frequencies):
            raise ValueError("Calibration changed the frequency grid; per-pair calibration cannot apply it.")
        s11[t, r], s21[t, r] = cal.S[0, 0], cal.S[0, 1]
        s12[t, r], s22[t, r] = cal.S[1, 0], cal.S[1, 1]
        out.S[t, r] = s21[t, r] if primary == "S21" else s12[t, r]
        tag, done = cal.calibration_status, done + 1
    if not done:
        raise ValueError("No Tx != Rx file to calibrate.")
    out.metadata.update(dict(zip(_REFLECTION_KEYS, matrices)))
    clear_time_data(out)
    out.calibration_status = tag
    out.provenance = "derived"
    out.processing_history.append(f"{tag}(per_file_pair, files={done})")
    return out


def apply_solt_calibration(
    dut: MWIDataset,
    measured_short: rf.Network,
    measured_open: rf.Network,
    measured_load: rf.Network,
    measured_thru: Optional[rf.Network] = None,
    ideal_short: Optional[rf.Network] = None,
    ideal_open: Optional[rf.Network] = None,
    ideal_load: Optional[rf.Network] = None,
    ideal_thru: Optional[rf.Network] = None,
) -> MWIDataset:
    """Algorithm #20: SOLT Calibration (2-port via scikit-rf, or 1-port SOL for monostatic 1x1 datasets)."""
    if _is_assembled_scan(dut):
        return calibrate_file_pairs(
            dut,
            lambda d: apply_solt_calibration(
                d, measured_short, measured_open, measured_load, measured_thru,
                ideal_short, ideal_open, ideal_load, ideal_thru,
            ),
        )
    if dut.S is not None and dut.S.shape[:2] == (1, 1):
        return apply_sol_1port_calibration(
            dut, measured_short, measured_open, measured_load,
            ideal_short=ideal_short, ideal_open=ideal_open, ideal_load=ideal_load,
        )
    dut_ntwk = _dataset_to_2port_network(dut)
    freq = dut_ntwk.frequency
    measured_short, measured_open, measured_load = (
        standard_on_grid(m, freq.f) for m in (measured_short, measured_open, measured_load)
    )
    if measured_thru is not None:
        measured_thru = standard_on_grid(measured_thru, freq.f)
    if ideal_short is None:
        ideal_short = rf.Network(frequency=freq, s=-np.eye(2)[None, :, :] * np.ones((len(freq), 1, 1)))
    if ideal_open is None:
        ideal_open = rf.Network(frequency=freq, s=np.eye(2)[None, :, :] * np.ones((len(freq), 1, 1)))
    if ideal_load is None:
        ideal_load = rf.Network(frequency=freq, s=np.zeros((len(freq), 2, 2)))
    if ideal_thru is None:
        thru_s = np.zeros((len(freq), 2, 2), dtype=complex)
        thru_s[:, 0, 1] = 1.0
        thru_s[:, 1, 0] = 1.0
        ideal_thru = rf.Network(frequency=freq, s=thru_s)
    if measured_thru is None:
        # Without a thru the transmission terms are unknown. That is harmless only for perfect ports.
        worst = max(
            float(np.max(np.abs(np.asarray(m.s)[:, [0, 1], [0, 1]] - np.asarray(i.s)[:, [0, 1], [0, 1]])))
            for m, i in ((measured_short, ideal_short), (measured_open, ideal_open), (measured_load, ideal_load))
        )
        if worst > 0.05:
            raise ValueError("2-port SOLT needs a measured thru: load one, or calibrate reflection only (1-port).")
        measured_thru = ideal_thru

    cal = SOLT(
        ideals=[ideal_short, ideal_open, ideal_load, ideal_thru],
        measured=[measured_short, measured_open, measured_load, measured_thru],
    )
    cal_dut = cal.apply_cal(dut_ntwk)
    return _network_to_dataset(cal_dut, dut, "SOLT_calibrated")


def apply_trl_calibration(
    dut: MWIDataset,
    measured_thru: rf.Network,
    measured_reflect: rf.Network,
    measured_lines: list[rf.Network],
    line_lengths_m: Optional[list[float]] = None,
    er_est: float = 1.0,
) -> MWIDataset:
    """Algorithm #21: TRL / Multiline-TRL Calibration using measured T/R/L standards."""
    if _is_assembled_scan(dut):
        return calibrate_file_pairs(
            dut,
            lambda d: apply_trl_calibration(d, measured_thru, measured_reflect, measured_lines, line_lengths_m, er_est),
        )
    dut_ntwk = _dataset_to_2port_network(dut)
    freq = dut_ntwk.frequency
    measured_thru, measured_reflect = (standard_on_grid(m, freq.f) for m in (measured_thru, measured_reflect))
    measured_lines = [standard_on_grid(m, freq.f) for m in measured_lines]
    if len(measured_lines) == 1:
        thru_s = np.zeros((len(freq), 2, 2), dtype=complex)
        thru_s[:, 0, 1] = 1.0
        thru_s[:, 1, 0] = 1.0
        ideal_thru = rf.Network(frequency=freq, s=thru_s)
        ideal_refl = rf.Network(frequency=freq, s=-np.eye(2)[None, :, :] * np.ones((len(freq), 1, 1)))
        # The ideal line only selects the root of the solution. It must not contain the fixture, so the raw
        # measurement cannot be used. None = "about 90 degrees" in scikit-rf.
        ideal_line = None
        if line_lengths_m:
            delay_s = float(line_lengths_m[0]) * np.sqrt(er_est) / C0
            line_s = thru_s * np.exp(-2j * np.pi * freq.f * delay_s)[:, None, None]
            ideal_line = rf.Network(frequency=freq, s=line_s)
        cal = TRL(
            ideals=[ideal_thru, ideal_refl, ideal_line],
            measured=[measured_thru, measured_reflect, measured_lines[0]],
        )
    else:
        if line_lengths_m is None or len(line_lengths_m) != len(measured_lines):
            raise ValueError("Multiline TRL requires line_lengths_m matching measured_lines.")
        ideal_refl = -1.0 * np.ones(len(freq), dtype=complex)
        cal = NISTMultilineTRL(
            measured=[measured_thru, measured_reflect] + measured_lines,
            Grefls=[ideal_refl],
            l=[0.0] + list(line_lengths_m),
            er_est=er_est,
        )
    cal_dut = cal.apply_cal(dut_ntwk)
    return _network_to_dataset(cal_dut, dut, "TRL_calibrated")


def apply_2x_thru_deembedding(
    dut: MWIDataset,
    measured_2x_thru: rf.Network,
    z0: float = 50.0,
) -> MWIDataset:
    """Algorithm #23: IEEE P370 2x-Thru Fixture De-embedding."""
    if _is_assembled_scan(dut):
        return calibrate_file_pairs(dut, lambda d: apply_2x_thru_deembedding(d, measured_2x_thru, z0))
    dut_ntwk = _dataset_to_2port_network(dut)
    is_harm, _ = check_harmonic_grid(dut.frequencies)  # type: ignore[arg-type]
    if not is_harm:
        raise ValueError(
            "IEEE P370 2x-Thru de-embedding requires a harmonic frequency grid (f_n = n * df)."
        )
    dm = IEEEP370_SE_NZC_2xThru(dummy_2xthru=standard_on_grid(measured_2x_thru, dut_ntwk.f), z0=z0)
    clean_dut = dm.deembed(dut_ntwk)
    return _network_to_dataset(clean_dut, dut, "2xThru_deembedded")


def apply_afr_deembedding(
    dut: MWIDataset,
    measured_2x_thru: Optional[rf.Network] = None,
    t_gate_start_s: Optional[float] = None,
    t_gate_stop_s: Optional[float] = None,
) -> MWIDataset:
    """Algorithm #24: Automatic Fixture Removal (bisection via 2x-Thru or TDR-assisted gating)."""
    if measured_2x_thru is None and _is_assembled_scan(dut):
        return calibrate_file_pairs(
            dut, lambda d: apply_afr_deembedding(d, None, t_gate_start_s, t_gate_stop_s)
        )
    if measured_2x_thru is not None:
        return apply_2x_thru_deembedding(dut, measured_2x_thru)
    if t_gate_start_s is not None and t_gate_stop_s is not None:
        t_ds = sparam_to_time(dut, mode="bandpass", pad_factor=8, keep_complex=True)
        gated = apply_time_gate(
            t_ds, t_start_s=t_gate_start_s, t_stop_s=t_gate_stop_s, gate_type="bandpass", return_gated_S=True
        )
        gated.calibration_status = "AFR_time_gated"
        return gated
    raise ValueError("AFR requires either a measured 2x-Thru standard or explicit TDR gate bounds.")


def apply_reference_plane_extension(ds: MWIDataset, electrical_delay_s: float) -> MWIDataset:
    """Shift S-parameter reference plane by electrical_delay_s (port extension, delay-only)."""
    if ds.S is None or ds.frequencies is None:
        raise ValueError("Dataset requires S and frequencies.")
    out = ds.copy()
    # Two-way reflection/transmission delay removal under exp(+jwt): multiply by exp(+j*2*pi*f*delay)
    out.S = out.S * np.exp(+1j * 2.0 * np.pi * out.frequencies[None, None, :] * electrical_delay_s)
    out.provenance = "derived"
    out.processing_history.append(f"reference_plane_extension({electrical_delay_s*1e12:.2f} ps)")
    return out


def _extract_s11(ntwk: rf.Network) -> np.ndarray:
    s = np.asarray(ntwk.s, dtype=np.complex128)
    if s.ndim == 3:
        return s[:, 0, 0]
    return s.reshape(-1)


def apply_sol_1port_calibration(
    dut: MWIDataset,
    measured_short: rf.Network,
    measured_open: rf.Network,
    measured_load: rf.Network,
    ideal_short: Optional[rf.Network] = None,
    ideal_open: Optional[rf.Network] = None,
    ideal_load: Optional[rf.Network] = None,
) -> MWIDataset:
    """Exact 3-term 1-port SOL calibration: S_m = e00 + (e10e01 * G) / (1 - e11 * G).

    Applied to every measured Tx==Rx channel; all other channels are left untouched.
    """
    if dut.S is None or dut.frequencies is None:
        raise ValueError("Dataset requires S and frequencies.")
    f = np.asarray(dut.frequencies, dtype=np.float64)

    def _on_grid(ntwk: rf.Network) -> np.ndarray:
        return _extract_s11(standard_on_grid(ntwk, f))

    m_s, m_o, m_l = _on_grid(measured_short), _on_grid(measured_open), _on_grid(measured_load)
    g_s = _on_grid(ideal_short) if ideal_short is not None else np.full_like(m_s, -1.0)
    g_o = _on_grid(ideal_open) if ideal_open is not None else np.full_like(m_o, 1.0)
    g_l = _on_grid(ideal_load) if ideal_load is not None else np.zeros_like(m_l)

    # e00 + m_i * g_i * e11 - g_i * delta = m_i, with delta = e00*e11 - e10e01 (one 3x3 system per frequency)
    g = np.stack([g_s, g_o, g_l], axis=1)
    m = np.stack([m_s, m_o, m_l], axis=1)
    A = np.stack([np.ones_like(g), m * g, -g], axis=2)
    e00, e11, delta = np.linalg.solve(A, m[:, :, None])[:, :, 0].T

    n = min(dut.S.shape[:2])
    if dut.tx_rx_pairs is not None:
        diag = sorted({int(t) for t, r in dut.tx_rx_pairs if t == r and t < n})
    else:
        diag = [i for i in range(n) if np.any(np.abs(dut.S[i, i]) > 0)]
    if not diag:
        raise ValueError("1-port SOL needs at least one measured reflection channel (Tx == Rx).")

    out = dut.copy()
    for i in diag:
        s_m = out.S[i, i].copy()
        denom = s_m * e11 - delta
        out.S[i, i] = (s_m - e00) / np.where(np.abs(denom) > 1e-18, denom, 1e-18)
    clear_time_data(out)
    out.calibration_status = "SOL_1port_calibrated"
    out.provenance = "derived"
    out.processing_history.append("SOL_1port_calibrated")
    return out
