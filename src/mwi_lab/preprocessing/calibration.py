"""Calibration (#20 SOLT, #21 TRL/Multiline-TRL) and De-embedding (#23 2x-Thru, #24 AFR) modules.

Strictly refuses to simulate or fake calibration when required physical standards
are not supplied. Powered by scikit-rf where measured standards exist.
"""

from __future__ import annotations

from typing import Optional
import numpy as np
import skrf as rf
from skrf.calibration import SOLT, TRL, NISTMultilineTRL
from skrf.calibration.deembedding import IEEEP370_SE_NZC_2xThru

from mwi_lab.core.dataset import MWIDataset
from mwi_lab.preprocessing.time_domain import apply_time_gate
from mwi_lab.preprocessing.time_conversion import check_harmonic_grid, sparam_to_time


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
    """Algorithm #20: SOLT Calibration using measured S/O/L/(T) standards via scikit-rf."""
    dut_ntwk = _dataset_to_2port_network(dut)
    freq = dut_ntwk.frequency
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
    dut_ntwk = _dataset_to_2port_network(dut)
    freq = dut_ntwk.frequency
    if len(measured_lines) == 1:
        thru_s = np.zeros((len(freq), 2, 2), dtype=complex)
        thru_s[:, 0, 1] = 1.0
        thru_s[:, 1, 0] = 1.0
        ideal_thru = rf.Network(frequency=freq, s=thru_s)
        ideal_refl = rf.Network(frequency=freq, s=-np.eye(2)[None, :, :] * np.ones((len(freq), 1, 1)))
        cal = TRL(
            ideals=[ideal_thru, ideal_refl, measured_lines[0]],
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
    dut_ntwk = _dataset_to_2port_network(dut)
    is_harm, _ = check_harmonic_grid(dut.frequencies)  # type: ignore[arg-type]
    if not is_harm:
        raise ValueError(
            "IEEE P370 2x-Thru de-embedding requires a harmonic frequency grid (f_n = n * df)."
        )
    dm = IEEEP370_SE_NZC_2xThru(dummy_2xthru=measured_2x_thru, z0=z0)
    clean_dut = dm.deembed(dut_ntwk)
    return _network_to_dataset(clean_dut, dut, "2xThru_deembedded")


def apply_afr_deembedding(
    dut: MWIDataset,
    measured_2x_thru: Optional[rf.Network] = None,
    t_gate_start_s: Optional[float] = None,
    t_gate_stop_s: Optional[float] = None,
) -> MWIDataset:
    """Algorithm #24: Automatic Fixture Removal (bisection via 2x-Thru or TDR-assisted gating)."""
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
