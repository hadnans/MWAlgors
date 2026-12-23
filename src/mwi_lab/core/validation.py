"""Automated Data Validation & Diagnostics for MWIDataset."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal
import numpy as np

from mwi_lab.core.dataset import MWIDataset
from mwi_lab.core.reciprocity import format_error, matrix_errors

Severity = Literal["Valid", "Warning", "Critical"]


@dataclass
class ValidationCheck:
    name: str
    severity: Severity
    message: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationReport:
    dataset_name: str
    checks: list[ValidationCheck] = field(default_factory=list)

    @property
    def has_critical(self) -> bool:
        return any(c.severity == "Critical" for c in self.checks)

    @property
    def overall_status(self) -> Severity:
        if self.has_critical:
            return "Critical"
        if any(c.severity == "Warning" for c in self.checks):
            return "Warning"
        return "Valid"

    def summary_lines(self) -> list[str]:
        return [f"[{c.severity}] {c.name}: {c.message}" for c in self.checks]


def validate_dataset(ds: MWIDataset) -> ValidationReport:
    """Run all scientific integrity and signal quality diagnostics on an MWIDataset."""
    report = ValidationReport(dataset_name=ds.name)

    # 1. Presence of signal data
    if ds.S is None and ds.time_signals is None:
        report.checks.append(
            ValidationCheck("Data Presence", "Critical", "Dataset contains neither S-parameters nor time_signals.")
        )
        return report

    # 2. NaN / Inf checks
    for field_name, arr in [
        ("S", ds.S),
        ("frequencies", ds.frequencies),
        ("time_signals", ds.time_signals),
        ("time", ds.time),
        ("antenna_positions", ds.antenna_positions),
    ]:
        if arr is not None:
            n_bad = int(np.sum(~np.isfinite(arr)))
            if n_bad > 0:
                report.checks.append(
                    ValidationCheck(
                        f"Finite Values ({field_name})",
                        "Critical",
                        f"Found {n_bad} NaN/Inf entries in {field_name}.",
                        {"count": n_bad},
                    )
                )
            else:
                report.checks.append(
                    ValidationCheck(f"Finite Values ({field_name})", "Valid", "All values finite.")
                )

    # 3. Frequency grid validation
    if ds.frequencies is not None:
        f = ds.frequencies
        if f.size < 2:
            report.checks.append(
                ValidationCheck("Frequency Points", "Warning", f"Only {f.size} frequency point(s); wideband IFFT disabled.")
            )
        else:
            diffs = np.diff(f)
            if np.any(diffs <= 0):
                report.checks.append(
                    ValidationCheck(
                        "Frequency Ordering",
                        "Critical",
                        "Frequencies are not strictly ascending or contain duplicates.",
                    )
                )
            else:
                rel_spread = float((np.max(diffs) - np.min(diffs)) / np.mean(diffs))
                if rel_spread > 1e-4:
                    report.checks.append(
                        ValidationCheck(
                            "Frequency Uniformity",
                            "Warning",
                            f"Non-uniform frequency spacing (relative spread={rel_spread:.3e}); standard FFT/IFFT requires uniform resampling.",
                            {"relative_spread": rel_spread},
                        )
                    )
                else:
                    df = float(np.mean(diffs))
                    harmonic_rem = float(abs(f[0] / df - round(f[0] / df)))
                    is_harmonic = harmonic_rem < 1e-3
                    report.checks.append(
                        ValidationCheck(
                            "Frequency Uniformity",
                            "Valid",
                            f"Uniform grid df={df/1e6:.3f} MHz, span={(f[-1]-f[0])/1e9:.3f} GHz, harmonic_grid={is_harmonic}.",
                            {"df_hz": df, "harmonic_grid": is_harmonic},
                        )
                    )

    # 4. Geometry check
    if ds.antenna_positions is None:
        report.checks.append(
            ValidationCheck(
                "Geometry Availability",
                "Warning",
                "No antenna_positions defined; spatial imaging algorithms will be blocked.",
            )
        )
    else:
        pos = ds.antenna_positions
        if pos.shape[0] > 1:
            dists = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
            np.fill_diagonal(dists, np.inf)
            min_d = float(np.min(dists))
            if min_d < 1e-9:
                report.checks.append(
                    ValidationCheck("Antenna Geometry", "Warning", "Duplicate antenna coordinates detected.")
                )
            else:
                report.checks.append(
                    ValidationCheck(
                        "Antenna Geometry",
                        "Valid",
                        f"{pos.shape[0]} positions; min element spacing = {min_d*1e3:.2f} mm.",
                    )
                )

    # 5. S-parameter dynamic range, channel imbalance & reciprocity
    if ds.S is not None and np.all(np.isfinite(ds.S)):
        mag = np.abs(ds.S)
        max_mag = float(np.max(mag))
        if max_mag > 1.05:
            report.checks.append(
                ValidationCheck(
                    "Passivity / Saturation",
                    "Warning",
                    f"Max |S| = {max_mag:.3f} > 1.05 (check calibration, active gain, or saturation).",
                )
            )
        ch_S = ds.get_channel_S()
        if ch_S is not None and ch_S.shape[0] > 1:
            ch_rms = np.sqrt(np.mean(np.abs(ch_S) ** 2, axis=1))
            med = float(np.median(ch_rms))
            if med > 0:
                imbalance_db = float(20.0 * np.log10((np.max(ch_rms) + 1e-15) / (np.min(ch_rms) + 1e-15)))
                sev: Severity = "Warning" if imbalance_db > 12.0 else "Valid"
                report.checks.append(
                    ValidationCheck(
                        "Channel Amplitude Balance",
                        sev,
                        f"Max-to-min channel RMS ratio = {imbalance_db:.2f} dB.",
                        {"imbalance_db": imbalance_db},
                    )
                )

        # Reciprocity error check for multiport matrices: only pairs measured in both directions
        if ds.S.shape[0] == ds.S.shape[1] and ds.S.shape[0] >= 2:
            pair_errors = matrix_errors(ds.S)
            file_err = (ds.metadata or {}).get("reciprocity_max_rel_error")
            rec_err: float | None
            if pair_errors:
                (tx, rx), rec_err = max(pair_errors.items(), key=lambda kv: kv[1])
                msg = (
                    f"Worst reciprocity error = {format_error(rec_err)} (antennas {tx + 1} and {rx + 1}; "
                    f"{len(pair_errors)} pairs measured both ways)."
                )
            elif file_err is not None:
                rec_err = float(file_err)
                msg = f"Worst S21 vs S12 error within the imported files = {format_error(rec_err)}."
            else:
                rec_err = None
                msg = "Not checked: no antenna pair was measured in both directions."
            sev_r: Severity = "Warning" if rec_err is not None and rec_err > 0.05 else "Valid"
            report.checks.append(
                ValidationCheck(
                    "Reciprocity (Sij vs Sji)",
                    sev_r,
                    msg,
                    {"relative_reciprocity_error": rec_err},
                )
            )

    # 6. Time-domain diagnostics
    if ds.time_signals is not None and np.all(np.isfinite(ds.time_signals)):
        if ds.time is not None and ds.time.size >= 2:
            dt_diffs = np.diff(ds.time)
            if np.any(dt_diffs <= 0):
                report.checks.append(
                    ValidationCheck("Time Axis Ordering", "Critical", "Time vector is not strictly ascending.")
                )
        peak_env = float(np.max(np.abs(ds.time_signals)))
        tail_n = max(1, ds.time_signals.shape[1] // 10)
        noise_est = float(np.std(np.abs(ds.time_signals[:, -tail_n:])))
        dyn_db = float(20.0 * np.log10((peak_env + 1e-15) / (noise_est + 1e-15)))
        report.checks.append(
            ValidationCheck(
                "Time-Domain Dynamic Range",
                "Valid",
                f"Estimated peak-to-tail SNR/dynamic range = {dyn_db:.1f} dB (kind={ds.time_signal_kind}).",
                {"dynamic_range_db": dyn_db},
            )
        )

    return report
