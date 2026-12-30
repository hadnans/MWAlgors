"""Background / reference subtraction and empty-scan attachment (Qt-free).

Every subtraction in the app goes through `subtract_background`. Channels are (tx, rx)
pairs: rows of `tx_rx_pairs` for time traces, cells of S for frequency data.

Rotation modes assume antennas evenly spaced and numbered around a circle, so channels
with the same spacing d = (rx - tx) mod N are rotated copies of each other:
  rotational_differential: S[t, r] - S[(t+Δ) mod N, (r+Δ) mod N]
  mean_rotation:           S[t, r] - mean of its spacing group
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from mwi_lab.core.dataset import MWIDataset, validate_dataset_shapes
from mwi_lab.core.setup_ops import antenna_labels, channel_pairs, clear_time_data, n_antennas_of

MODES = ("spatial_average", "empty_reference", "drift_aware", "rotational_differential", "mean_rotation")

#: Substrings of processing_history that mean "a background was already removed".
SUBTRACTION_MARKS = ("subtract", "drift_aware", "rotational_differential", "mean_rotation", "background_sub")

NO_ROTATION_MESSAGE = (
    "Rotation subtraction needs the same Tx–Rx spacing measured at several positions. "
    "T1→R2, T1→R3, T1→R4 alone cannot be rotation-subtracted; use an empty scan."
)


def has_subtraction(ds: MWIDataset) -> bool:
    return any(m in h.lower() for h in ds.processing_history for m in SUBTRACTION_MARKS)


def measured_pairs(ds: MWIDataset) -> np.ndarray:
    """(tx, rx) of every measured S cell."""
    if ds.tx_rx_pairs is not None:
        return np.asarray(ds.tx_rx_pairs, dtype=np.int64)
    if ds.S is None:
        return np.zeros((0, 2), dtype=np.int64)
    return np.argwhere(np.any(ds.S != 0, axis=2)).astype(np.int64)


def spacing_groups(pairs: np.ndarray, n_ant: int) -> dict[int, list[int]]:
    """Channel rows grouped by Tx-Rx spacing d = (rx - tx) mod N."""
    groups: dict[int, list[int]] = {}
    for k, (t, r) in enumerate(pairs):
        groups.setdefault(int((r - t) % n_ant), []).append(k)
    return groups


def _rotation(data: np.ndarray, pairs: np.ndarray, n_ant: int, mode: str, shift: int) -> tuple[np.ndarray, np.ndarray]:
    """data [n_channels, ...] -> (subtracted rows, kept mask)."""
    out = data.copy()
    keep = np.zeros(data.shape[0], dtype=bool)
    for rows in spacing_groups(pairs, n_ant).values():
        if mode == "mean_rotation":
            if len(rows) < 2:
                continue
            out[rows] = data[rows] - data[rows].mean(axis=0, keepdims=True)
            keep[rows] = True
        else:
            row_of = {(int(pairs[k, 0]), int(pairs[k, 1])): k for k in rows}
            for k in rows:
                partner = row_of.get((int((pairs[k, 0] + shift) % n_ant), int((pairs[k, 1] + shift) % n_ant)))
                if partner is None or partner == k:
                    continue
                out[k] = data[k] - data[partner]
                keep[k] = True
    return out, keep


def ring_warning(positions: np.ndarray | None) -> str | None:
    """Warn when the antennas are not evenly spaced and numbered around a circle."""
    msg = "Antennas are not evenly spaced and numbered around a circle; rotation subtraction may leave residuals."
    if positions is None or positions.shape[0] < 3:
        return msg
    xy = positions[:, :2] - positions[:, :2].mean(axis=0)
    radius = np.hypot(xy[:, 0], xy[:, 1])
    if radius.mean() <= 0 or radius.std() > 0.05 * radius.mean():
        return msg
    ang = np.arctan2(xy[:, 1], xy[:, 0])
    steps = np.angle(np.exp(1j * np.diff(np.append(ang, ang[0]))))
    want = 2.0 * np.pi / positions.shape[0]
    same_sign = np.all(steps > 0) or np.all(steps < 0)
    if not same_sign or np.any(np.abs(np.abs(steps) - want) > 0.1 * want):
        return msg
    return None


def subtract_background(
    ds: MWIDataset,
    mode: str,
    step_shift: int = 1,
    domain: Literal["frequency", "time"] | None = None,
) -> MWIDataset:
    """Return a new dataset with the background removed.

    `domain` None picks time traces when present, else S(f). An attached empty scan
    (`reference_S`) is always subtracted in frequency. A report is stored in
    metadata["subtraction_report"].
    """
    if mode not in MODES:
        raise ValueError(f"Unknown reference subtraction mode: {mode}")
    if domain is None:
        domain = "time" if ds.time_signals is not None else "frequency"
    if mode in ("empty_reference", "drift_aware"):
        if ds.reference_S is not None:
            domain = "frequency"
        if any(m in h and "subtract" in h for h in ds.processing_history for m in ("empty_reference", "drift_aware")):
            raise ValueError("The empty scan is already subtracted; a second subtraction would add it back inverted.")
        if any(m in h for h in ds.processing_history for m in ("rotational_differential", "mean_rotation")):
            raise ValueError("Subtract the empty scan before any rotation subtraction (undo it first).")

    report: dict[str, Any] = {"mode": mode, "dropped": 0, "warnings": []}
    out = ds.copy()
    rotating = mode in ("rotational_differential", "mean_rotation")

    if domain == "frequency":
        if ds.S is None:
            raise ValueError("Dataset requires S-parameters.")
        pairs = measured_pairs(ds)
        if not pairs.size:
            raise ValueError("Dataset has no measured channels.")
        tx, rx = pairs[:, 0], pairs[:, 1]
        data = ds.S[tx, rx, :]
    else:
        if ds.time_signals is None:
            raise ValueError("Time-domain subtraction requires time_signals.")
        data = ds.time_signals
        pairs = channel_pairs(ds)
        if rotating and pairs is None:
            raise ValueError("Rotation subtraction needs tx_rx_pairs for the time traces.")

    keep = np.ones(data.shape[0], dtype=bool)
    if mode == "empty_reference":
        if domain == "frequency":
            if ds.reference_S is None:
                raise ValueError("reference_S is not attached to dataset for empty_reference subtraction.")
            if ds.reference_S.shape != ds.S.shape:
                raise ValueError(f"reference_S shape {ds.reference_S.shape} != S shape {ds.S.shape}.")
            new = data - ds.reference_S[tx, rx, :]
        else:
            if ds.reference_time_signals is None:
                raise ValueError("Dataset has no reference_time_signals attached.")
            new = data - ds.reference_time_signals
    elif mode == "drift_aware":
        if domain != "frequency":
            raise ValueError("drift_aware subtraction operates in the frequency domain.")
        if ds.reference_S is None or ds.frequencies is None:
            raise ValueError("reference_S and frequencies are required for drift_aware subtraction.")
        if ds.reference_S.shape != ds.S.shape:
            raise ValueError(f"reference_S shape {ds.reference_S.shape} != S shape {ds.S.shape}.")
        ref_ch = ds.reference_S[tx, rx, :]
        diff = data - ref_ch
        w = 2.0 * np.pi * np.asarray(ds.frequencies, dtype=np.float64)
        w_n = (w - float(np.mean(w))) / max(float(np.std(w)), 1.0)
        proj = np.empty_like(diff, dtype=np.complex128)
        fracs: list[float] = []
        for k in range(diff.shape[0]):
            D = ref_ch[k]
            e_diff = float(np.sum(np.abs(diff[k]) ** 2))
            if float(np.sum(np.abs(D) ** 2)) <= 1e-30 or e_diff <= 1e-30:
                proj[k] = diff[k]
                fracs.append(0.0)
                continue
            b = np.stack([D, 1j * w_n * D, -(w_n ** 2) * D], axis=1)
            norms = np.maximum(np.linalg.norm(b, axis=0, keepdims=True), 1e-30)
            b = b / norms
            Q, _ = np.linalg.qr(b)
            y = diff[k] - Q @ (Q.conj().T @ diff[k])
            proj[k] = y
            fracs.append(float(np.clip(1.0 - np.sum(np.abs(y) ** 2) / e_diff, 0.0, 1.0)))
        med_frac = float(np.median(fracs)) if fracs else 0.0
        apply_proj = (diff.shape[0] < 7) or (med_frac > 0.80)
        new = proj if apply_proj else diff
        report["drift_removed_frac"] = med_frac
        report["drift_applied"] = bool(apply_proj)
    elif mode == "spatial_average":
        new = data - data.mean(axis=0, keepdims=True)
    else:
        n_ant = n_antennas_of(ds)
        if mode == "rotational_differential" and step_shift % n_ant == 0:
            raise ValueError(f"Rotation shift {step_shift} maps every channel onto itself ({n_ant} antennas).")
        new, keep = _rotation(data, pairs, n_ant, mode, int(step_shift))
        if not keep.any():
            raise ValueError(NO_ROTATION_MESSAGE)
        report["dropped"] = int((~keep).sum())
        warning = ring_warning(ds.antenna_positions)
        if warning:
            report["warnings"].append(warning)
        report["note"] = (
            f"Differential subtraction leaves a negative ghost rotated by Δ={step_shift}."
            if mode == "rotational_differential"
            else "Rotation-mean subtraction removes a centred target."
        )

    if domain == "frequency":
        S_new = ds.S.copy()
        S_new[tx, rx, :] = 0.0
        S_new[tx[keep], rx[keep], :] = new[keep]
        out.S = S_new
        if not keep.all():
            out.tx_rx_pairs = pairs[keep].copy()
        clear_time_data(out)
    else:
        out.time_signals = new[keep].copy()
        if not keep.all():
            out.tx_rx_pairs = pairs[keep].copy()
            if out.reference_time_signals is not None:
                out.reference_time_signals = out.reference_time_signals[keep].copy()
    out.active_channel_indices = None if not keep.all() else out.active_channel_indices

    detail = mode
    if mode == "rotational_differential":
        detail += f", shift={int(step_shift)}"
    if report["dropped"]:
        detail += f", dropped={report['dropped']}"
    name = "subtract_frequency_reference" if domain == "frequency" else "subtract_time_background"
    out.metadata["subtraction_report"] = report
    out.provenance = "derived"
    out.processing_history.append(f"{name}({detail})")
    validate_dataset_shapes(out)
    return out


def attach_reference(ds: MWIDataset, ref_ds: MWIDataset) -> MWIDataset:
    """Attach an empty scan as reference_S, matched by (Tx, Rx) antenna label and on the data's band."""
    if ds.S is None or ds.frequencies is None:
        raise ValueError("Load the target scan (S-parameters) before the empty scan.")
    if ref_ds.S is None or ref_ds.frequencies is None:
        raise ValueError("The empty scan has no S-parameters.")
    from mwi_lab.preprocessing.conditioning import resample_trace
    from mwi_lab.preprocessing.propagation import is_dispersion_corrected

    if is_dispersion_corrected(ds) != is_dispersion_corrected(ref_ds):
        raise ValueError("Only one of the two scans is corrected for dispersion. Undo the correction, attach the empty scan, then correct.")
    extra = ds.metadata.get("extra_channels")
    if extra:
        from mwi_lab.core.channels import expand_channels

        ref_ds = expand_channels(ref_ds, **extra)

    pairs = measured_pairs(ds)
    labels = antenna_labels(ds, max(n_antennas_of(ds), ds.S.shape[0], ds.S.shape[1]))
    ref_has = {(int(t), int(r)) for t, r in measured_pairs(ref_ds)}
    wanted = [(int(t), int(r), labels[t] - 1, labels[r] - 1) for t, r in pairs]
    missing = [f"T{a + 1}→R{b + 1}" for _, _, a, b in wanted if (a, b) not in ref_has]
    if missing:
        shown = ", ".join(missing[:12]) + (f" and {len(missing) - 12} more" if len(missing) > 12 else "")
        raise ValueError(f"The empty scan is missing {len(missing)} of {len(wanted)} measured pairs: {shown}.")

    f, fr = ds.frequencies, ref_ds.frequencies
    same_grid = f.shape == fr.shape and np.allclose(f, fr, rtol=1e-9, atol=1.0)
    tol = 1e-6 * max(float(f[-1]), 1.0)
    if not same_grid and (fr[0] > f[0] + tol or fr[-1] < f[-1] - tol):
        raise ValueError(
            f"The empty scan covers {fr[0] / 1e9:.3f}-{fr[-1] / 1e9:.3f} GHz, not the data band "
            f"{f[0] / 1e9:.3f}-{f[-1] / 1e9:.3f} GHz."
        )
    ref = np.zeros_like(ds.S)
    for t, r, a, b in wanted:
        tr = ref_ds.S[a, b]
        ref[t, r] = tr if same_grid else resample_trace(f, fr, tr)[0]

    out = ds.copy()
    out.reference_S = ref
    warnings = []
    if ds.calibration_status != "uncalibrated":
        warnings.append(f"The target scan is calibrated ({ds.calibration_status}) but the empty scan is not.")
    history = " ".join(ds.processing_history).lower()
    if "window" in history.replace("window=", ""):
        warnings.append("The target scan is windowed but the empty scan is not.")
    if "gate" in history:
        warnings.append("The target scan is time-gated but the empty scan is not.")
    n_files = len(ref_ds.metadata.get("file_records") or []) or len(wanted)
    out.metadata["reference_info"] = {"name": ref_ds.name, "files": n_files, "warnings": warnings}
    out.processing_history.append(f"load_empty_reference(files={n_files})")
    out.metadata["empty_repeat"] = dict(ref_ds.metadata.get("repeat_change") or {})
    return out
