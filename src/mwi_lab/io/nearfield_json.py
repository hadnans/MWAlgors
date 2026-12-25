"""Reader for 2D near-field microwave imaging JSON databases (e.g. IEEE DataPort DOI 10.21227/rh89-dv06).

Expected JSON layout:
    {
        "meta": {"target_x_mm": ..., "target_y_mm": ..., ...},
        "freq": [f0, f1, ...],          # Hz (or GHz if max < 1000)
        "data": {
            "t1r6": {"re": [...], "im": [...]},   # or complex pairs [[re, im], ...] / strings
            ...
        }
    }
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np

from mwi_lab.core.dataset import MWIDataset

_PAIR_RE = re.compile(r"^t(?:x)?(\d+)r(?:x)?(\d+)$", re.IGNORECASE)


def _to_complex_array(val: Any) -> np.ndarray:
    """Convert common JSON representations of complex frequency sweeps to complex128."""
    if isinstance(val, dict):
        re_arr = val.get("re") or val.get("real")
        im_arr = val.get("im") or val.get("imag")
        if re_arr is None or im_arr is None:
            raise ValueError("Complex channel dict must contain 're'/'real' and 'im'/'imag' keys.")
        return np.asarray(re_arr, dtype=np.float64) + 1j * np.asarray(im_arr, dtype=np.float64)
    arr = np.asarray(val)
    if arr.ndim == 2 and arr.shape[1] == 2:
        return arr[:, 0].astype(np.float64) + 1j * arr[:, 1].astype(np.float64)
    if arr.dtype.kind in ("U", "S", "O"):
        return np.array([complex(str(x).replace("i", "j")) for x in arr], dtype=np.complex128)
    return arr.astype(np.complex128)


def load_antenna_positions_txt(path: str | Path) -> np.ndarray:
    """Load antenna positions (x, y[, z]) from a whitespace/CSV text file.

    Values with max magnitude > 1.0 are assumed to be in millimetres and converted to metres.
    """
    raw = np.loadtxt(Path(path), delimiter=None, ndmin=2)
    if raw.shape[1] < 2:
        raise ValueError(f"Expected at least 2 columns (x, y) in {path}, got {raw.shape[1]}.")
    pos = raw[:, :3].astype(np.float64) if raw.shape[1] >= 3 else np.column_stack(
        [raw[:, :2].astype(np.float64), np.zeros(raw.shape[0], dtype=np.float64)]
    )
    if np.nanmax(np.abs(pos)) > 1.0:
        pos = pos * 1e-3
    return pos


def _parse_channels(data_dict: dict[str, Any], n_freq: int) -> tuple[dict[tuple[int, int], np.ndarray], int]:
    """Parse t<tx>r<rx> entries into 0-based (tx, rx) -> complex spectrum."""
    parsed: dict[tuple[int, int], np.ndarray] = {}
    max_idx = -1
    for key, val in data_dict.items():
        m = _PAIR_RE.match(key.strip())
        if not m:
            continue
        tx = int(m.group(1))
        rx = int(m.group(2))
        spec = _to_complex_array(val)
        if spec.shape != (n_freq,):
            raise ValueError(f"Channel {key!r} has length {spec.size}, expected {n_freq}.")
        parsed[(tx, rx)] = spec
        max_idx = max(max_idx, tx, rx)
    if not parsed:
        raise ValueError("No valid 't<tx>r<rx>' channel entries found in JSON 'data'.")

    # Convert 1-based indexing (common in IEEE DataPort datasets) to 0-based if min index >= 1
    min_idx = min(min(tx, rx) for tx, rx in parsed)
    if min_idx >= 1:
        parsed = {(tx - 1, rx - 1): spec for (tx, rx), spec in parsed.items()}
        max_idx -= 1
    return parsed, max_idx + 1


def _extract_ground_truth(meta: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Extract target centre in metres from common metadata keys if present."""
    if not meta:
        return None
    for xk, yk, scale in (
        ("target_x_m", "target_y_m", 1.0),
        ("target_x_mm", "target_y_mm", 1e-3),
        ("x_mm", "y_mm", 1e-3),
        ("x_m", "y_m", 1.0),
    ):
        if xk in meta and yk in meta and meta[xk] is not None and meta[yk] is not None:
            gt: dict[str, Any] = {
                "targets": [{"x": float(meta[xk]) * scale, "y": float(meta[yk]) * scale, "z": 0.0}]
            }
            if "radius_mm" in meta and meta["radius_mm"] is not None:
                gt["targets"][0]["radius_m"] = float(meta["radius_mm"]) * 1e-3
            elif "radius_m" in meta and meta["radius_m"] is not None:
                gt["targets"][0]["radius_m"] = float(meta["radius_m"])
            return gt
    if "center_mm" in meta and len(meta["center_mm"]) >= 2:
        c = meta["center_mm"]
        return {"targets": [{"x": float(c[0]) * 1e-3, "y": float(c[1]) * 1e-3, "z": 0.0}]}
    if "center_m" in meta and len(meta["center_m"]) >= 2:
        c = meta["center_m"]
        return {"targets": [{"x": float(c[0]), "y": float(c[1]), "z": 0.0}]}
    return None


def load_nearfield_json(
    path: str | Path,
    *,
    reference_path: Optional[str | Path] = None,
    antenna_positions_path: Optional[str | Path] = None,
    antenna_positions: Optional[np.ndarray] = None,
    name: Optional[str] = None,
) -> MWIDataset:
    """Load a 2D near-field JSON scan into an :class:`MWIDataset`."""
    p = Path(path)
    payload = json.loads(p.read_text(encoding="utf-8"))
    if "freq" not in payload or "data" not in payload:
        raise ValueError(f"{p} must contain 'freq' and 'data' keys.")

    freqs = np.asarray(payload["freq"], dtype=np.float64)
    if freqs.size > 0 and np.nanmax(freqs) < 1e3:
        freqs = freqs * 1e9  # GHz -> Hz

    meta: dict[str, Any] = dict(payload.get("meta") or {})
    channels, n_ant = _parse_channels(payload["data"], int(freqs.size))

    pos: Optional[np.ndarray] = None
    if antenna_positions is not None:
        pos = np.asarray(antenna_positions, dtype=np.float64)
        n_ant = max(n_ant, pos.shape[0])
    elif antenna_positions_path is not None:
        pos = load_antenna_positions_txt(antenna_positions_path)
        n_ant = max(n_ant, pos.shape[0])

    # Sort frequencies ascending if needed
    order = np.argsort(freqs)
    freqs = freqs[order]

    S = np.zeros((n_ant, n_ant, freqs.size), dtype=np.complex128)
    pairs = sorted(channels.keys())
    for tx, rx in pairs:
        S[tx, rx, :] = channels[(tx, rx)][order]

    ref_S: Optional[np.ndarray] = None
    if reference_path is not None:
        ref_payload = json.loads(Path(reference_path).read_text(encoding="utf-8"))
        ref_freqs = np.asarray(ref_payload["freq"], dtype=np.float64)
        if ref_freqs.size > 0 and np.nanmax(ref_freqs) < 1e3:
            ref_freqs = ref_freqs * 1e9
        ref_order = np.argsort(ref_freqs)
        ref_freqs = ref_freqs[ref_order]
        if ref_freqs.shape != freqs.shape or not np.allclose(ref_freqs, freqs, rtol=1e-5, atol=1.0):
            raise ValueError("Reference scan frequency grid does not match target scan.")
        ref_channels, ref_n_ant = _parse_channels(ref_payload["data"], int(ref_freqs.size))
        if ref_n_ant > n_ant:
            raise ValueError("Reference scan has more antennas than target scan.")
        ref_S = np.zeros_like(S)
        for tx, rx in ref_channels:
            ref_S[tx, rx, :] = ref_channels[(tx, rx)][ref_order]

    return MWIDataset(
        name=name or p.stem,
        S=S,
        frequencies=freqs,
        antenna_positions=pos,
        tx_rx_pairs=np.array(pairs, dtype=np.int64),
        measurement_mode="multistatic",
        reference_S=ref_S,
        ground_truth=_extract_ground_truth(meta),
        provenance="measured",
        metadata={"source_file": str(p), "meta": meta},
    )
