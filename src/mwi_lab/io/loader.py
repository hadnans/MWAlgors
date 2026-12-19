"""Universal Data Loader for Touchstone, CSV/TXT, NPZ/NPY, MAT, HDF5, and Coordinate files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional
import json
import re
import tempfile
import h5py
import numpy as np
import pandas as pd
import scipy.io as sio
import skrf as rf

from mwi_lab.core.dataset import MWIDataset

FREQ_UNIT_SCALE = {
    "hz": 1.0,
    "khz": 1e3,
    "mhz": 1e6,
    "ghz": 1e9,
}


@dataclass
class CSVColumnMapping:
    """Explicit user-configured mapping for tabular VNA / signal files."""

    freq_col: str = "freq"
    freq_unit: Literal["hz", "khz", "mhz", "ghz"] = "hz"
    representation: Literal["re_im", "mag_phase"] = "re_im"
    col_a: str = "re"  # real or magnitude
    col_b: str = "im"  # imag or phase
    mag_unit: Literal["linear", "db"] = "linear"
    phase_unit: Literal["deg", "rad"] = "rad"
    channel_col: Optional[str] = None
    tx_col: Optional[str] = None
    rx_col: Optional[str] = None
    delimiter: Optional[str] = None


def load_coordinates(path: str | Path) -> np.ndarray:
    """Load antenna coordinates [n_antennas, 3] (in meters) from CSV or JSON."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        arr = np.asarray(data["positions"] if isinstance(data, dict) else data, dtype=np.float64)
    elif suffix in (".csv", ".txt"):
        df = pd.read_csv(p, comment="#")
        cols = {c.lower().strip(): c for c in df.columns}
        if "x" in cols and "y" in cols:
            z = df[cols["z"]].to_numpy(dtype=np.float64) if "z" in cols else np.zeros(len(df))
            arr = np.column_stack(
                [df[cols["x"]].to_numpy(dtype=np.float64), df[cols["y"]].to_numpy(dtype=np.float64), z]
            )
        else:
            arr = df.to_numpy(dtype=np.float64)
    elif suffix == ".npy":
        arr = np.asarray(np.load(p), dtype=np.float64)
    else:
        raise ValueError(f"Unsupported coordinate file format: {suffix}")

    if arr.ndim != 2 or arr.shape[1] not in (2, 3):
        raise ValueError(f"Coordinates must have shape [N, 2] or [N, 3], got {arr.shape}.")
    if arr.shape[1] == 2:
        arr = np.column_stack([arr, np.zeros(arr.shape[0], dtype=np.float64)])
    return arr


TOUCHSTONE_EXT_RE = re.compile(r"^\.s(\d+|x)p$", re.IGNORECASE)


def is_touchstone_path(path: str | Path) -> bool:
    """Return True for .s1p, .s2p, ..., .sNp, or literal .sxp Touchstone files."""
    return bool(TOUCHSTONE_EXT_RE.match(Path(path).suffix))


def _load_skrf_network_any_sxp(p: Path) -> rf.Network:
    """Load any .sNp Touchstone file OR literal .sxp file via scikit-rf.

    For literal .sxp files (which scikit-rf rejects by extension), inspects
    Touchstone v2 `[Number of Ports]` or the first frequency row's numeric token
    count (1 + 2*N^2) to infer N and loads cleanly via a temporary .s{N}p copy.
    """
    if p.suffix.lower() != ".sxp":
        return rf.Network(str(p))

    text = p.read_text(encoding="utf-8", errors="ignore")
    n_ports: Optional[int] = None
    m_v2 = re.search(r"\[Number of Ports\]\s+(\d+)", text, re.IGNORECASE)
    if m_v2:
        n_ports = int(m_v2.group(1))
    else:
        # Touchstone v1: a frequency point starts on a line with an ODD token count
        # (1 freq + 2*k floats), followed by zero or more continuation lines with EVEN token counts.
        block_tokens = 0
        in_block = False
        for raw in text.splitlines():
            line = raw.split("!", 1)[0].strip()
            if not line or line.startswith("#") or line.startswith("["):
                continue
            tokens = line.split()
            n_tok = len(tokens)
            if not in_block:
                in_block = True
                block_tokens = n_tok
            else:
                if n_tok % 2 == 1:
                    # Reached the next frequency point
                    break
                block_tokens += n_tok

        if block_tokens >= 3 and (block_tokens - 1) % 2 == 0:
            rem = (block_tokens - 1) // 2
            cand = int(round(np.sqrt(rem)))
            if cand * cand == rem:
                n_ports = cand

    if n_ports is None or n_ports < 1:
        raise ValueError(
            f"Could not infer port count N from literal .sxp file '{p.name}'. "
            "Rename to .sNp (e.g. .s16p) or include '[Number of Ports] N'."
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / f"{p.stem}.s{n_ports}p"
        tmp_path.write_text(text, encoding="utf-8")
        return rf.Network(str(tmp_path))


def load_touchstone(
    path: str | Path,
    antenna_positions: Optional[np.ndarray] = None,
    name: Optional[str] = None,
    provenance: Literal["measured", "simulated"] = "measured",
) -> MWIDataset:
    """Load a single Touchstone (.s1p, .s2p, ..., .sNp, or .sxp) file using scikit-rf."""
    p = Path(path)
    ntwk = _load_skrf_network_any_sxp(p)
    # skrf stores ntwk.s as [n_freq, n_ports, n_ports]; convert to [n_tx, n_rx, n_freq]
    # Note: S_ij means Rx i, Tx j in standard microwave notation; transpose axes explicitly.
    s_raw = np.asarray(ntwk.s, dtype=np.complex128)  # (Nf, Np, Np)
    # In S[tx, rx, f], S[j, i, f] = ntwk.s[f, i, j]
    S = np.transpose(s_raw, (2, 1, 0)).copy()
    n_ports = ntwk.nports
    pairs = np.array([(tx, rx) for tx in range(n_ports) for rx in range(n_ports)], dtype=np.int64)
    mode = "single_port" if n_ports == 1 else ("bistatic" if n_ports == 2 else "multistatic")
    return MWIDataset(
        name=name or p.stem,
        S=S,
        frequencies=np.asarray(ntwk.f, dtype=np.float64),
        antenna_positions=antenna_positions,
        tx_rx_pairs=pairs,
        measurement_mode=mode,  # type: ignore[arg-type]
        provenance=provenance,
        processing_history=[f"load_touchstone({p.name}, ports={n_ports})"],
        metadata={"source_file": str(p), "z0": np.asarray(ntwk.z0[0]).tolist()},
    )


def load_csv_s_params(
    path: str | Path,
    mapping: CSVColumnMapping,
    antenna_positions: Optional[np.ndarray] = None,
    name: Optional[str] = None,
) -> MWIDataset:
    """Load S-parameters from a CSV/TXT file using an explicit CSVColumnMapping."""
    p = Path(path)
    df = pd.read_csv(p, sep=mapping.delimiter, engine="python" if mapping.delimiter is None else "c", comment="#")
    for col in (mapping.freq_col, mapping.col_a, mapping.col_b):
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in {p.name}. Available: {list(df.columns)}")

    scale = FREQ_UNIT_SCALE[mapping.freq_unit.lower()]
    freqs_all = df[mapping.freq_col].to_numpy(dtype=np.float64) * scale
    a = df[mapping.col_a].to_numpy(dtype=np.float64)
    b = df[mapping.col_b].to_numpy(dtype=np.float64)

    if mapping.representation == "re_im":
        vals = a + 1j * b
    else:
        mag = 10.0 ** (a / 20.0) if mapping.mag_unit == "db" else a
        phase = np.deg2rad(b) if mapping.phase_unit == "deg" else b
        vals = mag * np.exp(1j * phase)

    if mapping.tx_col and mapping.rx_col:
        tx_ids = df[mapping.tx_col].to_numpy(dtype=np.int64)
        rx_ids = df[mapping.rx_col].to_numpy(dtype=np.int64)
        unique_f = np.sort(np.unique(freqs_all))
        n_tx = int(np.max(tx_ids)) + 1
        n_rx = int(np.max(rx_ids)) + 1
        S = np.zeros((n_tx, n_rx, unique_f.size), dtype=np.complex128)
        f_idx = np.searchsorted(unique_f, freqs_all)
        S[tx_ids, rx_ids, f_idx] = vals
        pairs = np.unique(np.column_stack([tx_ids, rx_ids]), axis=0)
        freqs = unique_f
        mode = "multistatic" if n_tx > 1 and n_rx > 1 else "monostatic"
    elif mapping.channel_col:
        ch_ids = df[mapping.channel_col].to_numpy(dtype=np.int64)
        unique_ch = np.sort(np.unique(ch_ids))
        unique_f = np.sort(np.unique(freqs_all))
        n_ch = unique_ch.size
        S = np.zeros((n_ch, n_ch, unique_f.size), dtype=np.complex128)
        ch_map = {c: i for i, c in enumerate(unique_ch)}
        for k in range(len(df)):
            ci = ch_map[int(ch_ids[k])]
            fi = int(np.searchsorted(unique_f, freqs_all[k]))
            S[ci, ci, fi] = vals[k]
        pairs = np.column_stack([np.arange(n_ch), np.arange(n_ch)])
        freqs = unique_f
        mode = "monostatic"
    else:
        order = np.argsort(freqs_all)
        freqs = freqs_all[order]
        S = vals[order].reshape(1, 1, -1)
        pairs = np.array([[0, 0]], dtype=np.int64)
        mode = "single_port"

    return MWIDataset(
        name=name or p.stem,
        S=S,
        frequencies=freqs,
        antenna_positions=antenna_positions,
        tx_rx_pairs=pairs,
        measurement_mode=mode,  # type: ignore[arg-type]
        provenance="measured",
        processing_history=[f"load_csv_s_params({p.name})"],
        metadata={"source_file": str(p)},
    )


def load_scientific_array(path: str | Path, name: Optional[str] = None) -> MWIDataset:
    """Load an MWIDataset saved in .npz, .npy, .mat, or .h5/.hdf5 format."""
    p = Path(path)
    suffix = p.suffix.lower()
    data: dict[str, Any] = {}

    if suffix == ".npy":
        arr = np.load(p)
        if np.iscomplexobj(arr) and arr.ndim == 3:
            data["S"] = arr
        elif arr.ndim == 2:
            data["time_signals"] = arr
        else:
            raise ValueError(f"Ambiguous .npy shape {arr.shape}; supply .npz/.h5/.mat with keys.")
    elif suffix == ".npz":
        with np.load(p, allow_pickle=False) as z:
            for k in z.files:
                data[k] = z[k]
    elif suffix == ".mat":
        mat = sio.loadmat(p, squeeze_me=False)
        for k, v in mat.items():
            if not k.startswith("__"):
                data[k] = v.squeeze() if isinstance(v, np.ndarray) and v.ndim == 2 and 1 in v.shape else v
    elif suffix in (".h5", ".hdf5"):
        with h5py.File(p, "r") as hf:
            for k in hf.keys():
                obj = hf[k]
                if isinstance(obj, h5py.Dataset):
                    data[k] = obj[()]
            for k, v in hf.attrs.items():
                data.setdefault("metadata", {})[k] = v
    else:
        raise ValueError(f"Unsupported scientific array format: {suffix}")

    meta = data.get("metadata", {})
    if isinstance(meta, (bytes, str)):
        meta = json.loads(meta.decode() if isinstance(meta, bytes) else meta)
    elif isinstance(meta, np.ndarray) and meta.ndim == 0:
        raw = meta.item()
        meta = json.loads(raw) if isinstance(raw, str) else {}

    return MWIDataset(
        name=name or str(data.get("name", p.stem)),
        S=data.get("S"),
        frequencies=data.get("frequencies"),
        time_signals=data.get("time_signals"),
        time=data.get("time"),
        antenna_positions=data.get("antenna_positions"),
        tx_rx_pairs=data.get("tx_rx_pairs"),
        propagation_velocity=float(data.get("propagation_velocity", 299_792_458.0)),
        permittivity_bg=float(data.get("permittivity_bg", 1.0)),
        reference_S=data.get("reference_S"),
        reference_time_signals=data.get("reference_time_signals"),
        provenance="measured",
        processing_history=[f"load_scientific_array({p.name})"],
        metadata=meta if isinstance(meta, dict) else {},
    )


def load_dataset(
    path: str | Path,
    csv_mapping: Optional[CSVColumnMapping] = None,
    coord_path: Optional[str | Path] = None,
    name: Optional[str] = None,
) -> MWIDataset:
    """Auto-dispatch loader for Touchstone, CSV/TXT, NPZ/NPY, MAT, HDF5."""
    p = Path(path)
    pos = load_coordinates(coord_path) if coord_path is not None else None
    suffix = p.suffix.lower()
    if is_touchstone_path(p):
        return load_touchstone(p, antenna_positions=pos, name=name)
    if suffix in (".csv", ".txt"):
        if csv_mapping is None:
            raise ValueError(
                "CSV/TXT loading requires explicit CSVColumnMapping so schemas are never guessed silently."
            )
        return load_csv_s_params(p, csv_mapping, antenna_positions=pos, name=name)
    if suffix in (".npz", ".npy", ".mat", ".h5", ".hdf5"):
        ds = load_scientific_array(p, name=name)
        if pos is not None:
            ds.antenna_positions = pos
        return ds
    raise ValueError(f"Unsupported dataset format: {suffix}")
