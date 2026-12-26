"""First-class Multi-File .s2p Measurement Assembler.

Handles real VNA measurement sessions composed of many 2-port .s2p files
(from folders, file lists, or .zip archives), preserves S11/S21/S12/S22
independently without forcing reciprocity, validates frequency grids, builds a
visualizable measurement-pair matrix, and exports assembled MWIDatasets with
complete provenance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional
import io
import json
import re
import os
import tempfile
import zipfile
import numpy as np
import skrf as rf

from mwi_lab.core.dataset import MWIDataset
from mwi_lab.core.reciprocity import matrix_errors, pair_error
from mwi_lab.io.channel_diagnostics import diagnose_files
from mwi_lab.io.loader import _load_skrf_network_any_sxp, is_touchstone_path, load_coordinates


PAIR_PATTERNS = [
    re.compile(r"(?:^|[_\-\s])t(?:x)?[_\-]?(\d+)[_\-\s]*r(?:x)?[_\-]?(\d+)(?:$|[_\-\s])", re.IGNORECASE),
    re.compile(r"tx[_\-]?(\d+)[_\-]+rx[_\-]?(\d+)", re.IGNORECASE),
    re.compile(r"p(\d+)[_\-]+p(\d+)", re.IGNORECASE),
    re.compile(r"ant(\d+)[_\-]+ant(\d+)", re.IGNORECASE),
    re.compile(r"(\d+)[_\-]+(\d+)"),
]
MONO_PATTERN = re.compile(r"(?:pos|ant|ch|scan)[_\-]?(\d+)", re.IGNORECASE)


@dataclass
class S2PFileRecord:
    """Metadata and parsed port indices for a single .s2p file."""

    filename: str
    path: str
    tx_idx: Optional[int]
    rx_idx: Optional[int]
    n_freq: int
    f_min_hz: float
    f_max_hz: float
    parse_note: str = ""
    reflection_channels: str = ""
    transmission_channels: str = ""
    s11_mean_db: float = float("nan")
    s21_mean_db: float = float("nan")
    cable_status: str = "OK"


@dataclass
class MultiS2PAssemblyReport:
    """Diagnostics produced when assembling a session of .s2p files."""

    records: list[S2PFileRecord]
    n_antennas: int
    pair_matrix_counts: np.ndarray  # [n_ant, n_ant] int counts (0=missing, 1=ok, >1=duplicate)
    missing_pairs: list[tuple[int, int]]
    duplicate_pairs: list[tuple[int, int]]
    frequency_grid_aligned: bool
    interpolation_applied: bool
    reciprocity_mean_rel_error: Optional[float]  # None: no pair was measured in both directions
    reciprocity_max_rel_error: Optional[float]
    warnings: list[str] = field(default_factory=list)


def suggest_pair_from_filename(filename: str) -> tuple[Optional[int], Optional[int], str]:
    """Infer suggested (tx_idx, rx_idx) from an .s2p filename (0-based or 1-based normalized later)."""
    stem = Path(filename).stem
    for pat in PAIR_PATTERNS:
        m = pat.search(stem)
        if m:
            return int(m.group(1)), int(m.group(2)), f"matched {pat.pattern}"
    m_mono = MONO_PATTERN.search(stem)
    if m_mono:
        idx = int(m_mono.group(1))
        return idx, idx, f"matched monostatic {MONO_PATTERN.pattern}"
    return None, None, "unparsed filename"


def _load_s2p_networks(
    sources: list[str | Path] | str | Path,
) -> tuple[list[tuple[str, rf.Network]], Optional[tempfile.TemporaryDirectory]]:
    """Collect (display_name, skrf.Network) entries from file list, folder, or .zip (.s1p, .s2p, .sNp, .sxp)."""
    tmpdir: Optional[tempfile.TemporaryDirectory] = None
    paths: list[Path] = []

    if isinstance(sources, (str, Path)):
        src = Path(sources)
        if src.is_dir():
            paths = sorted(p for p in src.rglob("*") if p.is_file() and is_touchstone_path(p))
        elif src.suffix.lower() == ".zip":
            tmpdir = tempfile.TemporaryDirectory()
            with zipfile.ZipFile(src, "r") as zf:
                zf.extractall(tmpdir.name)
            paths = sorted(
                p for p in Path(tmpdir.name).rglob("*") if p.is_file() and is_touchstone_path(p)
            )
        else:
            paths = [src]
    else:
        paths = [Path(p) for p in sources]

    networks: list[tuple[str, rf.Network]] = []
    for p in paths:
        if not is_touchstone_path(p):
            continue
        ntwk = _load_skrf_network_any_sxp(p)
        networks.append((str(p), ntwk))

    if not networks:
        if tmpdir is not None:
            tmpdir.cleanup()
        raise ValueError("No valid Touchstone (.s1p/.s2p/.sNp/.sxp) files found in the provided source.")
    return networks, tmpdir


def scan_name(paths: list[str]) -> str:
    """What a scan made of several files is called: the start their names share, else their folder."""
    stems = [Path(p).stem for p in paths]
    shared = re.sub(r"([_ -]+(?:T|Tx|R|Rx|P|Ant)?\d*)+$|[_ -]+$", "", os.path.commonprefix(stems), flags=re.I)
    return shared if len(shared) >= 3 and not re.fullmatch(r"(?:T|Tx|S|Ant)\d*", shared, re.I) else Path(paths[0]).parent.name


def assemble_multi_s2p(
    sources: list[str | Path] | str | Path,
    pair_overrides: Optional[dict[str, tuple[int, int]]] = None,
    zero_based_indexing: Optional[bool] = None,
    allow_frequency_interpolation: bool = False,
    primary_transmission: Literal["S21", "S12"] = "S21",
    coord_path: Optional[str | Path] = None,
    antenna_positions: Optional[np.ndarray] = None,
    name: str = "assembled_multi_s2p",
) -> tuple[MWIDataset, MultiS2PAssemblyReport]:
    """Assemble multiple 2-port .s2p files into a unified multistatic MWIDataset.

    Parameters
    ----------
    sources : list of paths, directory path, or .zip archive containing .s2p files.
    pair_overrides : optional dict mapping filename (or basename) -> (tx_idx, rx_idx) 0-based.
    zero_based_indexing : if None, auto-detect whether parsed indices start at 1 (1-based -> subtract 1).
    allow_frequency_interpolation : if False, raise ValueError on mismatched frequency grids.
    primary_transmission : which 2-port parameter ('S21' or 'S12') populates S[tx, rx, f].
        All four S11, S21, S12, S22 are independently preserved in metadata/arrays.
    """
    networks, tmpdir = _load_s2p_networks(sources)
    if name == "assembled_multi_s2p" and tmpdir is None:
        name = scan_name([path for path, _ in networks])
    try:
        # Handle single multiport (>2 port) simulation Touchstone file directly
        if len(networks) == 1 and networks[0][1].nports > 2:
            path_str, ntwk = networks[0]
            pos = antenna_positions if antenna_positions is not None else (load_coordinates(coord_path) if coord_path is not None else None)
            n_ports = ntwk.nports
            S = np.transpose(np.asarray(ntwk.s, dtype=np.complex128), (2, 1, 0)).copy()
            pairs = np.array([(tx, rx) for tx in range(n_ports) for rx in range(n_ports)], dtype=np.int64)
            counts = np.ones((n_ports, n_ports), dtype=np.int64)
            rec = S2PFileRecord(
                filename=Path(path_str).name,
                path=path_str,
                tx_idx=0,
                rx_idx=0,
                n_freq=int(ntwk.f.size),
                f_min_hz=float(ntwk.f[0]),
                f_max_hz=float(ntwk.f[-1]),
                parse_note=f"single {n_ports}-port simulation Touchstone",
            )
            pair_errors = list(matrix_errors(S).values())
            rec_mean = float(np.mean(pair_errors)) if pair_errors else None
            rec_max = max(pair_errors) if pair_errors else None
            ds = MWIDataset(
                name=name,
                S=S,
                frequencies=np.asarray(ntwk.f, dtype=np.float64),
                antenna_positions=pos,
                tx_rx_pairs=pairs,
                measurement_mode="multistatic",
                provenance="simulated",
                processing_history=[f"assemble_multi_s2p({Path(path_str).name}, ports={n_ports})"],
                metadata={
                    "source_files": [Path(path_str).name],
                    "reciprocity_mean_rel_error": rec_mean,
                    "reciprocity_max_rel_error": rec_max,
                },
            )
            rep = MultiS2PAssemblyReport(
                records=[rec],
                n_antennas=n_ports,
                pair_matrix_counts=counts,
                missing_pairs=[],
                duplicate_pairs=[],
                frequency_grid_aligned=True,
                interpolation_applied=False,
                reciprocity_mean_rel_error=rec_mean,
                reciprocity_max_rel_error=rec_max,
            )
            return ds, rep

        overrides = pair_overrides or {}
        records: list[S2PFileRecord] = []
        raw_pairs: list[tuple[Optional[int], Optional[int]]] = []

        for path_str, ntwk in networks:
            bname = Path(path_str).name
            if path_str in overrides:
                tx, rx = overrides[path_str]
                note = "manual override"
            elif bname in overrides:
                tx, rx = overrides[bname]
                note = "manual override"
            else:
                tx, rx, note = suggest_pair_from_filename(bname)
            raw_pairs.append((tx, rx))
            records.append(
                S2PFileRecord(
                    filename=bname,
                    path=path_str,
                    tx_idx=tx,
                    rx_idx=rx,
                    n_freq=int(ntwk.f.size),
                    f_min_hz=float(ntwk.f[0]),
                    f_max_hz=float(ntwk.f[-1]),
                    parse_note=note,
                )
            )

        if any(tx is None or rx is None for tx, rx in raw_pairs):
            unparsed = [r.filename for r in records if r.tx_idx is None or r.rx_idx is None]
            raise ValueError(
                f"Could not parse Tx/Rx indices from filenames: {unparsed}. Supply pair_overrides."
            )

        # Normalize 1-based vs 0-based indices only for auto-parsed names (not manual overrides)
        auto_vals = [
            v
            for (tx, rx), r in zip(raw_pairs, records)
            if "manual override" not in r.parse_note
            for v in (tx, rx)
            if v is not None
        ]
        shift = 0
        if zero_based_indexing is False:
            shift = 1
        elif zero_based_indexing is None and auto_vals and min(auto_vals) == 1:
            shift = 1

        for r in records:
            if "manual override" not in r.parse_note:
                r.tx_idx = int(r.tx_idx) - shift  # type: ignore[arg-type]
                r.rx_idx = int(r.rx_idx) - shift  # type: ignore[arg-type]

        max_idx = max(max(r.tx_idx, r.rx_idx) for r in records)  # type: ignore[type-var]
        pos = antenna_positions
        if pos is None and coord_path is not None:
            pos = load_coordinates(coord_path)
        n_ant = max(max_idx + 1, pos.shape[0] if pos is not None else 0)

        # Frequency-grid alignment check
        ref_f = np.asarray(networks[0][1].f, dtype=np.float64)
        aligned = True
        warnings: list[str] = []
        for (p_str, ntwk) in networks[1:]:
            if ntwk.f.shape != ref_f.shape or not np.allclose(ntwk.f, ref_f, rtol=1e-6, atol=1e-3):
                aligned = False
                break

        interp_applied = False
        if not aligned:
            if not allow_frequency_interpolation:
                raise ValueError(
                    "Inconsistent frequency grids across .s2p files. Enable allow_frequency_interpolation=True to interpolate onto common grid."
                )
            f_start = max(float(n.f[0]) for _, n in networks)
            f_stop = min(float(n.f[-1]) for _, n in networks)
            n_pts = min(int(n.f.size) for _, n in networks)
            common_f = np.linspace(f_start, f_stop, n_pts, dtype=np.float64)
            interp_applied = True
            warnings.append(
                f"Frequency grids differed across files; interpolated onto common linear grid [{f_start/1e9:.3f}, {f_stop/1e9:.3f}] GHz ({n_pts} pts)."
            )
        else:
            common_f = ref_f

        n_f = common_f.size
        S_assembled = np.zeros((n_ant, n_ant, n_f), dtype=np.complex128)
        S11_all = np.zeros((n_ant, n_ant, n_f), dtype=np.complex128)
        S21_all = np.zeros((n_ant, n_ant, n_f), dtype=np.complex128)
        S12_all = np.zeros((n_ant, n_ant, n_f), dtype=np.complex128)
        S22_all = np.zeros((n_ant, n_ant, n_f), dtype=np.complex128)
        counts = np.zeros((n_ant, n_ant), dtype=np.int64)

        rec_errors: list[float] = []
        diag_s11: list[np.ndarray] = []
        diag_tr: list[Optional[np.ndarray]] = []
        used_pairs: list[tuple[int, int]] = []
        repeats: dict[tuple[int, int], list[np.ndarray]] = {}

        for (_, ntwk), rec in zip(networks, records):
            tx = int(rec.tx_idx)  # type: ignore[arg-type]
            rx = int(rec.rx_idx)  # type: ignore[arg-type]
            if interp_applied:
                ntwk_use = ntwk.interpolate(rf.Frequency.from_f(common_f, unit="hz"))
            else:
                ntwk_use = ntwk

            if ntwk_use.nports == 1:
                s11 = ntwk_use.s[:, 0, 0]
                S11_all[tx, rx, :] = s11
                S_assembled[tx, rx, :] = s11
                rec.reflection_channels = f"S11 (Ant {tx+1})"
                rec.transmission_channels = "None (1-port)"
                mag11 = np.abs(s11)
                rec.s11_mean_db = float(20.0 * np.log10(max(float(np.mean(mag11)), 1e-12)))
                diag_s11.append(s11)
                diag_tr.append(None)
            elif ntwk_use.nports == 2:
                s11 = ntwk_use.s[:, 0, 0]
                s21 = ntwk_use.s[:, 1, 0]
                s12 = ntwk_use.s[:, 0, 1]
                s22 = ntwk_use.s[:, 1, 1]

                S11_all[tx, rx, :] = s11
                S21_all[tx, rx, :] = s21
                S12_all[tx, rx, :] = s12
                S22_all[tx, rx, :] = s22

                rec.reflection_channels = f"S11 (Ant {tx+1}), S22 (Ant {rx+1})"
                rec.transmission_channels = f"{primary_transmission} (Ant {tx+1}→{rx+1})"
                mag11 = np.abs(s11)
                tr_sig = s21 if primary_transmission == "S21" else s12
                mag21 = np.abs(tr_sig)
                rec.s11_mean_db = float(20.0 * np.log10(max(float(np.mean(mag11)), 1e-12)))
                rec.s21_mean_db = float(20.0 * np.log10(max(float(np.mean(mag21)), 1e-12)))
                diag_s11.append(s11)
                diag_tr.append(tr_sig if tx != rx else None)

                if tx == rx:
                    repeats.setdefault((tx, rx), []).append(s11.copy())
                    S_assembled[tx, rx, :] = np.mean(repeats[(tx, rx)], axis=0)
                else:
                    repeats.setdefault((tx, rx), []).append(tr_sig.copy())
                    S_assembled[tx, rx, :] = np.mean(repeats[(tx, rx)], axis=0)
                    rec_err = pair_error(s21, s12)
                    if rec_err is not None:
                        rec_errors.append(rec_err)
            else:
                raise ValueError(
                    f"Multi-file assembly supports 1-port (.s1p) or 2-port (.s2p) files per pair; "
                    f"got {ntwk_use.nports}-port in {rec.filename}."
                )

            counts[tx, rx] += 1
            if (tx, rx) not in used_pairs:
                used_pairs.append((tx, rx))

        for rec, status in zip(records, diagnose_files(diag_s11, diag_tr, primary_transmission)):
            rec.cable_status = status
            if status != "OK":
                warnings.append(f"{rec.filename}: {status}")

        missing_pairs = [
            (i, j) for i in range(n_ant) for j in range(n_ant) if counts[i, j] == 0
        ]
        duplicate_pairs = [
            (i, j) for i in range(n_ant) for j in range(n_ant) if counts[i, j] > 1
        ]
        if duplicate_pairs:
            warnings.append(f"Duplicate measurements found for pairs: {duplicate_pairs} (averaged and repeatability stored).")
        repeatability: dict[str, list[float]] = {
            f"{tx+1}_{rx+1}": np.std(np.stack(vals, axis=0), axis=0).tolist()
            for (tx, rx), vals in repeats.items()
            if len(vals) > 1
        }

        rec_mean = float(np.mean(rec_errors)) if rec_errors else None
        rec_max = max(rec_errors) if rec_errors else None
        if rec_max is not None and rec_max > 0.05:
            warnings.append(
                f"Reciprocity discrepancy between S21 and S12 reached {rec_max*100:.2f}% (preserved without symmetrizing)."
            )

        is_mono_only = all(tx == rx for tx, rx in used_pairs)
        mode = "monostatic" if is_mono_only else "multistatic"

        ds = MWIDataset(
            name=name,
            S=S_assembled,
            frequencies=common_f,
            antenna_positions=pos,
            tx_rx_pairs=np.array(used_pairs, dtype=np.int64),
            measurement_mode=mode,  # type: ignore[arg-type]
            provenance="measured",
            processing_history=[
                f"assemble_multi_s2p(files={len(records)}, primary={primary_transmission}, interp={interp_applied})"
            ],
            metadata={
                "source_files": [r.filename for r in records],
                "file_records": [
                    {
                        "filename": r.filename,
                        "tx_idx": int(r.tx_idx),  # type: ignore[arg-type]
                        "rx_idx": int(r.rx_idx),  # type: ignore[arg-type]
                        "n_freq": r.n_freq,
                        "f_min_hz": r.f_min_hz,
                        "f_max_hz": r.f_max_hz,
                        "reflection_channels": r.reflection_channels,
                        "transmission_channels": r.transmission_channels,
                        "s11_mean_db": r.s11_mean_db,
                        "s21_mean_db": r.s21_mean_db,
                        "cable_status": r.cable_status,
                    }
                    for r in records
                ],
                "primary_transmission": primary_transmission,
                "S11_matrix": S11_all,
                "S21_matrix": S21_all,
                "S12_matrix": S12_all,
                "S22_matrix": S22_all,
                "reciprocity_mean_rel_error": rec_mean,
                "reciprocity_max_rel_error": rec_max,
                "repeatability": repeatability,
                "repeat_change": {
                    f"{tx+1}→{rx+1}": float(np.linalg.norm(vals[-1] - vals[0]) / max(np.linalg.norm(vals[0]), 1e-30))
                    for (tx, rx), vals in repeats.items()
                    if len(vals) > 1
                },
            },
        )
        report = MultiS2PAssemblyReport(
            records=records,
            n_antennas=n_ant,
            pair_matrix_counts=counts,
            missing_pairs=missing_pairs,
            duplicate_pairs=duplicate_pairs,
            frequency_grid_aligned=aligned,
            interpolation_applied=interp_applied,
            reciprocity_mean_rel_error=rec_mean,
            reciprocity_max_rel_error=rec_max,
            warnings=warnings,
        )
        return ds, report
    finally:
        if tmpdir is not None:
            tmpdir.cleanup()


def include_reflection_paths(ds: MWIDataset) -> MWIDataset:
    """Expose stored S11/S22 diagonal reflections as monostatic (i, i) paths in a copy of ds (5.5)."""
    if ds.S is None:
        raise ValueError("Dataset requires S-parameters.")
    out = ds.copy()
    S11 = ds.metadata.get("S11_matrix")
    S22 = ds.metadata.get("S22_matrix")
    if S11 is None and S22 is None:
        return out
    n_ant = out.S.shape[0]
    existing = set((int(t), int(r)) for t, r in (out.tx_rx_pairs if out.tx_rx_pairs is not None else []))
    added: list[tuple[int, int]] = []
    for i in range(n_ant):
        if (i, i) in existing:
            continue
        samples: list[np.ndarray] = []
        if S11 is not None:
            row = np.asarray(S11[i, :, :], dtype=np.complex128)
            for j in range(row.shape[0]):
                if np.any(np.abs(row[j]) > 0):
                    samples.append(row[j])
        if S22 is not None:
            col = np.asarray(S22[:, i, :], dtype=np.complex128)
            for j in range(col.shape[0]):
                if np.any(np.abs(col[j]) > 0):
                    samples.append(col[j])
        if samples:
            out.S[i, i, :] = np.mean(samples, axis=0)
            added.append((i, i))
    if added:
        base = list((int(t), int(r)) for t, r in (out.tx_rx_pairs if out.tx_rx_pairs is not None else []))
        out.tx_rx_pairs = np.array(base + added, dtype=np.int64)
        out.processing_history.append(f"include_reflection_paths(added={len(added)})")
    return out
