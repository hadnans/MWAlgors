"""Session persistence (.mwisession): saves & restores dataset, background medium, recent files, and plot markers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import zipfile
import numpy as np

from mwi_lab.core.dataset import MWIDataset
from mwi_lab.gui.plotting import MarkerPlotWidget
from mwi_lab.gui.state import AppState, BackgroundMedium


def save_session(
    path: str | Path,
    state: AppState,
    plots: dict[str, MarkerPlotWidget],
) -> Path:
    """Save active dataset, background medium, recent files, and per-plot markers to a .mwisession archive."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    markers_payload = {name: plt.export_markers_state() for name, plt in plots.items()}
    state.markers_by_plot = markers_payload

    meta = {
        "recent_files": state.recent_files,
        "context_flags": state.context_flags,
        "markers_by_plot": markers_payload,
        "background_medium": (
            {
                "name": state.background_medium.name,
                "eps_r": state.background_medium.eps_r,
                "sigma_s_m": state.background_medium.sigma_s_m,
                "f_ref_hz": state.background_medium.f_ref_hz,
                "velocity_m_s": state.background_medium.velocity_m_s,
            }
            if state.background_medium is not None
            else None
        ),
    }

    with zipfile.ZipFile(p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("session.json", json.dumps(meta, indent=2, default=str))
        if state.dataset is not None:
            ds = state.dataset
            ds_meta = {
                "name": ds.name,
                "measurement_mode": ds.measurement_mode,
                "propagation_velocity": ds.propagation_velocity,
                "permittivity_bg": ds.permittivity_bg,
                "conductivity_bg": ds.conductivity_bg,
                "time_signal_kind": ds.time_signal_kind,
                "calibration_status": ds.calibration_status,
                "provenance": ds.provenance,
                "processing_history": ds.processing_history,
                "ground_truth": ds.ground_truth,
            }
            zf.writestr("dataset_meta.json", json.dumps(ds_meta, indent=2, default=str))
            arrays: dict[str, Any] = {}
            for attr in ("S", "frequencies", "time_signals", "time", "antenna_positions", "tx_rx_pairs", "reference_S"):
                val = getattr(ds, attr)
                if val is not None:
                    arrays[attr] = val
            import io

            buf = io.BytesIO()
            np.savez_compressed(buf, **arrays)
            zf.writestr("dataset_arrays.npz", buf.getvalue())
    return p


def load_session(
    path: str | Path,
    state: AppState,
    plots: dict[str, MarkerPlotWidget],
) -> dict[str, Any]:
    """Restore a .mwisession archive into AppState and MarkerPlotWidgets."""
    p = Path(path)
    with zipfile.ZipFile(p, "r") as zf:
        meta = json.loads(zf.read("session.json").decode("utf-8"))
        for r in reversed(meta.get("recent_files", [])):
            state.add_recent_file(r)

        bg = meta.get("background_medium")
        if isinstance(bg, dict):
            state.set_background_medium(
                BackgroundMedium(
                    name=bg["name"],
                    eps_r=float(bg["eps_r"]),
                    sigma_s_m=float(bg["sigma_s_m"]),
                    f_ref_hz=float(bg["f_ref_hz"]),
                    velocity_m_s=float(bg["velocity_m_s"]),
                )
            )

        if "dataset_meta.json" in zf.namelist() and "dataset_arrays.npz" in zf.namelist():
            import io

            ds_meta = json.loads(zf.read("dataset_meta.json").decode("utf-8"))
            buf = io.BytesIO(zf.read("dataset_arrays.npz"))
            with np.load(buf, allow_pickle=False) as z:
                arrs = {k: z[k] for k in z.files}
            ds = MWIDataset(
                name=ds_meta.get("name", p.stem),
                S=arrs.get("S"),
                frequencies=arrs.get("frequencies"),
                time_signals=arrs.get("time_signals"),
                time=arrs.get("time"),
                time_signal_kind=ds_meta.get("time_signal_kind", "none"),
                antenna_positions=arrs.get("antenna_positions"),
                tx_rx_pairs=arrs.get("tx_rx_pairs"),
                reference_S=arrs.get("reference_S"),
                measurement_mode=ds_meta.get("measurement_mode", "unknown"),
                propagation_velocity=float(ds_meta.get("propagation_velocity", 299_792_458.0)),
                permittivity_bg=float(ds_meta.get("permittivity_bg", 1.0)),
                conductivity_bg=float(ds_meta.get("conductivity_bg", 0.0)),
                calibration_status=ds_meta.get("calibration_status", "uncalibrated"),
                provenance=ds_meta.get("provenance", "measured"),
                processing_history=ds_meta.get("processing_history", []),
                ground_truth=ds_meta.get("ground_truth"),
            )
            ctx_flags = meta.get("context_flags", {})
            state.set_dataset(ds, forward_available=bool(ctx_flags.get("has_forward_model", False)), is_new_raw=True)

        markers_map = meta.get("markers_by_plot", {})
        state.markers_by_plot = markers_map
        for name, items in markers_map.items():
            plt = plots.get(name)
            if plt is not None and isinstance(items, list):
                plt.import_markers_state(items)
    return meta
