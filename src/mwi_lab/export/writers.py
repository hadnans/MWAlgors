"""Export engine for CSV, NPZ, MAT, HDF5, PNG/SVG/PDF, Interactive HTML, and Markdown Reports."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Optional
import json
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import scipy.io as sio

from mwi_lab.core.dataset import MWIDataset, ReconstructionResult


def export_dataset_csv(ds: MWIDataset, output_path: str | Path) -> Path:
    """Export MWIDataset frequency-domain S-parameters (or time_signals) to CSV."""
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    if ds.S is not None and ds.frequencies is not None:
        pairs = (
            ds.tx_rx_pairs
            if ds.tx_rx_pairs is not None
            else np.array([(i, j) for i in range(ds.n_tx) for j in range(ds.n_rx)], dtype=np.int64)
        )
        rows: list[dict[str, Any]] = []
        freqs = ds.frequencies
        for tx, rx in pairs:
            vals = ds.S[tx, rx, :]
            mag = np.abs(vals)
            mag_db = 20.0 * np.log10(np.maximum(mag, 1e-15))
            phase = np.angle(vals)
            for fi in range(freqs.size):
                rows.append(
                    {
                        "tx": int(tx),
                        "rx": int(rx),
                        "freq_hz": float(freqs[fi]),
                        "s_real": float(vals[fi].real),
                        "s_imag": float(vals[fi].imag),
                        "s_mag": float(mag[fi]),
                        "s_mag_db": float(mag_db[fi]),
                        "s_phase_rad": float(phase[fi]),
                    }
                )
        pd.DataFrame(rows).to_csv(p, index=False)
        return p

    if ds.time_signals is not None and ds.time is not None:
        rows_t: list[dict[str, Any]] = []
        t = ds.time
        for ch in range(ds.time_signals.shape[0]):
            vals = ds.time_signals[ch]
            for ti in range(t.size):
                v = vals[ti]
                rows_t.append(
                    {
                        "channel": ch,
                        "time_s": float(t[ti]),
                        "real": float(np.real(v)),
                        "imag": float(np.imag(v)) if np.iscomplexobj(vals) else 0.0,
                        "magnitude": float(np.abs(v)),
                    }
                )
        pd.DataFrame(rows_t).to_csv(p, index=False)
        return p

    raise ValueError("Dataset contains neither S-parameters nor time_signals to export as CSV.")


def export_dataset(ds: MWIDataset, output_path: str | Path) -> Path:
    """Export an MWIDataset (including provenance) to .csv, .npz, .mat, or .h5/.hdf5."""
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    suffix = p.suffix.lower()

    if suffix == ".csv":
        return export_dataset_csv(ds, p)

    payload: dict[str, Any] = {
        "name": ds.name,
        "propagation_velocity": ds.propagation_velocity,
        "permittivity_bg": ds.permittivity_bg,
        "calibration_status": ds.calibration_status,
        "provenance": ds.provenance,
    }
    for attr in ("S", "frequencies", "time_signals", "time", "antenna_positions", "tx_rx_pairs", "reference_S"):
        val = getattr(ds, attr)
        if val is not None:
            payload[attr] = val

    meta_json = json.dumps(
        {
            "processing_history": ds.processing_history,
            "measurement_mode": ds.measurement_mode,
            "time_signal_kind": ds.time_signal_kind,
            "source_files": ds.metadata.get("source_files", []),
        }
    )

    if suffix == ".npz":
        payload["metadata"] = np.array(meta_json)
        np.savez_compressed(p, **payload)
    elif suffix == ".mat":
        payload["metadata"] = meta_json
        sio.savemat(p, payload)
    elif suffix in (".h5", ".hdf5"):
        with h5py.File(p, "w") as hf:
            for k, v in payload.items():
                if isinstance(v, np.ndarray):
                    hf.create_dataset(k, data=v)
                else:
                    hf.attrs[k] = str(v)
            hf.attrs["metadata"] = meta_json
    else:
        raise ValueError(f"Unsupported dataset export format: {suffix}")
    return p


def export_reconstruction_output(
    result: ReconstructionResult,
    output_path: str | Path,
    scale: str = "db",
    dpi: int = 300,
) -> Path:
    """Export a single ReconstructionResult directly to .png, .svg, .pdf, .html, .csv, .npz, .mat, or .h5."""
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    suffix = p.suffix.lower()

    if suffix in (".png", ".svg", ".pdf"):
        arr = (
            result.log_image_db
            if (scale == "db" and result.log_image_db is not None)
            else result.normalized_image
        )
        if arr is None or arr.ndim != 2:
            raise ValueError("Figure export requires a 2D reconstructed image.")
        fig, ax = plt.subplots(figsize=(6, 5), dpi=dpi)
        extent = [
            float(result.grid_x[0]) * 1e3,
            float(result.grid_x[-1]) * 1e3,
            float(result.grid_y[0]) * 1e3,
            float(result.grid_y[-1]) * 1e3,
        ]
        vmin, vmax = (-35.0, 0.0) if scale == "db" else (0.0, 1.0)
        lbl = "Normalized Intensity (dB)" if scale == "db" else "Normalized Intensity"
        im = ax.imshow(arr, origin="lower", extent=extent, aspect="equal", cmap="inferno", vmin=vmin, vmax=vmax)
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_title(f"{result.algorithm_name} ({'dB' if scale == 'db' else 'Linear'})")
        fig.colorbar(im, ax=ax, label=lbl)
        fig.tight_layout()
        fig.savefig(p)
        plt.close(fig)
        return p

    if suffix == ".html":
        arr = result.log_image_db if result.log_image_db is not None else result.normalized_image
        if arr is None or arr.ndim != 2:
            raise ValueError("HTML export requires a 2D reconstructed image.")
        fig_html = go.Figure(
            data=go.Heatmap(
                z=arr,
                x=result.grid_x * 1e3,
                y=result.grid_y * 1e3,
                colorscale="Inferno",
                zmin=-35.0 if result.log_image_db is not None else 0.0,
                zmax=0.0 if result.log_image_db is not None else 1.0,
            )
        )
        fig_html.update_layout(
            title=f"{result.algorithm_name} — Interactive Map",
            xaxis_title="x (mm)",
            yaxis_title="y (mm)",
            yaxis_scaleanchor="x",
        )
        fig_html.write_html(str(p))
        return p

    if suffix == ".csv":
        XX, YY = np.meshgrid(result.grid_x, result.grid_y, indexing="xy")
        data: dict[str, Any] = {
            "x_m": XX.ravel(),
            "y_m": YY.ravel(),
        }
        if result.intensity is not None:
            data["intensity"] = result.intensity.ravel()
        if result.normalized_image is not None:
            data["normalized_image"] = result.normalized_image.ravel()
        if result.log_image_db is not None:
            data["log_image_db"] = result.log_image_db.ravel()
        if result.permittivity_map is not None:
            data["permittivity_er"] = result.permittivity_map.ravel()
        if result.conductivity_map is not None:
            data["conductivity_S_per_m"] = result.conductivity_map.ravel()
        pd.DataFrame(data).to_csv(p, index=False)
        return p

    arr_dict: dict[str, Any] = {"grid_x": result.grid_x, "grid_y": result.grid_y}
    for attr in ("intensity", "normalized_image", "log_image_db", "complex_image", "permittivity_map"):
        val = getattr(result, attr)
        if val is not None:
            arr_dict[attr] = val

    if suffix == ".npz":
        np.savez_compressed(p, **arr_dict)
    elif suffix == ".mat":
        sio.savemat(p, arr_dict)
    elif suffix in (".h5", ".hdf5"):
        with h5py.File(p, "w") as hf:
            for k, v in arr_dict.items():
                hf.create_dataset(k, data=v)
            hf.attrs["algorithm_id"] = result.algorithm_id
            hf.attrs["algorithm_name"] = result.algorithm_name
    else:
        raise ValueError(f"Unsupported reconstruction export format: {suffix}")
    return p


def export_reconstruction_bundle(
    result: ReconstructionResult,
    metrics: dict[str, Any],
    dataset: MWIDataset,
    output_dir: str | Path,
) -> Path:
    """Create a complete reproducible experiment folder with arrays, plots, JSON, CSV, HTML, and MD report."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Arrays (.npz)
    arr_dict: dict[str, Any] = {
        "grid_x": result.grid_x,
        "grid_y": result.grid_y,
    }
    if result.intensity is not None:
        arr_dict["intensity"] = result.intensity
    if result.normalized_image is not None:
        arr_dict["normalized_image"] = result.normalized_image
    if result.log_image_db is not None:
        arr_dict["log_image_db"] = result.log_image_db
    if result.complex_image is not None:
        arr_dict["complex_image"] = result.complex_image
    if result.permittivity_map is not None:
        arr_dict["permittivity_map"] = result.permittivity_map
    np.savez_compressed(out_dir / "reconstruction.npz", **arr_dict)

    # 2. Config & Metrics JSON + CSV
    clean_metrics = {k: v for k, v in metrics.items() if not isinstance(v, np.ndarray)}
    (out_dir / "config_and_metrics.json").write_text(
        json.dumps(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "dataset_name": dataset.name,
                "algorithm_id": result.algorithm_id,
                "algorithm_name": result.algorithm_name,
                "config": result.config,
                "processing_history": result.processing_history,
                "metrics": clean_metrics,
                "warnings": result.warnings,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    pd.DataFrame([clean_metrics]).to_csv(out_dir / "metrics.csv", index=False)

    # 3. Publication Figures (.png, .svg, .pdf), Image Grid CSV & Interactive HTML
    if result.log_image_db is not None and result.log_image_db.ndim == 2:
        export_reconstruction_output(result, out_dir / "image_db.png", scale="db", dpi=150)
        export_reconstruction_output(result, out_dir / "image_db.svg", scale="db", dpi=150)
        export_reconstruction_output(result, out_dir / "image_db.pdf", scale="db", dpi=150)
        export_reconstruction_output(result, out_dir / "image_grid.csv")
        export_reconstruction_output(result, out_dir / "interactive_map.html")

    if dataset.S is not None or dataset.time_signals is not None:
        export_dataset_csv(dataset, out_dir / "dataset_signals.csv")

    # 5. Reproducible Markdown Report
    eqs = clean_metrics.get("equations", {})
    md_lines = [
        f"# Experiment Report — {result.algorithm_name}",
        "",
        f"- **Timestamp:** {datetime.now().isoformat(timespec='seconds')}",
        f"- **Dataset:** `{dataset.name}` (provenance: `{dataset.provenance}`)",
        f"- **Channels:** {dataset.n_channels} | **Frequencies:** {dataset.n_freq}",
        f"- **Background $\\varepsilon_r$:** {dataset.permittivity_bg} ($v = {dataset.propagation_velocity/1e8:.4f}\\times 10^8$ m/s)",
        f"- **Calibration Status:** `{dataset.calibration_status}`",
        f"- **Runtime:** {result.runtime_s:.4f} s | **Peak Memory:** {result.peak_memory_mb:.2f} MB",
        "",
        "## Processing History",
        *[f"- `{step}`" for step in result.processing_history],
        "",
        "## Quantitative Metrics",
        "| Metric | Value | Formula / Note |",
        "|---|---|---|",
    ]
    for k in ("SMR_dB", "peak_over_background_dB", "CR_linear", "CNR_dB", "localization_error_m", "fwhm_x_m", "fwhm_y_m", "RMSE_er", "NRMSE_er"):
        if k in clean_metrics and clean_metrics[k] is not None:
            md_lines.append(f"| `{k}` | {clean_metrics[k]} | {eqs.get(k, '')} |")

    if result.warnings:
        md_lines.extend(["", "## Warnings", *[f"- {w}" for w in result.warnings]])

    (out_dir / "REPORT.md").write_text("\n".join(md_lines), encoding="utf-8")
    return out_dir
