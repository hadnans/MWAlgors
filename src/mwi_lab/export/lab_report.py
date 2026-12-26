"""One-Click Lab Report Generator (self-contained HTML + multi-page PDF).

Dataset summary, file/cable diagnostics, antenna geometry, S-parameter curves,
time-domain pulses, UWB fidelity, reconstructed images (with 3D slices and an
embedded offline Plotly view) and metrics. Uses `matplotlib.figure.Figure` only,
so it can run in a worker thread. Every inserted string is HTML-escaped.
"""

from __future__ import annotations

import base64
import html
import textwrap
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from mwi_lab.preprocessing.reference import has_subtraction
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.core.fingerprint import dataset_fingerprint
from mwi_lab.core.setup_ops import antenna_labels, channel_pairs
from mwi_lab.metrics.antenna_fidelity import typical_fidelity
from mwi_lab.metrics.fidelity import compute_fidelity_pair

MAX_CURVES = 8
_PDF_ROWS = 30


def _e(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _plain(value: Any) -> str:
    """Text safe for matplotlib (no accidental mathtext)."""
    return str(value).replace("$", r"\$")


def _table_html(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    head = "".join(f"<th>{_e(h)}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{_e(c)}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def _table_figures(title: str, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[Figure]:
    """The same table as PDF pages; long cells are wrapped, long tables continue."""
    width = max(14, 110 // max(len(header), 1))
    flat: list[list[str]] = []
    for row in rows:
        cells = [textwrap.wrap(str(c), width) or [""] for c in row]
        for k in range(max(len(c) for c in cells)):
            flat.append([_plain(c[k]) if k < len(c) else "" for c in cells])
    figs = []
    for start in range(0, max(len(flat), 1), _PDF_ROWS):
        chunk = flat[start : start + _PDF_ROWS] or [[""] * len(header)]
        fig = Figure(figsize=(11.0, 8.0))
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.set_title(_plain(title))
        table = ax.table(cellText=chunk, colLabels=list(header), loc="upper center", cellLoc="left")
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        figs.append(fig)
    return figs


def _png_tag(fig: Figure, alt: str) -> str:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor=fig.get_facecolor())
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"<img src='data:image/png;base64,{data}' alt='{_e(alt)}'/>"


class _Report:
    """Collects HTML sections and PDF pages side by side."""

    def __init__(self) -> None:
        self.sections: list[str] = []
        self.figures: list[Figure] = []

    def table(self, heading: str, header: Sequence[str], rows: Sequence[Sequence[Any]], note: str = "") -> None:
        cap = f"<p class='cap'>{_e(note)}</p>" if note else ""
        self.sections.append(f"<section><h2>{_e(heading)}</h2>{_table_html(header, rows)}{cap}</section>")
        self.figures.extend(_table_figures(heading, header, rows))

    def figure(self, heading: str, fig: Figure, caption: str = "", extra_html: str = "") -> None:
        cap = f"<p class='cap'>{_e(caption)}</p>" if caption else ""
        self.sections.append(f"<section><h2>{_e(heading)}</h2>{_png_tag(fig, heading)}{cap}{extra_html}</section>")
        self.figures.append(fig)


def _time_traces(ds: MWIDataset) -> tuple[np.ndarray, np.ndarray, list[str]] | None:
    """(time_s, real traces [n_channels, n_t], channel names) of the measured channels."""
    ds_t = ds
    if ds_t.time_signals is None and ds_t.S is not None and ds_t.frequencies is not None and ds_t.n_freq >= 4:
        from mwi_lab.preprocessing.time_conversion import auto_time

        try:
            ds_t = auto_time(ds_t)
        except ValueError:
            return None
    if ds_t.time_signals is None or ds_t.time is None:
        return None
    sig = np.real(np.asarray(ds_t.time_signals))
    pairs = channel_pairs(ds_t)
    labels = antenna_labels(ds_t)
    names = [f"Ch {i + 1}" for i in range(sig.shape[0])]
    rows = list(range(sig.shape[0]))
    if pairs is not None and len(pairs) == sig.shape[0]:
        names = [f"T{labels[t]}→R{labels[r]}" if max(t, r) < len(labels) else names[i] for i, (t, r) in enumerate(pairs)]
        rows = [i for i, (t, r) in enumerate(pairs) if t != r] or rows
    rows = [i for i in rows if np.any(sig[i])]
    return ds_t.time, sig[rows], [names[i] for i in rows]


def _sparameter_curves(ds: MWIDataset) -> tuple[list[tuple[str, np.ndarray]], list[tuple[str, np.ndarray]]]:
    """Measured (reflection, transmission) traces only."""
    S = np.asarray(ds.S)
    labels = antenna_labels(ds, max(ds.n_antennas, S.shape[0], S.shape[1]))
    reflection: dict[int, tuple[str, np.ndarray]] = {}
    records = ds.metadata.get("file_records") or []
    s11, s22 = ds.metadata.get("S11_matrix"), ds.metadata.get("S22_matrix")
    if records and s11 is not None and s22 is not None:  # assembled scan: S[i, i] is empty there
        for rec in records:
            t, r = int(rec["tx_idx"]), int(rec["rx_idx"])
            for ant, matrix, port in ((t, s11, "S11"), (r, s22, "S22")):
                trace = np.asarray(matrix)[t, r]
                if ant not in reflection and np.any(trace):
                    reflection[ant] = (f"Ant {labels[ant]} ({port}, raw file)", trace)
    pairs = ds.tx_rx_pairs
    if pairs is None:
        pairs = np.argwhere(np.any(S != 0, axis=2))
    transmission = []
    for t, r in pairs:
        t, r = int(t), int(r)
        if t >= S.shape[0] or r >= S.shape[1] or not np.any(S[t, r]):
            continue
        if t != r:
            transmission.append((f"T{labels[t]}→R{labels[r]}", S[t, r]))
        elif t not in reflection:
            reflection[t] = (f"Ant {labels[t]}", S[t, r])
    return [reflection[k] for k in sorted(reflection)], transmission


def _dataset_sections(rep: _Report, ds: MWIDataset) -> None:
    band = (
        f"{ds.frequencies[0] / 1e9:.3f} – {ds.frequencies[-1] / 1e9:.3f} GHz"
        if ds.frequencies is not None and len(ds.frequencies) >= 2
        else "N/A"
    )
    rows = [
        ("Dataset Name", ds.name),
        ("Channels", ds.n_channels),
        ("Frequency Points", ds.n_freq),
        ("Frequency Band", band),
        ("Propagation Velocity", f"{ds.propagation_velocity:.3e} m/s"),
        ("Calibration", ds.calibration_status),
    ]
    rows += [(f"Processing step {i + 1}", step) for i, step in enumerate(ds.processing_history)] or [("Processing", "Raw")]
    rep.table("1. Dataset & Experiment Summary", ["Property", "Value"], rows)

    records = ds.metadata.get("file_records") or []
    labels = antenna_labels(ds)
    if records:
        def _lab(i: int) -> int:
            return labels[i] if 0 <= i < len(labels) else i + 1

        rep.table(
            "2. File ↔ Tx/Rx Mapping & Cable Diagnostics",
            ["File", "Tx", "Rx", "Reflection", "Transmission", "Cable Check"],
            [
                (r.get("filename", ""), _lab(int(r.get("tx_idx", 0))), _lab(int(r.get("rx_idx", 0))),
                 r.get("reflection_channels", "—"), r.get("transmission_channels", "—"), r.get("cable_status", "OK"))
                for r in records
            ],
        )

    warnings = [f"{r.get('filename', '')}: {r['cable_status']}" for r in records if str(r.get("cable_status", "OK")) != "OK"]
    warnings += (ds.metadata.get("reference_info") or {}).get("warnings", [])
    warnings += (ds.metadata.get("subtraction_report") or {}).get("warnings", [])
    if warnings:
        rep.table("Dataset Warnings", ["Warning"], [(w,) for w in warnings])

    if ds.antenna_positions is not None and len(ds.antenna_positions) > 0:
        pos = np.asarray(ds.antenna_positions, dtype=np.float64) * 1e3
        fig = Figure(figsize=(6.2, 5.2))
        ax = fig.add_subplot(111)
        ax.scatter(pos[:, 0], pos[:, 1], s=70, color="#0ea5e9", zorder=3)
        for i in range(pos.shape[0]):
            ax.annotate(str(labels[i]), (pos[i, 0], pos[i, 1]), textcoords="offset points", xytext=(6, 6), fontweight="bold")
        links = [] if ds.tx_rx_pairs is None else [(int(t), int(r)) for t, r in ds.tx_rx_pairs if t != r]
        if len(links) > 64:
            links = [(t, r) for t, r in links if t == links[0][0]]
        for t, r in links:
            if max(t, r) < pos.shape[0]:
                ax.annotate("", xy=(pos[r, 0], pos[r, 1]), xytext=(pos[t, 0], pos[t, 1]),
                            arrowprops=dict(arrowstyle="->", color="#f59e0b", lw=1.2, alpha=0.8))
        ax.set_aspect("equal")
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_title("Antenna Array Geometry & Tx → Rx Links")
        ax.grid(True, alpha=0.3)
        rep.figure("3. Antenna Geometry & Tx → Rx Orientation", fig)

    if ds.S is not None and ds.frequencies is not None:
        f_ghz = np.asarray(ds.frequencies) / 1e9
        reflection, transmission = _sparameter_curves(ds)
        fig = Figure(figsize=(10.5, 4.0))
        axes = fig.subplots(1, 2)
        for ax, curves, name in ((axes[0], reflection, "Reflection"), (axes[1], transmission, "Transmission")):
            for label, trace in curves[:MAX_CURVES]:
                ax.plot(f_ghz, 20.0 * np.log10(np.maximum(np.abs(trace), 1e-12)), label=_plain(label), lw=1.0)
            ax.set_title(f"{name} (dB)")
            ax.set_xlabel("Frequency (GHz)")
            ax.set_ylabel("Magnitude (dB)")
            ax.grid(True, alpha=0.3)
            if curves:
                ax.legend(fontsize=7)
        fig.tight_layout()
        left_out = max(0, len(reflection) - MAX_CURVES) + max(0, len(transmission) - MAX_CURVES)
        note = f"Measured channels only; {left_out} curve(s) left out to keep the plot readable."
        rep.figure("4. S-Parameter Curves (Reflection & Transmission)", fig, note)

    traces = _time_traces(ds)
    if traces is None or not traces[1].shape[0]:
        return
    time_s, sig, names = traces
    fig = Figure(figsize=(10.5, 4.0))
    ax = fig.add_subplot(111)
    for trace, name in zip(sig[:MAX_CURVES], names):
        ax.plot(time_s * 1e9, trace, label=_plain(name), lw=0.9)
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("s(t)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    rep.figure("5. Time-Domain Pulses", fig, f"{max(0, sig.shape[0] - MAX_CURVES)} channel(s) left out.")
    dt = float(time_s[1] - time_s[0]) if time_s.size > 1 else 1e-11
    typical = typical_fidelity(ds) if ds.S is not None and ds.frequencies is not None else {}
    if typical:
        labels = antenna_labels(ds, max(ds.n_antennas, ds.S.shape[0], ds.S.shape[1]))
        of_name = {f"T{labels[t]}→R{labels[r]}": entry[0] for (t, r), entry in typical.items()}
        rows = [(name, "Most typical curve at the same distance",
                 f"{of_name[name]:.4f}" if np.isfinite(of_name.get(name, np.nan)) else "–") for name in names[:MAX_CURVES]]
    else:
        rows = [(name, names[0], f"{compute_fidelity_pair(sig[0], trace, dt)[0]:.4f}")
                for trace, name in zip(sig[:MAX_CURVES], names)]
    rep.table("6. UWB Time-Domain Fidelity Factor", ["Channel", "Reference", "Fidelity Factor"], rows)


def _image_sections(rep: _Report, results: Sequence[ReconstructionResult], current_hash: str, db_floor: float) -> None:
    eps = 10.0 ** (db_floor / 10.0)
    plotly_done = False
    for number, res in enumerate(results, 1):
        vol = np.asarray(res.normalized_image, dtype=np.float64)
        db = np.clip(10.0 * np.log10(np.maximum(vol, eps)), db_floor, 0.0)
        gx, gy = np.asarray(res.grid_x) * 1e3, np.asarray(res.grid_y) * 1e3
        meta = res.metadata or {}
        if meta.get("dataset_hash") == current_hash:
            state = "Computed from the active dataset."
        else:
            history = " → ".join(meta.get("history") or res.processing_history) or "unknown"
            state = f"From a different dataset state ({meta.get('dataset_name', 'unknown')}): {history}"
        if res.warnings:
            state += " Warnings: " + " ".join(res.warnings)
        evidence = (res.metadata or {}).get("evidence")
        if evidence:
            state = f"{evidence['sentence']} {state}"
        extra = ""
        if vol.ndim == 3 and res.grid_z is not None:
            gz = np.asarray(res.grid_z) * 1e3
            iy, ix, iz = np.unravel_index(int(np.nanargmax(vol)), vol.shape)
            panels = [
                (db[:, :, iz], gx, gy, "x", "y", f"z = {gz[iz]:+.1f} mm"),
                (db[iy, :, :].T, gx, gz, "x", "z", f"y = {gy[iy]:+.1f} mm"),
                (db[:, ix, :].T, gy, gz, "y", "z", f"x = {gx[ix]:+.1f} mm"),
            ]
            from mwi_lab.gui.volume_viewer import build_volume_3d_figure

            radius = meta.get("phantom_radius_m")
            figure3d = build_volume_3d_figure(
                vol, res.grid_x, res.grid_y, res.grid_z, slice_indices=(int(iy), int(ix), int(iz)),
                db_floor=max(db_floor, -30.0), sphere_radius_m=radius,
                antenna_positions=meta.get("antenna_positions"), title=html.escape(res.algorithm_name),
            )
            # plotly.js is embedded once, so the report works offline.
            extra = figure3d.to_html(full_html=False, include_plotlyjs=not plotly_done)
            plotly_done = True
        else:
            panels = [(db[:, :, 0] if vol.ndim == 3 else db, gx, gy, "x", "y", "")]
        fig = Figure(figsize=(4.6 * len(panels), 3.9))
        axes = np.atleast_1d(fig.subplots(1, len(panels)))
        for ax, (img, a, b, xn, yn, label) in zip(axes, panels):
            im = ax.imshow(img, origin="lower", cmap="inferno", vmin=db_floor, vmax=0.0,
                           extent=[a[0], a[-1], b[0], b[-1]], aspect="equal")
            ax.set_title(_plain(f"{res.algorithm_name} {label}".strip()), fontsize=9)
            ax.set_xlabel(f"{xn} (mm)")
            ax.set_ylabel(f"{yn} (mm)")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="dB")
        fig.tight_layout()
        rep.figure(f"Reconstruction {number}: {res.algorithm_name}", fig, state, extra)


NOT_GOOD = "THIS PICTURE IS NOT SUPPORTED: the paths do not agree on the spot it shows. Do not read a target into it."


def _trust_sections(rep: _Report, ds: MWIDataset, res: ReconstructionResult) -> None:
    """Grade, reasons, what was not confirmed, setup and steps of one picture."""
    from mwi_lab.pipelines.guidance import diagnose

    evidence = (res.metadata or {}).get("evidence") or {}
    rows = [("Grade", evidence.get("sentence", "Not graded."))]
    rows += [("Reason", sentence) for _, sentence, _, _ in diagnose(ds, res)]
    unconfirmed = []
    if not ds.metadata.get("eps_confirmed"):
        unconfirmed.append(f"medium (εr {ds.permittivity_bg:g} assumed)")
    if ds.antenna_positions is None:
        unconfirmed.append("antenna positions")
    if ds.reference_S is None and not has_subtraction(ds):
        unconfirmed.append("background (no empty scan)")
    rows.append(("Not confirmed", ", ".join(unconfirmed) or "nothing"))
    rep.table("How far to trust the picture", ["", ""], rows)
    f = ds.frequencies
    setup = [("Medium", f"εr {ds.permittivity_bg:g}"),
             ("Antennas", str(0 if ds.antenna_positions is None else len(ds.antenna_positions))),
             ("Channels", str(ds.n_channels)),
             ("Band", "—" if f is None else f"{f[0] / 1e9:.2f} to {f[-1] / 1e9:.2f} GHz")]
    rep.table("Setup", ["", ""], setup)
    rep.table("Steps", ["#", "Step"], list(enumerate(res.processing_history or ds.processing_history, 1)))


def generate_lab_report(
    dataset: MWIDataset | None,
    results: Sequence[ReconstructionResult] = (),
    metrics_list: Sequence[dict[str, Any]] = (),
    output_dir: str | Path = ".",
    title: str = "MWI Lab — Microwave Imaging Experiment Report",
    db_floor: float = -35.0,
) -> tuple[Path, Path]:
    """Generate both `LAB_REPORT.html` (embedded figures) and `LAB_REPORT.pdf` in `output_dir`."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / "LAB_REPORT.html"
    pdf_path = out_dir / "LAB_REPORT.pdf"
    rep = _Report()
    poor = any(((r.metadata or {}).get("evidence") or {}).get("grade") == "not supported" for r in results)
    if dataset is not None:
        if len(results) == 1:
            _trust_sections(rep, dataset, results[0])
        _dataset_sections(rep, dataset)
    _image_sections(rep, results, dataset_fingerprint(dataset), db_floor)

    if results and metrics_list:
        rows = []
        for res, met in zip(results, metrics_list):
            flat: dict[str, Any] = {}
            for k, v in (met or {}).items():
                flat.update(v) if isinstance(v, dict) else flat.__setitem__(k, v)

            def _fmt(k: str, scale: float = 1.0) -> str:
                v = flat.get(k)
                return f"{float(v) * scale:.2f}" if isinstance(v, (int, float)) and np.isfinite(v) else "—"

            rows.append((res.algorithm_name, _fmt("peak_over_background_dB"), _fmt("CNR_dB"), _fmt("SMR_dB"), _fmt("fwhm_x_m", 1e3),
                         _fmt("fwhm_y_m", 1e3), _fmt("localization_error_m", 1e3), f"{res.runtime_s:.3f}"))
        rep.table(
            "Quantitative Metrics Summary",
            ["Algorithm", "Peak over background (dB)", "CNR (dB)", "SMR (dB)", "FWHM x (mm)", "FWHM y (mm)", "Loc Err (mm)", "Runtime (s)"],
            rows,
        )

    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with PdfPages(pdf_path) as pdf:
        if not rep.figures:
            fig = Figure(figsize=(8, 3))
            fig.text(0.5, 0.5, _plain(f"{title}\nGenerated {stamp}"), ha="center", va="center", fontsize=13)
            pdf.savefig(fig)
        for fig in rep.figures:
            if poor:
                fig.text(0.5, 1.02, "NOT SUPPORTED", ha="center", color="#b91c1c", fontsize=14, weight="bold")
            pdf.savefig(fig, bbox_inches="tight")

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{_e(title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 28px auto; max-width: 1080px; color: #0f172a; background: #f8fafc; line-height: 1.5; }}
  header {{ background: #0f172a; color: #f8fafc; padding: 20px 26px; border-radius: 10px; margin-bottom: 22px; }}
  header h1 {{ margin: 0 0 4px 0; font-size: 22px; }}
  header p {{ margin: 0; color: #94a3b8; font-size: 13px; }}
  section {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px 22px; margin-bottom: 18px; }}
  h2 {{ margin: 0 0 12px 0; font-size: 16px; color: #1e293b; border-bottom: 1px solid #e2e8f0; padding-bottom: 6px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 7px 10px; text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  img {{ max-width: 100%; height: auto; border-radius: 6px; border: 1px solid #e2e8f0; }}
  .cap {{ color: #64748b; font-size: 12px; margin-top: 6px; }}
</style>
</head>
<body>
{f'<p style="background:#b91c1c;color:#fff;padding:12px 16px;font-weight:700">{NOT_GOOD}</p>' if poor else ""}
<header>
  <h1>{_e(title)}</h1>
  <p>Generated on {stamp} &bull; MWI Lab</p>
</header>
{"".join(rep.sections)}
</body>
</html>
"""
    html_path.write_text(page, encoding="utf-8")
    return html_path, pdf_path
