"""One-Click Lab Report Generator (Self-Contained HTML + Multi-Page PDF).

Bundles S-parameter curves, time-domain pulse, UWB Fidelity Factor table,
antenna geometry + Tx->Rx links, file/cable diagnostics, and 2D/3D
reconstructed images (including multi-algorithm comparison) into a single
shareable HTML report and matching multi-page PDF.
"""

from __future__ import annotations

import base64
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from mwi_lab.core.dataset import MWIDataset, ReconstructionResult


def _fig_to_png_bytes(fig: Any) -> bytes:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor=fig.get_facecolor())
    return buf.getvalue()


def _b64_img(png_bytes: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def _compute_fidelity_rows(ds: MWIDataset) -> list[dict[str, Any]]:
    """Compute UWB Fidelity Factor between channel 0 (reference) and other channels if time signals exist."""
    from mwi_lab.preprocessing.time_conversion import sparam_to_time

    ds_t = ds
    if ds_t.time_signals is None and ds_t.S is not None and ds_t.frequencies is not None and ds_t.n_freq >= 4:
        try:
            ds_t = sparam_to_time(ds_t, mode="bandpass", pad_factor=4, window="hann", keep_complex=True)
        except Exception:
            return []
    if ds_t.time_signals is None:
        return []
    sig = np.asarray(ds_t.time_signals)
    if sig.ndim == 3:
        # Take off-diagonal or flattened channels up to 8
        n = sig.shape[0]
        pairs = [(i, j) for i in range(n) for j in range(n) if i != j and np.any(np.abs(sig[i, j]) > 0)]
        if not pairs:
            pairs = [(i, i) for i in range(n)]
        traces = [(f"T{i+1}->R{j+1}", np.real(sig[i, j])) for i, j in pairs[:8]]
    else:
        traces = [(f"Ch {i+1}", np.real(sig[i])) for i in range(min(sig.shape[0], 8))]
    if len(traces) < 1:
        return []
    ref_name, ref = traces[0]
    ref_n = np.linalg.norm(ref)
    if ref_n <= 1e-18:
        return []
    ref_u = ref / ref_n
    rows: list[dict[str, Any]] = []
    for name, tr in traces:
        tn = np.linalg.norm(tr)
        if tn <= 1e-18:
            fid = 0.0
        else:
            u = tr / tn
            corr = np.correlate(u, ref_u, mode="full")
            fid = float(np.clip(np.max(np.abs(corr)), 0.0, 1.0))
        rows.append({"channel": name, "reference": ref_name, "fidelity": fid})
    return rows


def generate_lab_report(
    dataset: MWIDataset | None,
    results: Sequence[ReconstructionResult] = (),
    metrics_list: Sequence[dict[str, Any]] = (),
    output_dir: str | Path = ".",
    title: str = "MWI Lab — Microwave Imaging Experiment Report",
    db_floor: float = -35.0,
) -> tuple[Path, Path]:
    """Generate both `LAB_REPORT.html` (embedded figures) and `LAB_REPORT.pdf` in `output_dir`."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / "LAB_REPORT.html"
    pdf_path = out_dir / "LAB_REPORT.pdf"

    sections_html: list[str] = []
    pdf_figs: list[Any] = []

    def _add_figure(fig: Any, heading: str, caption: str = "") -> None:
        png = _fig_to_png_bytes(fig)
        b64 = _b64_img(png)
        cap_html = f"<p class='cap'>{caption}</p>" if caption else ""
        sections_html.append(
            f"<section><h2>{heading}</h2><img src='{b64}' alt='{heading}'/>{cap_html}</section>"
        )
        pdf_figs.append(fig)

    # 1. Dataset Summary & File/Cable Table
    if dataset is not None:
        meta_rows = [
            ("Dataset Name", str(dataset.name)),
            ("Channels / Antennas", str(dataset.n_channels)),
            ("Frequency Points", str(dataset.n_freq)),
            (
                "Frequency Band",
                f"{float(dataset.frequencies[0])/1e9:.3f} – {float(dataset.frequencies[-1])/1e9:.3f} GHz"
                if dataset.frequencies is not None and len(dataset.frequencies) >= 2
                else "N/A",
            ),
            ("Propagation Velocity", f"{dataset.propagation_velocity:.3e} m/s"),
            ("Processing Steps", ", ".join(dataset.processing_history[-6:]) or "Raw"),
        ]
        tbl_meta = "<table><tr><th>Property</th><th>Value</th></tr>" + "".join(
            f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in meta_rows
        ) + "</table>"
        sections_html.append(f"<section><h2>1. Dataset & Experiment Summary</h2>{tbl_meta}</section>")

        recs = (dataset.metadata or {}).get("file_records") or []
        if recs:
            tbl_rec = (
                "<table><tr><th>File</th><th>Tx</th><th>Rx</th><th>Reflection</th>"
                "<th>Transmission</th><th>Cable Check</th></tr>"
                + "".join(
                    f"<tr><td>{r.get('filename','')}</td><td>{int(r.get('tx_idx',0))+1}</td>"
                    f"<td>{int(r.get('rx_idx',0))+1}</td><td>{r.get('reflection_channels','—')}</td>"
                    f"<td>{r.get('transmission_channels','—')}</td><td>{r.get('cable_status','OK')}</td></tr>"
                    for r in recs
                )
                + "</table>"
            )
            sections_html.append(f"<section><h2>2. File ↔ Tx/Rx Mapping & Cable Diagnostics</h2>{tbl_rec}</section>")

        # 2. Antenna Geometry Plot
        if dataset.antenna_positions is not None and len(dataset.antenna_positions) > 0:
            pos = np.asarray(dataset.antenna_positions, dtype=np.float64) * 1e3
            fig, ax = plt.subplots(figsize=(6.2, 5.2))
            ax.scatter(pos[:, 0], pos[:, 1], s=70, color="#0ea5e9", zorder=3, label="Antennas")
            for i in range(pos.shape[0]):
                ax.annotate(str(i + 1), (pos[i, 0], pos[i, 1]), textcoords="offset points", xytext=(6, 6), fontweight="bold")
            for r in recs:
                tx, rx = int(r.get("tx_idx", -1)), int(r.get("rx_idx", -1))
                if 0 <= tx < pos.shape[0] and 0 <= rx < pos.shape[0] and tx != rx:
                    ax.annotate(
                        "",
                        xy=(pos[rx, 0], pos[rx, 1]),
                        xytext=(pos[tx, 0], pos[tx, 1]),
                        arrowprops=dict(arrowstyle="->", color="#f59e0b", lw=1.4, alpha=0.8),
                    )
            ax.set_aspect("equal")
            ax.set_xlabel("x (mm)")
            ax.set_ylabel("y (mm)")
            ax.set_title("Antenna Array Geometry & Tx → Rx Links")
            ax.grid(True, alpha=0.3)
            _add_figure(fig, "3. Antenna Geometry & Tx → Rx Orientation")

        # 3. S-Parameters & Time-Domain Pulse
        if dataset.S is not None and dataset.frequencies is not None:
            f_ghz = np.asarray(dataset.frequencies, dtype=np.float64) / 1e9
            S = np.asarray(dataset.S)
            fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
            if S.ndim == 3:
                n = S.shape[0]
                for i in range(min(n, 6)):
                    s11 = 20.0 * np.log10(np.maximum(np.abs(S[i, i]), 1e-12))
                    axes[0].plot(f_ghz, s11, label=f"S{i+1}{i+1}")
                plotted = 0
                for i in range(n):
                    for j in range(n):
                        if i != j and np.any(np.abs(S[i, j]) > 0) and plotted < 6:
                            s21 = 20.0 * np.log10(np.maximum(np.abs(S[i, j]), 1e-12))
                            axes[1].plot(f_ghz, s21, label=f"S{j+1}{i+1} (T{i+1}→R{j+1})")
                            plotted += 1
            else:
                for i in range(min(S.shape[0], 6)):
                    axes[0].plot(f_ghz, 20.0 * np.log10(np.maximum(np.abs(S[i]), 1e-12)), label=f"Ch {i+1}")
            axes[0].set_title("Reflection |Sii| (dB)")
            axes[0].set_xlabel("Frequency (GHz)")
            axes[0].set_ylabel("Magnitude (dB)")
            axes[0].grid(True, alpha=0.3)
            axes[0].legend(fontsize=7)
            axes[1].set_title("Transmission |Sij| (dB)")
            axes[1].set_xlabel("Frequency (GHz)")
            axes[1].set_ylabel("Magnitude (dB)")
            axes[1].grid(True, alpha=0.3)
            if axes[1].has_data():
                axes[1].legend(fontsize=7)
            fig.tight_layout()
            _add_figure(fig, "4. S-Parameter Curves (Reflection & Transmission)")

        # 4. Time-Domain Pulse & Fidelity Factor Table
        fid_rows = _compute_fidelity_rows(dataset)
        if fid_rows:
            tbl_fid = (
                "<table><tr><th>Channel</th><th>Reference</th><th>UWB Fidelity Factor</th></tr>"
                + "".join(
                    f"<tr><td>{r['channel']}</td><td>{r['reference']}</td><td><b>{r['fidelity']:.4f}</b></td></tr>"
                    for r in fid_rows
                )
                + "</table>"
            )
            sections_html.append(f"<section><h2>5. UWB Time-Domain Fidelity Factor</h2>{tbl_fid}</section>")

    # 5. Reconstructed Images & Multi-Algorithm Comparison
    if results:
        n_res = len(results)
        cols = min(n_res, 3)
        rows = int(np.ceil(n_res / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.2, rows * 3.8))
        axes_flat = np.atleast_1d(axes).ravel()
        eps = 10.0 ** (db_floor / 10.0)
        for i, ax in enumerate(axes_flat):
            if i >= n_res:
                ax.axis("off")
                continue
            res = results[i]
            arr = np.asarray(res.normalized_image, dtype=np.float64)
            sl = arr[:, :, arr.shape[2] // 2] if arr.ndim == 3 else arr
            disp = np.clip(10.0 * np.log10(np.maximum(sl, eps)), db_floor, 0.0)
            ext = [
                float(res.grid_x[0]) * 1e3, float(res.grid_x[-1]) * 1e3,
                float(res.grid_y[0]) * 1e3, float(res.grid_y[-1]) * 1e3,
            ]
            im = ax.imshow(disp, origin="lower", cmap="inferno", vmin=db_floor, vmax=0.0, extent=ext, aspect="equal")
            ax.set_title(res.algorithm_name, fontsize=9)
            ax.set_xlabel("x (mm)")
            ax.set_ylabel("y (mm)")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="dB")
        fig.tight_layout()
        _add_figure(fig, "6. Reconstructed Images (dB Scale)")

        # Metrics table
        if metrics_list:
            m_rows: list[str] = []
            for res, met in zip(results, metrics_list):
                flat: dict[str, Any] = {}
                for k, v in (met or {}).items():
                    if isinstance(v, dict):
                        flat.update(v)
                    else:
                        flat[k] = v
                def _fmt(k: str, scale: float = 1.0, dec: int = 2) -> str:
                    v = flat.get(k)
                    return f"{float(v)*scale:.{dec}f}" if isinstance(v, (int, float)) and np.isfinite(v) else "—"
                m_rows.append(
                    f"<tr><td><b>{res.algorithm_name}</b></td>"
                    f"<td>{_fmt('SCR_dB')}</td><td>{_fmt('CNR_dB')}</td><td>{_fmt('SMR_dB')}</td>"
                    f"<td>{_fmt('fwhm_x_m', 1e3, 1)}</td><td>{_fmt('localization_error_m', 1e3, 2)}</td>"
                    f"<td>{res.runtime_s:.3f}</td></tr>"
                )
            tbl_m = (
                "<table><tr><th>Algorithm</th><th>SCR (dB)</th><th>CNR (dB)</th><th>SMR (dB)</th>"
                "<th>FWHM x (mm)</th><th>Loc Err (mm)</th><th>Runtime (s)</th></tr>"
                + "".join(m_rows)
                + "</table>"
            )
            sections_html.append(f"<section><h2>7. Quantitative Metrics Summary</h2>{tbl_m}</section>")

    # Write PDF
    with PdfPages(pdf_path) as pdf:
        if not pdf_figs:
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.axis("off")
            ax.text(0.5, 0.5, f"{title}\nGenerated {datetime.now().strftime('%Y-%m-%d %H:%M')}", ha="center", va="center", fontsize=13)
            pdf.savefig(fig)
            plt.close(fig)
        else:
            for fig in pdf_figs:
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)

    # Write HTML
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{title}</title>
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
<header>
  <h1>{title}</h1>
  <p>Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} &bull; MWI Lab</p>
</header>
{"".join(sections_html)}
</body>
</html>
"""
    html_path.write_text(html, encoding="utf-8")
    return html_path, pdf_path
