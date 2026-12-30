"""Command-Line Runner for headless mwi_lab workflows."""

from __future__ import annotations

from pathlib import Path
import click
import numpy as np
from rich.console import Console
from rich.table import Table

from mwi_lab.algorithms.registry import build_algorithm_registry
from mwi_lab.core.validation import validate_dataset
from mwi_lab.experiments.manager import ExperimentManager, run_channel_reduction_study
from mwi_lab.export.writers import export_reconstruction_bundle
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.io.loader import load_dataset
from mwi_lab.core.reciprocity import format_error
from mwi_lab.io.multi_s2p import assemble_multi_s2p
from mwi_lab.preprocessing.time_conversion import auto_time
from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers

console = Console()


@click.group()
def cli() -> None:
    """Microwave Imaging & Sensing Analysis Laboratory (mwi_lab) CLI."""


@cli.command("list-algorithms")
@click.option("--lane", default="", help="Filter by input lane: time_traces, freq_complex, multistatic_K, image, features, any.")
@click.option("--role", default="", help="Filter by role: calibration, preprocessing, reconstruction, regularized_inverse, ...")
def list_algorithms(lane: str, role: str) -> None:
    """List registered algorithms with input lane, role, regularizer, kind and status."""
    from mwi_lab.algorithms._core.spec import LANES, ROLES, lane_label, role_label

    if lane and lane not in LANES:
        raise click.BadParameter(f"unknown lane {lane!r}; choose from {', '.join(LANES)}", param_hint="--lane")
    if role and role not in ROLES:
        raise click.BadParameter(f"unknown role {role!r}; choose from {', '.join(ROLES)}", param_hint="--role")
    reg = build_algorithm_registry()
    table = Table(title="mwi_lab Algorithm Registry")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Qwen #", justify="right")
    table.add_column("Name")
    table.add_column("Input lane", no_wrap=True)
    table.add_column("Role")
    table.add_column("Regularizer")
    table.add_column("Kind")
    table.add_column("Status", style="green")
    for aid, entry in reg.items():
        m = entry.manifest
        if (lane and m.input_lane != lane) or (role and m.role != role):
            continue
        table.add_row(
            aid,
            str(m.original_number) if m.original_number is not None else "-",
            m.name,
            lane_label(m.input_lane),
            role_label(m.role),
            m.regularizer if m.regularizer != "none" else "-",
            entry.kind,
            m.implementation_status,
        )
    console.print(table)


@cli.command("psf")
@click.argument("algorithm_id")
@click.option("--x", "x_m", default=0.0, type=float, show_default=True, help="Point-target x [m].")
@click.option("--y", "y_m", default=0.0, type=float, show_default=True, help="Point-target y [m].")
@click.option("--window", default="hann", show_default=True, help="Spectral window: none, hann, hamming, kaiser, tukey, blackman.")
@click.option("--aperture", default="circular", type=click.Choice(["circular", "linear"]), show_default=True)
def psf_cmd(algorithm_id: str, x_m: float, y_m: float, window: str, aperture: str) -> None:
    """Image a point target with ALGORITHM_ID and compare the PSF with the t/f theory."""
    from mwi_lab.algorithms._core.psf import compute_psf
    from mwi_lab.geometry.grid import ImagingDomain
    from mwi_lab.gui.plotting import format_si
    from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers

    reg = build_algorithm_registry()
    if algorithm_id not in reg:
        raise click.BadParameter(f"unknown algorithm {algorithm_id!r}", param_hint="ALGORITHM_ID")
    kw = {"aperture_type": "linear", "n_antennas": 32, "radius_or_length_m": 0.2} if aperture == "linear" else {}
    tmpl = simulate_point_scatterers([PointScatterer(x_m, y_m)], **kw)
    multistatic = reg[algorithm_id].manifest.input_lane == "multistatic_K"
    dom = ImagingDomain(x_range=(-0.04, 0.04), y_range=(-0.04, 0.04), nx=13, ny=13) if multistatic else ImagingDomain(
        x_range=(-0.08, 0.08), y_range=(-0.08, 0.08), nx=81, ny=81
    )
    try:
        r = compute_psf(reg, algorithm_id, dom, None if multistatic else tmpl, (x_m, y_m), window=window)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    table = Table(title=f"PSF of {algorithm_id} ({r.psf_kind}) at ({x_m:g}, {y_m:g}) m, window={window}")
    table.add_column("Quantity")
    table.add_column("Theory", justify="right")
    table.add_column("Measured", justify="right")
    for q, th, me, unit in r.comparison_rows():
        table.add_row(q, format_si(th, unit), format_si(me, unit))
    console.print(table)
    for n in r.notes:
        console.print(f"[yellow]note:[/yellow] {n}")


@cli.command("run-synthetic")
@click.option("--algorithm", default="das", show_default=True, help="Algorithm ID to run.")
@click.option("--target-x", default=0.02, type=float, show_default=True)
@click.option("--target-y", default=-0.01, type=float, show_default=True)
@click.option("--n-antennas", default=36, type=int, show_default=True)
@click.option("--export-dir", default="", help="Optional experiment export directory.")
def run_synthetic(
    algorithm: str,
    target_x: float,
    target_y: float,
    n_antennas: int,
    export_dir: str,
) -> None:
    """Run a synthetic point-scatterer benchmark without external data."""
    mode = "multistatic" if algorithm == "tr_music" else "monostatic"
    ds = simulate_point_scatterers(
        targets=[PointScatterer(x=target_x, y=target_y)],
        n_antennas=n_antennas,
        measurement_mode=mode,  # type: ignore[arg-type]
    )
    reg = build_algorithm_registry()
    if reg[algorithm].manifest.requires_domain == "time":
        ds = auto_time(ds)

    domain = ImagingDomain(x_range=(-0.08, 0.08), y_range=(-0.08, 0.08), nx=81, ny=81, phantom_radius_m=0.075)
    mgr = ExperimentManager(reg)
    rec = mgr.run_and_record(ds, domain, algorithm)
    console.print(f"[bold green]Completed {algorithm}[/bold green] in {rec.result.runtime_s:.4f}s")
    console.print("Metrics:", rec.metrics)
    if export_dir:
        out = export_reconstruction_bundle(rec.result, rec.metrics, ds, Path(export_dir))
        console.print(f"Exported to [cyan]{out}[/cyan]")


@cli.command("validate")
@click.argument("path")
def validate_cmd(path: str) -> None:
    """Validate a dataset file or multi-S2P directory."""
    p = Path(path)
    if p.is_dir() or p.suffix.lower() == ".zip":
        ds, rep = assemble_multi_s2p(p)
        console.print(f"Assembled {len(rep.records)} .s2p files, max reciprocity error: {format_error(rep.reciprocity_max_rel_error)}")
    else:
        ds = load_dataset(p)
    vrep = validate_dataset(ds)
    for line in vrep.summary_lines():
        console.print(line)


@cli.command("channel-reduction")
@click.option("--algorithms", default="das,dmas,cf_das", show_default=True)
@click.option("--counts", default="36,18,12,8", show_default=True)
def channel_reduction_cmd(algorithms: str, counts: str) -> None:
    """Run a synthetic channel-reduction experiment."""
    ds = simulate_point_scatterers(targets=[PointScatterer(x=0.015, y=0.02)], n_antennas=36)
    ds = auto_time(ds)
    domain = ImagingDomain(x_range=(-0.08, 0.08), y_range=(-0.08, 0.08), nx=65, ny=65, phantom_radius_m=0.075)
    reg = build_algorithm_registry()
    df = run_channel_reduction_study(
        ds,
        domain,
        reg,
        [a.strip() for a in algorithms.split(",")],
        [int(c.strip()) for c in counts.split(",")],
    )
    console.print(df.to_string(index=False))


@cli.command("benchmark")
@click.option("--algorithms", default="", help="Comma-separated; default: every imaging algorithm.")
@click.option("--seeds", type=int, help="Scans per case; default: 20 for fast methods, 5 for the rest.")
@click.option("--fast-only", is_flag=True, help="Only methods under 0.5 s a picture.")
@click.option("--jobs", type=int, default=5, show_default=True)
@click.option("--report", "report_path", type=click.Path(path_type=Path), help="Save a report as Markdown.")
def benchmark_cmd(algorithms: str, seeds: int | None, fast_only: bool, jobs: int, report_path: Path | None) -> None:
    """Run the algorithms on simulated hard scans and rank them."""
    from mwi_lab.experiments.benchmark import image_algorithms, summary
    from mwi_lab.experiments.benchmark_report import report, run_planned
    from mwi_lab.synthetic.hard_cases import CASES

    names = [a.strip() for a in algorithms.split(",") if a.strip()] or image_algorithms()
    unknown = sorted(set(names) - set(image_algorithms()))
    if unknown:
        raise click.ClickException(f"Unknown algorithm: {', '.join(unknown)}. See list-algorithms.")
    result = run_planned(names, list(CASES), seeds, fast_only, jobs=jobs, root=Path.cwd())
    click.echo("\n".join(summary(result)))
    if report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report(result), encoding="utf-8")
        click.echo(f"Saved {report_path}")


@cli.command("antennas")
@click.argument("paths", nargs=-1, required=True, type=click.Path(path_type=Path))
@click.option("--band", nargs=2, type=float, default=(1.0, 6.0), show_default=True, help="From and to, in GHz.")
@click.option("--csv", "csv_path", type=click.Path(path_type=Path), help="Also save the table as CSV.")
def antennas_cmd(paths: tuple[Path, ...], band: tuple[float, float], csv_path: Path | None) -> None:
    """Compare antennas measured into one Touchstone file each (a folder, or the files)."""
    import csv
    import re

    from mwi_lab.io.scan_folder import touchstone_files
    from mwi_lab.metrics.antenna_fidelity import compare_reflections, load_antenna_files
    from mwi_lab.physics.sparam_analysis import analyze_reflection

    try:
        files: list[str] = []
        for path in paths:
            if path.is_dir():
                found = touchstone_files(path)
                # a folder of a whole measurement holds scans too: take the files that name an antenna
                named = [f for f in found if re.search(r"(?:reflection|ant(?:enna)?)[ _-]?\d+", Path(f).stem, re.I)]
                files += named or found
            elif path.is_file():
                files.append(str(path))
            else:
                raise ValueError(f"Not found: {path}")
        labels, kinds, freqs, s11, notes = load_antenna_files(files)
        result = compare_reflections(labels, freqs, s11, (band[0] * 1e9, band[1] * 1e9))
        rows = []
        for name, kind, like, family, curve in zip(labels, kinds, result.to_typical, result.families, result.spectra):
            main = analyze_reflection(result.freqs, curve).main
            rows.append([name, kind, f"{like:.3f}", str(family), f"{main.f0 / 1e9:.2f} GHz" if main else "none"])
        head = ["Antenna", "Kind", "Likeness", "Family", "Main resonance"]
        if csv_path:
            with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
                csv.writer(handle).writerows([head, *rows])
    except Exception as exc:  # noqa: BLE001 - one plain line, not a traceback
        raise click.ClickException(" ".join(str(exc).split()) or type(exc).__name__) from None
    width = [max(len(row[i]) for row in [head, *rows]) for i in range(len(head))]
    for row in [head, *rows]:
        click.echo("  ".join(cell.ljust(w) for cell, w in zip(row, width)).rstrip())
    for note in [*result.notes, *notes]:
        click.echo(note)


if __name__ == "__main__":
    cli()
