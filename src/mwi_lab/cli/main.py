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
from mwi_lab.io.multi_s2p import assemble_multi_s2p
from mwi_lab.preprocessing.time_conversion import sparam_to_time
from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers

console = Console()


@click.group()
def cli() -> None:
    """Microwave Imaging & Sensing Analysis Laboratory (mwi_lab) CLI."""


@cli.command("list-algorithms")
def list_algorithms() -> None:
    """List all registered algorithms with their Qwen numbering and status."""
    reg = build_algorithm_registry()
    table = Table(title="mwi_lab Algorithm Registry")
    table.add_column("ID", style="cyan")
    table.add_column("Qwen #", justify="right")
    table.add_column("Name")
    table.add_column("Category")
    table.add_column("Status", style="green")
    for aid, entry in reg.items():
        m = entry.manifest
        table.add_row(
            aid,
            str(m.original_number) if m.original_number is not None else "-",
            m.name,
            m.category,
            m.implementation_status,
        )
    console.print(table)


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
        ds = sparam_to_time(ds, mode="bandpass", pad_factor=8, keep_complex=True)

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
        console.print(f"Assembled {len(rep.records)} .s2p files, reciprocity max={rep.reciprocity_max_rel_error:.4f}")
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
    ds = sparam_to_time(ds, mode="bandpass", pad_factor=8, keep_complex=True)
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


if __name__ == "__main__":
    cli()
