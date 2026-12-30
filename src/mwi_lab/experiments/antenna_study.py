"""Linear against circular antennas: the same phantom and targets measured with two antenna sets (Qt-free).

    python -m mwi_lab.experiments.antenna_study LINEAR_FOLDER CIRCULAR_FOLDER --report study.md

Each folder holds:
    antennas/          one Touchstone file per antenna
    empty/             one file per path (names with Tx and Rx), the phantom without target
    repeat/            the same scan measured a second time
    positions/NAME/    the scan with the target at one place
    positions.csv      name,x_mm,y_mm  (the true places)
    coords.csv         antenna coordinates
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from mwi_lab import C0
from mwi_lab.algorithms._core.psf import antenna_response, compute_psf
from mwi_lab.algorithms.registry import build_algorithm_registry
from mwi_lab.experiments.benchmark import CONTEXT
from mwi_lab.experiments.benchmark_stats import paired_p
from mwi_lab.experiments.manager import ExperimentManager
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.io.multi_s2p import assemble_multi_s2p
from mwi_lab.io.scan_folder import find_coords_file, touchstone_files
from mwi_lab.metrics.antenna_fidelity import compare_reflections, load_antenna_files
from mwi_lab.metrics.repeatability import compare_scans, load_scan
from mwi_lab.physics.measurement_setup import estimate_medium
from mwi_lab.physics.sparam_analysis import analyze_reflection
from mwi_lab.pipelines.quick import prepare

METHOD = "das"
ROWS = (("likeness", "Likeness between antennas (lowest)", "{:.3f}"), ("band", "Usable band (% of sweep, mean)", "{:.0f}"),
        ("leftover", "Repeatability: leftover (dB)", "{:.1f}"), ("margin", "Target signal over leftover (dB)", "{:.1f}"),
        ("found", "Targets found", "{}"), ("error", "Position error (mm, median)", "{:.1f}"),
        ("false_spots", "False spots per picture", "{:.2f}"), ("spot", "Spot width (mm)", "{:.1f}"))


def _places(folder: Path) -> dict[str, tuple[float, float]]:
    path = folder / "positions.csv"
    if not path.is_file():
        raise ValueError(f"{folder.name}: positions.csv is missing (name,x_mm,y_mm).")
    with path.open(encoding="utf-8-sig") as handle:
        return {row["name"]: (float(row["x_mm"]) / 1e3, float(row["y_mm"]) / 1e3) for row in csv.DictReader(handle)}


def _scan(folder: Path, coords: str):
    files = touchstone_files(folder)
    if not files:
        raise ValueError(f"No Touchstone files in {folder}.")
    return assemble_multi_s2p(files, coord_path=coords)[0]


def _measure(folder: Path, places: dict, eps: float | None, registry: dict) -> dict:
    coords = find_coords_file(folder)
    if coords is None:
        raise ValueError(f"{folder.name}: coords.csv is missing.")
    labels, _, freqs, s11, _ = load_antenna_files(touchstone_files(folder / "antennas"))
    alike = compare_reflections(labels, freqs, s11, (1e9, 6e9))
    band = float(np.mean([100 * analyze_reflection(freqs, s).matched_fraction for s in s11]))

    empty = _scan(folder / "empty", coords)
    if eps is None:
        estimate = estimate_medium(empty)
        if not estimate["reliable"]:
            raise ValueError(f"{folder.name}: the permittivity cannot be read from the empty scan. Give --eps.")
        eps = estimate["eps_eff"]
    empty = replace(empty, permittivity_bg=eps, propagation_velocity=C0 / float(np.sqrt(eps)))
    radius = float(np.mean(np.linalg.norm(empty.antenna_positions[:, :2], axis=1)))
    half = 0.65 * radius
    domain = ImagingDomain(x_range=(-half, half), y_range=(-half, half), nx=41, ny=41, phantom_radius_m=0.6 * radius)
    response = antenna_response(empty)

    first, second = (load_scan(touchstone_files(folder / name)) for name in ("empty", "repeat"))
    leftover = compare_scans(first, second).leftover_db
    margins, found, errors, false_spots, spots = [], [], [], [], []
    for name, (x, y) in places.items():
        scan = _scan(folder / "positions" / name, coords)
        target = replace(scan, reference_S=empty.S, permittivity_bg=eps, propagation_velocity=empty.propagation_velocity,
                         ground_truth={"targets": [{"x": x, "y": y, "z": 0.0, "radius_m": 0.005}]})
        margins.append(compare_scans(first, second, load_scan(touchstone_files(folder / "positions" / name))).margin_db)
        ds, _ = prepare(target, registry[METHOD].manifest)
        metrics = ExperimentManager(registry).run_and_record(ds, domain, METHOD, context=dict(CONTEXT)).metrics
        found.append(metrics["found"] > 0)
        errors += [1e3 * e for e in metrics["target_errors_m"] if e is not None]
        false_spots.append(metrics["false_spots"])
        psf = compute_psf(registry, METHOD, domain, empty, (x, y), response=response).measured
        spots.append(1e3 * np.nanmax([psf["axial_fwhm_m"], psf["cross_fwhm_m"]]))
    return {
        "likeness": float(alike.matrix.min()), "band": band, "leftover": leftover, "margin": float(np.median(margins)),
        "found": f"{sum(found)} of {len(found)}", "found_list": found,
        "error": float(np.median(errors)) if errors else float("nan"), "false_spots": float(np.mean(false_spots)),
        "spot": float(np.nanmedian(spots)), "range_hz": (float(empty.frequencies[0]), float(empty.frequencies[-1])),
    }


def antenna_study(first: str | Path, second: str | Path, eps: float | None = None) -> dict:
    """{"names", "sets": [values, values], "gained", "lost", "p"}. Raises ValueError when the sets cannot be compared."""
    folders = [Path(first), Path(second)]
    places = [_places(f) for f in folders]
    if set(places[0]) != set(places[1]):
        odd = sorted(set(places[0]) ^ set(places[1]))
        raise ValueError(f"The target positions differ: {', '.join(odd)} is in one folder only.")
    moved = [n for n in places[0] if np.hypot(*np.subtract(places[0][n], places[1][n])) > 1e-3]
    if moved:
        raise ValueError(f"The target positions differ by more than 1 mm: {', '.join(moved)}.")
    registry = build_algorithm_registry()
    sets = [_measure(f, places[0], eps, registry) for f in folders]
    a, b = (s["range_hz"] for s in sets)
    if abs(a[0] - b[0]) > 1e6 or abs(a[1] - b[1]) > 1e6:
        raise ValueError(f"The bands differ: {a[0] / 1e9:.2f} to {a[1] / 1e9:.2f} GHz against "
                         f"{b[0] / 1e9:.2f} to {b[1] / 1e9:.2f} GHz.")
    gained, lost, p = paired_p(sets[0]["found_list"], sets[1]["found_list"])
    return {"names": [f.name for f in folders], "sets": sets, "gained": gained, "lost": lost, "p": p}


def table(result: dict) -> str:
    lines = ["# Two antenna sets", "", f"| Value | {result['names'][0]} | {result['names'][1]} |", "|---|---|---|"]
    lines += [f"| {label} | {form.format(result['sets'][0][key])} | {form.format(result['sets'][1][key])} |"
              for key, label, form in ROWS]
    verdict = "a real difference" if result["p"] <= 0.05 else "no difference that can be shown"
    lines += ["", f"Position by position the second set finds {result['gained']} more and misses {result['lost']} "
              f"(p = {result['p']:.3f}): {verdict}."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("first", type=Path)
    ap.add_argument("second", type=Path)
    ap.add_argument("--eps", type=float, help="permittivity of the phantom; default: read from the empty scan")
    ap.add_argument("--report", type=Path, help="save as Markdown")
    args = ap.parse_args(argv)
    try:
        text = table(antenna_study(args.first, args.second, args.eps))
    except ValueError as exc:
        print(exc)
        return 1
    print(text)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
