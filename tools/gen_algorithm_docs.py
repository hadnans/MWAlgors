"""Regenerate the algorithm-folder READMEs and docs/ALGORITHM_CATALOG.md from the plugin registry.

    .venv/Scripts/python.exe tools/gen_algorithm_docs.py          # write
    .venv/Scripts/python.exe tools/gen_algorithm_docs.py --check  # exit 1 if any file is stale

Each README = a hand-written intro (FOLDER_INTROS below) + a table generated from every plugin's
SPEC / PARAMS / KIND, so the docs cannot drift from the code. Edit the intro here, not in the README.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mwi_lab.algorithms._core.spec import KINDS, REGULARIZERS, lane_label, role_label  # noqa: E402
from mwi_lab.algorithms.registry import PLUGIN_PACKAGES, build_algorithm_registry  # noqa: E402

ALGO_DIR = ROOT / "src" / "mwi_lab" / "algorithms"

FOLDER_INTROS: dict[str, str] = {
    "time_domain": (
        "Beamformers that read **time traces s(t)** (one echo per channel, after the frequency-to-time "
        "conversion). Each pixel sums the samples at its round-trip delay τ = (|r−tx| + |r−rx|)/v.\n\n"
        "Run *Preprocessing → Frequency → Time* first; the compatibility check blocks these on raw S(f)."
    ),
    "frequency_domain": (
        "Imaging that reads the **complex spectrum S(f)** directly: phase-compensated sums over frequency "
        "(BPA, Huygens), wavenumber-domain migration (RMA) and CLEAN deconvolution. Needs phase."
    ),
    "multistatic": (
        "Algorithms that need the **full multistatic matrix K(f)** (every Tx × Rx pair): time-reversal "
        "MUSIC (signal subspace of K) and the adjoint / back-propagation image Aᴴd."
    ),
    "regularized_inverse": (
        "Linearized (Born / Rytov) inverses **A χ = d** with an explicit regularizer. The knob that trades "
        "resolution for stability is listed in the *Regularizer* column; Born-Tikhonov can also pick λ "
        "automatically (L-curve, GCV, discrepancy — see `_core/regularization.py`). Their PSF is the "
        "model-resolution kernel R = V F Vᴴ (PSF tab)."
    ),
    "nonlinear_inverse": (
        "Quantitative, iterative inverses that model multiple scattering (CSI, MR-GNI, level set). "
        "They need a forward model and return permittivity / contrast numbers; their PSF is not defined."
    ),
    "calibration": (
        "VNA / system calibration and de-embedding that make S(f) match the forward model "
        "(SOLT, TRL, 2x-Thru, AFR, time-domain-gated de-embedding) plus holography."
    ),
    "preprocessing": (
        "Dataset **transforms** (KIND = transform): gating, background subtraction, SVD clutter "
        "removal, pulse compression, wavelet denoising, adaptive filtering. In the GUI *Run* pushes a "
        "new dataset step (undo works); in pipelines they are stages."
    ),
    "features": (
        "**Analysis** plugins (KIND = analysis) that return curves and numbers instead of an image: "
        "PCA / kernel PCA on the channel matrix, cyclostationarity."
    ),
    "postprocessing": (
        "**Post-processing** plugins (KIND = postprocess) that work on the last reconstructed image "
        "(adaptive Otsu thresholding / localization)."
    ),
    "learned": (
        "ML / DL methods. They are listed so the catalogue matches the Qwen numbering, but need "
        "trained weights or a training set (`HOW_TO_RUN` in each file says what)."
    ),
}

HOW_TO_EDIT = """## How to edit an algorithm here

1. Open its file below. Everything the app needs is in that one file:
   `SPEC` (classification + docs), `PARAMS` (typed knobs → GUI form), `KIND`, and the entry function.
2. Change the math in the kernel / entry function. Keep the signature `run(ds, domain, **params)`
   (or `apply` / `analyze` / `process` for the other kinds).
3. Add a knob = add a `ParamSpec(...)` to `PARAMS` and a keyword argument with the same name.
4. Run `pytest tests/algorithms -q`, then `python tools/gen_algorithm_docs.py` to refresh this README.

New algorithm: copy `algorithms/_TEMPLATE.py` into the folder of its input lane. The registry discovers
it automatically. See `CONTRIBUTING_ALGORITHMS.md`.
"""


def _row(aid: str, e) -> str:
    m = e.manifest
    reg = REGULARIZERS.get(m.regularizer, m.regularizer) if m.regularizer != "none" else "—"
    if m.regularization_param:
        reg += f" (`{m.regularization_param}`)"
    file = e.module.rsplit(".", 1)[-1] + ".py"
    knobs = ", ".join(f"`{p.name}`" for p in e.params[:5]) + (" …" if len(e.params) > 5 else "")
    return (
        f"| [`{file}`]({file}) | {m.original_number or '—'} | {m.name} | {lane_label(m.input_lane)} | "
        f"{role_label(m.role)} | {reg} | {e.kind} | {m.psf_kind} | {m.implementation_status} | {knobs or '—'} |"
    )


HEADER = (
    "| File | Qwen # | Algorithm | Input lane | Role | Regularizer | Kind | PSF | Status | Main knobs |\n"
    "|---|---|---|---|---|---|---|---|---|---|"
)


def build() -> dict[Path, str]:
    reg = build_algorithm_registry()
    by_folder: dict[str, list[tuple[str, object]]] = defaultdict(list)
    for aid, e in reg.items():
        parts = e.module.split(".")
        if len(parts) >= 4 and parts[-3] == "algorithms":
            by_folder[parts[-2]].append((aid, e))
    out: dict[Path, str] = {}
    for pkg in PLUGIN_PACKAGES:
        folder = pkg.rsplit(".", 1)[-1]
        rows = sorted(by_folder.get(folder, []), key=lambda t: (t[1].module, t[0]))
        title = folder.replace("_", " ").title()
        body = [
            f"# `algorithms/{folder}/` — {title}",
            "",
            "<!-- Generated by tools/gen_algorithm_docs.py: edit FOLDER_INTROS there, not this file. -->",
            "",
            FOLDER_INTROS.get(folder, ""),
            "",
            HEADER,
            *[_row(a, e) for a, e in rows],
            "",
            "Kinds: " + "; ".join(f"**{k}** = {v}" for k, v in KINDS.items()) + ".",
            "",
            HOW_TO_EDIT,
        ]
        out[ALGO_DIR / folder / "README.md"] = "\n".join(body)

    cat = [
        "# Algorithm catalogue",
        "",
        "<!-- Generated by tools/gen_algorithm_docs.py -->",
        "",
        f"{len(reg)} registered algorithms, ordered by role then input lane. "
        "*Input lane* = the data the algorithm reads; *Kind* = what Run does in the GUI.",
        "",
        HEADER.replace("| File |", "| Folder / file |"),
    ]
    for aid, e in reg.items():
        folder = e.module.split(".")[-2]
        cat.append(_row(aid, e).replace(f"]({e.module.rsplit('.', 1)[-1]}.py)", f"](../src/mwi_lab/algorithms/{folder}/{e.module.rsplit('.', 1)[-1]}.py)"))
    out[ROOT / "docs" / "ALGORITHM_CATALOG.md"] = "\n".join(cat) + "\n"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="Fail if a generated file is out of date.")
    args = ap.parse_args()
    stale = []
    for path, text in build().items():
        old = path.read_text(encoding="utf-8") if path.exists() else ""
        if old != text:
            stale.append(path)
            if not args.check:
                path.write_text(text, encoding="utf-8", newline="\n")
    for p in stale:
        print(("stale: " if args.check else "wrote: ") + str(p.relative_to(ROOT)))
    return 1 if (args.check and stale) else 0


if __name__ == "__main__":
    raise SystemExit(main())
