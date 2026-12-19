"""Automatic Algorithm Recommendation Assistant."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional

from mwi_lab.algorithms.registry import RegisteredAlgorithm
from mwi_lab.core.compatibility import check_algorithm_compatibility
from mwi_lab.core.dataset import MWIDataset


@dataclass
class RecommenderQuery:
    objective: Literal["localize_target", "quantify_permittivity", "suppress_clutter", "classify_signal", "metrology_calibration"] = "localize_target"
    speed_priority: Literal["real_time", "balanced", "offline_high_accuracy"] = "balanced"
    has_phase_calibration: bool = True
    has_empty_reference: bool = False
    is_uniform_planar: bool = False
    known_velocity: bool = True


@dataclass
class RecommendationItem:
    algorithm_id: str
    name: str
    fit_score: int
    compatibility_status: str
    why_it_fits: str
    requirements: str
    limitations: str
    next_steps: str


def recommend_algorithms(
    registry: dict[str, RegisteredAlgorithm],
    dataset: Optional[MWIDataset],
    query: RecommenderQuery,
    context: Optional[dict[str, Any]] = None,
) -> list[RecommendationItem]:
    """Recommend compatible algorithms ranked for the user's scientific objective."""
    recs: list[RecommendationItem] = []

    for aid, entry in registry.items():
        m = entry.manifest
        if m.implementation_status == "not_implemented":
            continue

        compat_status = "Unknown (no dataset loaded)"
        if dataset is not None:
            comp = check_algorithm_compatibility(m, dataset, context=context)
            if not comp.can_run:
                continue
            compat_status = comp.status

        score = 50
        why = ""
        if query.objective == "localize_target":
            if m.category in ("Beamforming", "Frequency-Domain Reconstruction") or aid == "tr_music":
                score += 30
                why = "Designed for spatial target localization."
            if query.speed_priority == "real_time" and m.compute_cost in ("trivial", "low"):
                score += 15
            if query.is_uniform_planar and aid == "rma":
                score += 20
                why = "Uniform planar aperture allows fast O(N^3 log N) RMA focusing."
            if not query.known_velocity and aid in ("mvdr", "tr_music", "micf_dmas"):
                score -= 25
        elif query.objective == "quantify_permittivity":
            if m.category == "Inverse Scattering":
                score += 40
                why = "Solves for quantitative dielectric contrast chi(r)."
            else:
                continue
        elif query.objective == "suppress_clutter":
            if m.category == "Clutter Suppression" or aid in ("cf_das", "micf_dmas", "f_dmas"):
                score += 35
                why = "Suppresses background/antenna clutter before or during imaging."
        elif query.objective == "classify_signal":
            if m.category in ("Feature Extraction", "Machine Learning", "Deep Learning"):
                score += 35
                why = "Extracts features or classifies radar/VNA signatures."
            else:
                continue
        elif query.objective == "metrology_calibration":
            if m.category == "Metrology & Calibration":
                score += 40
                why = "Characterizes or removes systematic cable/fixture errors."
            else:
                continue

        doc = m.documentation
        recs.append(
            RecommendationItem(
                algorithm_id=aid,
                name=m.name,
                fit_score=score,
                compatibility_status=compat_status,
                why_it_fits=why or doc.get("physical_intuition", ""),
                requirements=f"Domain={m.requires_domain}, Phase={m.requires_complex_phase}, Multistatic={m.requires_multistatic}",
                limitations=doc.get("failure_modes", "See Educational Panel."),
                next_steps="Verify background velocity v and run with default starter parameters.",
            )
        )

    recs.sort(key=lambda r: r.fit_score, reverse=True)
    return recs
