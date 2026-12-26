"""Phase 8 tests: learned selector (8.1) and hidden unavailable placeholders (8.3)."""

from __future__ import annotations

import numpy as np

from mwi_lab.recommender.learned_selector import SweepRow, fit_learned_selector


def test_learned_selector_fits_and_ranks_by_setup():
    rng = np.random.default_rng(0)
    rows: list[SweepRow] = []
    for i in range(20):
        noise = float(rng.uniform(0.01, 0.5))
        drift = float(rng.uniform(0.0, 2.0))
        n_paths = float(rng.choice([7, 15, 28]))
        feats = {
            "n_paths": n_paths,
            "bandwidth_ghz": 4.0,
            "f_center_ghz": 3.5,
            "noise": noise,
            "drift": drift,
            "sigma": 0.3,
            "eps_r": 10.0,
        }
        # Clean synthetic signal where robust_image beats das under drift.
        robust_hr = float(np.clip(0.95 - 0.1 * noise - 0.05 * drift, 0.0, 1.0))
        das_hr = float(np.clip(0.85 - 0.1 * noise - 0.25 * drift, 0.0, 1.0))
        rows.append(SweepRow(setup_id=f"s{i}", features=feats, hit_rates={"robust_image": robust_hr, "das": das_hr}))

    sel = fit_learned_selector(rows, max_mae_pts=10.0, seed=0)
    assert set(sel.models.keys()) == {"robust_image", "das"}
    ranking = sel.predict_ranking(
        {"n_paths": 15, "bandwidth_ghz": 4.0, "f_center_ghz": 3.5, "noise": 0.05, "drift": 1.8, "sigma": 0.3, "eps_r": 10.0}
    )
    assert ranking[0][0] == "robust_image"
    assert ranking[0][1] > ranking[1][1]
