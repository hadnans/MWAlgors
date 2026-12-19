"""Principle tests: each algorithm does what its working principle says.

- Registry integrity: classification fields, honest statuses, valid PARAMS.
- Imaging: a synthetic point target is localized within one resolution cell.
- Regularized inverses: larger lambda -> smaller solution norm and larger data residual.
- Preprocessing: the documented effect on the traces holds.
"""

from __future__ import annotations

import numpy as np
import pytest

from mwi_lab.algorithms._core.operators import build_linear_system
from mwi_lab.algorithms._core.spec import LANES, OUTPUT_KINDS, REGULARIZERS, ROLES
from mwi_lab.algorithms.registry import DISCOVERY_ERRORS, build_algorithm_registry, execute_algorithm, run_entry
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.preprocessing.time_conversion import sparam_to_time
from mwi_lab.synthetic.forward_2d import simulate_2d_dielectric_phantom
from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers

TARGET = (0.02, -0.01)


@pytest.fixture(scope="module")
def reg():
    return build_algorithm_registry()


@pytest.fixture(scope="module")
def point_freq():
    return simulate_point_scatterers([PointScatterer(*TARGET)], n_antennas=24, n_freq=101)


@pytest.fixture(scope="module")
def point_time(point_freq):
    return sparam_to_time(point_freq, mode="bandpass")


@pytest.fixture(scope="module")
def domain():
    return ImagingDomain(x_range=(-0.06, 0.06), y_range=(-0.06, 0.06), nx=41, ny=41)


@pytest.fixture(scope="module")
def phantom():
    dom = ImagingDomain(x_range=(-0.04, 0.04), y_range=(-0.04, 0.04), nx=13, ny=13)
    ds, chi_true, _ = simulate_2d_dielectric_phantom(domain=dom, n_antennas=12, snr_db=40.0)
    return ds, dom


# ----------------------------------------------------------------------------- registry integrity
def test_registry_discovers_all_plugins_without_errors(reg):
    assert not DISCOVERY_ERRORS, DISCOVERY_ERRORS
    assert len(reg) >= 53
    numbers = {e.manifest.original_number for e in reg.values() if e.manifest.original_number}
    assert numbers == set(range(1, 40)), f"missing Qwen numbers: {set(range(1, 40)) - numbers}"


def test_every_entry_is_classified(reg):
    for aid, e in reg.items():
        m = e.manifest
        assert m.input_lane in LANES, aid
        assert m.role in ROLES, aid
        assert m.output_kind in OUTPUT_KINDS, aid
        assert m.regularizer in REGULARIZERS, aid
        if m.regularization_param:
            assert m.regularization_param in {p.name for p in e.params}, f"{aid}: regularization_param not in PARAMS"


def test_status_is_honest(reg):
    for aid, e in reg.items():
        if e.manifest.implementation_status == "implemented":
            assert e.kind != "unavailable", f"{aid} claims implemented but cannot run"
        if e.kind == "unavailable":
            assert e.manifest.implementation_status != "implemented", aid


def test_regularized_inverses_declare_a_regularizer(reg):
    for aid, e in reg.items():
        if e.manifest.role == "regularized_inverse":
            assert e.manifest.regularizer != "none", aid
            assert e.manifest.regularization_param, aid


def test_param_defaults_validate(reg):
    for aid, e in reg.items():
        for p in e.params:
            p.validate(p.default)


# ----------------------------------------------------------------------------- imaging principle
@pytest.mark.parametrize(
    "aid", ["das", "weighted_das", "dmas", "f_dmas", "cf_das", "gcf_das", "mvdr", "itdas", "micf_dmas"]
)
def test_time_domain_imaging_localizes_point(reg, point_time, domain, aid):
    res = execute_algorithm(reg, aid, point_time, domain)
    iy, ix = np.unravel_index(int(np.argmax(res.intensity)), res.intensity.shape)
    err = np.hypot(domain.x[ix] - TARGET[0], domain.y[iy] - TARGET[1])
    assert err < 0.012, f"{aid}: localization error {err * 1e3:.1f} mm"


@pytest.mark.parametrize("aid", ["bpa", "clean"])
def test_frequency_domain_imaging_localizes_point(reg, point_freq, domain, aid):
    res = execute_algorithm(reg, aid, point_freq, domain)
    iy, ix = np.unravel_index(int(np.argmax(res.intensity)), res.intensity.shape)
    err = np.hypot(domain.x[ix] - TARGET[0], domain.y[iy] - TARGET[1])
    assert err < 0.012, f"{aid}: localization error {err * 1e3:.1f} mm"


def test_dmas_phasor_mode_runs(reg, point_time, domain):
    res = execute_algorithm(reg, "dmas", point_time, domain, {"complex_mode": "phasor"})
    assert res.config["complex_mode"] == "phasor"
    assert np.isfinite(res.intensity).all()


# ----------------------------------------------------------------------------- regularization principle
def test_tikhonov_lambda_tradeoff(reg, phantom):
    ds, dom = phantom
    A, d = build_linear_system(ds, dom)
    norms, resid = [], []
    for lam in (1e-4, 1e-2, 1.0):
        chi = execute_algorithm(reg, "born_tikhonov", ds, dom, {"reg_lambda": lam}).complex_image.ravel()
        norms.append(np.linalg.norm(chi))
        resid.append(np.linalg.norm(A @ chi - d))
    assert norms[0] >= norms[1] >= norms[2]
    assert resid[0] <= resid[1] <= resid[2]


def test_tsvd_more_modes_fit_data_better(reg, phantom):
    ds, dom = phantom
    A, d = build_linear_system(ds, dom)
    r = []
    for k in (2, 10, 40):
        chi = execute_algorithm(reg, "tsvd", ds, dom, {"n_modes": k}).complex_image.ravel()
        r.append(np.linalg.norm(A @ chi - d))
    assert r[0] >= r[1] >= r[2]


def test_wiener_is_labelled_correctly_and_multifrequency_runs(reg, phantom):
    ds, dom = phantom
    res = execute_algorithm(reg, "wiener_deconvolution", ds, dom, {"n_freqs": 3})
    assert res.algorithm_id == "wiener_deconvolution"
    assert res.config["n_freqs"] == 3
    assert res.complex_image.shape == dom.grid_shape


# ----------------------------------------------------------------------------- preprocessing principle
def test_background_subtraction_removes_common_mode(reg, point_time):
    out = run_entry(reg, "background_subtraction", point_time)
    assert np.allclose(np.mean(out.time_signals, axis=0), 0.0, atol=1e-12)


def test_simple_time_gating_zeroes_early_time(reg, point_time):
    t_cut = float(point_time.time[len(point_time.time) // 4])
    out = run_entry(reg, "simple_time_gating", point_time, params={"t_cut_ns": t_cut * 1e9})
    early = point_time.time < t_cut - 2 * (point_time.time[1] - point_time.time[0])
    assert np.allclose(out.time_signals[:, early], 0.0)


def test_svd_clutter_removes_dominant_component(reg, point_time):
    out = run_entry(reg, "svd_clutter", point_time, params={"n_clutter_components": 1})
    s_before = np.linalg.svd(point_time.time_signals, compute_uv=False)
    s_after = np.linalg.svd(out.time_signals, compute_uv=False)
    assert s_after[0] < s_before[0]


@pytest.mark.parametrize("aid", ["pca", "kpca", "cyclostationarity", "tdr"])
def test_analysis_entries_return_plottable_curves(reg, point_freq, point_time, aid):
    ds = point_freq if aid == "tdr" else point_time
    out = run_entry(reg, aid, ds)
    assert out["x"].ndim == 1 and out["curves"]
    for y in out["curves"].values():
        assert np.asarray(y).shape == out["x"].shape


def test_otsu_postprocess_masks_last_image(reg, point_time, domain):
    img = execute_algorithm(reg, "das", point_time, domain)
    out = run_entry(reg, "adaptive_otsu", point_time, domain, last_result=img)
    assert out.algorithm_id == "adaptive_otsu"
    assert np.count_nonzero(out.intensity) < img.intensity.size


def test_unavailable_entries_explain_how_to_run(reg, point_freq):
    for aid in ("solt", "cnn"):
        with pytest.raises(NotImplementedError, match="Needs"):
            run_entry(reg, aid, point_freq)


def test_template_is_a_valid_plugin_and_docs_are_current():
    """_TEMPLATE.py must load as a plugin when copied; generated READMEs must match the registry."""
    import importlib
    import subprocess
    import sys
    from pathlib import Path

    from mwi_lab.algorithms.registry import _entry_from_module
    from mwi_lab.geometry.grid import ImagingDomain
    from mwi_lab.preprocessing.time_conversion import sparam_to_time
    from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers

    mod = importlib.import_module("mwi_lab.algorithms._TEMPLATE")
    entry = _entry_from_module(mod)
    assert entry.manifest.algorithm_id == "my_algorithm" and len(entry.params) == 2
    ds = sparam_to_time(simulate_point_scatterers([PointScatterer(0.0, 0.0)]), mode="bandpass")
    res = entry.runner(ds, ImagingDomain(nx=11, ny=11), **entry.default_params)
    assert res.algorithm_id == "my_algorithm"

    root = Path(__file__).resolve().parents[2]
    out = subprocess.run([sys.executable, str(root / "tools" / "gen_algorithm_docs.py"), "--check"], capture_output=True, text=True)
    assert out.returncode == 0, "Run: python tools/gen_algorithm_docs.py\n" + out.stdout
