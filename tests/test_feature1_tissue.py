"""Feature 1: tissue dielectric library and dispersion-aware physics (known-answer tests)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mwi_lab import C0
from mwi_lab.physics.tissue import (
    ColeColeModel,
    ColeColeTerm,
    ConstantModel,
    Layer,
    MixtureModel,
    TemperatureAdjustedModel,
    bruggeman,
    fresnel_coefficients,
    get_tissue,
    layered_impulse_response,
    list_tissues,
    load_dielectric_csv,
    maxwell_garnett,
    multilayer_reflection,
    predict_layer_echoes,
    tissue_properties,
)

# IFAC-CNR online calculator values (Gabriel 1996 parametric model). See REFERENCE_AUDIT.md.
GABRIEL_REF = [
    ("muscle", 1.0e9, 54.811, 0.97819),
    ("fat", 1.0e9, 5.4469, 0.053502),
    ("blood", 1.0e9, 61.065, 1.5829),
    ("skin_dry", 1.0e9, 40.936, 0.89977),
    ("muscle", 2.45e9, 52.729, 1.7388),
    ("fat", 2.45e9, 5.2801, 0.10452),
]


@pytest.mark.parametrize("name,f,eps_ref,sig_ref", GABRIEL_REF)
def test_gabriel_known_values(name, f, eps_ref, sig_ref):
    p = tissue_properties(name, f)
    assert p.eps_real[0] == pytest.approx(eps_ref, rel=2e-3)
    assert p.sigma_s_m[0] == pytest.approx(sig_ref, rel=2e-3)


def test_library_is_passive_and_complete():
    required = {"skin_dry", "skin_wet", "fat", "muscle", "blood", "bone_cortical", "bone_cancellous",
                "brain_grey", "brain_white", "breast_adipose", "breast_glandular", "breast_tumor",
                "liver", "lung_inflated"}
    assert required <= set(list_tissues())
    f = np.linspace(0.5e9, 10e9, 50)
    for name in list_tissues():
        eps = get_tissue(name).complex_permittivity(f)
        assert np.all(eps.real >= 1.0 - 1e-12), name
        assert np.all(eps.imag <= 1e-12), f"{name}: exp(+jwt) passive media need Im(eps) <= 0"
    # tumour contrast vs adipose is large; vs glandular is modest (Lazebnik 2007 conclusion)
    p_t, p_a, p_g = (tissue_properties(n, 3e9) for n in ("breast_tumor", "breast_adipose", "breast_glandular"))
    assert p_t.eps_real[0] / p_a.eps_real[0] > 8
    assert 1.0 < p_t.eps_real[0] / p_g.eps_real[0] < 1.3


def test_debye_limits_and_match_with_propagation_debye():
    from mwi_lab.preprocessing.propagation import debye_permittivity

    eps_inf, d, tau = 5.0, 70.0, 8e-12
    m = ColeColeModel("debye", eps_inf, (ColeColeTerm(d, tau, 0.0),))
    f = np.logspace(6, 12, 30)
    assert np.allclose(m.complex_permittivity(f), debye_permittivity(f, eps_inf, d, tau))
    assert m.complex_permittivity(1e3)[0].real == pytest.approx(eps_inf + d, rel=1e-9)
    assert m.complex_permittivity(1e15)[0].real == pytest.approx(eps_inf, rel=1e-3)
    # loss peak at w tau = 1 with eps'' = d / 2
    fp = 1.0 / (2 * np.pi * tau)
    assert -m.complex_permittivity(fp)[0].imag == pytest.approx(d / 2, rel=1e-9)


def test_lossless_limit_gives_real_k():
    p = tissue_properties(ConstantModel("lossless", 4.0, 0.0), np.array([1e9, 3e9]))
    assert np.allclose(p.alpha_np_m, 0.0)
    assert np.all(np.isinf(p.penetration_depth_m))
    assert np.allclose(p.phase_velocity_m_s, C0 / 2.0)
    assert np.allclose(p.wavelength_m, C0 / 2.0 / np.array([1e9, 3e9]))
    assert np.allclose(p.impedance_ohm.imag, 0.0)


def test_attenuation_and_penetration_consistent():
    p = tissue_properties("muscle", 2.45e9)
    assert p.attenuation_db_cm[0] == pytest.approx(8.685889638 * p.alpha_np_m[0] / 100)
    assert p.penetration_depth_m[0] == pytest.approx(1.0 / p.alpha_np_m[0])
    assert 0.01 < p.penetration_depth_m[0] < 0.05  # roughly 2 cm field penetration in muscle at 2.45 GHz


def test_fresnel_normal_incidence_and_energy():
    f = np.array([2e9])
    g_te, t_te = fresnel_coefficients(1.0, 4.0, f, 0.0, "TE")
    g_tm, _ = fresnel_coefficients(1.0, 4.0, f, 0.0, "TM")
    assert g_te[0] == pytest.approx(-1.0 / 3.0)
    assert g_tm[0] == pytest.approx(g_te[0])
    assert t_te[0] == pytest.approx(2.0 / 3.0)
    assert abs(g_te[0]) ** 2 + 2.0 * abs(t_te[0]) ** 2 == pytest.approx(1.0)  # |G|^2 + (n2/n1)|T|^2 = 1
    # Brewster angle (TM) and total internal reflection (TE)
    th_b = np.arctan(2.0)
    assert abs(fresnel_coefficients(1.0, 4.0, f, th_b, "TM")[0][0]) < 1e-12
    assert abs(fresnel_coefficients(4.0, 1.0, f, np.deg2rad(45), "TE")[0][0]) == pytest.approx(1.0)


def test_multilayer_known_answers():
    f = np.linspace(1e9, 3e9, 21)
    air, sub = ConstantModel("a", 1.0), ConstantModel("s", 9.0)
    single = fresnel_coefficients(1.0, 9.0, f)[0]
    # zero-thickness layer == plain interface
    assert np.allclose(multilayer_reflection(air, [Layer(ConstantModel("x", 5.0), 0.0)], sub, f), single)
    # quarter-wave matching layer n = sqrt(n1 n3) = sqrt(3): Gamma = 0 at design frequency
    f0 = 2e9
    n_m = np.sqrt(3.0)
    d = C0 / f0 / n_m / 4.0
    g_q = multilayer_reflection(air, [Layer(ConstantModel("q", n_m ** 2), d)], sub, np.array([f0]))
    assert abs(g_q[0]) < 1e-12
    # half-wave layer is "absent" at f0
    d2 = C0 / f0 / 2.0 / 2.0
    g_h = multilayer_reflection(air, [Layer(ConstantModel("h", 4.0), d2)], sub, np.array([f0]))
    assert g_h[0] == pytest.approx(fresnel_coefficients(1.0, 9.0, np.array([f0]))[0][0])


def test_echo_prediction_timing():
    d_fat = 0.02
    rows = predict_layer_echoes("air", [Layer("fat", d_fat)], "muscle", 3e9)
    assert len(rows) == 2 and rows[0]["time_s"] == 0.0
    v_fat = tissue_properties("fat", 3e9).phase_velocity_m_s[0]
    assert rows[1]["time_s"] == pytest.approx(2 * d_fat / v_fat)
    t, r = layered_impulse_response("air", [Layer("fat", d_fat)], "muscle", 1e9, 6e9, n_time=4096)
    _, r_front = layered_impulse_response("air", [], "fat", 1e9, 6e9, n_time=4096)  # front-face echo only
    t_peak = t[np.argmax(np.abs(r - r_front)[: t.size // 2])]
    assert t_peak == pytest.approx(rows[1]["time_s"], abs=0.08e-9)


def test_mixing_rules():
    eh, ei = np.array([2.5 - 0.1j]), np.array([50.0 - 15.0j])
    for rule in (maxwell_garnett, bruggeman):
        assert np.allclose(rule(eh, ei, 0.0), eh)
        assert np.allclose(rule(eh, ei, 1.0), ei)
        e = rule(eh, ei, 0.3)
        assert e.real[0] > 0 and e.imag[0] <= 0
    assert np.allclose(bruggeman(eh, ei, 0.3), bruggeman(ei, eh, 0.7))
    # dilute limit: both rules agree to first order
    assert maxwell_garnett(eh, ei, 0.01)[0] == pytest.approx(bruggeman(eh, ei, 0.01)[0], rel=2e-3)
    # lossless MG lies within the Hashin-Shtrikman bounds; MG(host low) is the lower bound
    e1, e2, fr = 2.0, 10.0, 0.4
    mg = maxwell_garnett(np.array([e1]), np.array([e2]), fr)[0].real
    hs_upper = maxwell_garnett(np.array([e2]), np.array([e1]), 1 - fr)[0].real
    assert e1 < mg <= hs_upper < e2
    mix = MixtureModel("fat_gland_30", get_tissue("breast_adipose"), get_tissue("breast_glandular"), 0.3, "bruggeman")
    assert np.all(np.isfinite(mix.complex_permittivity(np.array([1e9, 5e9]))))


def test_temperature_hook():
    base = get_tissue("muscle")
    same = TemperatureAdjustedModel("t", base, 40.0)
    f = np.array([2e9])
    assert np.allclose(same.complex_permittivity(f), base.complex_permittivity(f))
    hot = TemperatureAdjustedModel("t", base, 38.0, 37.0, c_eps_per_k=-0.002, c_sigma_per_k=0.02)
    p0, p1 = tissue_properties(base, f), tissue_properties(hot, f)
    assert p1.sigma_s_m[0] == pytest.approx(p0.sigma_s_m[0] * 1.02)
    assert p1.eps_real[0] == pytest.approx(p0.eps_real[0] * 0.998)


def test_csv_import_roundtrip(tmp_path: Path):
    f_ghz = np.array([1.0, 2.0, 4.0, 8.0])
    eps_r = np.array([50.0, 48.0, 45.0, 40.0])
    sig = np.array([1.0, 1.5, 3.0, 7.0])
    csv = tmp_path / "meas.csv"
    csv.write_text("freq_ghz,eps_real,sigma\n" + "\n".join(f"{a},{b},{c}" for a, b, c in zip(f_ghz, eps_r, sig)))
    m = load_dielectric_csv(csv, name="my_meas")
    p = tissue_properties("my_meas", f_ghz * 1e9)
    assert np.allclose(p.eps_real, eps_r) and np.allclose(p.sigma_s_m, sig)
    assert np.isnan(m.complex_permittivity(np.array([20e9]))[0].real)


def test_tissue_background_medium_and_dispersion_compensation():
    from mwi_lab.algorithms.registry import build_algorithm_registry
    from mwi_lab.core.compatibility import check_algorithm_compatibility
    from mwi_lab.geometry.grid import ImagingDomain

    def localization_error(res, targets):
        img = res.intensity
        iy, ix = np.unravel_index(int(np.argmax(img)), img.shape)
        return float(np.hypot(res.grid_x[ix] - targets[0][0], res.grid_y[iy] - targets[0][1]))
    from mwi_lab.preprocessing.propagation import compensate_dispersion, set_propagation_medium_from_tissue
    from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers

    truth = (0.02, -0.015)
    ds = simulate_point_scatterers(
        [PointScatterer(*truth, tissue="breast_tumor")], n_antennas=16, radius_or_length_m=0.06,
        f_min_hz=1e9, f_max_hz=6e9, n_freq=61, background_medium="breast_adipose",
    )
    assert ds.metadata["background_medium"]["name"] == "breast_adipose"
    ds2 = set_propagation_medium_from_tissue(ds, "breast_adipose")
    assert ds2.permittivity_bg == pytest.approx(tissue_properties("breast_adipose", 3.5e9).eps_real[0])
    assert "set_propagation_medium_from_tissue" in ds2.processing_history[-1]

    reg = build_algorithm_registry()
    entry = reg["bpa_dispersive"]
    assert check_algorithm_compatibility(entry.manifest, ds2).can_run
    dom = ImagingDomain(x_range=(-0.04, 0.04), y_range=(-0.04, 0.04), nx=41, ny=41)
    res_disp = entry.runner(ds2, dom, **entry.default_params)
    res_plain = reg["bpa"].runner(ds2, dom)
    e_disp = localization_error(res_disp, [truth])
    e_plain = localization_error(res_plain, [truth])
    assert e_disp <= 0.003, e_disp
    assert e_disp <= e_plain + 1e-9
    focus = lambda r: float(r.intensity.max() / r.intensity.mean())  # noqa: E731
    assert focus(res_disp) > 1.05 * focus(res_plain), (focus(res_disp), focus(res_plain))

    comp = compensate_dispersion(ds2)
    assert comp.S.shape == ds2.S.shape and "compensate_dispersion" in comp.processing_history[-1]
    e_comp = localization_error(reg["bpa"].runner(comp, dom), [truth])
    assert e_comp <= e_plain + 0.002


def test_tissue_phantom_frequency_dependent_contrast():
    from mwi_lab.synthetic.forward_2d import breast_phantom_regions, simulate_tissue_phantom

    ds, chis, ops = simulate_tissue_phantom(frequencies_hz=np.array([1e9, 2e9]), snr_db=None)
    assert ds.S.shape == (16, 16, 2)
    assert np.all(np.isfinite(ds.S)) and np.max(np.abs(ds.S)) > 0
    assert not np.allclose(chis[0], chis[1])  # dispersion: contrast changes with frequency
    assert isinstance(ops[0].k_b, complex) and ops[0].k_b.imag < 0  # lossy background decays
    labels = ds.ground_truth["tissue_labels"]
    assert "breast_tumor" in set(labels.ravel())
    assert ds.ground_truth["targets"][0]["tissue"] == "breast_tumor"
    assert len(breast_phantom_regions()) == 4
