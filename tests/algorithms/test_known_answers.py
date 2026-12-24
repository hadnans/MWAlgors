"""Known-answer tests for faults that used to give a plausible but wrong result."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import skrf as rf

from mwi_lab.algorithms.registry import build_algorithm_registry, execute_algorithm, run_entry
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.geometry.grid import ImagingDomain
from mwi_lab.preprocessing.time_conversion import sparam_to_time
from mwi_lab.synthetic.forward_2d import simulate_2d_dielectric_phantom
from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers

DOMAIN = ImagingDomain(x_range=(-0.06, 0.06), y_range=(-0.06, 0.06), nx=31, ny=31)
TARGET = (0.02, -0.01)
PAIR = [(0.03, 0.02), (-0.03, -0.02)]


@pytest.fixture(scope="module")
def reg():
    return build_algorithm_registry()


def scan(points, n=12, mode="multistatic", n_freq=61):
    return simulate_point_scatterers([PointScatterer(*p) for p in points], n_antennas=n, n_freq=n_freq,
                                     measurement_mode=mode)


@pytest.fixture(scope="module")
def two_targets():
    return scan(PAIR, n=16)


def peak_error_mm(image, target=TARGET) -> float:
    iy, ix = np.unravel_index(int(np.argmax(image)), image.shape)
    return float(np.hypot(DOMAIN.x[ix] - target[0], DOMAIN.y[iy] - target[1]) * 1e3)


def outside_db(image, targets) -> float:
    """Strongest false response more than 12 mm from every target, relative to the image peak."""
    X, Y = np.meshgrid(DOMAIN.x, DOMAIN.y)
    near = np.any([np.hypot(X - x, Y - y) < 0.012 for x, y in targets], axis=0)
    return float(10 * np.log10(image[~near].max() / image.max() + 1e-30))


# ------------------------------------------------------------------ imaging
@pytest.mark.parametrize(
    "aid", ["adjoint", "born_tikhonov", "tsvd", "fista", "ista", "omp", "wiener_deconvolution", "tv_regularization"]
)
def test_linear_inversion_shows_both_targets_and_no_ghost(reg, two_targets, aid):
    image = execute_algorithm(reg, aid, two_targets, DOMAIN).intensity
    assert outside_db(image, PAIR) < -1.0
    X, Y = np.meshgrid(DOMAIN.x, DOMAIN.y)
    for x, y in PAIR:
        assert image[np.hypot(X - x, Y - y) < 0.012].max() > 0.5 * image.max()


@pytest.mark.parametrize("aid", ["itdas", "itdmas"])
def test_iterative_das_is_not_worse_than_das(reg, aid):
    ds = sparam_to_time(scan([TARGET], n=24, mode="monostatic"), mode="bandpass")
    image = execute_algorithm(reg, aid, ds, DOMAIN).intensity
    assert peak_error_mm(image) < 5
    assert outside_db(image, [TARGET]) <= outside_db(execute_algorithm(reg, "das", ds, DOMAIN).intensity, [TARGET]) + 1


@pytest.mark.parametrize("mode", ["monostatic", "multistatic"])
def test_holography_on_a_ring_scan(reg, mode):
    assert peak_error_mm(execute_algorithm(reg, "holography", scan([TARGET], mode=mode), DOMAIN).intensity) < 5


def test_f_dmas_keeps_a_target_near_the_image_edge(reg):
    ds = sparam_to_time(scan([(-0.052, 0.0)], n=16), mode="bandpass")
    image = execute_algorithm(reg, "f_dmas", ds, DOMAIN).intensity
    assert peak_error_mm(image, (-0.052, 0.0)) < 6 and outside_db(image, [(-0.052, 0.0)]) < -5


@pytest.mark.parametrize("target", [(0.02, -0.015, 0.0), (-0.03, 0.02, 0.02)])
def test_rma_finds_the_depth_too(reg, target):
    ds = simulate_point_scatterers([PointScatterer(*target)], aperture_type="planar", n_antennas=169,
                                   radius_or_length_m=0.2, f_min_hz=3e9, f_max_hz=6e9, n_freq=15)
    dom = ImagingDomain(x_range=(-0.06, 0.06), y_range=(-0.06, 0.06), z_range=(-0.04, 0.04), nx=25, ny=25, nz=9)
    peak = dom.points[int(np.argmax(execute_algorithm(reg, "rma", ds, dom).intensity))]
    assert np.allclose(peak, target, atol=1e-3)


@pytest.mark.parametrize("forward_backward", [True, False])
def test_mvdr_low_rank_solution_equals_the_full_matrix_solution(forward_backward):
    from mwi_lab.algorithms._core.delays import compute_bistatic_delays
    from mwi_lab.algorithms.time_domain.mvdr import run_mvdr

    ds = sparam_to_time(scan([TARGET], n=6), mode="bandpass")
    dom = ImagingDomain(x_range=(-0.04, 0.04), y_range=(-0.04, 0.04), nx=5, ny=5)
    got = run_mvdr(ds, dom, forward_backward=forward_backward).intensity.ravel()
    tau = compute_bistatic_delays(ds, dom)[0]
    dt = ds.time[1] - ds.time[0]
    m = tau.shape[1]
    for p in range(tau.shape[0]):
        idx = np.rint((tau[p] - ds.time[0]) / dt).astype(int)[:, None] + np.arange(-4, 5)
        X = ds.time_signals[np.arange(m)[:, None], np.clip(idx, 0, ds.time.size - 1)]
        R = X @ X.conj().T / 9
        if forward_backward:
            R = 0.5 * (R + R.conj()[::-1, ::-1])
        R = R + 0.05 * np.trace(R).real / m * np.eye(m)
        assert got[p] == pytest.approx(1 / np.sum(np.linalg.solve(R, np.ones(m))).real, rel=1e-8)


@pytest.mark.parametrize("aid", ["das", "dmas", "f_dmas", "cf_das", "micf_dmas", "mvdr", "eibmv_rcb_auto", "itdas"])
@pytest.mark.parametrize("band", [(5e9, 6e9), (9e9, 9.5e9)])
def test_time_domain_imaging_with_a_narrow_sweep(reg, aid, band):
    """The time step must resolve the carrier, not only the bandwidth: this used to be off by about 70 mm."""
    ds = simulate_point_scatterers([PointScatterer(*TARGET)], n_antennas=12, n_freq=41, measurement_mode="multistatic",
                                   f_min_hz=band[0], f_max_hz=band[1])
    dom = ImagingDomain(x_range=(-0.06, 0.06), y_range=(-0.06, 0.06), nx=25, ny=25)
    image = execute_algorithm(reg, aid, sparam_to_time(ds, mode="bandpass", pad_factor=4), dom).intensity
    assert np.hypot(*(dom.points[int(np.argmax(image)), :2] - TARGET)) < 0.0075


# ------------------------------------------------------------------ bad input
def test_one_invalid_value_stops_every_algorithm(reg):
    ds = sparam_to_time(scan([TARGET], n=8, n_freq=21), mode="bandpass")
    ds.S[1, 2, 3] = np.nan
    ds.time_signals[1, 5] = np.nan
    dom = ImagingDomain(nx=9, ny=9)
    for aid, entry in reg.items():
        if entry.kind in ("unavailable", "postprocess") or entry.manifest.requires_calibration_standards:
            continue
        with pytest.raises(ValueError, match="invalid values"):
            run_entry(reg, aid, ds, dom)


def test_empty_data_is_refused(reg):
    ds = scan([TARGET], n=6, n_freq=11)
    ds.S = ds.S * 0
    with pytest.raises(ValueError, match="all zero"):
        execute_algorithm(reg, "bpa", ds, DOMAIN)


@pytest.mark.parametrize("aid", ["born_tikhonov", "level_set", "sbl_bayesian_inversion"])
def test_a_downward_sweep_gives_the_same_image(reg, aid):
    ds = scan([TARGET], n=8, n_freq=11)
    down = ds.copy()
    down.S, down.frequencies = ds.S[..., ::-1].copy(), ds.frequencies[::-1].copy()
    dom = ImagingDomain(x_range=(-0.04, 0.04), y_range=(-0.04, 0.04), nx=11, ny=11)
    a, b = (execute_algorithm(reg, aid, d, dom).intensity for d in (ds, down))
    assert np.allclose(a, b, rtol=1e-6)
    assert np.allclose(sparam_to_time(ds).time_signals, sparam_to_time(down).time_signals)


def test_an_unstable_solve_says_what_to_change(reg, monkeypatch):
    def fail(*_args, **_kwargs):
        raise np.linalg.LinAlgError("Singular matrix")

    monkeypatch.setattr(reg["bpa"], "runner", fail)
    with pytest.raises(ValueError, match="no stable solution"):
        execute_algorithm(reg, "bpa", scan([TARGET], n=4, n_freq=5), DOMAIN)


# ------------------------------------------------------------------ nonlinear inversion
def test_mr_gni_recovers_the_contrast(reg):
    dom = ImagingDomain(x_range=(-0.06, 0.06), y_range=(-0.06, 0.06), nx=21, ny=21)
    ds, truth, _ = simulate_2d_dielectric_phantom(domain=dom, frequencies_hz=np.linspace(1e9, 3e9, 5), snr_db=35.0)
    res = execute_algorithm(reg, "mr_gni", ds, dom, {"n_freqs_hop": 1})
    assert abs(res.complex_image[truth != 0].mean() - 0.8) < 0.15
    misfit = np.array(res.convergence_history)
    assert misfit[-1] < 0.05 * misfit[0]


@pytest.mark.parametrize("aid", ["csi", "mr_gni", "level_set", "rytov"])
def test_uncalibrated_scale_is_reported_and_the_target_still_found(reg, aid):
    dom = ImagingDomain(x_range=(-0.06, 0.06), y_range=(-0.06, 0.06), nx=21, ny=21)
    res = execute_algorithm(reg, aid, scan([TARGET]), dom)
    assert any("rescaled" in w for w in res.warnings)
    y, x = np.nonzero(res.intensity > 0.5 * res.intensity.max())
    assert np.hypot(dom.x[x].mean() - TARGET[0], dom.y[y].mean() - TARGET[1]) < 0.012


def test_calibrated_data_are_not_rescaled(reg):
    dom = ImagingDomain(x_range=(-0.04, 0.04), y_range=(-0.04, 0.04), nx=15, ny=15)
    ds, _, _ = simulate_2d_dielectric_phantom(domain=dom)
    assert not execute_algorithm(reg, "csi", ds, dom).warnings


def test_last_frequency_means_last(reg):
    dom = ImagingDomain(x_range=(-0.04, 0.04), y_range=(-0.04, 0.04), nx=11, ny=11)
    ds, _, _ = simulate_2d_dielectric_phantom(domain=dom, n_antennas=8)
    a, b, c = (execute_algorithm(reg, "csi", ds, dom, {"n_freqs_hop": 1, "freq_index": i}).intensity for i in (-1, 2, 1))
    assert np.allclose(a, b) and not np.allclose(a, c)


@pytest.mark.parametrize("aid", ["csi", "mr_gni", "level_set", "tv_regularization"])
def test_2d_methods_refuse_a_volume_in_plain_words(reg, aid):
    dom = ImagingDomain(nx=5, ny=5, nz=3, z_range=(-0.01, 0.01))
    with pytest.raises(ValueError, match="Nz = 1"):
        execute_algorithm(reg, aid, scan([TARGET], n=6, n_freq=5), dom)


# ------------------------------------------------------------------ preprocessing
@pytest.mark.parametrize("reference", ["mean", "channel"])
def test_pulse_compression_keeps_arrival_times(reg, reference):
    ds = sparam_to_time(scan([TARGET], n=24, mode="monostatic"), mode="bandpass")
    out = run_entry(reg, "pulse_compression", ds, params={"reference": reference})
    shift = np.argmax(np.abs(out.time_signals), 1) - np.argmax(np.abs(ds.time_signals), 1)
    assert np.max(np.abs(shift)) <= 2
    assert peak_error_mm(execute_algorithm(reg, "das", out, DOMAIN).intensity) < 5


def test_wiener_prediction_works_on_complex_traces():
    from mwi_lab.algorithms.preprocessing.har_skin_removal import _wiener

    rng = np.random.default_rng(0)
    common = rng.normal(size=200) + 1j * rng.normal(size=200)
    x = np.exp(1j * np.arange(6))[:, None] * common  # every channel is predictable from its neighbours
    assert np.linalg.norm(x[2] - _wiener(x, 2, 200, 3, 1e-6)) < 1e-3 * np.linalg.norm(x[2])


def test_audit_leaves_the_dataset_alone(reg):
    ds = scan([TARGET], n=4, n_freq=21)
    before = list(ds.processing_history)
    run_entry(reg, "sparam_physicality_audit", ds)
    assert ds.processing_history == before


# ------------------------------------------------------------------ calibration
def scene_error(S, truth) -> float:
    scale = np.vdot(S, truth) / np.vdot(S, S)
    return float(np.linalg.norm(scale * S - truth) / np.linalg.norm(truth))


@pytest.mark.parametrize("points", [[TARGET], [TARGET, (-0.03, 0.02)]])
def test_gain_self_calibration(reg, points):
    ds = scan(points, n_freq=9)
    rng = np.random.default_rng(1)
    g = (1 + 0.1 * rng.normal(size=12)) * np.exp(0.3j * rng.normal(size=12))
    bad = ds.copy()
    bad.S = ds.S * g[:, None, None] * g[None, :, None]
    assert scene_error(run_entry(reg, "insitu_mutual_coupling_cal", bad).S, ds.S) < 0.4 * scene_error(bad.S, ds.S)
    assert scene_error(run_entry(reg, "insitu_mutual_coupling_cal", ds).S, ds.S) < 0.02, "damaged good data"


@pytest.fixture(scope="module")
def two_port():
    freq = rf.Frequency(1, 6, 101, "ghz")
    med = rf.media.DefinedGammaZ0(freq, z0=50, gamma=2j * np.pi * freq.f / 299792458.0)
    left = med.line(20, "mm") ** med.shunt_capacitor(0.15e-12) ** med.line(10, "mm")
    right = left.flipped()
    dut = med.line(7, "mm") ** med.resistor(20) ** med.shunt_capacitor(0.3e-12)

    def fixture(n):
        return left ** n ** right

    def both(n):
        s = np.zeros((101, 2, 2), complex)
        s[:, 0, 0] = s[:, 1, 1] = n.s[:, 0, 0]
        return fixture(rf.Network(frequency=freq, s=s))

    ds = MWIDataset(name="dut", frequencies=freq.f, S=np.transpose(fixture(dut).s, (2, 1, 0)).copy())
    return ds, np.transpose(dut.s, (2, 1, 0)), med, fixture, both


def test_solt_is_exact_and_needs_its_thru(reg, two_port):
    ds, truth, med, fixture, both = two_port
    info = {"measured_short": both(med.short()), "measured_open": both(med.open()), "measured_load": both(med.match())}
    ds = copy.copy(ds)
    ds.calibration_info = {**info, "measured_thru": fixture(med.thru())}
    assert np.abs(run_entry(reg, "solt", ds).S - truth).max() < 1e-6
    ds.calibration_info = info
    with pytest.raises(ValueError, match="thru"):
        run_entry(reg, "solt", ds)


@pytest.mark.parametrize("lengths", [[0.012], None])
def test_single_line_trl_is_exact(reg, two_port, lengths):
    ds, truth, med, fixture, both = two_port
    ds = copy.copy(ds)
    ds.calibration_info = {"measured_thru": fixture(med.thru()), "measured_reflect": both(med.short()),
                           "measured_lines": [fixture(med.line(12, "mm"))], "line_lengths_m": lengths}
    assert np.abs(run_entry(reg, "trl", ds).S - truth).max() < 1e-6


# ------------------------------------------------------------------ detection and analysis
@pytest.mark.parametrize("aid, params", [
    *[("cfar_2d_ca_os", {"variant": v}) for v in ("ca_cfar", "os_cfar", "go_cfar", "so_cfar")],
    *[("clutter_adaptive_np_threshold", {"distribution": d}) for d in ("weibull", "k_distribution", "rayleigh")],
])
def test_false_alarm_rate_is_the_requested_one(reg, aid, params):
    dom = ImagingDomain(nx=201, ny=201)
    ds = sparam_to_time(scan([TARGET], n=4, mode="monostatic", n_freq=11), mode="bandpass")
    noise = copy.copy(execute_algorithm(reg, "das", ds, ImagingDomain(nx=5, ny=5)))
    noise.intensity, noise.image_shape = np.random.default_rng(0).exponential(size=(201, 201)), (201, 201)
    rate = run_entry(reg, aid, None, dom, {**params, "p_fa": 0.01}, noise).intensity.mean()
    assert 0.007 < rate < 0.013


def test_cyclostationarity_finds_a_narrow_cycle_frequency(reg):
    t = np.arange(2048) / 1e9
    x = (1 + 0.8 * np.cos(2 * np.pi * 5e7 * t)) * np.random.default_rng(0).normal(size=t.size)
    out = run_entry(reg, "cyclostationarity", MWIDataset(name="am", time=t, time_signals=x[None], time_signal_kind="rf_real"))
    assert out["summary"]["strongest cycle frequency [Hz]"] == pytest.approx(5e7, rel=0.02)
