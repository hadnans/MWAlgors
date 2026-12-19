"""Phase 1 Gate 1 Unit & Known-Answer Synthetic Validation Suite."""

from __future__ import annotations

from pathlib import Path
import zipfile
import numpy as np
import pytest
import skrf as rf

from mwi_lab import C0
from mwi_lab.algorithms.registry import build_algorithm_registry
from mwi_lab.core.compatibility import check_algorithm_compatibility
from mwi_lab.core.dataset import MWIDataset, select_channel_indices
from mwi_lab.core.validation import validate_dataset
from mwi_lab.experiments.manager import ExperimentManager, run_channel_reduction_study
from mwi_lab.export.writers import export_dataset, export_reconstruction_bundle
from mwi_lab.geometry.arrays import make_circular_array, make_planar_array
from mwi_lab.geometry.grid import ImagingDomain, check_aperture_and_sampling
from mwi_lab.io.loader import CSVColumnMapping, load_coordinates, load_dataset
from mwi_lab.io.multi_s2p import assemble_multi_s2p
from mwi_lab.metrics.evaluation import compute_clutter_metrics
from mwi_lab.preprocessing.calibration import (
    apply_2x_thru_deembedding,
    apply_reference_plane_extension,
    apply_solt_calibration,
)
from mwi_lab.preprocessing.frequency import (
    apply_frequency_window,
    crop_frequency_band,
    resample_uniform_frequency,
    subtract_frequency_reference,
)
from mwi_lab.preprocessing.propagation import autofocus_velocity_sweep, debye_permittivity, set_propagation_medium
from mwi_lab.preprocessing.time_conversion import (
    compute_hilbert_envelope,
    iczt_to_time,
    run_tdr,
    sparam_to_time,
)
from mwi_lab.preprocessing.time_domain import apply_time_gate, pulse_compression_matched_filter, subtract_time_background
from mwi_lab.synthetic.generator import PointScatterer, simulate_point_scatterers


def test_dataset_shape_validation_and_subsetting():
    freqs = np.linspace(1e9, 5e9, 51)
    S = np.zeros((4, 4, 51), dtype=np.complex128)
    pos = make_circular_array(4, 0.1)
    pairs = np.array([(i, j) for i in range(4) for j in range(4)], dtype=np.int64)
    ds = MWIDataset(S=S, frequencies=freqs, antenna_positions=pos, tx_rx_pairs=pairs)
    assert ds.n_channels == 16
    assert ds.is_multistatic

    with pytest.raises(ValueError):
        MWIDataset(S=np.zeros((4, 4), dtype=np.complex128))

    idx = select_channel_indices(16, strategy="uniform", count=4)
    sub = ds.subset_channels(idx)
    assert sub.n_channels == 4
    assert sub.tx_rx_pairs is not None and sub.tx_rx_pairs.shape == (4, 2)


def test_validation_diagnostics_catches_critical_and_warnings():
    freqs = np.array([3e9, 2e9, 4e9])  # unsorted
    S = np.ones((2, 2, 3), dtype=np.complex128)
    S[0, 1, 0] = 0.2  # non-reciprocal
    ds = MWIDataset(S=S, frequencies=freqs)
    rep = validate_dataset(ds)
    assert rep.has_critical
    assert rep.overall_status == "Critical"


def test_compatibility_engine_blocks_invalid_inputs():
    reg = build_algorithm_registry()
    ds_freq = simulate_point_scatterers([PointScatterer(0.02, 0.0)], n_antennas=16)

    # DMAS requires time_signals (not raw S)
    c_dmas = check_algorithm_compatibility(reg["dmas"].manifest, ds_freq)
    assert not c_dmas.can_run

    # Envelope-only time signals must block coherent DMAS & MVDR, allow DAS
    ds_env = compute_hilbert_envelope(sparam_to_time(ds_freq, mode="bandpass"))
    assert check_algorithm_compatibility(reg["das"].manifest, ds_env).can_run
    assert not check_algorithm_compatibility(reg["dmas"].manifest, ds_env).can_run
    assert not check_algorithm_compatibility(reg["mvdr"].manifest, ds_env).can_run

    # TR-MUSIC requires multistatic S
    assert not check_algorithm_compatibility(reg["tr_music"].manifest, ds_freq).can_run


def test_universal_loader_and_multi_s2p_assembler(tmp_path: Path):
    freqs = np.linspace(1e9, 4e9, 61)
    s2p_dir = tmp_path / "session"
    s2p_dir.mkdir()
    for tx in range(1, 3):
        for rx in range(1, 3):
            s = np.zeros((61, 2, 2), dtype=complex)
            s[:, 0, 0] = 0.1 * tx
            s[:, 1, 0] = 0.5 * np.exp(-1j * 2 * np.pi * freqs * 1e-9)  # S21
            s[:, 0, 1] = 0.35 * np.exp(-1j * 2 * np.pi * freqs * 1e-9)  # S12 non-reciprocal
            s[:, 1, 1] = 0.1 * rx
            ntwk = rf.Network(f=freqs, s=s, f_unit="hz")
            ntwk.write_touchstone(str(s2p_dir / f"tx{tx}_rx{rx}.s2p"))

    coords_file = tmp_path / "coords.csv"
    coords_file.write_text("x,y,z\n0.1,0.0,0.0\n-0.1,0.0,0.0\n", encoding="utf-8")

    ds, rep = assemble_multi_s2p(s2p_dir, coord_path=coords_file)
    assert ds.S is not None and ds.S.shape == (2, 2, 61)
    assert len(rep.missing_pairs) == 0
    assert rep.reciprocity_max_rel_error > 0.2  # S21 vs S12 preserved independently!

    # Test ZIP assembly
    zip_path = tmp_path / "session.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for f in s2p_dir.glob("*.s2p"):
            zf.write(f, arcname=f.name)
    ds_zip, _ = assemble_multi_s2p(zip_path, coord_path=coords_file)
    assert np.allclose(ds_zip.S, ds.S)

    # Test NPZ, MAT, HDF5 roundtrip exports & loading
    for ext in (".npz", ".mat", ".h5"):
        out_p = export_dataset(ds, tmp_path / f"assembled{ext}")
        loaded = load_dataset(out_p)
        assert loaded.S is not None and np.allclose(loaded.S, ds.S)

    # Test explicit CSV loading
    csv_p = tmp_path / "s11.csv"
    csv_p.write_text("freq_ghz,re,im\n1.0,0.1,-0.2\n2.0,0.3,-0.1\n", encoding="utf-8")
    ds_csv = load_dataset(
        csv_p,
        csv_mapping=CSVColumnMapping(freq_col="freq_ghz", freq_unit="ghz", representation="re_im", col_a="re", col_b="im"),
    )
    assert ds_csv.n_freq == 2 and np.isclose(ds_csv.frequencies[1], 2e9)


def test_preprocessing_harmonic_guard_iczt_gating_calibration():
    # Non-harmonic frequency grid (f0 / df = 26.2, not integer) must reject lowpass_impulse
    freqs_nonharm = np.linspace(1.31e9, 4.31e9, 61)
    S = np.ones((1, 1, 61), dtype=np.complex128) * np.exp(-1j * 2 * np.pi * freqs_nonharm * 2e-9)
    ds_nh = MWIDataset(S=S, frequencies=freqs_nonharm)
    with pytest.raises(ValueError, match="harmonic grid"):
        sparam_to_time(ds_nh, mode="lowpass_impulse")

    # Bandpass and ICZT succeed and find echo near 2 ns
    ds_bp = sparam_to_time(ds_nh, mode="bandpass", pad_factor=8, keep_complex=True)
    assert ds_bp.time is not None and ds_bp.time_signals is not None
    t_peak = ds_bp.time[int(np.argmax(np.abs(ds_bp.time_signals[0])))]
    assert abs(t_peak - 2e-9) < 0.25e-9

    ds_iczt = iczt_to_time(ds_nh, 0.0, 4e-9, n_time=401)
    t_peak_iczt = ds_iczt.time[int(np.argmax(np.abs(ds_iczt.time_signals[0])))]
    assert abs(t_peak_iczt - 2e-9) < 0.15e-9

    # TDR on harmonic grid
    freqs_h = np.linspace(0.5e9, 5.0e9, 10)  # df = 0.5 GHz -> f_n = n*df
    S_h = np.exp(-1j * 2 * np.pi * freqs_h * 2e-9).reshape(1, 1, -1)
    tdr_out = run_tdr(MWIDataset(S=S_h, frequencies=freqs_h), step_mode=False)
    assert tdr_out["distance_m"].size == tdr_out["magnitude"].size

    # Time gating, background subtraction, pulse compression
    gated = apply_time_gate(ds_bp, 1.0e-9, 3.0e-9)
    assert gated.time_signals is not None
    sub_bg = subtract_time_background(gated, mode="spatial_average")
    assert np.allclose(sub_bg.time_signals, 0.0)
    pc = pulse_compression_matched_filter(gated)
    assert pc.time_signals is not None

    # Frequency ops + Debye + reference-plane extension
    cropped = crop_frequency_band(ds_nh, 1.5e9, 3.5e9)
    assert cropped.n_freq < ds_nh.n_freq
    resamp, warns = resample_uniform_frequency(cropped, n_points=50, f_max_hz=4.0e9)
    assert len(warns) == 1  # extrapolation warning
    win = apply_frequency_window(resamp, window="hann")
    with pytest.raises(ValueError, match="double windowing"):
        apply_frequency_window(win, window="hann")
    ext = apply_reference_plane_extension(resamp, 1e-9)
    assert ext.S is not None
    eps_d = debye_permittivity(np.array([2e9, 4e9]), eps_inf=5.0, delta_eps=40.0, tau_s=8e-12)
    assert np.all(eps_d.real > 5.0) and np.all(eps_d.imag < 0.0)

    # Calibration: SOLT & 2x-Thru roundtrip using scikit-rf ideal standards
    f_cal = np.linspace(0.1e9, 5.0e9, 50)
    s_dut = np.zeros((50, 2, 2), dtype=complex)
    s_dut[:, 1, 0] = 0.7 * np.exp(-1j * 2 * np.pi * f_cal * 0.2e-9)
    s_dut[:, 0, 1] = s_dut[:, 1, 0]
    ntwk_dut = rf.Network(f=f_cal, s=s_dut, f_unit="hz")
    # Fixture / error box: lossless 0.5 ns line on each side
    theta = 2 * np.pi * f_cal * 0.5e-9
    s_fix = np.zeros((50, 2, 2), dtype=complex)
    s_fix[:, 1, 0] = np.exp(-1j * theta)
    s_fix[:, 0, 1] = np.exp(-1j * theta)
    fix = rf.Network(f=f_cal, s=s_fix, f_unit="hz")
    fdf = fix ** ntwk_dut ** fix
    two_x = fix ** fix
    ds_fdf = MWIDataset(S=np.transpose(fdf.s, (2, 1, 0)), frequencies=f_cal)
    ds_deemb = apply_2x_thru_deembedding(ds_fdf, two_x)
    assert np.allclose(ds_deemb.S[0, 1], s_dut[:, 1, 0], atol=1e-4)

    # SOLT ideal roundtrip
    freq_obj = ntwk_dut.frequency
    s_id = rf.Network(frequency=freq_obj, s=-np.eye(2)[None, :, :] * np.ones((50, 1, 1)))
    o_id = rf.Network(frequency=freq_obj, s=np.eye(2)[None, :, :] * np.ones((50, 1, 1)))
    l_id = rf.Network(frequency=freq_obj, s=np.zeros((50, 2, 2)))
    t_s = np.zeros((50, 2, 2), dtype=complex); t_s[:, 0, 1] = 1; t_s[:, 1, 0] = 1
    t_id = rf.Network(frequency=freq_obj, s=t_s)
    ds_solt = apply_solt_calibration(
        MWIDataset(S=np.transpose(ntwk_dut.s, (2, 1, 0)), frequencies=f_cal),
        s_id, o_id, l_id, t_id,
    )
    assert np.allclose(ds_solt.S[0, 1], s_dut[:, 1, 0], atol=1e-6)


@pytest.mark.parametrize(
    "algo_id,mode",
    [
        ("das", "monostatic"),
        ("weighted_das", "monostatic"),
        ("dmas", "monostatic"),
        ("f_dmas", "monostatic"),
        ("cf_das", "monostatic"),
        ("gcf_das", "monostatic"),
        ("micf_dmas", "monostatic"),
        ("bpa", "monostatic"),
        ("mvdr", "monostatic"),
        ("robust_capon", "monostatic"),
        ("tr_music", "multistatic"),
    ],
)
def test_known_answer_point_scatterer_localization(algo_id: str, mode: str):
    """Verify every Phase 1 algorithm localizes a known synthetic target within <= 6 mm."""
    true_x, true_y = 0.020, -0.015
    n_ant = 16 if mode == "multistatic" else 36
    ds = simulate_point_scatterers(
        targets=[PointScatterer(x=true_x, y=true_y)],
        n_antennas=n_ant,
        radius_or_length_m=0.10,
        f_min_hz=2.0e9,
        f_max_hz=6.0e9,
        n_freq=101,
        measurement_mode=mode,  # type: ignore[arg-type]
        static_clutter_amp=0.2 if algo_id == "das" else 0.0,
        include_empty_reference=(algo_id == "das"),
        snr_db=35.0,
        seed=123,
    )
    if ds.reference_S is not None:
        ds = subtract_frequency_reference(ds, mode="empty_reference")

    reg = build_algorithm_registry()
    if reg[algo_id].manifest.requires_domain == "time":
        ds = sparam_to_time(ds, mode="bandpass", pad_factor=8, keep_complex=True)

    domain = ImagingDomain(x_range=(-0.06, 0.06), y_range=(-0.06, 0.06), nx=61, ny=61, phantom_radius_m=0.055)
    mgr = ExperimentManager(reg)
    rec = mgr.run_and_record(ds, domain, algo_id)
    loc_err = rec.metrics.get("localization_error_m")
    assert loc_err is not None
    assert loc_err <= 0.006, f"{algo_id} localization error too high: {loc_err*1e3:.2f} mm"


def test_metrics_fairness_guard_channel_reduction_and_exports(tmp_path: Path):
    # Verify explicit 20*log10 vs 10*log10 SCR distinction
    img = np.ones((10, 10), dtype=np.float64)
    img[2:4, 2:4] = 100.0
    t_mask = np.zeros((10, 10), dtype=bool); t_mask[2:4, 2:4] = True
    c_mask = ~t_mask
    m20 = compute_clutter_metrics(img, t_mask, c_mask, convention="amplitude_20log10")
    m10 = compute_clutter_metrics(img, t_mask, c_mask, convention="power_10log10")
    assert np.isclose(m20["SCR_dB"], 20.0)
    assert np.isclose(m10["SCR_dB"], 20.0)
    # Wait: for intensity=100 vs 1, amplitude is sqrt(100)=10 vs 1 -> 20*log10(10)=20 dB;
    # power is 100 vs 1 -> 10*log10(100)=20 dB! Verify equations differ cleanly:
    assert "20*log10" in m20["equations"]["SCR_dB"]
    assert "10*log10" in m10["equations"]["SCR_dB"]

    # Channel reduction + export bundle
    ds = simulate_point_scatterers([PointScatterer(0.015, 0.015)], n_antennas=24, f_min_hz=2e9, f_max_hz=6e9, n_freq=81)
    ds = sparam_to_time(ds, mode="bandpass", pad_factor=8, keep_complex=True)
    domain = ImagingDomain(x_range=(-0.05, 0.05), y_range=(-0.05, 0.05), nx=41, ny=41, phantom_radius_m=0.048)
    reg = build_algorithm_registry()

    df_cr = run_channel_reduction_study(ds, domain, reg, ["das", "cf_das"], [24, 12])
    assert len(df_cr) == 4

    mgr = ExperimentManager(reg)
    r1 = mgr.run_and_record(ds, domain, "das")
    r2 = mgr.run_and_record(ds.subset_channels(select_channel_indices(24, "first_n", 12)), domain, "dmas")
    comp_df, warns = mgr.compare_records([r1, r2], intended_independent_var="algorithm_id")
    assert len(comp_df) == 2
    assert any("Fairness Guard" in w for w in warns)

    # Export bundle verification
    bundle = export_reconstruction_bundle(r1.result, r1.metrics, ds, tmp_path / "exp1")
    for fname in ("reconstruction.npz", "config_and_metrics.json", "metrics.csv", "image_db.png", "image_db.svg", "interactive_map.html", "REPORT.md"):
        assert (bundle / fname).exists()

    # Geometry sampling check & autofocus
    samp_info = check_aperture_and_sampling(ds.antenna_positions, ds.frequencies, ds.propagation_velocity)
    assert samp_info["physical_range_resolution_m"] > 0
    af = autofocus_velocity_sweep(
        ds,
        lambda d: reg["das"].runner(d, domain).intensity,
        np.array([2.5e8, C0, 3.3e8]),
    )
    assert np.isclose(af["best_velocity_m_s"], C0)
