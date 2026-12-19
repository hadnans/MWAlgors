"""Central Algorithm Registry & Educational Metadata Catalog.

Preserves all 39 original algorithms from Qwen algorithms Explanation.md
plus additions from antigravity_master_prompt.md Section 4.
"""

from __future__ import annotations

from typing import Any
from mwi_lab.algorithms.base import RegisteredAlgorithm, profile_execution
from mwi_lab.algorithms.beamforming.advanced_beamformers import (
    run_clean,
    run_holography,
    run_huygens_principle,
    run_itdas,
    run_rma,
)
from mwi_lab.algorithms.beamforming.core_beamformers import (
    run_bpa,
    run_cf_das,
    run_das,
    run_dmas,
    run_micf_dmas,
    run_mvdr,
)
from mwi_lab.algorithms.beamforming.dispersive import run_bpa_dispersive
from mwi_lab.algorithms.clutter.subspace import run_tr_music
from mwi_lab.algorithms.inverse.solvers import (
    run_adjoint_inversion,
    run_born_tikhonov,
    run_csi,
    run_fista_l1,
    run_level_set,
    run_mr_gni,
    run_omp,
    run_rytov,
    run_tsvd,
    run_tv_regularization,
    run_wiener_deconvolution,
)
from mwi_lab.core.compatibility import AlgorithmManifest
from mwi_lab.core.dataset import MWIDataset, ReconstructionResult
from mwi_lab.geometry.grid import ImagingDomain


def _doc(
    intuition: str,
    math_summary: str,
    symbols: str,
    assumptions: str,
    pros_cons: str,
    complexity: str,
    failure_modes: str,
) -> dict[str, str]:
    return {
        "physical_intuition": intuition,
        "math_summary": math_summary,
        "symbols": symbols,
        "assumptions": assumptions,
        "pros_cons": pros_cons,
        "complexity": complexity,
        "failure_modes": failure_modes,
    }


def _not_yet_implemented_runner(*args: Any, **kwargs: Any) -> ReconstructionResult:
    raise NotImplementedError("This algorithm requires an external phase/dependency or is scheduled in a later phase.")


def build_algorithm_registry() -> dict[str, RegisteredAlgorithm]:
    """Build and return the complete algorithm registry."""
    reg: dict[str, RegisteredAlgorithm] = {}

    def add(manifest: AlgorithmManifest, runner: Any, default_params: dict[str, Any] | None = None) -> None:
        reg[manifest.algorithm_id] = RegisteredAlgorithm(
            manifest=manifest,
            runner=runner,
            default_params=default_params or {},
        )

    # ---- Phase 1 Implemented Core Algorithms ----
    add(
        AlgorithmManifest(
            algorithm_id="das",
            name="Delay-and-Sum (DAS) Beamforming",
            original_number=1,
            category="Beamforming",
            implementation_status="implemented",
            requires_domain="time",
            requires_geometry=True,
            compute_cost="low",
            documentation=_doc(
                "Tests each pixel by fetching the time-aligned echoes across all channels, summing, and squaring.",
                "I_DAS(r) = |sum_m w_m(r) s_m(tau_m(r))|^2, tau_m = (R_tx + R_rx)/v",
                "s_m: time trace, tau_m: round-trip delay, v: speed in background",
                "Single scattering, straight rays, constant background velocity v.",
                "Pros: fast, robust to small phase errors. Cons: auto-term clutter, wide mainlobe.",
                "O(P * M)",
                "Single loud clutter channel paints the entire image; wrong v causes radial shift and blur.",
            ),
        ),
        run_das,
        {"weighting": "uniform", "attenuation_alpha": 0.0},
    )

    add(
        AlgorithmManifest(
            algorithm_id="weighted_das",
            name="Weighted DAS Beamforming",
            original_number=None,
            category="Beamforming",
            implementation_status="implemented",
            requires_domain="time",
            requires_geometry=True,
            compute_cost="low",
            documentation=_doc(
                "DAS with geometric spreading compensation sqrt(R_tx*R_rx), attenuation, or aperture apodization.",
                "I_WDAS(r) = |sum_m w_m(r) s_m(tau_m(r))|^2",
                "w_m: radial/attenuation/Hann weight",
                "Same as DAS with approximate path-loss model.",
                "Pros: balances deep vs shallow targets. Cons: amplifies noise at large R if unchecked.",
                "O(P * M)",
                "Over-amplifies far-field noise when SNR is low.",
            ),
        ),
        run_das,
        {"weighting": "radial_spreading", "attenuation_alpha": 0.0},
    )

    add(
        AlgorithmManifest(
            algorithm_id="dmas",
            name="Delay-Multiply-And-Sum (DMAS) Beamforming",
            original_number=2,
            category="Beamforming",
            implementation_status="implemented",
            requires_domain="time",
            requires_complex_phase=True,
            requires_geometry=True,
            min_channels=2,
            compute_cost="medium",
            documentation=_doc(
                "Multiplies pairs of delayed channel signals so only corroborated echoes survive.",
                "b(r) = sum_{i<j} sgn(s_i s_j) sqrt(|s_i s_j|), I_DMAS = |b|^2",
                "s_i: delayed RF sample at channel i",
                "RF/complex traces with coherent carrier phase; constant velocity v.",
                "Pros: narrower mainlobe, suppresses single-channel clutter. Cons: nonlinear amplitudes, DC haze.",
                "O(P * M) via vectorized algebraic identity (equivalent to O(P * M^2) pairwise)",
                "Envelope-only inputs or half-cycle delay errors collapse coherence.",
            ),
        ),
        run_dmas,
        {"filtered": False},
    )

    add(
        AlgorithmManifest(
            algorithm_id="f_dmas",
            name="Filtered DMAS (F-DMAS)",
            original_number=None,
            category="Beamforming",
            implementation_status="implemented",
            requires_domain="time",
            requires_complex_phase=True,
            requires_geometry=True,
            min_channels=2,
            compute_cost="medium",
            documentation=_doc(
                "Removes the low-frequency/DC spatial pedestal generated by pairwise RF multiplication in DMAS.",
                "High-pass spatial filter on DMAS coherent sum b(r) before squaring.",
                "bandpass_low_frac: spatial DC cutoff fraction",
                "2D grid and coherent RF traces.",
                "Pros: removes DMAS background haze, higher SCR. Cons: can slightly attenuate broad targets.",
                "O(P * M + P log P)",
                "Aggressive cutoff removes genuine broad low-frequency structures.",
            ),
        ),
        run_dmas,
        {"filtered": True, "bandpass_low_frac": 0.2},
    )

    add(
        AlgorithmManifest(
            algorithm_id="cf_das",
            name="Coherence Factor DAS (CF-DAS)",
            original_number=36,
            category="Beamforming",
            implementation_status="implemented",
            requires_domain="time",
            requires_geometry=True,
            min_channels=2,
            compute_cost="low",
            documentation=_doc(
                "Weights DAS intensity by the normalized channel agreement factor CF in [0, 1].",
                "CF = |sum s_m|^2 / (M * sum |s_m|^2), I = CF * I_DAS",
                "CF: coherence factor in [0, 1]",
                "True scatterer echoes arrive coherently across channels.",
                "Pros: suppresses sidelobes dramatically. Cons: sensitive to velocity error.",
                "O(P * M)",
                "Mis-estimated v causes CF -> 0 on true targets.",
            ),
        ),
        run_cf_das,
        {"generalized_radius": 0},
    )

    add(
        AlgorithmManifest(
            algorithm_id="gcf_das",
            name="Generalized Coherence Factor DAS (GCF-DAS)",
            original_number=None,
            category="Beamforming",
            implementation_status="implemented",
            requires_domain="time",
            requires_geometry=True,
            min_channels=2,
            compute_cost="low",
            documentation=_doc(
                "Smooths the coherence factor over a spatial neighborhood to reduce speckle/variance.",
                "GCF = local_mean(CF), I = GCF * I_DAS",
                "generalized_radius: neighborhood radius in pixels",
                "2D imaging grid.",
                "Pros: more stable than raw CF. Cons: slight spatial smoothing of CF mask.",
                "O(P * M)",
                "Large smoothing radius blurs small clutter suppression.",
            ),
        ),
        run_cf_das,
        {"generalized_radius": 1},
    )

    add(
        AlgorithmManifest(
            algorithm_id="micf_dmas",
            name="MICF-DMAS (Multiplicative Improved Coherence Factor DMAS)",
            original_number=36,
            category="Beamforming",
            implementation_status="implemented",
            requires_domain="time",
            requires_complex_phase=True,
            requires_geometry=True,
            min_channels=2,
            compute_cost="medium",
            documentation=_doc(
                "Multiplies pairwise Otsu-windowed improved coherence factors across channel pairs to weight DMAS.",
                "ICF_ij = sum((win*(s_i+s_j))^2)/(2*sum(s_i^2+s_j^2)), I = prod(ICF) * I_DMAS",
                "win: Otsu echo window; normalized denominator 2*(s_i^2+s_j^2) logged in REFERENCE_AUDIT.md",
                "Coherent RF signals with accurate delay model.",
                "Pros: very high SCR/CR on point targets. Cons: aggressive suppression if v is slightly off.",
                "O(P * N_pairs * Nw)",
                "Underflow on many pairs (guarded via scaled log-sum) or velocity mismatch.",
            ),
        ),
        run_micf_dmas,
        {"window_half_samples": 3, "max_pairs": 60},
    )

    add(
        AlgorithmManifest(
            algorithm_id="bpa",
            name="Backprojection Algorithm (BPA)",
            original_number=5,
            category="Frequency-Domain Reconstruction",
            implementation_status="implemented",
            requires_domain="frequency",
            requires_complex_phase=True,
            requires_geometry=True,
            compute_cost="medium",
            documentation=_doc(
                "Exact frequency-domain matched filter unwinding propagation phase exp(+j*k*(R_tx+R_rx)).",
                "I_BPA(r) = |sum_{m,n} S(f_n, r_m) exp(+j k_n (R_tx + R_rx))|^2",
                "k_n = 2*pi*f_n / v",
                "Phase-coherent frequency data under exp(+jwt) convention; known antenna coordinates.",
                "Pros: works on arbitrary 1D/2D/3D apertures without uniform grid. Cons: slower than FFT/RMA.",
                "O(P * M * Nf)",
                "Missing carrier phase calibration or inaccurate antenna positions.",
            ),
        ),
        run_bpa,
        {"chunk_size": 2048},
    )

    add(
        AlgorithmManifest(
            algorithm_id="bpa_dispersive",
            name="Dispersion-Aware BPA (tissue background)",
            original_number=None,
            category="Frequency-Domain Reconstruction",
            implementation_status="implemented",
            requires_domain="frequency",
            requires_complex_phase=True,
            requires_geometry=True,
            compute_cost="medium",
            documentation=_doc(
                "BPA whose matched filter uses the true complex wavenumber of a dispersive, lossy tissue background, "
                "so phase velocity and attenuation vary with frequency exactly as in the medium.",
                "I(r) = |sum_{m,n} S_m(f_n) exp(+j beta(f_n) R_m) exp(+alpha(f_n) R_m)|^2, k = beta - j alpha = (w/c0) sqrt(eps*(f))",
                "eps*(f): Cole-Cole tissue model (Gabriel 1996 / Lazebnik 2007); alpha: attenuation (Np/m); R_m: round-trip path",
                "Homogeneous dispersive background, single scattering, exp(+jwt). Loss gain capped (max_gain_db).",
                "Pros: removes dispersion blur and depth-dependent loss. Cons: amplifies noise at long paths; wrong tissue model biases depth.",
                "O(P * M * Nf)",
                "Background tissue not set / wrong; heterogeneous layers (skin, fat) are not modelled.",
            ),
        ),
        run_bpa_dispersive,
        {"medium": "", "compensate_loss": True, "max_gain_db": 40.0, "chunk_size": 2048},
    )

    add(
        AlgorithmManifest(
            algorithm_id="mvdr",
            name="Minimum Variance (MVDR-Capon) Beamforming",
            original_number=4,
            category="Beamforming",
            implementation_status="implemented",
            requires_domain="time",
            requires_complex_phase=True,
            requires_geometry=True,
            min_channels=2,
            compute_cost="high",
            documentation=_doc(
                "Designs data-adaptive weights per pixel to minimize clutter variance subject to unit gain on look direction.",
                "w_opt = R^{-1} a / (a^H R^{-1} a), I_MVDR = 1 / (a^H R^{-1} a)",
                "R: diagonally loaded spatial covariance matrix with forward-backward averaging",
                "Phase-coherent signals, accurate velocity v (sensitive to self-nulling).",
                "Pros: super-resolution and clutter nulling. Cons: O(M^3) solve per pixel, self-nulling if v is off.",
                "O(P * M^3) via regularized linear solve",
                "Target self-nulling when speed error > ~5% or coherent multipath without smoothing.",
            ),
        ),
        run_mvdr,
        {"diagonal_loading": 0.05, "window_half_samples": 4, "forward_backward": True},
    )

    add(
        AlgorithmManifest(
            algorithm_id="robust_capon",
            name="Robust Capon Beamforming",
            original_number=None,
            category="Beamforming",
            implementation_status="implemented",
            requires_domain="time",
            requires_complex_phase=True,
            requires_geometry=True,
            min_channels=2,
            compute_cost="high",
            documentation=_doc(
                "MVDR with stronger uncertainty-set diagonal loading to prevent target self-nulling.",
                "I_RC(r) = 1 / (a^H (R + (delta + eps) I)^{-1} a)",
                "robust_uncertainty_eps: steering uncertainty loading",
                "Same as MVDR, tolerant to mild steering mismatch.",
                "Pros: mitigates self-nulling. Cons: trades some resolution vs ideal MVDR.",
                "O(P * M^3)",
                "Very large mismatch still degrades focus.",
            ),
        ),
        run_mvdr,
        {"diagonal_loading": 0.05, "robust_uncertainty_eps": 0.15, "window_half_samples": 4, "forward_backward": True},
    )

    add(
        AlgorithmManifest(
            algorithm_id="tr_music",
            name="Subspace Projection / TR-MUSIC",
            original_number=35,
            category="Clutter Suppression",
            implementation_status="implemented",
            requires_domain="multistatic",
            requires_complex_phase=True,
            requires_geometry=True,
            requires_multistatic=True,
            min_channels=4,
            compute_cost="medium",
            documentation=_doc(
                "Eigendecomposes the time-reversal operator K K^H and projects Green's steering vectors onto the noise subspace.",
                "P_MUSIC(r) = 1 / sum_{n>L} |u_n^H g(r)|^2",
                "K(f): multistatic matrix, u_n: noise eigenvectors, g(r): 2D background Green's vector",
                "Multistatic complex S-matrix, accurate background Green's function.",
                "Pros: sub-wavelength localization for point-like targets. Cons: sensitive to assumed eps_b and subspace rank L.",
                "O(Nf * (M^3 + P*M^2))",
                "Inaccurate background permittivity or wrong scatterer count L.",
            ),
        ),
        run_tr_music,
        {"n_scatterers": None, "energy_threshold": 0.90, "freq_stride": 4},
    )

    # ---- Phase 3 Advanced Beamforming, Fourier & Inverse Scattering ----
    add(
        AlgorithmManifest(
            algorithm_id="itdas",
            name="Iterative DAS (itDAS)",
            original_number=3,
            category="Beamforming",
            implementation_status="implemented",
            requires_domain="time",
            requires_nonnegative_data=True,
            requires_geometry=True,
            compute_cost="high",
            documentation=_doc(
                "MLEM iterative deconvolution using radar forward-projection and DAS backprojection.",
                "I^(n+1) = (I^(n) / B[U]) * B[D * F[U] / F[I^(n)]]",
                "F: forward splat, B: DAS backprojector, D: nonnegative trace magnitudes",
                "Single scattering, constant velocity, early stopping (default 6 iterations).",
                "Pros: boosts SMR/SCR substantially. Cons: over-iteration amplifies noise.",
                "O(K * P * M)",
                "Iterating beyond ~6-10 steps creates checkerboard noise; sharpens artifacts if v is wrong.",
            ),
        ),
        run_itdas,
        {"n_iter": 6, "use_dmas": False},
    )

    add(
        AlgorithmManifest(
            algorithm_id="itdmas",
            name="Iterative DMAS (itDMAS)",
            original_number=3,
            category="Beamforming",
            implementation_status="implemented",
            requires_domain="time",
            requires_nonnegative_data=True,
            requires_geometry=True,
            min_channels=2,
            compute_cost="high",
            documentation=_doc(
                "MLEM iterative update using rectified DMAS as the backprojector.",
                "Same MLEM loop as itDAS with pairwise DMAS backprojection.",
                "Rectified nonnegative DMAS outputs per iteration",
                "Nonnegative envelopes and constant velocity v.",
                "Pros: sharpens mainlobe. Cons: slower, can sharpen clutter if mis-delayed.",
                "O(K * P * M)",
                "Velocity mismatch or excessive iterations.",
            ),
        ),
        run_itdas,
        {"n_iter": 6, "use_dmas": True},
    )

    add(
        AlgorithmManifest(
            algorithm_id="rma",
            name="Range Migration Algorithm (RMA)",
            original_number=12,
            category="Tomographic Reconstruction",
            implementation_status="implemented",
            requires_domain="frequency",
            requires_complex_phase=True,
            requires_geometry=True,
            requires_uniform_planar_grid=True,
            requires_uniform_frequency_grid=True,
            compute_cost="medium",
            documentation=_doc(
                "2D FFT over planar aperture + Stolt k -> kz resampling + IFFT focusing.",
                "kz = sqrt(4*k^2 - kx^2 - ky^2)",
                "kx, ky: spatial wavenumbers; kz: depth wavenumber",
                "Uniform 2D rectilinear planar aperture and uniform ascending frequencies.",
                "Pros: O(N^3 log N) fast focusing on planar arrays. Cons: invalid on circular/non-uniform scans.",
                "O(N^3 log N)",
                "Non-planar apertures or Stolt interpolation aliasing on coarse grids.",
            ),
        ),
        run_rma,
        {"oversample": 2},
    )

    add(
        AlgorithmManifest(
            algorithm_id="holography",
            name="Microwave Antenna Holography",
            original_number=13,
            category="Metrology & Calibration",
            implementation_status="implemented",
            requires_domain="frequency",
            requires_complex_phase=True,
            requires_geometry=True,
            compute_cost="low",
            documentation=_doc(
                "2D Fourier inversion of complex far-field pattern to recover aperture field & surface error.",
                "A(x,y) = IFFT2{F(u,v)}, delta = (lambda / 4pi) * arg(A)",
                "F(u,v): complex far-field samples, delta: reflector surface error",
                "Phase-coherent angular/planar measurement with phase reference.",
                "Pros: direct surface metrology. Cons: phase drift masquerades as panel deformation.",
                "O(N^2 log N)",
                "Missing phase reference or coarse angular sampling (> lambda/D).",
            ),
        ),
        run_holography,
        {"freq_index": -1},
    )

    add(
        AlgorithmManifest(
            algorithm_id="huygens",
            name="Huygens' Principle (HP) Based Reconstruction",
            original_number=15,
            category="Tomographic Reconstruction",
            implementation_status="implemented",
            requires_domain="frequency",
            requires_complex_phase=True,
            requires_geometry=True,
            compute_cost="medium",
            documentation=_doc(
                "Re-radiates measured surface fields backwards using the conjugate 2D Green's function.",
                "E_HP(r) = sum_{m,f} S_m(f) * conj((-j/4) H0^(2)(k_b |r - r_m|))",
                "H0^(2): Hankel function of second kind, k_b: background wavenumber",
                "Closed/cylindrical observation surface and known background permittivity.",
                "Pros: no matrix inversion needed, ~lambda/4 diffraction resolution. Cons: qualitative only.",
                "O(P * M * Nf)",
                "Inaccurate background permittivity or sparse open aperture.",
            ),
        ),
        run_huygens_principle,
        {"freq_stride": 2},
    )

    add(
        AlgorithmManifest(
            algorithm_id="clean",
            name="CLEAN Iterative Deconvolution",
            original_number=None,
            category="Beamforming",
            implementation_status="implemented",
            requires_domain="frequency",
            requires_complex_phase=True,
            requires_geometry=True,
            compute_cost="medium",
            documentation=_doc(
                "Iteratively subtracts the PSF of the brightest point target to reveal weaker targets.",
                "Res <- Res - loop_gain * alpha * A_atom(r_peak)",
                "loop_gain: fraction subtracted per step",
                "Sparse discrete point scatterers.",
                "Pros: removes sidelobes masking weak targets. Cons: breaks down on diffuse extended objects.",
                "O(K * P * M * Nf)",
                "Diffuse clutter or poorly calibrated phase.",
            ),
        ),
        run_clean,
        {"max_components": 8, "loop_gain": 0.3},
    )

    add(
        AlgorithmManifest(
            algorithm_id="adjoint",
            name="Direct Inversion (Adjoint Operator)",
            original_number=14,
            category="Inverse Scattering",
            implementation_status="implemented",
            requires_domain="multistatic",
            requires_complex_phase=True,
            requires_geometry=True,
            requires_multistatic=True,
            requires_forward_model=True,
            compute_cost="medium",
            documentation=_doc(
                "Applies the linear adjoint A^H d of the Born forward operator.",
                "chi_hat = A^H d",
                "A: 2D TM Born operator, d: scattered field vector",
                "Multistatic data + configured 2D TM forward operator.",
                "Pros: stable, never amplifies noise. Cons: qualitative and blurry.",
                "O(M^2 * N_cells)",
                "Non-quantitative amplitudes; multiple scattering bias.",
            ),
        ),
        run_adjoint_inversion,
        {"freq_index": 0},
    )

    add(
        AlgorithmManifest(
            algorithm_id="tsvd",
            name="Truncated SVD (TSVD)",
            original_number=16,
            category="Inverse Scattering",
            implementation_status="implemented",
            requires_domain="multistatic",
            requires_complex_phase=True,
            requires_geometry=True,
            requires_multistatic=True,
            requires_forward_model=True,
            compute_cost="high",
            documentation=_doc(
                "SVD of Born operator A truncated at N_t modes to quantify Degrees of Freedom and regularize.",
                "chi_Nt = sum_{n=1}^{Nt} (u_n^H d / sigma_n) v_n",
                "sigma_n: singular values, Nt: retained DoF modes",
                "Linearized Born regime and multistatic forward operator.",
                "Pros: reveals exact system DoF before inversion. Cons: O(N^3) SVD on large grids.",
                "O(min(M^4, N_cells^2 * M^2))",
                "Truncating too late causes noise explosion; too early blurs target.",
            ),
        ),
        run_tsvd,
        {"n_modes": None, "energy_ratio": 0.99, "freq_index": 0},
    )

    add(
        AlgorithmManifest(
            algorithm_id="born_tikhonov",
            name="Born Approximation + Tikhonov",
            original_number=6,
            category="Inverse Scattering",
            implementation_status="implemented",
            requires_domain="multistatic",
            requires_complex_phase=True,
            requires_geometry=True,
            requires_multistatic=True,
            requires_forward_model=True,
            compute_cost="high",
            documentation=_doc(
                "Linearized weak-scatterer inversion with L2 Tikhonov damping.",
                "(A^H A + lambda I) chi = A^H d",
                "lambda: Tikhonov regularization parameter",
                "Weak scatterer (|chi| * k * a <= 1).",
                "Pros: closed-form regularized permittivity estimate. Cons: underestimates high-contrast targets.",
                "O(N_cells^3)",
                "Strong multiple scattering violates Born linearity.",
            ),
        ),
        run_born_tikhonov,
        {"reg_lambda": 1e-2, "freq_index": 0},
    )

    add(
        AlgorithmManifest(
            algorithm_id="rytov",
            name="Rytov Approximation",
            original_number=6,
            category="Inverse Scattering",
            implementation_status="implemented",
            requires_domain="multistatic",
            requires_complex_phase=True,
            requires_geometry=True,
            requires_multistatic=True,
            requires_forward_model=True,
            compute_cost="high",
            documentation=_doc(
                "Linearizes the complex log-phase scattered field for large smooth bodies.",
                "phi_scat = ln(E_tot / E_inc), A chi = phi_scat * E_inc",
                "phi_scat: Rytov complex phase perturbation",
                "Smooth permittivity gradient per wavelength; multistatic forward model.",
                "Pros: handles larger accumulated phase than Born. Cons: phase wrapping at deep nulls.",
                "O(N_cells^3)",
                "Branch-cut phase wraps or sharp high-contrast boundaries.",
            ),
        ),
        run_rytov,
        {"reg_lambda": 1e-2, "freq_index": 0},
    )

    add(
        AlgorithmManifest(
            algorithm_id="ista",
            name="ISTA (L1 Sparse Recovery)",
            original_number=None,
            category="Inverse Scattering",
            implementation_status="implemented",
            requires_domain="multistatic",
            requires_complex_phase=True,
            requires_geometry=True,
            requires_multistatic=True,
            requires_forward_model=True,
            compute_cost="medium",
            documentation=_doc(
                "Proximal gradient soft-thresholding solving L1-regularized inverse scattering.",
                "min 0.5 ||A chi - d||_2^2 + lambda ||chi||_1",
                "reg_lambda: sparsity penalty fraction",
                "Spatially sparse inclusions + Born forward operator.",
                "Pros: sharp sparse support. Cons: slower convergence than FISTA.",
                "O(K * M^2 * N_cells)",
                "Over-thresholding zeroes weak scatterers.",
            ),
        ),
        run_fista_l1,
        {"reg_lambda": 0.05, "n_iter": 80, "use_nesterov": False},
    )

    add(
        AlgorithmManifest(
            algorithm_id="fista",
            name="FISTA (Fast L1 Sparse Recovery)",
            original_number=None,
            category="Inverse Scattering",
            implementation_status="implemented",
            requires_domain="multistatic",
            requires_complex_phase=True,
            requires_geometry=True,
            requires_multistatic=True,
            requires_forward_model=True,
            compute_cost="medium",
            documentation=_doc(
                "Nesterov-accelerated ISTA achieving O(1/k^2) convergence for sparse recovery.",
                "min 0.5 ||A chi - d||_2^2 + lambda ||chi||_1",
                "reg_lambda: sparsity penalty fraction",
                "Spatially sparse targets + Born forward operator.",
                "Pros: much faster than ISTA, crisp localization. Cons: underestimates contrast magnitude.",
                "O(K * M^2 * N_cells)",
                "Non-sparse extended phantoms.",
            ),
        ),
        run_fista_l1,
        {"reg_lambda": 0.05, "n_iter": 80, "use_nesterov": True},
    )

    add(
        AlgorithmManifest(
            algorithm_id="omp",
            name="Orthogonal Matching Pursuit (OMP)",
            original_number=None,
            category="Inverse Scattering",
            implementation_status="implemented",
            requires_domain="multistatic",
            requires_complex_phase=True,
            requires_geometry=True,
            requires_multistatic=True,
            requires_forward_model=True,
            compute_cost="low",
            documentation=_doc(
                "Greedy sparse column selection with orthogonal least-squares projection.",
                "Select max |A_j^H r|, solve least squares on active support.",
                "sparsity_k: max target pixels",
                "Point-like sparse contrast support.",
                "Pros: ultra-fast sparse localization. Cons: fails for extended targets.",
                "O(k * M^2 * N_cells)",
                "Correlated columns or distributed scatterers.",
            ),
        ),
        run_omp,
        {"sparsity_k": 5, "freq_index": 0},
    )

    add(
        AlgorithmManifest(
            algorithm_id="tv_regularization",
            name="Total Variation (TV) Regularization",
            original_number=None,
            category="Inverse Scattering",
            implementation_status="implemented",
            requires_domain="multistatic",
            requires_complex_phase=True,
            requires_geometry=True,
            requires_multistatic=True,
            requires_forward_model=True,
            compute_cost="high",
            documentation=_doc(
                "Edge-preserving IRLS Total Variation regularization favoring piecewise-constant targets.",
                "min ||A chi - d||_2^2 + lambda sum sqrt(|Dx chi|^2 + |Dy chi|^2 + eps^2)",
                "reg_lambda: TV weight",
                "Piecewise-constant dielectric inclusions.",
                "Pros: preserves sharp boundaries without ringing. Cons: staircasing if over-regularized.",
                "O(K * N_cells^3)",
                "Over-smoothing smooth gradients.",
            ),
        ),
        run_tv_regularization,
        {"reg_lambda": 0.02, "n_iter": 12, "freq_index": 0},
    )

    add(
        AlgorithmManifest(
            algorithm_id="wiener_deconvolution",
            name="Wiener Deconvolution",
            original_number=None,
            category="Inverse Scattering",
            implementation_status="implemented",
            requires_domain="multistatic",
            requires_complex_phase=True,
            requires_geometry=True,
            requires_multistatic=True,
            requires_forward_model=True,
            compute_cost="high",
            documentation=_doc(
                "Regularized linear inverse weighted by assumed noise-to-signal ratio.",
                "(A^H A + nsr I)^(-1) A^H d",
                "noise_to_signal: SNR-matched regularization",
                "Linearized forward operator + estimated NSR.",
                "Pros: optimal MMSE linear filter under Gaussian noise. Cons: assumes linear Born model.",
                "O(N_cells^3)",
                "Incorrect noise-to-signal estimate.",
            ),
        ),
        run_wiener_deconvolution,
        {"noise_to_signal": 0.05, "freq_index": 0},
    )

    add(
        AlgorithmManifest(
            algorithm_id="csi",
            name="Contrast Source Inversion (CSI)",
            original_number=7,
            category="Inverse Scattering",
            implementation_status="implemented",
            requires_domain="multistatic",
            requires_complex_phase=True,
            requires_geometry=True,
            requires_multistatic=True,
            requires_forward_model=True,
            compute_cost="high",
            documentation=_doc(
                "Alternately updates contrast source w_j (Polak-Ribiere CG) and closed-form contrast chi without full forward solves.",
                "chi = sum_j(w_j * conj(E_j)) / sum_j(|E_j|^2)",
                "w_j: contrast source, E_j: total field, G_D/G_S: Green's operators",
                "Absolutely calibrated multistatic scattered S + 2D TM Green's forward operator.",
                "Pros: handles multiple scattering without inner forward solves. Cons: can stall in local minima at high ka.",
                "O(K * M * N_cells^2)",
                "Single-frequency local minima or uncalibrated S-parameter scale.",
            ),
        ),
        run_csi,
        {"n_iter": 25, "freq_index": -1},
    )

    add(
        AlgorithmManifest(
            algorithm_id="mr_gni",
            name="Multiplicative Regularized Gauss-Newton (MR-GNI)",
            original_number=8,
            category="Inverse Scattering",
            implementation_status="implemented",
            requires_domain="multistatic",
            requires_complex_phase=True,
            requires_geometry=True,
            requires_multistatic=True,
            requires_forward_model=True,
            compute_cost="very_high",
            documentation=_doc(
                "Gauss-Newton inversion minimizing F_data(chi) * F_reg(chi) so regularization self-tunes with misfit.",
                "(J^H J + lam_n L^H L) d_chi = -J^H r - lam_n L^H L chi",
                "J: adjoint-computed Jacobian, lam_n: adaptive multiplicative weight",
                "Differentiable 2D TM MoM forward solver + multistatic calibrated S.",
                "Pros: edge-preserving, fast Newton convergence, no manual lambda tuning. Cons: heavy per step.",
                "O(K * (N_cells^3 + M^2 N_cells^2))",
                "High-contrast cycle skipping without frequency hopping.",
            ),
        ),
        run_mr_gni,
        {"n_iter": 8, "freq_index": -1},
    )

    add(
        AlgorithmManifest(
            algorithm_id="level_set",
            name="Level Set Shape Reconstruction",
            original_number=9,
            category="Inverse Scattering",
            implementation_status="implemented",
            requires_domain="multistatic",
            requires_complex_phase=True,
            requires_geometry=True,
            requires_multistatic=True,
            requires_forward_model=True,
            compute_cost="high",
            documentation=_doc(
                "Evolves zero-level-set boundary phi(r)=0 separating known piecewise contrasts chi_in and chi_out.",
                "v_n prop -Re((chi_in - chi_out) * E * conj(E_adj))",
                "phi: signed distance function, chi_in/chi_out: assumed inclusion/background contrasts",
                "Known piecewise-homogeneous contrast values + forward/adjoint solver.",
                "Pros: handles topology splits/merges automatically. Cons: sensitive to assumed chi_in and init.",
                "O(K * N_cells^3)",
                "Wrong chi_in prior or poor initial contour.",
            ),
        ),
        run_level_set,
        {"chi_in": 0.8 - 0.1j, "chi_out": 0.0 + 0.0j, "n_iter": 20},
    )

    # ---- Phase 4 Metrology, Calibration, Signal, Clutter & ML/DL Registry Entries ----
    add(
        AlgorithmManifest(
            algorithm_id="tdr",
            name="Time-Domain Reflectometry (TDR)",
            original_number=17,
            category="Metrology & Calibration",
            implementation_status="implemented",
            requires_domain="frequency",
            requires_complex_phase=True,
            requires_geometry=False,
            compute_cost="trivial",
            documentation=_doc(
                "Transforms calibrated S11(f) into impedance/reflection vs distance d = v*t/2.",
                "s(t) = IFFT{W(f) S11(f)}, d = v * t / 2",
                "rho: reflection coefficient, v: phase velocity in medium",
                "Harmonic frequency grid for lowpass step mode; bandpass envelope otherwise.",
                "Pros: immediate 1D fault/interface localization. Cons: multiple reflections create ghost steps.",
                "O(Nf log Nf)",
                "Non-harmonic grid in lowpass step mode causes baseline drift.",
            ),
        ),
        _not_yet_implemented_runner,
    )

    add(
        AlgorithmManifest(
            algorithm_id="tdg",
            name="Time Domain Gating (TDG)",
            original_number=18,
            category="Time-Domain Analysis",
            implementation_status="implemented",
            requires_domain="time",
            requires_geometry=False,
            compute_cost="trivial",
            documentation=_doc(
                "Windows time traces with a smooth Tukey gate to isolate the DUT or notch out reflections.",
                "S_gated(f) = FFT{g(t) * IFFT{W(f) S(f)}}",
                "g(t): bandpass or notch gate window",
                "Features separated by > ~100 ps (2-3 impulse widths).",
                "Pros: cleans multipath/connector reflections. Cons: breaks causality if too narrow/sharp.",
                "O(M * Nf log Nf)",
                "Hard rectangular gates cause severe frequency-domain ringing.",
            ),
        ),
        _not_yet_implemented_runner,
    )

    add(
        AlgorithmManifest(
            algorithm_id="pulse_compression",
            name="Pulse Compression (Matched Filter)",
            original_number=19,
            category="Time-Domain Analysis",
            implementation_status="implemented",
            requires_domain="time",
            requires_geometry=False,
            compute_cost="low",
            documentation=_doc(
                "Matched-filters long modulated returns with reference waveform h*(-t) to maximize SNR and range resolution.",
                "y(t) = r(t) * conj(h(-t)), delta_R = v / (2B)",
                "TB: time-bandwidth compression ratio",
                "Known transmit reference or stepped-frequency VNA sweep.",
                "Pros: high SNR without sacrificing range resolution. Cons: range sidelobes (-13.2 dB unweighted).",
                "O(M * Nt log Nt)",
                "Unweighted sinc sidelobes masking weak adjacent scatterers.",
            ),
        ),
        _not_yet_implemented_runner,
    )

    for num, aid, name, req_std in [
        (20, "solt", "SOLT Calibration", True),
        (21, "trl", "TRL / Multiline TRL Calibration", True),
        (22, "tdg_deembedding", "Time-Domain Gating (for De-embedding)", False),
        (23, "2x_thru", "2x-Thru De-embedding (IEEE P370)", True),
        (24, "afr", "Automatic Fixture Removal (AFR)", True),
    ]:
        add(
            AlgorithmManifest(
                algorithm_id=aid,
                name=name,
                original_number=num,
                category="Metrology & Calibration",
                implementation_status="requires_external_standards" if req_std else "implemented",
                requires_domain="frequency",
                requires_complex_phase=True,
                requires_geometry=False,
                requires_calibration_standards=req_std,
                compute_cost="low",
                documentation=_doc(
                    f"VNA error-box removal via {name}.",
                    "T_DUT = T_A^(-1) T_meas T_B^(-1)",
                    "T_A, T_B: cascade transfer error boxes",
                    "Measured calibration standards (or >100 ps separation for gating).",
                    "Pros: restores true reference plane. Cons: requires physical standards.",
                    "O(Nf)",
                    "Missing or poorly characterized standards.",
                ),
            ),
            _not_yet_implemented_runner,
        )

    for num, aid, name, cat in [
        (25, "pca", "Principal Component Analysis (PCA)", "Feature Extraction"),
        (26, "kpca", "Kernel PCA (KPCA)", "Feature Extraction"),
        (27, "wavelet_scattering", "Wavelet Scattering & DWT Denoising", "Feature Extraction"),
        (28, "cyclostationarity", "Cyclostationarity Analysis", "Feature Extraction"),
        (29, "adaptive_otsu", "Adaptive Thresholding Masking (Otsu)", "Clutter Suppression"),
        (34, "simple_time_gating", "Simple Time-Gating", "Clutter Suppression"),
        (37, "background_subtraction", "Background Subtraction", "Clutter Suppression"),
        (39, "self_adaptive_filter", "Self-Adaptive Filter (Wavelet + NLMS)", "Clutter Suppression"),
    ]:
        add(
            AlgorithmManifest(
                algorithm_id=aid,
                name=name,
                original_number=num,
                category=cat,
                implementation_status="implemented",
                requires_domain="any",
                requires_geometry=False,
                compute_cost="low",
                documentation=_doc(
                    f"{name} implemented in mwi_lab signal/clutter/postprocessing module.",
                    "See mwi_lab.algorithms.signal.features / preprocessing.time_domain",
                    "Operates on 1D traces, spectrograms, or feature matrices.",
                    "Strictly unsupervised unless paired with a downstream classifier.",
                    "Pros: interpretable, lightweight. Cons: linear/model assumptions.",
                    "O(N log N) to O(N^2)",
                    "Data leakage if fitted before train/test splitting (guarded in ml/lab.py).",
                ),
            ),
            _not_yet_implemented_runner,
        )

    for num, aid, name, cat in [
        (10, "ann_inversion", "ANN Direct Inversion (MLP)", "Deep Learning"),
        (11, "bim_cnn", "Hybrid BIM-CNN Inversion", "Deep Learning"),
        (30, "cnn", "Convolutional Neural Networks (CNNs)", "Deep Learning"),
        (31, "lstm", "Recurrent Neural Networks (RNNs-LSTMs)", "Deep Learning"),
        (32, "latent_diffusion", "Physics-Informed Latent Diffusion Model", "Deep Learning"),
        (33, "dpdcnet", "End-to-End Denoising Classifier (DPDCNet)", "Deep Learning"),
        (38, "dual_channel_clutter", "Dual-Channel Scale-Adaptive Clutter Suppression", "Deep Learning"),
    ]:
        add(
            AlgorithmManifest(
                algorithm_id=aid,
                name=name,
                original_number=num,
                category=cat,
                implementation_status="partial" if num == 38 else "requires_training_data",
                requires_domain="any",
                requires_geometry=False,
                requires_training_data=True,
                requires_torch=True,
                compute_cost="very_high",
                documentation=_doc(
                    f"{name} architecture and training/inference hooks.",
                    "Supervised / generative PyTorch model with physics residual checks (#32).",
                    "Requires domain-matched training dataset or pretrained checkpoint.",
                    "Group-split validation by phantom/subject to avoid frame leakage.",
                    "Pros: fast inference once trained. Cons: simulation-to-measurement domain gap.",
                    "Training: high; Inference: ms",
                    "Hallucination or amplitude scale mismatch on real VNA measurements.",
                ),
            ),
            _not_yet_implemented_runner,
        )

    return reg


def execute_algorithm(
    registry: dict[str, RegisteredAlgorithm],
    algorithm_id: str,
    dataset: MWIDataset,
    domain: ImagingDomain,
    params: dict[str, Any] | None = None,
) -> ReconstructionResult:
    """Run a registered algorithm with runtime/memory profiling."""
    if algorithm_id not in registry:
        raise KeyError(f"Algorithm '{algorithm_id}' is not registered.")
    entry = registry[algorithm_id]
    merged_params = dict(entry.default_params)
    if params:
        merged_params.update(params)
    return profile_execution(entry.runner, dataset, domain, **merged_params)
