# Algorithm implementation batches (state file — tick `[x]` when done)

Audit done 2026-12-19: **all 43 report cards are NOT implemented** (no `proposed_algorithm_id` exists in `src/`).
Paths are relative to `src/mwi_lab/algorithms/`. `NEW` = create file; `PATCH` = edit the existing file; `PROMOTE` = turn a `KIND="unavailable"` placeholder into a runnable plugin (keep its `algorithm_id`, put the card id in `documentation["aliases"]`).
Card for each id: `docs/algo_cards/<id>.yaml`. Contract: `docs/algo_cards/CONTRACT.md`.
`X*` = extra patches to existing algorithms that the report's audit table (section 1.1) asked for but gave no card. Their spec is the line itself.

## 00 Taxonomy (do first, no cards)
- [x] T0 `_core/spec.py`: add LANES `multistatic_K_pair`, `multistatic_K_stack`, `array_geometry_spec`; ROLES `detection` (order 5), `data_quality` (1), `experiment_design` (0); OUTPUT_KINDS `detection_report`, `uncertainty_map`, `quality_report`. Use a short label, a hex colour and a one-line description, matching the existing style.
- [x] T1 create packages `detection/ uncertainty/ temporal/ design/ quality/`, each with an `__init__.py` holding a one-line docstring, and append them to `registry.PLUGIN_PACKAGES`.
- [x] T2 cards use roles like `"NEW:detection"` → write `role="detection"`; `category="NEW:Detection & Decision"` → `category="Detection & Decision"`.

## 01 Time-domain beamformers (S)
- [x] pci_coherence_weighting → NEW `time_domain/pci_coherence.py` (reuse the delay helpers; leave cf_das untouched)
- [x] ds_dmas_cf → NEW `time_domain/ds_dmas_cf.py` (O(M) identity; leave dmas.py as the reference)
- [x] eibmv_rcb_auto → NEW `time_domain/eibmv_rcb.py` (read `time_domain/robust_capon.py` for the covariance/windowing code and copy only what you need)

## 02 Lambda + regularized inverse (S/M)
- [x] tikhonov_auto_lambda_suite → PATCH `_core/regularization.py`: add `"upre"` to `LAMBDA_RULES` plus its branch in `choose_lambda` (needs noise_level). L-curve, GCV and discrepancy already exist. born_tikhonov/tsvd pick it up via `LAMBDA_RULES`.
- [x] sbl_bayesian_inversion → NEW `regularized_inverse/sbl.py`
- [x] cs_freq_subsample_l1 → NEW `regularized_inverse/cs_freq_l1.py`

## 03 Preprocess / post / detection (S)
- [x] skin_artifact_removal_har → NEW `preprocessing/har_skin_removal.py` (KIND transform)
- [x] richardson_lucy_clean → NEW `postprocessing/richardson_lucy_clean.py`
- [x] cfar_2d_ca_os → NEW `detection/cfar_2d.py` (expose a pure fn `cfar_mask(img2d, variant, p_fa, guard, ref, k_frac)` for reuse)
- [x] clutter_adaptive_np_threshold → NEW `detection/np_threshold.py`

## 04 Data quality + calibration (S/M)
- [ ] sparam_physicality_audit → NEW `quality/sparam_audit.py` (KIND analysis, returns a dict)
- [ ] vna_calibration_suite_skrf → PROMOTE `calibration/solt.py`, `trl.py`, `two_x_thru.py`, `afr.py` to KIND transform calling `mwi_lab.preprocessing.calibration.apply_*` (standards come from `ds.calibration_info`/`ds.metadata`; raise a ValueError naming the missing key)
- [ ] antenna_phase_center_comp → NEW `calibration/phase_center_comp.py`
- [ ] insitu_mutual_coupling_cal → NEW `calibration/mutual_coupling_cal.py`

## 05 Multistatic subspace + features (S/M)
- [ ] mf_tr_music_dort → PATCH `multistatic/tr_music.py`: add `rank_rule` choice (`energy` default | `mdl` | `aic`) and `combine` choice (`incoherent` default | `dort`). Keep the current output when defaults are used.
- [ ] lsm_factorization → NEW `multistatic/lsm_factorization.py` (expose `lsm_indicator(ds, domain, ...) -> [P]` for X1)
- [ ] glrt_multistatic_detector → NEW `detection/glrt_multistatic.py`
- [ ] riemannian_covariance_tangent_space → NEW `features/riemannian_tangent.py` (numpy/scipy logm; pyriemann optional)

## 06 Nonlinear core (M)
- [ ] dbim → NEW `nonlinear_inverse/dbim.py` (expose `dbim_solve(ds, domain, reg="tikhonov"|"twist", ...)`; reuse `extract_data_and_operator`; read `nonlinear_inverse/mr_gni.py` only for operator usage)
- [ ] dbim_twist → NEW `nonlinear_inverse/dbim_twist.py` (thin wrapper over `dbim_solve(reg="twist")` + its TwIST params)
- [ ] mf_mr_csi → NEW `nonlinear_inverse/mf_mr_csi.py` (read `nonlinear_inverse/csi.py` and extend: frequency hopping + multiplicative regularizer)

## 07 More quantitative solvers (M)
- [ ] fft_som → NEW `nonlinear_inverse/fft_som.py`
- [ ] lp_banach_inversion → NEW `nonlinear_inverse/lp_banach.py`
- [ ] eki_inversion → NEW `uncertainty/eki_inversion.py` (KIND image; the std map goes in metadata)

## 08 UQ + temporal (S) — needs 06
- [ ] laplace_gn_posterior → NEW `uncertainty/laplace_gn_posterior.py`
- [ ] bootstrap_confidence_map → NEW `uncertainty/bootstrap_confidence.py` (wrap any registry algorithm via `registry.execute_algorithm`; param `base_algorithm` str)
- [ ] differential_dbim_csi → NEW `temporal/differential_dbim_csi.py` (baseline S from `ds.metadata["S_ref"]`; reuse `dbim_solve`)
- [ ] coherent_change_detection_svd → NEW `temporal/ccd_svd.py` (stack from `ds.metadata["S_stack"]`)

## 09 Frequency-domain imaging + autofocus (M)
- [ ] nufft_rma → NEW `frequency_domain/nufft_rma.py` (finufft lazy; fall back to scipy griddata + FFT)
- [ ] mist_beamformer → NEW `frequency_domain/mist.py`
- [ ] entropy_pga_autofocus → NEW `preprocessing/entropy_pga_autofocus.py`
- [ ] refracted_ray_beamformer → NEW `time_domain/refracted_ray_das.py`

## 10 3-D + array design (L/M)
- [ ] volumetric_3d_beamformer → NEW `time_domain/volumetric_3d.py` (chunk over pixels; works when `domain.points` has 3 columns)
- [ ] array_design_optimizer → NEW `design/array_design.py` (KIND analysis; inputs from `ds.metadata["candidates"|"freq_grid"|"roi"]`)

## 11 Classical ML (S/M)
- [ ] nested_group_cv_classifier_pipeline → NEW `features/nested_group_cv.py` (sklearn GroupKFold nested; reuse `ml.lab.run_supervised_classifier` where it fits)
- [ ] physics_guided_synthetic_augmentation → NEW `learned/synthetic_augmentation.py` (KIND transform; use the existing 2-D MoM forward solver, which you can find with `grep -rl "class Forward2DTMOperator" src`)
- [ ] sim_to_real_domain_adaptation → NEW `learned/domain_adaptation.py` (CORAL/MMD in numpy)

## 12 Torch plugins (M) — lazy torch via `ml.lab.require_torch()`
- [ ] dcs_bps_unet_inversion → PROMOTE `learned/bim_cnn.py`
- [ ] deepnis_complex_cnn → PROMOTE `learned/ann_inversion.py`
- [ ] complex_valued_cnn_classifier → PROMOTE `learned/cnn.py`
- [ ] dip_mom_untrained_inversion → NEW `learned/dip_mom.py`

## 13 Heavy torch (L)
- [ ] unrolled_som_cie_net → NEW `learned/unrolled_som_cie.py`
- [ ] pinn_helmholtz_2d_inverse → NEW `learned/pinn_helmholtz.py`

## 14 Extra patches to existing algorithms (from the audit table) — needs 02, 03, 05
- [ ] X1 `nonlinear_inverse/level_set.py`: add `init` choice (`manual` default | `lsm`); `lsm` thresholds `lsm_indicator` at Otsu to seed the contour.
- [ ] X2 `preprocessing/simple_time_gating.py`: make sure `shape` offers `tukey` and `hann` (soft edges against Gibbs ringing); add `taper_frac` float (0.25).
- [ ] X3 `postprocessing/adaptive_otsu.py`: add `pre_cfar` bool (False); when True, apply `detection.cfar_2d.cfar_mask` before Otsu.
- [ ] X4 `regularized_inverse/wiener_deconvolution.py`: add `nsr_rule` choice (`manual` default | `gcv` | `upre`) that picks the NSR via `choose_lambda` on the same system.
- [ ] X5 `time_domain/mvdr.py`: add `loading_rule` choice (`fixed` default | `ledoit_wolf`) using a shrinkage estimate of the diagonal loading.
- [ ] X6 docs-only: append the report's verdict to `documentation["failure_modes"]` for `rytov`, `cyclostationarity` (scope: temporal/vital-signs only), `lstm`, `latent_diffusion`, `dpdcnet`, `dual_channel_clutter`, and `dmas` ("naive O(M^2); prefer ds_dmas_cf"). One sentence each; no code changes.
