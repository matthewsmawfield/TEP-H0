# TEP-H0 Analysis Pipeline

Entry point for reproducing the audited results in Paper 11: *Paper 11: The Cepheid Bias: Resolving the Hubble Tension*.

## Quick Start

```bash
cd Temporal\ Equivalence\ Principle/TEP-H0
python3 scripts/run_pipeline.py
```

This executes the full pipeline and populates `results/figures/` and `results/outputs/` with fresh data.

## Pipeline Steps

| Step | Script | Description |
|------|--------|-------------|
| 00 | `step_00_sigma_catalog.py` | Build and validate the velocity-dispersion compilation from literature and catalog sources. |
| 01 | `step_01_data_ingestion.py` | Downloads SH0ES/Pantheon+ data, reconstructs catalogs, matches hosts. |
| 02 | `step_02_aperture_correction.py` | Fetches RC3 metadata and applies aperture normalization to velocity dispersions. |
| 03 | `step_03_stratification.py` | Calculates descriptive host-level H₀-equivalent values and stratification summaries. |
| 04 | `step_04_tep_correction.py` | Historical in-sample residual-flattening diagnostic; not the primary inference. |
| 05 | `step_05_prespecified_predictions.py` | Generates the conditional Cepheid-allocation prediction grid from Step 39. |
| 06 | `step_06_shear_suppression_viz.py` | Generates shear-suppression visualization. |
| 07 | `step_07_aperture_sensitivity.py` | Tests stability against aperture size and correction parameters. |
| 08 | `step_08_robustness_checks.py` | Jackknife, Bootstrap, and Peculiar Velocity Monte Carlo tests. |
| 09 | `step_09_hierarchical_sigma.py` | Hierarchical measurement-error model for σ (method-specific bias & scatter; ODR slope). |
| 10 | `step_10_m31_analysis.py` | Analyzes Inner vs Outer Cepheids in M31 (ground-based). |
| 11 | `step_11_m31_radial_suppression.py` | Continuous and step-function radial suppression models. |
| 12 | `step_12_multivariate_analysis.py` | Controls for Age, Dust, and Stellar Mass confounds. |
| 13 | `step_13_enhanced_robustness.py` | Enhanced robustness tests. |
| 14 | `step_14_lmc_replication.py` | Replicates differential analysis in LMC (null control). |
| 15 | `step_15_trgb_comparison.py` | TRGB differential-insensitivity analysis. |
| 16 | `step_16_trgb_reanalysis.py` | TRGB differential-insensitivity reanalysis. |
| 17 | `step_17_host_mass_residual.py` | Host-mass residual test: isolates TEP-specific signal from shared systematics (Cepheid vs TRGB). |
| 18 | `step_18_regressor_audit.py` | Primary TEP regressor audit: compares σ, σ², S_local·σ², S_total·σ², confounds, and null controls. |
| 19 | `step_19_group_env_models.py` | Group environment model comparison: tests whether N_mb is a confound or a TEP screening mechanism. |
| 20 | `step_20_joint_indicator_model.py` | Weighted 16-host Cepheid+TRGB differential endpoint diagnostic. |
| 21 | `step_21_stratified_validation.py` | Small-sample physical-regime transfer diagnostics. |
| 22 | `step_22_exact_sigma_ref.py` | Exact anchor-leverage σ_ref reconstruction from multiple weighting schemes. |
| 23 | `step_23_sn_residual_test.py` | SN Ia downstream residual test: does TEP correction remove σ dependence in corrected H0? |
| 24 | `step_24_synthetic_injection.py` | Synthetic signal injection and recovery test. |
| 25 | `step_25_leave_one_out.py` | Leave-One-Out influence analysis. |
| 26 | `step_26_m31_phat_analysis.py` | High-resolution HST analysis of M31 Cepheids (PHAT). |
| 27 | `step_27_anchor_stratification.py` | Tests for TEP effects in geometric anchors (MW, LMC, NGC 4258). |
| 28 | `step_28_local_gravity_closure.py` | Exclusion record: no PPN closure is derived from the host coefficient. |
| 29 | `step_29_cross_channel.py` | Exclusion record: no supported pulsar cross-channel prior exists here. |
| 30 | `step_30_cosmology_inference.py` | Historical exploratory template; excluded from the authoritative pipeline. |
| 31 | `step_31_final_synthesis.py` | Retired narrative generator; manuscript prose comes from site HTML components. |
| 32 | `step_32_comprehensive_audit.py` | Compatibility wrapper around the current pipeline audit. |
| 34 | `step_34_full_ladder_likelihood.py` | Raw SH0ES matrix fit and row-level injection tests. |
| 36 (standalone) | `step_36_apparent_hubble_environment_likelihood.py` | Apparent-Hubble environment likelihood; run standalone, not called by `run_pipeline.py`. Shares the numeric prefix 36 with the blinded-TRGB step below for historical reasons; the two are distinct analyses with distinct output JSONs, and the prefix is retained because published manuscript and test references cite the blinded-TRGB output by its `step_36_` filename. |
| 36 | `step_36_blinded_trgb_2026_and_dr4_cepheids.py` | Blinded HST/ACS TRGB cross-check, exact leave-one-out audit, SH0ES covariance-aware GLS sensitivity, and Gaia DR4 Cepheid ABL local-anchor test. Executed after Step 45 in the canonical run because it consumes the exported host-modulus covariance. |
| 39 | `step_39_environment_slope_decomposition.py` | Primary endpoint likelihood, profile/LRT, permutation, bootstrap, and LOHO. |
| 40 | `step_40_flow_sky_controls.py` | Redshift, dipole, full quadrupole, and constrained-permutation controls. |
| 44 | `step_44_joint_distance_redshift_likelihood.py` | Joint multi-block distance-redshift likelihood supplying the primary cosmological H0 estimator and channel-closure variants. |
| 45 | `step_45_full_ladder_h0_propagation.py` | Conditional full-ladder projection and exact reference-gauge audit. |
| 47 | `step_47_anchor_double_counting_audit.py` | Cepheid-row ownership and anchor-prior audit. |
| 49 | `step_49_independent_kappa_estimation.py` | Exclusion record: published H0 summaries are not an independent kappa estimate. |
| 50 | `step_50_unified_joint_likelihood.py` | Diagnostic-only historical summary; excluded for gauge failure. |
| 51 | `step_51_recent_velocity_sensitivity.py` | Sensitivity of the endpoint inference to recent-velocity choices. |
| 52 | `step_52_bounded_response_comparison.py` | Bounded-response model comparison (LOO-CV), κP×κZ disentanglement, injection validation. |
| 53 | `step_53_within_host_structure_battery.py` | Within-host period-structure discriminating battery: PL-shape controls, modulator discrimination, per-host slopes, host-assignment permutation. |
| 54 | `step_54_ned_tracer_provenance.py` | Scaffold for NED redshift-tracer provenance compilation (optional). WARNING: tracer classes are currently simulated placeholders (`np.random.choice`), not real NED classifications — outputs must not be cited as provenance (issue 11-4). |
| 55 | `step_55_within_host_plz_decomposition.py` | Within-host demeaned PLZ decomposition: separates the conventional per-Cepheid period–metallicity interaction from the environment-coupled metallicity term; per-host Z-slope ordering on X_i. |
| 61 | `step_61_nested_kappa.py` | Nested clock-ratio bound on the raw conformal channel: q = r_spec/r_Cep under three reference-clock conventions, showing the clock channel contributes |κ| ≲ 1 mag — the measured κ_Cep is a response-sector coefficient, not a clock-ratio artifact. |
| 64 | `step_64_inclination_proxy_audit.py` | Inclination-aware audit of the V_rot proxy: HyperLEDA inclination error propagation, EIV κ estimate with injection-based bias calibration, low-inclination robustness cuts (NGC 976 lever-arm test), and a K-band Tully–Fisher hybrid proxy for hosts below i = 45°. |
| 65 | `step_65_hfsn_environment_contrast.py` | Hubble-flow SN environment contrast: common-mode clock response propagation to H0 through the calibrator–HF host environment difference, with bootstrap map propagation and alternative (robust/quadratic/rank) transfer-map checks. |
| 66 | `step_66_combined_evidence.py` | Cross-channel combined-evidence Stouffer combination over the four independent-noise primary channels (Γ_X, κ_P, κ_Z, Cepheid–TRGB differential) with explicit fitted-correlation handling, shared-correlation sensitivity analysis, and a ρ_crit scan locating the shared-correlation level at which the combination falls below 2σ. |
| 67 | `step_67_validation_battery.py` | Robustness battery: leave-one-host-out predictive validation (held-out log-likelihood, model-vs-null wins, predicted-vs-observed residual concordance), σ_* source jackknife (direct-measurement subset, proxy-median surrogate null, leave-one-bibcode-out), and an anchor-weight simplex sweep quantifying the gauge-level insensitivity of all headline estimators. |
| 33 | `step_33_stellar_validation.py` | MESA/RSP/GYRE stellar-structure validation (optional, post-pipeline). |

## Options

```bash
python3 scripts/run_pipeline.py --skip-sigma-step      # Skip sigma catalog rebuild
python3 scripts/run_pipeline.py --rebuild-sigma        # Force rebuild sigma catalog
python3 scripts/run_pipeline.py --use-lit-overrides    # Use literature overrides
python3 scripts/run_pipeline.py --skip-audit           # Skip post-run audit
python3 scripts/run_pipeline.py --run-stellar-validation  # Run Step 13
```

## Folder Structure

```
scripts/
  run_pipeline.py          # Master orchestrator for authoritative results
  steps/                   # Formal pipeline steps (numbered, ordered, reproducible)
    step_0_sigma_catalog.py
    step_1_data_ingestion.py
    ...
    step_15_hierarchical_sigma.py
  utils/                   # Shared utilities (tep_correction, logger, plot_style, etc.)
  diagnostics/             # Post-hoc diagnostic scripts (NOT part of reproducible pipeline)
    analyze_redshift_cuts.py
    check_astrophysical_bias.py
    check_n4258_density.py
    ...
```

**Rule:** Every number quoted in the manuscript must trace to a current output
produced by the authoritative path in `scripts/run_pipeline.py`. Steps 28--31
and 50 are excluded from that path. The `diagnostics/` folder is exploratory.

## Audit

After running the pipeline, validate internal consistency:

```bash
python3 scripts/utils/pipeline_audit.py
```

## Outputs

- `results/figures/` — PNG figures referenced in the manuscript.
- `results/outputs/` — JSON/CSV tables (TEP correction, robustness, multivariate, etc.).
- `logs/` — Step-by-step execution logs.
