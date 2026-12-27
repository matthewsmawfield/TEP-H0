"""Regression tests for TEP-H0 #103 hierarchical latent-variable EIV propagation."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = BASE_DIR / "results" / "outputs"


def test_hosts_processed_carries_sigma_uncertainty_and_provenance():
    df = pd.read_csv(BASE_DIR / "data" / "processed" / "hosts_processed.csv")
    for col in ("sigma_err_kms", "sigma_method", "sigma_traceability", "sigma_source_bibcode"):
        assert col in df.columns, f"Missing {col} in hosts_processed.csv"
    assert df["sigma_err_kms"].notna().all(), "Every processed host must have sigma_err_kms"
    assert (df["sigma_err_kms"] > 0).all()
    methods = set(df["sigma_method"].dropna().unique())
    assert "stellar absorption" in methods
    assert "HI linewidth proxy" in methods


def test_step_09_injection_recovery_eliminates_attenuation():
    d = json.loads((OUT_DIR / "step_09_hierarchical_sigma_measurement_model.json").read_text())
    assert d["hosts_processed_has_error_columns"] is True
    hlm = d["hierarchical_latent_model"]
    assert hlm["n_hosts_frac_err_gt_20pct"] == 6
    inj = hlm["injection_recovery"]["cases"]
    # Exact regressor suffers downward attenuation bias (<0.85), while EIV recovers unbiased (~1.0)
    c4 = inj["gamma_4.0e+07"]
    assert c4["exact_recovery_ratio"] < 0.85
    assert 0.88 <= c4["eiv_recovery_ratio"] <= 1.15
    c2 = inj["gamma_2.0e+07"]
    assert c2["exact_recovery_ratio"] < 0.85
    assert 0.85 <= c2["eiv_recovery_ratio"] <= 1.15


def test_step_39_41_52_62_65_66_eiv_outputs_present_and_consistent():
    s39 = json.loads((OUT_DIR / "step_39_eiv_sensitivity.json").read_text())
    c250 = s39["canonical_sv250"]
    assert c250["Gamma_X"] > 3.0e7
    assert c250["Gamma_X_lrt_sig"] > 2.0
    assert c250["Gamma_X_profile_low"] < c250["Gamma_X"] < c250["Gamma_X_profile_high"]

    s41 = json.loads((OUT_DIR / "step_41_external_distance_breakers.json").read_text())
    assert "differential_kappa_eiv" in s41
    assert s41["differential_kappa_eiv"]["kappa_Cep"] > 0

    s52 = json.loads((OUT_DIR / "step_52_bounded_response_comparison.json").read_text())
    assert "eiv_bounded_response_sv250" in s52
    assert "kappaP_kappaZ_eiv" in s52
    assert s52["eiv_bounded_response_sv250"]["sA_sigma"]["delta_2logL_vs_null"] > s52["eiv_bounded_response_sv250"]["linear_X"]["delta_2logL_vs_null"]

    s62 = json.loads((OUT_DIR / "step_62_q_structure_derivation.json").read_text())
    eiv62 = s62["part_B_eiv_carrier_discrimination"]
    # Derived P2 carrier beats logP and logP2 in both anchor conventions under EIV
    for aconv in ("anchor_screened_physical", "anchor_reference_zero"):
        d_p2 = [r for r in eiv62 if r["anchor_convention"] == aconv and r["model"] == "P2_alone"][0]["delta_2logL_vs_null"]
        d_lp = [r for r in eiv62 if r["anchor_convention"] == aconv and r["model"] == "logP_alone"][0]["delta_2logL_vs_null"]
        d_lp2 = [r for r in eiv62 if r["anchor_convention"] == aconv and r["model"] == "logP2_alone"][0]["delta_2logL_vs_null"]
        assert d_p2 > d_lp and d_p2 > d_lp2

    s65 = json.loads((OUT_DIR / "step_65_hfsn_environment_contrast.json").read_text())
    assert s65["eiv_propagated"]["delta_X_mean"] < 0

    s66 = json.loads((OUT_DIR / "step_66_combined_evidence.json").read_text())
    assert s66["eiv_n_primary_in_predicted_direction"] == 4
    assert s66["headline_eiv"]["Z"] > 2.5
    assert s66["headline_eiv"]["Z_derived_carrier"] > 3.0


def test_step36_trgb_covariance_and_leave_one_out_audit():
    d = json.loads((OUT_DIR / "step_36_blinded_trgb_2026_and_dr4_cepheids.json").read_text())
    trgb = d["blinded_hst_trgb_2026"]
    assert trgb["h0_comparison"]["blinded_trgb_2026_h0_kms_mpc"] == 68.65
    assert trgb["h0_comparison"]["tep_e11_multiblock_h0_kms_mpc"] == 68.69
    shared = trgb["shared_15_host_differential"]
    cov = shared["covariance_sensitivity"]["shoes_full_covariance_plus_trgb_diagonal"]
    assert abs(cov["weighted_mean_all"]["weighted_mean_mag"] - 0.052040671071070355) < 1e-12
    assert abs(cov["weighted_mean_all"]["weighted_se_mag"] - 0.02909119310900571) < 1e-12
    assert abs(cov["sigma_star"]["slope_mmag_per_100kms"] - 138.65777319307182) < 1e-9
    assert abs(cov["nested_potential_exploratory"]["slope_mmag_per_100kms"] - 101.95288866904168) < 1e-9
    assert shared["inner_sigma_star_leave_one_out"]["n_positive_pearson"] == 15
    assert shared["inner_sigma_star_leave_one_out"]["pearson_p_max"] < 0.07
    assert shared["rule22_nested_potential_correlation"]["status"].startswith("exploratory")
    assert shared["rule22_nested_leave_one_out"]["n_positive_pearson"] == 15
    # Verify 11-field-host excision, full-cov 15-host chi^2, shared TRGB ZP sys, and dynamic pivot
    f11 = shared["field_11_host_excision"]
    assert f11["n_field_hosts"] == 11
    assert abs(f11["pearson_r"] - 0.65187088) < 1e-5
    assert abs(f11["spearman_rho"] - 0.68337307) < 1e-5
    chi2_fc = shared["model_chi2_comparison_15_hosts"]["shoes_full_covariance_plus_trgb_diagonal"]
    assert chi2_fc["frozen_tep_kappa0_step63_unscreened_chi2"] < chi2_fc["fitted_constant_chi2"] < chi2_fc["zero_null_chi2"]
    cov_zp = shared["covariance_sensitivity"]["shoes_full_covariance_plus_trgb_diagonal_and_zp_sys"]
    assert abs(cov_zp["sigma_star"]["slope_mmag_per_100kms"] - cov["sigma_star"]["slope_mmag_per_100kms"]) < 1e-9
    dcep = d["gaia_dr4_milky_way_cepheids_abl"]["classes"]["dcep_fundamental"]
    assert abs(dcep["kappa_pred_10d_pivot_mag_from_step63"] - 13930.408) < 1.0


def test_step63_signed_closure_and_five_bin_profile():
    d = json.loads((OUT_DIR / "step_63_unified_response_closure.json").read_text())
    comp = d["kappa_composition"]
    assert comp["delta_kappaU_at_pivot_mag"] < 0
    assert abs(comp["kappa_pred_at_pivot_mag"] - 13930.408) < 1.0
    assert abs(comp["lambda0_rho_T_median_g_cm3"] - 0.23288) < 1e-3
    fb = d["five_bin_kappa0_profile"]["anchor_screened_physical"]
    assert fb["n_bins"] == 5
    assert abs(fb["bins"][0]["kappa0_6"] - 7.791e5) < 1e3
    assert abs(fb["bins"][4]["kappa0_6"] - (-1.286e5)) < 1e3
    # FWL omitted-variable identity must hold to machine precision
    assert abs(comp["kappa_eff_at_fwl_joint_mag"] - fb["real_data_col0_only_kappa0_mag"]) < 1e-3


def test_step45_matrix_hierarchy_values_present():
    d = json.loads((OUT_DIR / "step_45_full_ladder_h0_propagation.json").read_text())
    rows = {r["kappa_name"]: r for r in d["matrix_propagation"]}
    endpoint = rows["kappa_endpoint_equiv"]
    assert abs(endpoint["H0"] - 70.4203) < 2e-3
    assert abs(endpoint["H0_err"] - 0.971) < 2e-3
    assert abs(endpoint["tension_planck"] - 2.77) < 0.02
    assert endpoint["n_corrected_rows"] > 3000
