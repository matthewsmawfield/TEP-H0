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
