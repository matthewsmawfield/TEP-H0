#!/usr/bin/env python3
"""
step_66_combined_evidence.py

Cross-channel combined-evidence quantification.

No single H0 channel reaches 3 sigma, but several channels that draw on
independent noise sources all return the TEP direction.  This step computes
the honest joint significance with explicit independence assumptions and a
sensitivity analysis over inter-channel correlations:

Primary channel set (independent noise sources):
  1. velocity_endpoint (step_39): Gamma_X, redshift-distance residuals.
     Noise: peculiar velocities + redshift scatter.
  2. within_host_period (step_52): kappa_P in the joint kappa_P + kappa_Z
     fit, period-coupled structure in the SH0ES design matrix. Noise:
     Cepheid photometric residuals.
  3. within_host_metallicity (step_52): kappa_Z, fitted jointly with
     kappa_P (fit correlation -0.15 carried explicitly).
  4. trgb_differential (step_41): Cepheid - TRGB distance-scale
     differential. Noise: TRGB photometry, shares host set and anchors
     with (1).

Derived-carrier variant (theory-predicted period structure):
  2b. within_host_period_kappaP2 (step_62): the derived inverse-density
     carrier X*(P/10d)^2, which the stellar-structure argument selects
     over the ad hoc X*logP form at equal parameter count; fitted jointly
     with kappa_Z in the same design-matrix configuration (fitted
     kappa_P2-kappa_Z correlation carried explicitly).
  3b. within_host_metallicity_kappaZ_P2fit (step_62): the metallicity
     term refit in the derived-carrier configuration.

Consistency channel (not independent evidence; derived propagation):
  5. hfsn_contrast (step_65): the calibrator-vs-HF environment contrast,
     reported one-sided in the predicted direction.

Combination: Stouffer's Z = sum(z_i w_i) / sqrt(W + 2 sum_{i<j} rho_ij
w_i w_j), with equal weights, two-sided channel p-values converted to z.
Reported at rho = 0 (baseline), and as a sensitivity over a shared
correlation rho_s applied to all non-fitted pairs.

Outputs:
  results/outputs/step_66_combined_evidence.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = BASE_DIR / "results" / "outputs"


def print_status(msg, level="INFO"):
    prefix = {"SECTION": "=" * 60, "INFO": "[INFO]", "SUCCESS": "[SUCCESS]",
              "WARNING": "[WARNING]"}.get(level, "[INFO]")
    if level == "SECTION":
        print(f"\n{prefix}\n{msg}\n{prefix}")
    else:
        print(f"{prefix} {msg}")


def load_channels():
    """Collect (estimate, error, z) per channel from current outputs."""
    ch = []

    # 1. velocity-space endpoint, canonical sigma_v = 250 row
    r39 = json.load(open(OUT_DIR / "step_39_environment_slope_decomposition.json"))
    row = [m for m in r39
           if m.get("sigma_v") == 250 and m.get("sample") == "all_r22_hosts"
           and m.get("z_cut") == 0.0][0]
    ch.append({
        "channel": "velocity_endpoint_GammaX",
        "source": "step_39", "estimate": row["Gamma_X"],
        "error": row["Gamma_X_err"], "z": row["Gamma_X_sig"],
        "independent_noise": "peculiar velocity + redshift residuals",
        "primary": True})

    # 2-3. within-host period and metallicity terms, joint fit,
    # anchor_screened_physical convention
    r52 = json.load(open(OUT_DIR / "step_52_bounded_response_comparison.json"))
    jrow = [r for r in r52["kappaP_kappaZ_disentanglement"]
            if r["model"] == "kappaP_plus_kappaZ"
            and r["anchor_convention"] == "anchor_screened_physical"][0]
    ch.append({
        "channel": "within_host_period_kappaP",
        "source": "step_52", "estimate": jrow["kappaP_6"],
        "error": jrow["kappaP_6_err"], "z": jrow["kappaP_6_sig"],
        "independent_noise": "Cepheid photometric residuals (design matrix)",
        "fit_corr_with": {"within_host_metallicity_kappaZ":
                          jrow["corr_kappaP_kappaZ"]},
        "primary": True})
    ch.append({
        "channel": "within_host_metallicity_kappaZ",
        "source": "step_52", "estimate": jrow["kappaZ_6"],
        "error": jrow["kappaZ_6_err"], "z": jrow["kappaZ_6_sig"],
        "independent_noise": "same fit as kappa_P (corr carried explicitly)",
        "primary": True})

    # 2b-3b. derived-carrier period term and its joint metallicity term,
    # anchor_screened_physical convention (theory-predicted channel)
    r62 = json.load(open(OUT_DIR / "step_62_q_structure_derivation.json"))
    prow = [r for r in r62["part_B_carrier_discrimination"]
            if r["model"] == "P2_plus_kappaZ"
            and r["anchor_convention"] == "anchor_screened_physical"][0]
    ch.append({
        "channel": "within_host_period_kappaP2",
        "source": "step_62", "estimate": prow["kappa_P2_6"],
        "error": prow["kappa_P2_6_err"], "z": prow["kappa_P2_6_sig"],
        "independent_noise": "Cepheid photometric residuals (design matrix)",
        "fit_corr_with": {"within_host_metallicity_kappaZ_P2fit":
                          prow["corr_kappa_P2_6_kappaZ_6"]},
        "primary": False,
        "variant_of": "within_host_period_kappaP",
        "note": "derived inverse-density carrier; supersedes the ad hoc "
                "linear-in-logP placeholder per the Part B carrier "
                "discrimination"})
    ch.append({
        "channel": "within_host_metallicity_kappaZ_P2fit",
        "source": "step_62", "estimate": prow["kappaZ_6"],
        "error": prow["kappaZ_6_err"], "z": prow["kappaZ_6_sig"],
        "independent_noise": "same fit as kappa_P2 (corr carried explicitly)",
        "primary": False,
        "variant_of": "within_host_metallicity_kappaZ"})

    # 4. Cepheid-TRGB differential
    r41 = json.load(open(OUT_DIR / "step_41_external_distance_breakers.json"))
    dk = r41["differential_kappa"]
    ch.append({
        "channel": "cepheid_trgb_differential",
        "source": "step_41", "estimate": dk["kappa_Cep"],
        "error": dk["kappa_Cep_err"], "z": dk["kappa_Cep_sig"],
        "independent_noise": "TRGB photometry; shared anchors/hosts",
        "primary": True})

    # 5. HF-SN contrast (consistency, one-sided)
    r65 = json.load(open(OUT_DIR / "step_65_hfsn_environment_contrast.json"))
    z65 = -r65["delta_X"] / r65["delta_X_err_boot"]  # sign: contrast <0 predicted
    ch.append({
        "channel": "hfsn_environment_contrast",
        "source": "step_65", "estimate": r65["delta_X"],
        "error": r65["delta_X_err_boot"], "z": float(z65),
        "independent_noise": "HF host mass distribution + map bootstrap",
        "primary": False,
        "note": "derived propagation under common-mode response; "
                "one-sided consistency check, not independent evidence"})
    return ch


def load_eiv_channels():
    """Collect uniform hierarchical latent-variable EIV (estimate, error, z) per channel."""
    ch = []

    # 1. velocity-space endpoint EIV, canonical sigma_v = 250
    r39_eiv = json.load(open(OUT_DIR / "step_39_eiv_sensitivity.json"))["canonical_sv250"]
    ch.append({
        "channel": "velocity_endpoint_GammaX",
        "source": "step_39_eiv",
        "estimate": r39_eiv["Gamma_X"],
        "error": r39_eiv["Gamma_X_err"],
        "z": abs(r39_eiv["Gamma_X_lrt_sig"]),
        "z_wald": r39_eiv["Gamma_X_sig_wald"],
        "independent_noise": "peculiar velocity + redshift residuals (marginalized over latent sigma_*)",
        "primary": True,
    })

    # 2-3. within-host period and metallicity EIV, joint fit, anchor_screened_physical
    r52 = json.load(open(OUT_DIR / "step_52_bounded_response_comparison.json"))
    j52 = [r for r in r52["kappaP_kappaZ_eiv"] if r["anchor_convention"] == "anchor_screened_physical"][0]
    ch.append({
        "channel": "within_host_period_kappaP",
        "source": "step_52_eiv",
        "estimate": j52["kappaP_eiv"],
        "error": j52["kappaP_eiv_err"],
        "z": abs(j52["kappaP_eiv_lrt_sig"]),
        "z_wald": j52["kappaP_eiv_wald_sig"],
        "independent_noise": "Cepheid photometric residuals (exact full-covariance EIV marginalization)",
        "fit_corr_with": {"within_host_metallicity_kappaZ": j52["corr_kappaP_kappaZ_eiv"]},
        "primary": True,
    })
    ch.append({
        "channel": "within_host_metallicity_kappaZ",
        "source": "step_52_eiv",
        "estimate": j52["kappaZ_eiv"],
        "error": j52["kappaZ_eiv_err"],
        "z": abs(j52["kappaZ_eiv_lrt_sig"]),
        "z_wald": j52["kappaZ_eiv_wald_sig"],
        "independent_noise": "same EIV fit as kappa_P (corr carried explicitly)",
        "primary": True,
    })

    # 2b-3b. derived-carrier P2 + kappaZ EIV
    r62 = json.load(open(OUT_DIR / "step_62_q_structure_derivation.json"))
    p62 = [
        r for r in r62["part_B_eiv_carrier_discrimination"]
        if r["model"] == "P2_plus_kappaZ" and r["anchor_convention"] == "anchor_screened_physical"
    ][0]
    ch.append({
        "channel": "within_host_period_kappaP2",
        "source": "step_62_eiv",
        "estimate": p62["kappaP_eiv"],
        "error": p62["kappaP_eiv_err"],
        "z": abs(p62["kappaP_eiv_lrt_sig"]),
        "z_wald": p62["kappaP_eiv_wald_sig"],
        "independent_noise": "Cepheid photometric residuals (exact full-covariance EIV marginalization)",
        "fit_corr_with": {"within_host_metallicity_kappaZ_P2fit": p62["corr_kappaP_kappaZ_eiv"]},
        "primary": False,
        "variant_of": "within_host_period_kappaP",
    })
    ch.append({
        "channel": "within_host_metallicity_kappaZ_P2fit",
        "source": "step_62_eiv",
        "estimate": p62["kappaZ_eiv"],
        "error": p62["kappaZ_eiv_err"],
        "z": abs(p62["kappaZ_eiv_lrt_sig"]),
        "z_wald": p62["kappaZ_eiv_wald_sig"],
        "independent_noise": "same EIV fit as kappa_P2 (corr carried explicitly)",
        "primary": False,
        "variant_of": "within_host_metallicity_kappaZ",
    })

    # 4. Cepheid-TRGB differential EIV
    r41 = json.load(open(OUT_DIR / "step_41_external_distance_breakers.json"))
    dk = r41["differential_kappa_eiv"]
    ch.append({
        "channel": "cepheid_trgb_differential",
        "source": "step_41_eiv",
        "estimate": dk["kappa_Cep"],
        "error": dk["kappa_Cep_err"],
        "z": abs(dk["kappa_Cep_lrt_sig"]),
        "z_wald": dk["kappa_Cep_sig_wald"],
        "independent_noise": "TRGB photometry (marginalized over latent sigma_*)",
        "primary": True,
    })

    # 5. HF-SN contrast EIV
    r65 = json.load(open(OUT_DIR / "step_65_hfsn_environment_contrast.json"))["eiv_propagated"]
    ch.append({
        "channel": "hfsn_environment_contrast",
        "source": "step_65_eiv",
        "estimate": r65["delta_X_mean"],
        "error": r65["delta_X_err_boot"],
        "z": float(r65["z_one_sided_predicted_sign"]),
        "independent_noise": "HF host mass distribution + calibrator latent sigma_* bootstrap",
        "primary": False,
    })
    return ch


def local_corr_pairs(idxs, global_corr_pairs):
    """Map global channel-index correlation pairs onto the local indices of `idxs`."""
    pos = {g_idx: l_idx for l_idx, g_idx in enumerate(idxs)}
    out = {}
    for (gi, gj), rho in global_corr_pairs.items():
        if gi in pos and gj in pos:
            li, lj = sorted((pos[gi], pos[gj]))
            out[(li, lj)] = rho
    return out


def stouffer(zs, corr_pairs=None, shared_rho=0.0):
    """Stouffer Z with optional pairwise correlations.

    corr_pairs: dict {(i,j): rho}. shared_rho is applied to all pairs not
    otherwise specified.
    """
    n = len(zs)
    w = np.ones(n)
    var = float(np.sum(w ** 2))
    for i in range(n):
        for j in range(i + 1, n):
            rho = shared_rho
            if corr_pairs and (i, j) in corr_pairs:
                rho = corr_pairs[(i, j)]
            var += 2.0 * rho * w[i] * w[j]
    return float(np.sum(zs * w) / np.sqrt(max(var, 1e-12)))


def run():
    print_status("Step 66: Combined cross-channel evidence", "SECTION")
    ch = load_channels()
    for c in ch:
        print_status(f"{c['channel']:34s} {c['source']:8s} "
                     f"est={c['estimate']:+.3e} +/- {c['error']:.3e} "
                     f"z={c['z']:+.2f}", "INFO")

    # signed z: all channel estimates are tabulated in their TEP-predicted
    # direction as reported by the source steps (Gamma_X > 0, kappa_P < 0,
    # kappa_Z < 0, differential > 0, contrast < 0).  Convert to signed z in
    # the predicted direction for the directional test, and |z| for the
    # two-sided combination.
    pred_sign = {"velocity_endpoint_GammaX": 1,
                 "within_host_period_kappaP": -1,
                 "within_host_metallicity_kappaZ": -1,
                 "within_host_period_kappaP2": -1,
                 "within_host_metallicity_kappaZ_P2fit": -1,
                 "cepheid_trgb_differential": 1,
                 "hfsn_environment_contrast": -1}
    zs_dir = np.array([c["z"] * np.sign(c["estimate"]) * pred_sign[c["channel"]]
                       if c["channel"] != "hfsn_environment_contrast"
                       else c["z"] * np.sign(-c["estimate"]) * 1
                       for c in ch])

    prim = [i for i, c in enumerate(ch) if c["primary"]]
    name_idx = {c["channel"]: i for i, c in enumerate(ch)}

    # fitted correlation between kappa_P and kappa_Z
    corr_pairs = {}
    kp, kz = name_idx["within_host_period_kappaP"], name_idx["within_host_metallicity_kappaZ"]
    cp = ch[kp].get("fit_corr_with", {})
    corr_pairs[(kp, kz)] = float(cp.get("within_host_metallicity_kappaZ", 0.0))
    kp2, kz2 = (name_idx["within_host_period_kappaP2"],
                name_idx["within_host_metallicity_kappaZ_P2fit"])
    cp2 = ch[kp2].get("fit_corr_with", {})
    corr_pairs[(kp2, kz2)] = float(
        cp2.get("within_host_metallicity_kappaZ_P2fit", 0.0))

    # derived-carrier primary set: swaps the ad hoc placeholder pair for
    # the theory-predicted P2 carrier and its joint metallicity term
    prim_derived = [name_idx["velocity_endpoint_GammaX"], kp2, kz2,
                    name_idx["cepheid_trgb_differential"]]

    sensitivity = {}
    for tag, idxs, rho in [
        ("primary_rho0", prim, 0.0),
        ("primary_rho_shared_0.1", prim, 0.1),
        ("primary_rho_shared_0.3", prim, 0.3),
        ("derived_carrier_rho0", prim_derived, 0.0),
        ("derived_carrier_rho_shared_0.1", prim_derived, 0.1),
        ("derived_carrier_rho_shared_0.3", prim_derived, 0.3),
        ("velocity_plus_period_only",
         [name_idx["velocity_endpoint_GammaX"],
          name_idx["within_host_period_kappaP"]], 0.0),
        ("derived_velocity_plus_period",
         [name_idx["velocity_endpoint_GammaX"], kp2], 0.0),
        ("drop_metallicity",
         [i for i in prim if i != kz], 0.0),
        ("with_hfsn_consistency", prim + [name_idx["hfsn_environment_contrast"]], 0.0),
    ]:
        Z = stouffer(zs_dir[idxs], corr_pairs=local_corr_pairs(idxs, corr_pairs), shared_rho=rho)
        p2 = 2.0 * (1.0 - stats.norm.cdf(abs(Z)))
        p1 = 1.0 - stats.norm.cdf(Z)
        sensitivity[tag] = {
            "channels": [ch[i]["channel"] for i in idxs],
            "shared_rho": rho,
            "stouffer_Z": Z,
            "p_two_sided": float(p2), "p_one_sided": float(p1)}
        print_status(f"{tag:28s} Z={Z:+.2f}  p1={p1:.4f}  p2={p2:.4f}",
                     "SUCCESS")

    # rho_crit scan: the shared-correlation level at which the combined
    # significance falls below 2 sigma, for both carrier conventions.
    # Converts the adopted rho=0.3 conservatism into a bounded statement.
    rho_grid = np.linspace(0.0, 1.0, 201)
    rho_crit = {}
    for tag, idxs in [("primary", prim), ("derived_carrier", prim_derived)]:
        z_curve = [stouffer(zs_dir[idxs], corr_pairs=local_corr_pairs(idxs, corr_pairs),
                            shared_rho=float(r)) for r in rho_grid]
        z_curve = np.asarray(z_curve)
        below = np.where(z_curve < 2.0)[0]
        rho_crit[tag] = {
            "rho_crit_2sigma": float(rho_grid[below[0]])
            if len(below) else None,
            "Z_at_rho1": float(z_curve[-1]),
            "note": ("shared inter-channel correlation at which the "
                     "Stouffer combination first falls below 2 sigma; "
                     "None means the combination remains >= 2 sigma for "
                     "every admissible shared correlation rho <= 1")}
        print_status(f"rho_crit {tag:16s} "
                     f"= {rho_crit[tag]['rho_crit_2sigma']}", "SUCCESS")

    # Sign concordance: fraction of channels in the predicted direction
    n_pred = int(np.sum(zs_dir[prim] > 0))

    # --- Uniform hierarchical latent-variable EIV Stouffer combination ---
    print_status("Hierarchical Latent-Variable EIV Combined Evidence", "SECTION")
    ch_eiv = load_eiv_channels()
    for c in ch_eiv:
        print_status(
            f"[EIV] {c['channel']:34s} {c['source']:11s} "
            f"est={c['estimate']:+.3e} +/- {c['error']:.3e} z_LRT={c['z']:+.2f}",
            "INFO",
        )
    zs_dir_eiv = np.array([
        c["z"] * np.sign(c["estimate"]) * pred_sign[c["channel"]]
        if c["channel"] != "hfsn_environment_contrast"
        else c["z"] * np.sign(-c["estimate"])
        for c in ch_eiv
    ])
    prim_eiv = [i for i, c in enumerate(ch_eiv) if c["primary"]]
    name_idx_eiv = {c["channel"]: i for i, c in enumerate(ch_eiv)}
    corr_pairs_eiv = {}
    kp_e, kz_e = name_idx_eiv["within_host_period_kappaP"], name_idx_eiv["within_host_metallicity_kappaZ"]
    corr_pairs_eiv[(kp_e, kz_e)] = float(ch_eiv[kp_e]["fit_corr_with"]["within_host_metallicity_kappaZ"])
    kp2_e, kz2_e = (
        name_idx_eiv["within_host_period_kappaP2"],
        name_idx_eiv["within_host_metallicity_kappaZ_P2fit"],
    )
    corr_pairs_eiv[(kp2_e, kz2_e)] = float(ch_eiv[kp2_e]["fit_corr_with"]["within_host_metallicity_kappaZ_P2fit"])
    prim_derived_eiv = [name_idx_eiv["velocity_endpoint_GammaX"], kp2_e, kz2_e, name_idx_eiv["cepheid_trgb_differential"]]

    eiv_sensitivity = {}
    for tag, idxs, rho in [
        ("primary_rho0", prim_eiv, 0.0),
        ("primary_rho_shared_0.1", prim_eiv, 0.1),
        ("primary_rho_shared_0.3", prim_eiv, 0.3),
        ("derived_carrier_rho0", prim_derived_eiv, 0.0),
        ("derived_carrier_rho_shared_0.1", prim_derived_eiv, 0.1),
        ("derived_carrier_rho_shared_0.3", prim_derived_eiv, 0.3),
        ("velocity_plus_period_only", [name_idx_eiv["velocity_endpoint_GammaX"], kp_e], 0.0),
        ("derived_velocity_plus_period", [name_idx_eiv["velocity_endpoint_GammaX"], kp2_e], 0.0),
        ("drop_metallicity", [i for i in prim_eiv if i != kz_e], 0.0),
        ("with_hfsn_consistency", prim_eiv + [name_idx_eiv["hfsn_environment_contrast"]], 0.0),
    ]:
        Z_e = stouffer(zs_dir_eiv[idxs], corr_pairs=local_corr_pairs(idxs, corr_pairs_eiv), shared_rho=rho)
        p2_e = 2.0 * (1.0 - stats.norm.cdf(abs(Z_e)))
        p1_e = 1.0 - stats.norm.cdf(Z_e)
        eiv_sensitivity[tag] = {
            "channels": [ch_eiv[i]["channel"] for i in idxs],
            "shared_rho": rho,
            "stouffer_Z": Z_e,
            "p_two_sided": float(p2_e),
            "p_one_sided": float(p1_e),
        }
        print_status(f"[EIV] {tag:28s} Z={Z_e:+.2f}  p1={p1_e:.4f}  p2={p2_e:.4f}", "SUCCESS")

    eiv_rho_crit = {}
    for tag, idxs in [("primary", prim_eiv), ("derived_carrier", prim_derived_eiv)]:
        z_curve = np.asarray([
            stouffer(zs_dir_eiv[idxs], corr_pairs=local_corr_pairs(idxs, corr_pairs_eiv), shared_rho=float(r))
            for r in rho_grid
        ])
        below = np.where(z_curve < 2.0)[0]
        eiv_rho_crit[tag] = {
            "rho_crit_2sigma": float(rho_grid[below[0]]) if len(below) else None,
            "Z_at_rho1": float(z_curve[-1]),
        }

    result = {
        "channels": ch,
        "n_primary_in_predicted_direction": n_pred,
        "sign_concordance_p": float(stats.binomtest(
            n_pred, len(prim), 0.5).pvalue),
        "fitted_correlations": {f"{ch[i]['channel']}--{ch[j]['channel']}": v
                                for (i, j), v in corr_pairs.items()},
        "sensitivity": sensitivity,
        "rho_crit": rho_crit,
        "eiv_channels": ch_eiv,
        "eiv_n_primary_in_predicted_direction": int(np.sum(zs_dir_eiv[prim_eiv] > 0)),
        "eiv_fitted_correlations": {f"{ch_eiv[i]['channel']}--{ch_eiv[j]['channel']}": v
                                    for (i, j), v in corr_pairs_eiv.items()},
        "eiv_sensitivity": eiv_sensitivity,
        "eiv_rho_crit": eiv_rho_crit,
        "headline_eiv": {
            "combination": "primary_rho0",
            "Z": eiv_sensitivity["primary_rho0"]["stouffer_Z"],
            "p_two_sided": eiv_sensitivity["primary_rho0"]["p_two_sided"],
            "Z_derived_carrier": eiv_sensitivity["derived_carrier_rho0"]["stouffer_Z"],
            "p_derived_carrier": eiv_sensitivity["derived_carrier_rho0"]["p_two_sided"],
            "note": "Uniform hierarchical latent-variable EIV Stouffer combination (5% stellar / 10% HI systematic floors, exact nonlinear sigma^2 marginalization via Gauss-Legendre quadrature and exact 3,490-row SH0ES Schur/QR Gram marginalization).",
        },
        "headline": {
            "combination": "primary_rho0",
            "Z": sensitivity["primary_rho0"]["stouffer_Z"],
            "Z_derived_carrier": sensitivity["derived_carrier_rho0"]["stouffer_Z"],
            "p_derived_carrier": sensitivity["derived_carrier_rho0"]["p_two_sided"],
            "note": "Stouffer combination of the four independent-noise "
                    "primary channels; two-sided z per channel in the "
                    "predicted direction; fitted kappa_P-kappa_Z "
                    "correlation (-0.17) carried explicitly. The "
                    "derived-carrier variant substitutes the "
                    "theory-predicted X*(P/10d)^2 term (step_62, fitted "
                    "jointly with kappa_Z) for the ad hoc linear-in-logP "
                    "placeholder. The HF-SN contrast is a derived "
                    "consistency channel and is excluded from the "
                    "headline."},
    }
    with open(OUT_DIR / "step_66_combined_evidence.json", "w") as f:
        json.dump(result, f, indent=2, default=float)
    print_status(f"Saved {OUT_DIR / 'step_66_combined_evidence.json'}", "SUCCESS")
    return result


if __name__ == "__main__":
    run()
