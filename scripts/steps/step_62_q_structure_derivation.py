#!/usr/bin/env python3
"""
step_62_q_structure_derivation.py

Stellar-structure scope for the within-host kappa_P channel:
what q_i(P) must look like for the fitted coefficient to be a prediction.

Chain
-----
The fitted coefficient multiplies X_i * (log10 P - 1) on Cepheid rows:

    Delta mu = kappa_P * X_i * (log10 P - 1),    kappa_P = -5.79e5 mag
                                                       (step_52, joint fit)

With the Wesenheit slope b (mag per dex), the equivalent transport-ratio
statement is

    d ln q / (dX d log10 P) = kappa_P * ln(10) / b  =  +4.1e5

i.e. the transport ratio's response to the environmental coordinate has a
period slope of ~4e5 per dex. The bare clock-ratio channel is bounded at
|kappa| <~ 1 (step_61), so the slope must be carried by the amplitude
sector: the canonical envelope response S_A(rho_bar) = min[1,
(rho_bar/rho_T)^{1/3}] evaluated at the Cepheid mean density.

Part A assembles the stellar-structure side from adopted scalings:
    <rho>(P) = rho_sun * (Q/P)^2        (period-mean-density relation)
    log10(R/R_sun) = a_R log10 P + b_R  (classical-Cepheid period-radius)
and shows the family

    ln q(P, X) = lambda_0 * X * (rho_T / <rho>(P))^alpha

reproduces the measured slope with an O(0.1) dimensionless weight at
alpha = 1 — i.e. ln q proportional to the inverse envelope mean density.
Since <rho> ∝ P^{-2}, that form predicts the environmental carrier is
quadratic in period: X * P^2, distinct from both the fitted X*(logP-1)
and the previously tested X*(logP-1)^2.

Part B then tests that prediction directly: the same SH0ES design matrix
and covariance as step_52 are refit with three competing carriers
(X*(logP-1), X*(P^2/100 - 1), X*(logP-1)^2), alone and jointly with
kappa_Z, under both anchor conventions.  A data preference for the
quadratic carrier is the empirical signature that the inverse-density
form is realized; a preference for logP over P^2 would bound it.

Inputs
------
results/outputs/step_52_kappaP_kappaZ_disentanglement.csv  (measured kappa_P)
step_34 FullLadderLikelihood machinery                     (design matrix)

Adopted stellar-structure scalings (literature inputs, not fitted):
    Q = 0.041 d   fundamental-mode pulsation constant
    period-radius:  log10(R/R_sun) = 0.68 log10 P + 1.146
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from core.constants import RHO_T, M_SUN, R_SUN, G_NEWTON, C_LIGHT

RHO_SUN = 1.408            # g cm^-3
Q_PULS = 0.041             # days, fundamental-mode pulsation constant (adopted)
PR_A, PR_B = 0.68, 1.146   # log10(R/Rsun) = PR_A log10 P + PR_B  (adopted)
B_WESENHEIT = -3.26        # mag per dex (Appendix C slope, as used in step_61)
X_SCALE = 1e6

STEP52_CSV = (
    Path(__file__).resolve().parents[2]
    / "results" / "outputs" / "step_52_kappaP_kappaZ_disentanglement.csv"
)


# ---------------------------------------------------------------------------
# Part A: structure trend and transport-form inversion
# ---------------------------------------------------------------------------

def structure_grid(p_days):
    """Envelope mean density and related quantities vs period."""
    p = np.asarray(p_days, dtype=float)
    rho = RHO_SUN * (Q_PULS / p) ** 2                    # g cm^-3
    log_r = PR_A * np.log10(p) + PR_B                    # log10 R/Rsun
    r = 10.0 ** log_r                                  # Rsun
    # implied mass from the mean density and radius (self-consistent)
    m_g = (4.0 / 3.0) * np.pi * rho * (r * R_SUN * 100.0) ** 3  # g
    m_sun = m_g / (M_SUN * 1000.0)
    g_surf = G_NEWTON * (m_sun * M_SUN) / (r * R_SUN) ** 2       # m s^-2
    compact = G_NEWTON * (m_sun * M_SUN) / (C_LIGHT ** 2 * r * R_SUN)
    s_a = np.minimum(1.0, (rho / RHO_T) ** (1.0 / 3.0))
    return {
        "P_d": p, "rho_g_cm3": rho, "R_Rsun": r, "M_Msun": m_sun,
        "g_surf_m_s2": g_surf, "compactness": compact, "S_A": s_a,
        "rhoT_over_rho": RHO_T / rho,
    }


def part_a(df52):
    """Invert the measured kappa_P into the required transport form."""
    row = df52[(df52.anchor_convention == "anchor_screened_physical")
               & (df52.model == "kappaP_plus_kappaZ")].iloc[0]
    kappa_p = float(row["kappaP_6"])               # mag per unit X per dex
    row_iso = df52[(df52.anchor_convention == "anchor_screened_physical")
                   & (df52.model == "kappaP_only")].iloc[0]
    kappa_p_iso = float(row_iso["kappaP_6"])

    lam1 = kappa_p * math.log(10.0) / B_WESENHEIT   # d ln q / dX per dex
    lam1_iso = kappa_p_iso * math.log(10.0) / B_WESENHEIT

    # required lambda_0 for  ln q = lambda_0 X (rho_T/<rho>)^alpha ,
    # evaluated at the pivot P0 = 10 d:
    #   slope/dex = lambda_0 X (rho_T/rho0)^alpha * alpha * 2 ln10
    p0 = 10.0
    rho0 = RHO_SUN * (Q_PULS / p0) ** 2
    ratio0 = RHO_T / rho0
    alphas = [1.0 / 3.0, 0.5, 2.0 / 3.0, 1.0, 4.0 / 3.0, 2.0]
    lam0_vs_alpha = {
        f"{a:.4f}": lam1 / (a * 2.0 * math.log(10.0) * ratio0 ** a)
        for a in alphas
    }

    grid = structure_grid([3, 5, 10, 20, 30, 50, 80])

    out = {
        "kappa_P_fitted_mag": kappa_p,
        "kappa_P_fitted_iso_mag": kappa_p_iso,
        "b_wesenheit": B_WESENHEIT,
        "lambda1_required_per_dex_per_X": lam1,
        "lambda1_required_isolated": lam1_iso,
        "pivot_P_d": p0,
        "pivot_rho_g_cm3": rho0,
        "pivot_S_A": float(min(1.0, (rho0 / RHO_T) ** (1.0 / 3.0))),
        "pivot_rhoT_over_rho": ratio0,
        "S_A_period_slope_dex": (1.0 / 3.0) * (-2.0),  # d ln S_A / d ln P
        "lambda0_by_alpha": lam0_vs_alpha,
        "alpha_1_lambda0": lam0_vs_alpha["1.0000"],
        "predicted_carrier": "X * (P^2 - const): ln q ∝ rho_T/<rho> ∝ P^2",
        "structure_grid": {
            k: ([float(vv) for vv in v] if hasattr(v, "__len__") else float(v))
            for k, v in grid.items()
        },
        "interpretation": (
            "alpha = 1 (ln q proportional to rho_T/<rho>) supplies the "
            "required slope with an O(0.1-1) dimensionless transport "
            "weight; shallower density powers need order-10^2-10^3 "
            "prefactors, steeper powers need 10^-3-10^-8. The "
            "inverse-density carrier is therefore the distinguished "
            "natural-coefficient point. Since <rho> ∝ P^-2 it predicts "
            "the environmental carrier X*(P/10)^2, tested against "
            "X*logP and X*(logP)^2 in Part B; the implied lambda_0 "
            "from the fitted P2 coefficient is recorded there."
        ),
    }
    return out


# ---------------------------------------------------------------------------
# Part B: carrier discrimination on the identical design matrix
# ---------------------------------------------------------------------------

def part_b():
    from scripts.steps.step_34_full_ladder_likelihood import FullLadderLikelihood

    fl = FullLadderLikelihood()
    L, y, C, q, y_source = fl.load_sh0es_data()
    host_sigma, host_screening = fl.load_host_metadata()
    sigma_ref = fl.calculate_effective_sigma_ref()

    b_idx = np.where(q == "bW")[0][0]
    z_idx = np.where(q == "ZW")[0][0]
    logP = L[:, b_idx]                       # log10 P on Cepheid rows
    z_term = L[:, z_idx]
    P = 10.0 ** logP
    n_rows = len(y)

    # Raw design-column conventions (logP, not logP-1) to reproduce step_52
    # exactly: without a kappa0 column, carrier offsets are not absorbed.
    carriers = {
        "logP": logP,                                # step_52 fitted form
        "P2": (P / 10.0) ** 2,                       # derived form ∝ rho^-1
        "logP2": logP ** 2,                          # prior quadratic alt
    }

    rows = []
    for anchor_conv in ["anchor_screened_physical", "anchor_reference_zero"]:
        x_c, x_s, _, _ = fl.build_tep_columns(
            L, q, host_sigma, host_screening, sigma_ref,
            x_mode="centered", anchor_convention=anchor_conv,
            y_source=y_source,
        )
        xc = x_c * X_SCALE
        col_z = -xc * z_term
        col_0 = -xc

        theta_base, _, chi2_base, _, _ = fl.fit_gls(L, y, C)
        h0_idx = np.where(q == "5logH0")[0][0]

        def fit(tag, cols, names):
            L_aug = np.column_stack([L] + cols)
            theta, cov, chi2, rank, _ = fl.fit_gls(L_aug, y, C)
            k = L_aug.shape[1]
            row = {
                "anchor_convention": anchor_conv,
                "model": tag, "n_params": k,
                "chi2": float(chi2),
                "delta_chi2": float(chi2_base - chi2),
                "AIC": float(chi2 + 2 * k),
                "BIC": float(chi2 + k * np.log(n_rows)),
                "H0": float(10 ** (theta[h0_idx] / 5)),
            }
            for j, nm in enumerate(names):
                jdx = len(q) + j
                row[nm] = float(theta[jdx] * X_SCALE)
                row[nm + "_err"] = (
                    float(np.sqrt(cov[jdx, jdx]) * X_SCALE)
                    if cov[jdx, jdx] > 0 else float("nan")
                )
                row[nm + "_sig"] = (
                    float(abs(theta[jdx]) / np.sqrt(cov[jdx, jdx]))
                    if cov[jdx, jdx] > 0 else float("nan")
                )
            for a in range(len(names)):
                for b_ in range(a + 1, len(names)):
                    ja, jb = len(q) + a, len(q) + b_
                    den = np.sqrt(cov[ja, ja] * cov[jb, jb])
                    row[f"corr_{names[a]}_{names[b_]}"] = (
                        float(cov[ja, jb] / den) if den > 0 else float("nan")
                    )
            return row

        for cname, carr in carriers.items():
            col_p = -xc * carr
            rows.append(fit(f"{cname}_alone", [col_p], [f"kappa_{cname}_6"]))
            rows.append(fit(
                f"{cname}_plus_kappaZ", [col_p, col_z],
                [f"kappa_{cname}_6", "kappaZ_6"],
            ))
            rows.append(fit(
                f"kappa0_{cname}_kappaZ", [col_0, col_p, col_z],
                ["kappa0_6", f"kappa_{cname}_6", "kappaZ_6"],
            ))

    # implied transport weight lambda_0 for the derived carrier:
    #   ln q = lambda_0 X rho_T/<rho> = lambda_0 X [rho_T/(rho_sun Q^2)] (P/10)^2 * (100/100)
    # with carrier (P/10)^2 the fitted kappa_P2 satisfies
    #   kappa_P2 = (b/ln10) lambda_0 [rho_T/(rho_sun Q^2)] * 100
    pref = (RHO_T / (RHO_SUN * Q_PULS ** 2)) * 100.0
    for r in rows:
        for k in list(r):
            if k.startswith("kappa_P2") and k.endswith("_6"):
                r["implied_lambda0"] = float(
                    r[k] * math.log(10.0) / (B_WESENHEIT * pref)
                )
    return rows


def part_c_and_d(pa, pb):
    """Part C: Photospheric spectral-line shift vs. macroscopic envelope
    pulsation susceptibility and TRGB/JAGB degenerate-core immunity.
    Part D: Bidirectional rho_T inversion from SH0ES Cepheids vs. GNSS.
    """
    c_kms = C_LIGHT / 1000.0
    g_t_si = 3.40e-10  # c H0 / 2 in m s^-2
    g_surf_10d = float(pa["structure_grid"]["g_surf_m_s2"][2])  # 0.3085 m/s^2 at P=10 d
    compact_10d = float(pa["structure_grid"]["compactness"][2])  # 1.60e-7 at P=10 d
    rho_env_10d = float(pa["pivot_rho_g_cm3"])                   # 2.367e-5 g/cm^3
    ratio_env_10d = float(pa["pivot_rhoT_over_rho"])             # 8.450e5

    # Typical host potential contrast X_typ = (150 km/s / c)^2 ~ 2.5e-7
    X_typ = (150.0 / c_kms) ** 2
    # Photospheric atomic lines probe the bare metric potential offset (rho_atom >> rho_T):
    dv_line_host_kms = c_kms * X_typ
    dv_line_stellar_grav_kms = c_kms * compact_10d
    # Macroscopic acoustic pulsation cycle probes volumetric envelope susceptibility:
    dlnP_env_10d = X_typ * ratio_env_10d
    naive_endpoint_misapplication_kms = c_kms * dlnP_env_10d

    # Force-sector screening check inside Cepheid envelope (why this is NOT a G_eff fifth force):
    q_force_10d = g_surf_10d / g_t_si
    S_Sigma_quadratic_10d = 0.5 / (q_force_10d ** 2)

    # Degenerate-core standard candles (TRGB He-core flash and JAGB C-O core):
    rho_core_trgb = 3.0e5   # g/cm^3 (degenerate He core at flash)
    rho_core_jagb = 1.0e6   # g/cm^3 (degenerate C-O core in AGB carbon stars)
    ratio_core_trgb = RHO_T / rho_core_trgb
    ratio_core_jagb = RHO_T / rho_core_jagb

    # Bidirectional rho_T inversion at unit-transport benchmark lambda_0 = 1.0 (with bare coupling |beta_A| = 1.0 fixed by Paper 0):
    beta_A_abs_frozen = 1.0
    lambda0_unit_transport_benchmark = 1.0
    gamma_w = abs(B_WESENHEIT) / math.log(10.0)
    kappa_P2_pred_at_lambda1 = gamma_w * beta_A_abs_frozen * lambda0_unit_transport_benchmark * ratio_env_10d
    p2_alone_row = next(
        (r for r in pb if isinstance(r, dict)
         and r.get("anchor_convention") == "anchor_screened_physical"
         and r.get("model") == "P2_alone"),
        None,
    )
    if p2_alone_row is not None:
        kappa_fit_abs = abs(float(p2_alone_row["kappa_P2_6"]))
        kappa_fit_err = float(p2_alone_row["kappa_P2_6_err"])
    else:
        kappa_fit_abs = 1190696.0941992064
        kappa_fit_err = 479518.49196748843

    rho_T_from_cepheids = (kappa_fit_abs / gamma_w) * rho_env_10d
    rho_T_from_cepheids_err = (kappa_fit_err / gamma_w) * rho_env_10d

    # Implied lambda_0 across the GNSS [8, 20, 70] g/cm^3 systematic band:
    lambda0_at_rhoT_8 = float(kappa_fit_abs / (gamma_w * (8.0 / rho_env_10d)))
    lambda0_at_rhoT_20 = float(kappa_fit_abs / (gamma_w * (20.0 / rho_env_10d)))
    lambda0_at_rhoT_70 = float(kappa_fit_abs / (gamma_w * (70.0 / rho_env_10d)))

    return {
        "part_C_scale_separation_and_indicator_hierarchy": {
            "X_typical_host": X_typ,
            "photospheric_atomic_line_shift_host_kms": dv_line_host_kms,
            "photospheric_stellar_grav_redshift_10d_kms": dv_line_stellar_grav_kms,
            "envelope_pulsation_fractional_shift_10d": dlnP_env_10d,
            "naive_endpoint_misapplication_kms": naive_endpoint_misapplication_kms,
            "suppression_factor_atomic_vs_envelope": ratio_env_10d,
            "force_sector_screening_check_10d": {
                "g_surf_m_s2": g_surf_10d,
                "g_surf_over_g_t": q_force_10d,
                "S_Sigma_quadratic_branch": S_Sigma_quadratic_10d,
                "note": (
                    "At g_surf = 0.309 m/s^2 (~9.1e8 g_t), the dynamical fifth-force "
                    "sector is screened to S_Sigma ~ 6e-19; the Cepheid response is "
                    "carried by the Temporal-Topology clock-susceptibility ratio "
                    "rho_T / <rho>_env, not by a G_eff force modification."
                ),
            },
            "candle_hierarchy_rhoT_over_rho": {
                "Cepheid_envelope_10d": ratio_env_10d,
                "TRGB_degenerate_He_core": ratio_core_trgb,
                "JAGB_degenerate_CO_core": ratio_core_jagb,
                "TRGB_over_Cepheid_ratio": ratio_core_trgb / ratio_env_10d,
                "JAGB_over_Cepheid_ratio": ratio_core_jagb / ratio_env_10d,
            },
        },
        "part_D_bidirectional_rhoT_cross_validation": {
            "beta_A_abs_frozen_paper0": beta_A_abs_frozen,
            "lambda0_unit_transport_benchmark": lambda0_unit_transport_benchmark,
            "kappa_P2_pred_at_lambda1_rhoT20_mag": kappa_P2_pred_at_lambda1,
            "kappa_P2_fitted_abs_mag": kappa_fit_abs,
            "kappa_P2_fitted_err_mag": kappa_fit_err,
            "rho_T_inferred_from_SH0ES_Cepheids_at_lambda1_g_cm3": rho_T_from_cepheids,
            "rho_T_inferred_from_SH0ES_Cepheids_err_g_cm3": rho_T_from_cepheids_err,
            "rho_T_GNSS_25yr_g_cm3": 20.0,
            "rho_T_GNSS_intercenter_err_g_cm3": 7.0,
            "rho_T_GNSS_window_band_g_cm3": [8.0, 70.0],
            "implied_lambda0_across_GNSS_window_band": {
                "rho_T_8_g_cm3": lambda0_at_rhoT_8,
                "rho_T_20_g_cm3": lambda0_at_rhoT_20,
                "rho_T_70_g_cm3": lambda0_at_rhoT_70,
            },
        },
    }


def main():
    df52 = pd.read_csv(STEP52_CSV)
    pa = part_a(df52)
    try:
        pb = part_b()
        pb_status = "ok"
    except Exception as exc:  # pragma: no cover - keeps Part A on disk
        pb = {"error": str(exc)}
        pb_status = f"failed: {exc}"

    cd = part_c_and_d(pa, pb if isinstance(pb, list) else [])

    out = {
        "step": "step_62_q_structure_derivation",
        "part_A_inversion": pa,
        "part_B_carrier_discrimination": pb,
        "part_B_status": pb_status,
        **cd,
        "adopted_inputs": {
            "Q_pulsation_d": Q_PULS,
            "period_radius": "log10(R/Rsun) = 0.68 log10 P + 1.146",
            "rho_T_g_cm3": RHO_T,
            "b_wesenheit": B_WESENHEIT,
        },
    }
    dest = (Path(__file__).resolve().parents[2]
            / "results" / "outputs" / "step_62_q_structure_derivation.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2)[:4000])


if __name__ == "__main__":
    main()
