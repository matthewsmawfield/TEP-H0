#!/usr/bin/env python3
"""
Step 36 (2026 Extension): Blinded 26-Host HST/ACS TRGB (Jang, Hoyt, Freedman et al. 2026)
and Gaia DR4 Milky Way Cepheid high-SNR parallax audit.

Evaluates:
1. Blinded December-2026 HST/ACS outer-halo TRGB calibration (arXiv:2612.05933, 26 hosts;
   H_0 = 68.65 +/- 0.98 stat km/s/Mpc) against E11's TEP clock-corrected multi-block
   H_0 = 68.69 +/- 1.45 km/s/Mpc, and per-host distance-modulus differentials
   Delta_mu = mu_TRGB,2026 - mu_Cep,SH0ES across all 15 shared Riess et al. (2022) hosts
   as a function of frozen inner velocity dispersion sigma_* and TEP Rule 22 hierarchical
   nested galaxy+group potential depth sqrt(sigma_*^2 + 0.5 * sigma_grp^2).
2. High-SNR parallax-magnitude regression (with linear-space ABL sensitivity fit) on Gaia DR4 Milky Way
   Cepheids (gaiadr4.vari_cepheid, solar annulus d < 4.5 kpc, E(BP-RP) < 1.2, controlling
   simultaneously for log10 P, [Fe/H], and E(BP-RP)) across 309 fundamental-mode classical
   Cepheids (DCEP) and 106 Population II Cepheid controls (T2CEP).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
DATA_2026 = ROOT / "data" / "external_2026"
STEP_03_CSV = ROOT / "results" / "outputs" / "step_03_stratified_h0.csv"
TRGB_2026_CSV = DATA_2026 / "jang_hoyt_freedman_2026_table4_trgb.csv"
DR4_CEP_CSV = DATA_2026 / "gaia_dr4_mw_cepheids.csv"
OUT_JSON = ROOT / "results" / "outputs" / "step_36_blinded_trgb_2026_and_dr4_cepheids.json"
STEP45_JSON = ROOT / "results" / "outputs" / "step_45_full_ladder_h0_propagation.json"
STEP63_JSON = ROOT / "results" / "outputs" / "step_63_unified_response_closure.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def input_provenance() -> dict[str, Any]:
    specs = {
        "blinded_trgb_table": (
            TRGB_2026_CSV,
            "Jang, Hoyt, Freedman et al. 2026 blinded HST/ACS outer-halo TRGB host table (arXiv:2612.05933).",
        ),
        "gaia_dr4_mw_cepheids": (
            DR4_CEP_CSV,
            "Gaia DR4 gaiadr4.vari_cepheid solar-annulus query export used for the high-SNR parallax control.",
        ),
        "stratified_h0_input": (
            STEP_03_CSV,
            "Canonical Step 03 stratified-H0 host table generated inside this repository.",
        ),
        "full_ladder_covariance_input": (
            STEP45_JSON,
            "Canonical Step 45 full-ladder propagation output supplying the SH0ES host-modulus covariance.",
        ),
        "unified_response_closure_input": (
            STEP63_JSON,
            "Canonical Step 63 unified response closure output supplying post-mask-fix kappa_pred(10 d) and joint kappa_0.",
        ),
    }
    out: dict[str, Any] = {}
    missing = []
    for key, (path, origin) in specs.items():
        if not path.exists():
            missing.append(str(path.relative_to(ROOT)))
            continue
        out[key] = {
            "path": str(path.relative_to(ROOT)),
            "origin": origin,
            "size_bytes": int(path.stat().st_size),
            "sha256": sha256_file(path),
        }
    if missing:
        raise FileNotFoundError("Step 36 input files missing: " + ", ".join(missing))
    return out


def normalize_galaxy_name(name: str) -> str:
    u = name.upper().replace(" ", "").replace("_", "").replace("-", "")
    aliases = {
        "M101": "NGC5457",
        "M66": "NGC3627",
        "M85": "NGC4382",
        "M96": "NGC3368",
    }
    if u in aliases:
        return aliases[u]
    if u.startswith("N") and not u.startswith("NGC") and u[1:].isdigit():
        return f"NGC{int(u[1:]):d}"
    if u.startswith("NGC") and u[3:].isdigit():
        return f"NGC{int(u[3:]):d}"
    return u


def leave_one_out_correlation_audit(x: np.ndarray, y: np.ndarray, names: list[str]) -> dict[str, Any]:
    """Exact leave-one-host-out sensitivity for Pearson/Spearman correlations."""
    rows = []
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    for i, name in enumerate(names):
        mask = np.arange(len(x)) != i
        pr, pp = stats.pearsonr(x[mask], y[mask])
        sr, sp = stats.spearmanr(x[mask], y[mask])
        rows.append({
            "dropped_host": name,
            "pearson_r": float(pr),
            "pearson_p": float(pp),
            "spearman_rho": float(sr),
            "spearman_p": float(sp),
        })
    return {
        "n_hosts": len(rows),
        "n_positive_pearson": int(sum(r["pearson_r"] > 0 for r in rows)),
        "n_positive_spearman": int(sum(r["spearman_rho"] > 0 for r in rows)),
        "pearson_r_min": float(min(r["pearson_r"] for r in rows)),
        "pearson_r_max": float(max(r["pearson_r"] for r in rows)),
        "pearson_p_max": float(max(r["pearson_p"] for r in rows)),
        "spearman_rho_min": float(min(r["spearman_rho"] for r in rows)),
        "spearman_rho_max": float(max(r["spearman_rho"] for r in rows)),
        "spearman_p_max": float(max(r["spearman_p"] for r in rows)),
        "rows": rows,
    }


def gls_slope_fit(x: np.ndarray, y: np.ndarray, cov: np.ndarray) -> dict[str, float]:
    """Fit y = intercept + slope*x by generalized least squares."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    cov = np.asarray(cov, dtype=float)
    n = len(x)
    X = np.column_stack([np.ones(n), x])
    inv_cov = np.linalg.inv(cov)
    xtici = X.T @ inv_cov
    beta_cov = np.linalg.inv(xtici @ X)
    beta = beta_cov @ xtici @ y
    slope = float(beta[1])
    slope_se = float(math.sqrt(beta_cov[1, 1]))
    z = slope / slope_se
    p = 2.0 * float(stats.t.sf(abs(z), n - 2))
    resid = y - X @ beta
    chi2 = float(resid.T @ inv_cov @ resid)
    return {
        "intercept_mag": float(beta[0]),
        "slope_mmag_per_100kms": 1000.0 * 100.0 * slope,
        "slope_se_mmag_per_100kms": 1000.0 * 100.0 * slope_se,
        "z_sigma": float(z),
        "p_value": p,
        "gls_chi2": chi2,
        "dof": n - 2,
    }


def gls_weighted_mean(y: np.ndarray, cov: np.ndarray) -> dict[str, float]:
    """Covariance-aware inverse-variance mean."""
    y = np.asarray(y, dtype=float)
    cov = np.asarray(cov, dtype=float)
    inv_cov = np.linalg.inv(cov)
    one = np.ones(len(y))
    denom = float(one @ inv_cov @ one)
    mean = float((one @ inv_cov @ y) / denom)
    se = float(math.sqrt(1.0 / denom))
    return {"weighted_mean_mag": mean, "weighted_se_mag": se, "z_sigma": mean / se}


def gls_binary_contrast(indicator: np.ndarray, y: np.ndarray, cov: np.ndarray) -> dict[str, float]:
    """GLS slope on a binary group indicator, in magnitudes."""
    x = np.asarray(indicator, dtype=float)
    y = np.asarray(y, dtype=float)
    cov = np.asarray(cov, dtype=float)
    n = len(y)
    X = np.column_stack([np.ones(n), x])
    inv_cov = np.linalg.inv(cov)
    xtici = X.T @ inv_cov
    beta_cov = np.linalg.inv(xtici @ X)
    beta = beta_cov @ xtici @ y
    slope = float(beta[1])
    se = float(math.sqrt(beta_cov[1, 1]))
    z = slope / se
    return {
        "contrast_mag": slope,
        "contrast_se_mag": se,
        "z_sigma": float(z),
        "p_value": 2.0 * float(stats.t.sf(abs(z), n - 2)),
    }


def covariance_sensitivity_audit(
    sig: np.ndarray,
    snest: np.ndarray,
    dmu: np.ndarray,
    edmu: np.ndarray,
    shared_hosts: list[dict[str, Any]],
) -> dict[str, Any]:
    """Covariance-aware sensitivity of the delta-mu/potential ordering.

    The independent-diagonal baseline uses the tabulated quadratic sum of TRGB
    and SH0ES modulus errors. The full-covariance variant replaces the SH0ES
    diagonal-only block by the baseline design-matrix covariance of the fitted
    host moduli exported by Step 45, then adds independent TRGB errors. The
    inferential target is the GLS slope rather than a noiseless Pearson
    coefficient, because covariance belongs to the measurement model.
    """
    err_cep = np.array([h["err_cep_shoes"] for h in shared_hosts], dtype=float)
    err_trgb = np.array([h["err_trgb_2026"] for h in shared_hosts], dtype=float)
    independent_cov = np.diag(np.asarray(edmu, dtype=float) ** 2)

    def pack(label, cov):
        shallow = sig < 95.0
        deep = ~shallow
        idx_shallow = np.where(shallow)[0]
        idx_deep = np.where(deep)[0]
        return {
            label: {
                "sigma_star": gls_slope_fit(sig, dmu, cov),
                "nested_potential_exploratory": gls_slope_fit(snest, dmu, cov),
                "weighted_mean_all": gls_weighted_mean(dmu, cov),
                "weighted_mean_shallow": gls_weighted_mean(
                    dmu[idx_shallow], cov[np.ix_(idx_shallow, idx_shallow)]
                ),
                "weighted_mean_deep": gls_weighted_mean(
                    dmu[idx_deep], cov[np.ix_(idx_deep, idx_deep)]
                ),
                "deep_minus_shallow": gls_binary_contrast(
                    deep.astype(float), dmu, cov
                ),
            }
        }

    out = {
        "method": (
            "GLS slope sensitivity. Independent diagonal errors are compared with "
            "the SH0ES design-matrix host-modulus covariance plus independent TRGB "
            "errors; common-mode calibration covariance is therefore included rather "
            "than approximated as zero. Slopes are reported in mmag per 100 km/s."
        ),
        **pack("independent_diagonal", independent_cov),
    }

    if STEP45_JSON.exists():
        s45 = json.loads(STEP45_JSON.read_text(encoding="utf-8"))
        cov_block = s45.get("host_mu_covariance")
        if cov_block:
            host_names = cov_block["host_names"]
            pos = {name: i for i, name in enumerate(host_names)}
            ids = [h["shoes_source_id"] for h in shared_hosts]
            if all(h in pos for h in ids):
                idx = [pos[h] for h in ids]
                cov_full = np.array(cov_block["covariance_mag2"], dtype=float)[np.ix_(idx, idx)]
                cov_full = cov_full + np.diag(err_trgb ** 2)
                diag_ratio = np.sqrt(np.diag(cov_full)) / np.asarray(edmu, dtype=float)
                out.update(pack("shoes_full_covariance_plus_trgb_diagonal", cov_full))
                # Also include Jang et al. (2026) shared TRGB zero-point systematic (+/- 1.20 km/s/Mpc
                # at H0 = 68.65 km/s/Mpc -> sigma_sys_trgb = (5 / ln 10) * (1.20 / 68.65) = 0.03796 mag)
                # as a rank-1 constant common-mode covariance block. A shared zero-point systematic lowers
                # the overall and deep-host mean significance while cancelling identically in the slope
                # and deep-minus-shallow contrast.
                sigma_sys_trgb_mag = (5.0 / math.log(10.0)) * (1.20 / 68.65)
                cov_full_plus_zp = cov_full + (sigma_sys_trgb_mag ** 2) * np.ones((len(idx), len(idx)))
                out.update(pack("shoes_full_covariance_plus_trgb_diagonal_and_zp_sys", cov_full_plus_zp))
                out["shared_trgb_zp_systematic_mag"] = float(sigma_sys_trgb_mag)
                out["covariance_diagnostics"] = {
                    "n_shared_hosts_matched": len(idx),
                    "cepheid_covariance_median_abs_offdiag_mag2": float(
                        np.median(np.abs(cov_full[np.triu_indices_from(cov_full, k=1)]))
                    ) if len(idx) > 1 else 0.0,
                    "sqrt_full_over_independent_diag_median": float(np.median(diag_ratio)),
                    "sqrt_full_over_independent_diag_max": float(np.max(diag_ratio)),
                }
                out["_cov_full_matrix"] = cov_full
            else:
                out["status"] = "Step 45 covariance present but host names did not all match"
        else:
            out["status"] = "Step 45 covariance block absent"
    else:
        out["status"] = "Step 45 covariance artifact absent; independent covariance only"
    return out


def analyze_blinded_trgb_2026() -> dict[str, Any]:
    trgb_rows = list(csv.DictReader(TRGB_2026_CSV.open(encoding="utf-8")))
    assert len(trgb_rows) == 26, f"Expected 26 TRGB hosts, got {len(trgb_rows)}"

    trgb_by_name = {
        normalize_galaxy_name(r["normalized_name"]): r
        for r in trgb_rows
    }
    s03_by_name = {
        normalize_galaxy_name(r["normalized_name"]): r
        for r in csv.DictReader(STEP_03_CSV.open(encoding="utf-8"))
    }

    shared_hosts: list[dict[str, Any]] = []
    for gname in sorted(trgb_by_name):
        if gname not in s03_by_name:
            continue
        rt = trgb_by_name[gname]
        rs = s03_by_name[gname]
        mu_trgb = float(rt["mu_trgb"])
        err_trgb = float(rt["sigma_mu_trgb"])
        mu_cep = float(rs["value"])
        err_cep = float(rs["error"])
        dmu = mu_trgb - mu_cep
        err_dmu = math.hypot(err_trgb, err_cep)

        sigma_star = float(rs["sigma_corrected"])
        nmb = float(rs["tully_nmb"]) if rs["tully_nmb"] != "" else 1.0
        sigma_grp = 60.0 * ((max(nmb, 1.0) / 5.0) ** 0.35) if nmb >= 5.0 else 0.0
        sigma_nested = math.sqrt(sigma_star ** 2 + 0.5 * (sigma_grp ** 2))

        shared_hosts.append(
            {
                "galaxy": gname,
                "shoes_source_id": rs["source_id"],
                "trgb_table_label": rt["galaxy_raw"],
                "mu_trgb_2026": round(mu_trgb, 4),
                "err_trgb_2026": round(err_trgb, 4),
                "mu_cep_shoes": round(mu_cep, 4),
                "err_cep_shoes": round(err_cep, 4),
                "delta_mu_trgb_minus_cep": round(dmu, 6),
                "err_delta_mu": round(err_dmu, 6),
                "sigma_star_kms": round(sigma_star, 2),
                "tully_nmb": int(round(nmb)),
                "sigma_grp_kms": round(sigma_grp, 3),
                "sigma_nested_rule22_kms": round(sigma_nested, 3),
                "is_cluster_embedded": bool(nmb >= 40.0),
            }
        )

    assert len(shared_hosts) == 15, f"Expected 15 shared SH0ES hosts, got {len(shared_hosts)}"

    sig = np.array([h["sigma_star_kms"] for h in shared_hosts], dtype=float)
    snest = np.array([h["sigma_nested_rule22_kms"] for h in shared_hosts], dtype=float)
    dmu = np.array([h["delta_mu_trgb_minus_cep"] for h in shared_hosts], dtype=float)
    edmu = np.array([h["err_delta_mu"] for h in shared_hosts], dtype=float)
    w = 1.0 / (edmu ** 2)

    def wmean_stats(mask: np.ndarray) -> dict[str, float | int]:
        wm = float(np.sum(w[mask] * dmu[mask]) / np.sum(w[mask]))
        we = float(1.0 / np.sqrt(np.sum(w[mask])))
        return {
            "n_hosts": int(np.sum(mask)),
            "weighted_mean_mag": wm,
            "weighted_se_mag": we,
            "z_sigma": wm / we,
        }

    all_stats = wmean_stats(np.ones(len(shared_hosts), dtype=bool))
    shallow_stats = wmean_stats(sig < 95.0)
    deep_stats = wmean_stats(sig >= 95.0)

    r_sig, p_sig = stats.pearsonr(sig, dmu)
    rho_sig, prho_sig = stats.spearmanr(sig, dmu)
    r_nest, p_nest = stats.pearsonr(snest, dmu)
    rho_nest, prho_nest = stats.spearmanr(snest, dmu)

    host_names = [h["galaxy"] for h in shared_hosts]
    loo_sigma = leave_one_out_correlation_audit(sig, dmu, host_names)
    loo_nested = leave_one_out_correlation_audit(snest, dmu, host_names)
    covariance_audit = covariance_sensitivity_audit(sig, snest, dmu, edmu, shared_hosts)
    cov_full_15 = covariance_audit.pop("_cov_full_matrix", None)
    cov_diag_15 = np.diag(edmu ** 2)

    # 11-field-host excision audit (excluding the 4 cluster-embedded hosts: nmb >= 40)
    field_idx = [i for i, h in enumerate(shared_hosts) if not h["is_cluster_embedded"]]
    sig_f = sig[field_idx]
    dmu_f = dmu[field_idx]
    edmu_f = edmu[field_idx]
    r_f, p_f = stats.pearsonr(sig_f, dmu_f)
    rho_f, prho_f = stats.spearmanr(sig_f, dmu_f)
    field_cov_diag = np.diag(edmu_f ** 2)
    field_cov_full = cov_full_15[np.ix_(field_idx, field_idx)] if cov_full_15 is not None else None

    def _pack_field(cov_mat: np.ndarray) -> dict[str, Any]:
        sh = sig_f < 95.0
        dp = ~sh
        i_sh = np.where(sh)[0]
        i_dp = np.where(dp)[0]
        wm_sh = gls_weighted_mean(dmu_f[i_sh], cov_mat[np.ix_(i_sh, i_sh)])
        wm_dp = gls_weighted_mean(dmu_f[i_dp], cov_mat[np.ix_(i_dp, i_dp)])
        return {
            "n_shallow": int(len(i_sh)),
            "n_deep": int(len(i_dp)),
            "weighted_mean_all": gls_weighted_mean(dmu_f, cov_mat),
            "weighted_mean_shallow": wm_sh,
            "weighted_mean_deep": wm_dp,
            "deep_minus_shallow_mean_diff_mag": float(
                wm_dp["weighted_mean_mag"] - wm_sh["weighted_mean_mag"]
            ),
            "deep_minus_shallow_gls": gls_binary_contrast(dp.astype(float), dmu_f, cov_mat),
            "sigma_star_gls": gls_slope_fit(sig_f, dmu_f, cov_mat),
        }

    field_11_host_excision: dict[str, Any] = {
        "n_field_hosts": int(len(field_idx)),
        "excised_cluster_hosts": [h["galaxy"] for h in shared_hosts if h["is_cluster_embedded"]],
        "field_hosts": [shared_hosts[i]["galaxy"] for i in field_idx],
        "pearson_r": float(r_f),
        "pearson_p": float(p_f),
        "spearman_rho": float(rho_f),
        "spearman_p": float(prho_f),
        "independent_diagonal": _pack_field(field_cov_diag),
    }
    if field_cov_full is not None:
        field_11_host_excision["shoes_full_covariance_plus_trgb_diagonal"] = _pack_field(field_cov_full)

    # 15-host chi^2 model comparison under full SH0ES covariance (primary) and diagonal sensitivity
    import sys as _sys
    if str(ROOT) not in _sys.path:
        _sys.path.insert(0, str(ROOT))
    from scripts.steps.step_34_full_ladder_likelihood import FullLadderLikelihood
    fl = FullLadderLikelihood()
    host_sigma_map, host_screening_map = fl.load_host_metadata()
    sigma_ref = float(fl.calculate_effective_sigma_ref())
    c_kms = 299792.458

    s63 = json.loads(STEP63_JSON.read_text(encoding="utf-8"))
    kappa0_step63 = float(
        next(
            m["kappa0_6"]
            for m in s63["models"]
            if m["anchor_convention"] == "anchor_screened_physical"
            and m["model"] == "kappa0_plus_unified"
        )
    )
    kappa_gal_canonical = 9.6e5

    x_screened_15 = np.array(
        [
            (host_screening_map[h["shoes_source_id"]] * (host_sigma_map[h["shoes_source_id"]] ** 2) - sigma_ref ** 2)
            / (c_kms ** 2)
            for h in shared_hosts
        ],
        dtype=float,
    )
    x_unscreened_15 = np.array(
        [
            ((host_sigma_map[h["shoes_source_id"]] ** 2) - sigma_ref ** 2) / (c_kms ** 2)
            for h in shared_hosts
        ],
        dtype=float,
    )

    def _chi2_models(cov_mat: np.ndarray) -> dict[str, Any]:
        inv_c = np.linalg.inv(cov_mat)
        one = np.ones(len(dmu))
        chi2_zero = float(dmu @ inv_c @ dmu)
        mu_const = float((one @ inv_c @ dmu) / (one @ inv_c @ one))
        r_const = dmu - mu_const
        chi2_const = float(r_const @ inv_c @ r_const)

        def _eval_pred(pred: np.ndarray) -> float:
            r = dmu - pred
            return float(r @ inv_c @ r)

        return {
            "dof_zero_param_models": int(len(dmu)),
            "dof_fitted_constant": int(len(dmu) - 1),
            "zero_null_chi2": chi2_zero,
            "fitted_constant_offset_mag": mu_const,
            "fitted_constant_chi2": chi2_const,
            "frozen_tep_kappa_gal_9p6e5_unscreened_chi2": _eval_pred(kappa_gal_canonical * x_unscreened_15),
            "frozen_tep_kappa0_step63_unscreened_chi2": _eval_pred(kappa0_step63 * x_unscreened_15),
            "frozen_tep_kappa_gal_9p6e5_screened_chi2": _eval_pred(kappa_gal_canonical * x_screened_15),
            "frozen_tep_kappa0_step63_screened_chi2": _eval_pred(kappa0_step63 * x_screened_15),
        }

    model_chi2_comparison_15_hosts: dict[str, Any] = {
        "sigma_ref_kms": sigma_ref,
        "kappa_gal_canonical_mag": kappa_gal_canonical,
        "kappa0_step63_joint_screened_mag": kappa0_step63,
        "independent_diagonal": _chi2_models(cov_diag_15),
    }
    if cov_full_15 is not None:
        model_chi2_comparison_15_hosts["shoes_full_covariance_plus_trgb_diagonal"] = _chi2_models(cov_full_15)

    h0_trgb_2026 = 68.65
    h0_trgb_2026_stat = 0.98
    h0_trgb_2026_sys_sn = 1.21
    h0_trgb_2026_sys_trgb = 1.20
    h0_tep_multiblock = 68.69
    h0_tep_multiblock_se = 1.45
    h0_diff = abs(h0_tep_multiblock - h0_trgb_2026)
    h0_diff_sigma_stat = h0_diff / math.hypot(h0_trgb_2026_stat, h0_tep_multiblock_se)

    cluster_hosts = [h for h in shared_hosts if h["is_cluster_embedded"]]
    deep_cluster_hosts = [
        h for h in shared_hosts if h["galaxy"] in {"NGC1365", "NGC3982", "NGC4424"}
    ]

    return {
        "reference": "Jang, Hoyt, Freedman et al. (Dec 2026), arXiv:2612.05933, Table 4",
        "n_total_trgb_hosts": len(trgb_rows),
        "n_shared_r22_shoes_hosts": len(shared_hosts),
        "h0_comparison": {
            "blinded_trgb_2026_h0_kms_mpc": h0_trgb_2026,
            "blinded_trgb_2026_stat_err": h0_trgb_2026_stat,
            "blinded_trgb_2026_sys_sn": h0_trgb_2026_sys_sn,
            "blinded_trgb_2026_sys_trgb": h0_trgb_2026_sys_trgb,
            "tep_e11_multiblock_h0_kms_mpc": h0_tep_multiblock,
            "tep_e11_multiblock_err": h0_tep_multiblock_se,
            "abs_difference_kms_mpc": round(h0_diff, 4),
            "difference_sigma": round(h0_diff_sigma_stat, 4),
        },
        "shared_15_host_differential": {
            "all_15_hosts": all_stats,
            "shallow_sigma_lt_95kms": shallow_stats,
            "deep_sigma_ge_95kms": deep_stats,
            "deep_minus_shallow_mag": float(
                deep_stats["weighted_mean_mag"] - shallow_stats["weighted_mean_mag"]
            ),
            "inner_sigma_star_correlation": {
                "pearson_r": float(r_sig),
                "pearson_p": float(p_sig),
                "spearman_rho": float(rho_sig),
                "spearman_p": float(prho_sig),
            },
            "rule22_nested_potential_correlation": {
                "definition": "sqrt(sigma_star^2 + 0.5 * sigma_grp^2)",
                "status": "exploratory hierarchical-potential diagnostic; the group term is a heuristic post hoc construction, not a prespecified independent estimator",
                "pearson_r": float(r_nest),
                "pearson_p": float(p_nest),
                "spearman_rho": float(rho_nest),
                "spearman_p": float(prho_nest),
            },
            "inner_sigma_star_leave_one_out": loo_sigma,
            "rule22_nested_leave_one_out": loo_nested,
            "covariance_sensitivity": covariance_audit,
            "field_11_host_excision": field_11_host_excision,
            "model_chi2_comparison_15_hosts": model_chi2_comparison_15_hosts,
            "cluster_embedded_hosts": cluster_hosts,
            "per_host_table": shared_hosts,
        },
    }


def analyze_gaia_dr4_cepheids_abl() -> dict[str, Any]:
    rows = list(csv.DictReader(DR4_CEP_CSV.open(encoding="utf-8")))
    results_by_class: dict[str, Any] = {}

    for key, label, ctype, mode_req in [
        ("dcep_fundamental", "DCEP Fundamental", "DCEP", "FUNDAMENTAL"),
        ("t2cep_pop2_control", "T2CEP Pop-II Control", "T2CEP", None),
    ]:
        pts = []
        for r in rows:
            if r["type_best_classification"] != ctype:
                continue
            if mode_req and r["mode_best_classification"] != mode_req:
                continue
            try:
                pf = float(r["pf"])
                plx = float(r["parallax"]) - float(r["tentative_parallax_bias"] or 0.0)
                e_plx = float(r["parallax_error"])
                ruwe = float(r["ruwe"])
                g = float(r["int_average_g"] or r["phot_g_mean_mag"])
                bp = float(r["int_average_bp"] or r["phot_bp_mean_mag"])
                rp = float(r["int_average_rp"] or r["phot_rp_mean_mag"])
                l_deg, b_deg = float(r["l"]), float(r["b"])
                feh = (
                    float(r["metallicity"])
                    if r["metallicity"] != ""
                    else (float(r["mh"]) if r["mh"] != "" else np.nan)
                )
                ebprp = (
                    float(r["ebpminrp"])
                    if r["ebpminrp"] != ""
                    else max(0.0, (bp - rp) - 0.75)
                )
            except Exception:
                continue

            if (
                pf <= 1.5
                or plx <= 0.15
                or (plx / e_plx) < 10.0
                or ruwe > 1.25
                or not np.isfinite(feh)
            ):
                continue
            # Solar-annulus low/moderate-reddening domain: d < 4.5 kpc (plx >= 0.22 mas), E(BP-RP) < 1.2
            if plx < 0.22 or ebprp > 1.2:
                continue

            d_kpc = 1.0 / plx
            l_rad, b_rad = math.radians(l_deg), math.radians(b_deg)
            r_gc = math.hypot(
                8.178 - d_kpc * math.cos(b_rad) * math.cos(l_rad),
                d_kpc * math.cos(b_rad) * math.sin(l_rad),
            )
            z_gal = abs(d_kpc * math.sin(b_rad) + 0.0208)
            w_g = g - 1.90 * (bp - rp)
            abl = plx * (10.0 ** (0.2 * w_g - 2.0))
            sig_abl = math.hypot(
                e_plx * (10.0 ** (0.2 * w_g - 2.0)),
                abl * 0.2 * math.log(10.0) * 0.04,
            )
            phi_100 = (
                -((229.0) ** 2) * math.log(max(r_gc, 1.0) / 8.178) - 3500.0 * z_gal
            ) / 1.0e4
            pts.append(
                (math.log10(pf) - 0.8, pf, feh, ebprp, r_gc, z_gal, phi_100, abl, sig_abl)
            )

        arr = np.array(pts, dtype=float)
        lp, pf, feh, eb, rgc, zg, phi, abl, sabl = arr.T
        y_mw = 5.0 * np.log10(abl)
        sy_mw = (5.0 / math.log(10.0)) * (sabl / abl)
        w = 1.0 / (sy_mw ** 2)
        p2_carrier = phi * ((pf / 10.0) ** 2)

        regressions: dict[str, Any] = {}
        sw = np.sqrt(w)[:, None]
        for rk, col_x in [
            ("potential_phi_100", phi),
            ("vertical_z_kpc", zg),
            ("period_quadratic_carrier", p2_carrier),
        ]:
            X = np.column_stack([np.ones_like(lp), lp, feh, eb, col_x])
            Xw = X * sw
            yw = y_mw * sw[:, 0]
            cov = np.linalg.inv(np.einsum("ni,nj->ij", Xw, Xw))
            beta = np.einsum("ij,nj,n->i", cov, Xw, yw)
            pred = np.einsum("ni,i->n", X, beta)
            chi2_red = float(
                np.sum(w * ((y_mw - pred) ** 2)) / (len(y_mw) - X.shape[1])
            )
            se = math.sqrt(float(cov[-1, -1]) * chi2_red)
            # Genuine linear-space Astrometry-Based Luminosity fit (Feast & Catchpole 1997;
            # Arenou & Luri 1999): model ABL = 10^(0.2 M_W(theta)) directly against the
            # measured ABL with its symmetric (parallax-linear) uncertainty, so no logarithm
            # of a noisy parallax enters the likelihood. Started from the magnitude WLS solution.
            def _abl_resid(theta, X=X):
                return (abl - 10.0 ** (0.2 * (X @ theta))) / sabl
            sol = least_squares(_abl_resid, beta, method="lm", xtol=1e-14, ftol=1e-14)
            J = sol.jac
            chi2_red_abl = float(np.sum(sol.fun ** 2) / (len(abl) - X.shape[1]))
            cov_abl = np.linalg.inv(J.T @ J) * chi2_red_abl
            se_abl = math.sqrt(float(cov_abl[-1, -1]))
            regressions[rk] = {
                "slope_mag": float(beta[-1]),
                "se_mag": float(se),
                "z_sigma": float(beta[-1] / se),
                "chi2_reduced": chi2_red,
                "estimator": "high-SNR (plx/sigma >= 10) parallax-magnitude WLS",
                "linear_space_abl_sensitivity": {
                    "slope_mag": float(sol.x[-1]),
                    "se_mag": float(se_abl),
                    "z_sigma": float(sol.x[-1] / se_abl),
                    "chi2_reduced": chi2_red_abl,
                    "note": "ABL-space weights scale with parallax and up-weight the nearest stars; the T2CEP Pop-II control returns slopes of comparable size, so this weighting is systematics-dominated and is archived as a sensitivity diagnostic only",
                },
            }

        # Predicted E11 differential across the solar-annulus potential IQR loaded dynamically
        # from Step 63 unified-response closure (post-mask-fix 10 d pivot |Delta kappa_U(10 d)|)
        s63_pivot = json.loads(STEP63_JSON.read_text(encoding="utf-8"))
        kappa_pred_10d = float(s63_pivot["kappa_composition"]["kappa_pred_at_pivot_mag"])
        iqr_phi_km2_s2 = float(np.percentile(phi, 75) - np.percentile(phi, 25)) * 1.0e4
        c_kms = 299792.458
        med_p_days = float(np.median(pf))
        pred_delta_mag_iqr = kappa_pred_10d * ((med_p_days / 10.0) ** 2) * (iqr_phi_km2_s2 / (c_kms ** 2))

        results_by_class[key] = {
            "label": label,
            "n_stars": int(len(pts)),
            "median_period_days": med_p_days,
            "r_gc_range_kpc": [float(rgc.min()), float(rgc.max())],
            "r_gc_iqr_kpc": [float(np.percentile(rgc, 25)), float(np.percentile(rgc, 75))],
            "phi_iqr_km2_s2": iqr_phi_km2_s2,
            "kappa_pred_10d_pivot_mag_from_step63": kappa_pred_10d,
            "e11_predicted_solar_annulus_iqr_shift_mag": float(pred_delta_mag_iqr),
            "regressions_controlling_logP_feh_ebprp": regressions,
        }

    assert results_by_class["dcep_fundamental"]["n_stars"] == 309
    assert results_by_class["t2cep_pop2_control"]["n_stars"] == 106

    return {
        "catalog": "ESA Gaia DR4 gaiadr4.vari_cepheid cross-matched with gaiadr4.gaia_source",
        "total_catalog_rows_snr5": len(rows),
        "selection": {
            "parallax_corr_min_mas": 0.22,
            "max_distance_kpc": 4.5,
            "max_ebpminrp": 1.2,
            "min_parallax_snr": 10.0,
            "max_ruwe": 1.25,
            "min_period_days": 1.5,
            "controls": ["log10(P_F) - 0.8", "[Fe/H]", "E(BP-RP)"],
            "estimator": "High-SNR (plx/sigma >= 10, Lutz-Kelker bias < 0.01 mag) solar-annulus parallax-magnitude WLS on W_G = G - 1.90 (BP - RP); linear-space ABL nonlinear fit (ABL = plx_corr * 10^(0.2 W_G - 2)) archived as sensitivity diagnostic",
        },
        "classes": results_by_class,
    }


def main() -> None:
    trgb_res = analyze_blinded_trgb_2026()
    cep_res = analyze_gaia_dr4_cepheids_abl()

    payload = {
        "step": "36_blinded_trgb_2026_and_dr4_cepheids",
        "description": (
            "Blinded December-2026 26-host HST/ACS TRGB cross-check (arXiv:2612.05933) "
            "and Gaia DR4 vari_cepheid high-SNR parallax solar-annulus consistency audit"
        ),
        "input_provenance": input_provenance(),
        "blinded_hst_trgb_2026": trgb_res,
        "gaia_dr4_milky_way_cepheids_abl": cep_res,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    d15 = trgb_res["shared_15_host_differential"]
    print(
        f"[Step 36] Blinded TRGB 2026 H0 = {trgb_res['h0_comparison']['blinded_trgb_2026_h0_kms_mpc']} +/- "
        f"{trgb_res['h0_comparison']['blinded_trgb_2026_stat_err']} vs TEP E11 "
        f"{trgb_res['h0_comparison']['tep_e11_multiblock_h0_kms_mpc']} +/- "
        f"{trgb_res['h0_comparison']['tep_e11_multiblock_err']} "
        f"(diff = {trgb_res['h0_comparison']['abs_difference_kms_mpc']:.2f} km/s/Mpc, "
        f"{trgb_res['h0_comparison']['difference_sigma']:.2f} sigma)"
    )
    print(
        f"[Step 36] 15 shared SH0ES hosts <mu_TRGB - mu_Cep> = "
        f"{d15['all_15_hosts']['weighted_mean_mag']:+.4f} +/- {d15['all_15_hosts']['weighted_se_mag']:.4f} mag "
        f"({d15['all_15_hosts']['z_sigma']:+.2f} sigma); shallow (n={d15['shallow_sigma_lt_95kms']['n_hosts']}): "
        f"{d15['shallow_sigma_lt_95kms']['weighted_mean_mag']:+.4f} +/- {d15['shallow_sigma_lt_95kms']['weighted_se_mag']:.4f}, "
        f"deep (n={d15['deep_sigma_ge_95kms']['n_hosts']}): "
        f"{d15['deep_sigma_ge_95kms']['weighted_mean_mag']:+.4f} +/- {d15['deep_sigma_ge_95kms']['weighted_se_mag']:.4f}"
    )
    print(
        f"[Step 36] Correlations: sigma_* r={d15['inner_sigma_star_correlation']['pearson_r']:+.3f} "
        f"(p={d15['inner_sigma_star_correlation']['pearson_p']:.4f}), "
        f"rho={d15['inner_sigma_star_correlation']['spearman_rho']:+.3f} "
        f"(p={d15['inner_sigma_star_correlation']['spearman_p']:.4f}); "
        f"Rule 22 nested r={d15['rule22_nested_potential_correlation']['pearson_r']:+.3f} "
        f"(p={d15['rule22_nested_potential_correlation']['pearson_p']:.4f}), "
        f"rho={d15['rule22_nested_potential_correlation']['spearman_rho']:+.3f} "
        f"(p={d15['rule22_nested_potential_correlation']['spearman_p']:.4f})"
    )
    dcep = cep_res["classes"]["dcep_fundamental"]
    t2 = cep_res["classes"]["t2cep_pop2_control"]
    print(
        f"[Step 36] Gaia DR4 high-SNR parallax: DCEP (N={dcep['n_stars']}, pred IQR shift={dcep['e11_predicted_solar_annulus_iqr_shift_mag']:.5f} mag) "
        f"Phi slope={dcep['regressions_controlling_logP_feh_ebprp']['potential_phi_100']['slope_mag']:+.4f} +/- "
        f"{dcep['regressions_controlling_logP_feh_ebprp']['potential_phi_100']['se_mag']:.4f} mag; "
        f"T2CEP (N={t2['n_stars']}) Phi slope={t2['regressions_controlling_logP_feh_ebprp']['potential_phi_100']['slope_mag']:+.4f} +/- "
        f"{t2['regressions_controlling_logP_feh_ebprp']['potential_phi_100']['se_mag']:.4f} mag"
    )


if __name__ == "__main__":
    main()
