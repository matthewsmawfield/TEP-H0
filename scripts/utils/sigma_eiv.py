"""Hierarchical latent-variable errors-in-variables (EIV) measurement model
for the TEP-H0 inner-potential coordinate sigma_*.

Design
------
Each host galaxy i has an unknown true inner-potential velocity dispersion
sigma_i = exp(u_i) > 0, observed as sigma_obs,i with catalog uncertainty
e_cat,i and measurement method m(i) in {stellar absorption, stellar kinematics,
HI linewidth proxy}.

1. Method-specific error budget (matching Step 07's established convention):
       e_tot,i = sqrt(e_cat,i^2 + (f_sys[m(i)] * sigma_obs,i)^2),
   with canonical f_sys = 0.05 for direct stellar absorption/kinematics and
   f_sys = 0.10 for HI linewidth proxies.  Sensitivity floors (catalog-only
   0%/0% and elevated proxy 5%/15%) are supported through the same interface.

2. Hierarchical log-normal population prior fitted by empirical Bayes purely
   from the kinematic catalog (strictly independent of cz_i or H_0):
       u_i = ln(sigma_i) ~ N(mu_u[m(i)], tau_u[m(i)]^2),
       sigma_obs,i | u_i ~ N(exp(u_i), e_tot,i^2).
   Direct stellar-absorption hosts and HI-proxy hosts carry separate
   population priors by default; a shared-prior sensitivity mode is also
   provided.

3. Exact nonlinear quadrature propagation through X_i(u_i) =
   (S_i * exp(2 u_i) - sigma_ref^2) / c^2 (or any bounded functional
   g(exp(u_i), S_i)):
   - Velocity-space likelihood (Steps 39, 52): exact 64-point Gauss-Legendre
     1D marginalization per host with nested LRT and profile-likelihood 68% CI.
   - Full SH0ES 3,490-row ladder likelihood (Steps 52, 62): exact QR/Schur
     Gram projection orthogonal to the 46-parameter baseline design matrix,
     marginalized over deterministic QMC/MC draws from the exact per-host
     posterior CDFs p(u_i | sigma_obs,i).
   - External TRGB differential likelihood (Step 41): exact 64-point
     Gauss-Legendre marginalization per host with nested LRT and profile CI.
   - Injection-recovery validation spanning the empirical error distribution.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss
from scipy import linalg, optimize

C_KM_S: float = 299792.458
C_SQUARED_KM_S: float = C_KM_S ** 2
LN10_OVER_5: float = np.log(10.0) / 5.0

CANONICAL_F_SYS_STELLAR: float = 0.05
CANONICAL_F_SYS_HI: float = 0.10

# Anchor measurement uncertainties from data/raw/external/velocity_dispersions_literature.csv
# and MW local disk dispersion uncertainty (+/- 5 km/s).
ANCHOR_SIGMA_SPEC: dict[str, tuple[float, float, str]] = {
    "MW": (30.0, 5.0, "stellar kinematics"),
    "LMC": (24.0, 4.0, "stellar kinematics"),
    "SMC": (22.0, 4.0, "stellar kinematics"),
    "M31": (160.0, 15.0, "stellar absorption"),
    "N4258": (115.0, 10.0, "stellar absorption"),
}

_GH_X, _GH_W = hermgauss(64)
_GH_LOGW = np.log(_GH_W) - 0.5 * np.log(np.pi)
_GL_X, _GL_W = leggauss(64)


def is_hi_proxy(methods) -> np.ndarray:
    """Boolean mask identifying HI-linewidth-proxy rows."""
    arr = np.asarray([str(m) for m in methods], dtype=str)
    return np.char.find(arr, "HI") >= 0


def compute_total_sigma_error(
    sigma_obs: np.ndarray,
    err_cat: np.ndarray,
    methods,
    f_sys_stellar: float = CANONICAL_F_SYS_STELLAR,
    f_sys_hi: float = CANONICAL_F_SYS_HI,
) -> np.ndarray:
    """Quadrature sum of catalog measurement error and method systematic floor."""
    sig = np.asarray(sigma_obs, dtype=float)
    ec = np.asarray(err_cat, dtype=float)
    hi = is_hi_proxy(methods)
    f_sys = np.where(hi, float(f_sys_hi), float(f_sys_stellar))
    return np.sqrt(np.maximum(ec, 0.0) ** 2 + (f_sys * np.maximum(sig, 0.0)) ** 2)


def load_host_sigma_uncertainty_maps(project_root: Path) -> tuple[dict[str, float], dict[str, str], dict[str, str]]:
    """Load per-host (sigma_err_kms, sigma_method, sigma_traceability) maps
    with all SH0ES / normalized / compact aliases from hosts_processed.csv
    (falling back to velocity_dispersions_literature.csv if needed).
    """
    hosts_path = Path(project_root) / "data" / "processed" / "hosts_processed.csv"
    df = pd.read_csv(hosts_path)

    # Backfill from master literature CSV only if Step 01 columns are absent
    if "sigma_err_kms" not in df.columns or "sigma_method" not in df.columns:
        cat_path = Path(project_root) / "data" / "raw" / "external" / "velocity_dispersions_literature.csv"
        cat = pd.read_csv(cat_path, comment="#")
        lookup = {}
        for _, r in cat.iterrows():
            g = str(r["galaxy"]).strip()
            rec = (float(r["error_kms"]), str(r["method"]).strip(), str(r["traceability_confidence"]).strip())
            lookup[g] = rec
            if g.startswith("NGC "):
                num = g[4:].lstrip("0")
                lookup[f"NGC {num}"] = rec
                lookup[f"NGC {num.zfill(4)}"] = rec
        df["sigma_err_kms"] = [lookup.get(str(n).strip(), (np.nan, "", ""))[0] for n in df["normalized_name"]]
        df["sigma_method"] = [lookup.get(str(n).strip(), (np.nan, "", ""))[1] for n in df["normalized_name"]]
        df["sigma_traceability"] = [lookup.get(str(n).strip(), (np.nan, "", ""))[2] for n in df["normalized_name"]]

    err_map: dict[str, float] = {}
    meth_map: dict[str, str] = {}
    trace_map: dict[str, str] = {}

    def _register(key: str, err_val: float, meth_val: str, trace_val: str):
        if not key:
            return
        err_map[key] = float(err_val)
        meth_map[key] = str(meth_val)
        trace_map[key] = str(trace_val)

    for _, row in df.iterrows():
        name = str(row["normalized_name"]).strip()
        sid = str(row.get("source_id", "")).strip()
        ev = row.get("sigma_err_kms", np.nan)
        mv = str(row.get("sigma_method", "")).strip()
        tv = str(row.get("sigma_traceability", "")).strip()
        if pd.isna(ev):
            continue
        _register(name, ev, mv, tv)
        if sid:
            _register(sid, ev, mv, tv)
        compact = name.replace(" ", "").replace("NGC", "N").replace("UGC", "U")
        if compact.startswith(("N", "U")):
            parts = compact[1:]
            if parts.isdigit():
                _register(compact[0] + parts.zfill(4), ev, mv, tv)
                unpadded = compact[0] + parts.lstrip("0")
                if unpadded != compact[0] + parts.zfill(4):
                    _register(unpadded, ev, mv, tv)
        if compact.startswith("N"):
            _register("NGC" + compact[1:], ev, mv, tv)

    explicit = {"M101": "M 101", "M1337": "Mrk 1337", "N105A": "N105", "N976A": "N976"}
    for sh0es_name, csv_name in explicit.items():
        if csv_name in err_map and sh0es_name not in err_map:
            _register(sh0es_name, err_map[csv_name], meth_map[csv_name], trace_map[csv_name])

    for anc, (_, e_anc, m_anc) in ANCHOR_SIGMA_SPEC.items():
        if anc not in err_map:
            _register(anc, e_anc, m_anc, "HIGH")

    return err_map, meth_map, trace_map


def fit_latent_prior(sigma_obs: np.ndarray, err_tot: np.ndarray) -> tuple[float, float]:
    """Empirical-Bayes MLE of log-normal population prior u = ln(sigma) ~ N(mu_u, tau_u^2)
    under sigma_obs | u ~ N(exp(u), err_tot^2).
    """
    sig = np.asarray(sigma_obs, dtype=float)
    err = np.asarray(err_tot, dtype=float)

    def nll(p):
        mu_u, log_tau = p
        tau = np.exp(np.clip(log_tau, -4.0, 1.5))
        u_grid = mu_u + np.sqrt(2.0) * tau * _GH_X[None, :]
        s_grid = np.exp(u_grid)
        ll = (
            -0.5 * ((sig[:, None] - s_grid) / err[:, None]) ** 2
            - np.log(err[:, None])
            - 0.5 * np.log(2.0 * np.pi)
            + _GH_LOGW[None, :]
        )
        m = np.max(ll, axis=1)
        return float(-np.sum(m + np.log(np.sum(np.exp(ll - m[:, None]), axis=1))))

    init_mu = float(np.mean(np.log(np.maximum(sig, 5.0))))
    init_tau = float(max(np.std(np.log(np.maximum(sig, 5.0))), 0.15))
    res = optimize.minimize(
        nll,
        [init_mu, np.log(init_tau)],
        method="Nelder-Mead",
        options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 1000},
    )
    return float(res.x[0]), float(np.exp(np.clip(res.x[1], -4.0, 1.5)))


def fit_method_priors(
    sigma_obs: np.ndarray,
    err_tot: np.ndarray,
    methods,
    prior_mode: str = "method_specific",
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit empirical-Bayes latent priors (separate by method or shared)."""
    sig = np.asarray(sigma_obs, dtype=float)
    err = np.asarray(err_tot, dtype=float)
    hi = is_hi_proxy(methods)
    mu_all, tau_all = fit_latent_prior(sig, err)
    info = {
        "prior_mode": prior_mode,
        "shared": {"mu_ln_sigma": mu_all, "median_sigma_kms": float(np.exp(mu_all)), "tau_ln_sigma": tau_all},
    }
    if prior_mode == "method_specific" and np.sum(hi) >= 3 and np.sum(~hi) >= 3:
        mu_st, tau_st = fit_latent_prior(sig[~hi], err[~hi])
        mu_hi, tau_hi = fit_latent_prior(sig[hi], err[hi])
        mu_i = np.where(hi, mu_hi, mu_st)
        tau_i = np.where(hi, tau_hi, tau_st)
        info["stellar_absorption"] = {
            "n_hosts": int(np.sum(~hi)),
            "mu_ln_sigma": mu_st,
            "median_sigma_kms": float(np.exp(mu_st)),
            "tau_ln_sigma": tau_st,
        }
        info["hi_linewidth_proxy"] = {
            "n_hosts": int(np.sum(hi)),
            "mu_ln_sigma": mu_hi,
            "median_sigma_kms": float(np.exp(mu_hi)),
            "tau_ln_sigma": tau_hi,
        }
    else:
        mu_i = np.full(len(sig), mu_all, dtype=float)
        tau_i = np.full(len(sig), tau_all, dtype=float)
    return mu_i, tau_i, info


def build_posterior_quadrature(
    sigma_obs: np.ndarray,
    err_tot: np.ndarray,
    mu_i: np.ndarray,
    tau_i: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 64-point Gauss-Legendre posterior quadrature (u_nodes, log_weights)
    for p(u_i | sigma_obs,i) proportional to N(sigma_obs,i; e^u_i, e_tot,i^2) N(u_i; mu_i, tau_i^2).
    """
    sig = np.asarray(sigma_obs, dtype=float)
    err = np.asarray(err_tot, dtype=float)
    n = len(sig)
    u_nodes = np.empty((n, len(_GL_X)), dtype=float)
    log_w = np.empty((n, len(_GL_X)), dtype=float)

    for i in range(n):
        def neg_lp(u):
            s = np.exp(u)
            return 0.5 * ((sig[i] - s) / err[i]) ** 2 + 0.5 * ((u - mu_i[i]) / tau_i[i]) ** 2

        rm = optimize.minimize_scalar(neg_lp, bounds=(np.log(3.0), np.log(700.0)), method="bounded")
        u0 = float(rm.x)
        s0 = float(np.exp(u0))
        h2 = ((s0 ** 2 + s0 * (s0 - sig[i])) / (err[i] ** 2)) + 1.0 / (tau_i[i] ** 2)
        usd = 1.0 / np.sqrt(max(h2, 1.0 / (tau_i[i] ** 2)))
        lo = max(np.log(2.0), u0 - 6.5 * usd)
        hi = min(np.log(900.0), u0 + 6.5 * usd)
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        ui = mid + half * _GL_X
        wi = half * _GL_W
        lp = -0.5 * ((sig[i] - np.exp(ui)) / err[i]) ** 2 - 0.5 * ((ui - mu_i[i]) / tau_i[i]) ** 2 + np.log(wi)
        lp -= np.max(lp)
        lp -= np.log(np.sum(np.exp(lp)))
        u_nodes[i] = ui
        log_w[i] = lp

    return u_nodes, log_w


def sample_host_sigma_posterior(
    sigma_obs: float,
    err_tot: float,
    mu_u: float | None,
    tau_u: float | None,
    n_draws: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw exact posterior samples of latent sigma_i via inverse-CDF on a fine grid.
    If mu_u is None (anchor host), sample truncated positive Gaussian around sigma_obs.
    """
    if mu_u is None or tau_u is None:
        s_grid = np.linspace(max(2.0, sigma_obs - 6.0 * err_tot), sigma_obs + 6.0 * err_tot, 600)
        lp = -0.5 * ((sigma_obs - s_grid) / err_tot) ** 2
        lp -= np.max(lp)
        p = np.exp(lp)
        p /= np.sum(p)
        cdf = np.cumsum(p)
        return np.interp(rng.random(n_draws), cdf, s_grid)

    u_grid = np.linspace(np.log(3.0), np.log(700.0), 600)
    lp = -0.5 * ((sigma_obs - np.exp(u_grid)) / err_tot) ** 2 - 0.5 * ((u_grid - mu_u) / tau_u) ** 2
    lp -= np.max(lp)
    p = np.exp(lp)
    p /= np.sum(p)
    cdf = np.cumsum(p)
    return np.exp(np.interp(rng.random(n_draws), cdf, u_grid))


def fit_velocity_eiv(
    cz_obs: np.ndarray,
    d_obs: np.ndarray,
    g_nodes: np.ndarray,
    log_w: np.ndarray,
    sigma_mu: np.ndarray,
    sigma_v: float,
    compute_profile: bool = True,
) -> dict:
    """Exact marginalized velocity-space likelihood:

        cz_i = d_i * (H_app + Gamma * g_i(sigma_i)) + noise,

    integrated over each host's exact posterior quadrature (g_nodes, log_w).
    Works identically for linear X_i(sigma_i) or any nonlinear bounded response g_i(sigma_i).
    """
    cz_obs = np.asarray(cz_obs, dtype=float)
    d_obs = np.asarray(d_obs, dtype=float)
    g_nodes = np.asarray(g_nodes, dtype=float)
    log_w = np.asarray(log_w, dtype=float)
    sigma_mu = np.asarray(sigma_mu, dtype=float)
    n = len(cz_obs)

    post_w = np.exp(log_w)
    g_mean = np.sum(post_w * g_nodes, axis=1)
    g_norm = float(np.max(np.abs(g_mean)))
    gamma_scale = 1.0 / g_norm if g_norm > 0 else 1e7
    g_scaled = g_nodes * gamma_scale

    def nll(params):
        H_app, g_p, s_int = params[0], params[1], max(params[2], 0.01)
        cz_mod = d_obs[:, None] * (H_app + g_p * g_scaled)
        resid = cz_obs[:, None] - cz_mod
        var = sigma_v ** 2 + (LN10_OVER_5 * np.abs(cz_mod) * sigma_mu[:, None]) ** 2 + s_int ** 2
        var = np.maximum(var, 0.01)
        lt = -0.5 * (resid ** 2 / var + np.log(var)) + log_w
        m = np.max(lt, axis=1)
        return float(-np.sum(m + np.log(np.sum(np.exp(lt - m[:, None]), axis=1))))

    # Linear initializer using posterior means
    design = np.column_stack([np.ones(n), g_mean * gamma_scale])
    H0_init, g0_init = np.linalg.lstsq(design, cz_obs / d_obs, rcond=None)[0]
    g_bound = 100.0 * 1e7 / gamma_scale if gamma_scale > 1e3 else 250.0
    bounds = [(30.0, 90.0), (-g_bound, g_bound), (0.01, 250.0)]

    best = None
    for si0 in (0.05, 50.0, 150.0):
        r = optimize.minimize(nll, [np.clip(H0_init, 40.0, 85.0), np.clip(g0_init, -g_bound * 0.5, g_bound * 0.5), si0],
                              method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r

    # Nested null (Gamma = 0)
    best_null = None
    for si0 in (0.05, 50.0, 150.0):
        rn = optimize.minimize(
            lambda p: nll([p[0], 0.0, p[1]]),
            [best.x[0], si0],
            method="L-BFGS-B",
            bounds=[bounds[0], bounds[2]],
        )
        if best_null is None or rn.fun < best_null.fun:
            best_null = rn

    d2ll = float(max(0.0, 2.0 * (best_null.fun - best.fun)))
    H_app, g_hat, s_int = float(best.x[0]), float(best.x[1]), float(best.x[2])
    Gamma_hat = g_hat * gamma_scale
    lrt_sig = float(np.sign(Gamma_hat) * np.sqrt(d2ll))

    prof_lo, prof_hi, se_gamma = np.nan, np.nan, np.nan
    if compute_profile:
        target = best.fun + 0.5

        def prof_nll(gp):
            r = optimize.minimize(
                lambda p: nll([p[0], gp, p[1]]),
                [H_app, s_int],
                method="L-BFGS-B",
                bounds=[bounds[0], bounds[2]],
            )
            return float(r.fun)

        def find_root(direction):
            step = max(0.25, 0.15 * abs(g_hat))
            inner = g_hat
            outer = g_hat + direction * step
            while bounds[1][0] < outer < bounds[1][1] and prof_nll(outer) < target:
                inner = outer
                step *= 1.8
                outer = g_hat + direction * step
            outer = float(np.clip(outer, bounds[1][0], bounds[1][1]))
            if prof_nll(outer) < target:
                return np.nan
            left, right = sorted([inner, outer])
            return float(optimize.brentq(lambda x: prof_nll(x) - target, left, right))

        try:
            lo_p = find_root(-1.0)
            hi_p = find_root(+1.0)
            if np.isfinite(lo_p) and np.isfinite(hi_p):
                prof_lo = lo_p * gamma_scale
                prof_hi = hi_p * gamma_scale
                se_gamma = 0.5 * (prof_hi - prof_lo)
        except (ValueError, RuntimeError):
            pass

    kappa_equiv = Gamma_hat / (LN10_OVER_5 * H_app) if H_app > 0 else np.nan
    kappa_equiv_err = se_gamma / (LN10_OVER_5 * H_app) if (H_app > 0 and np.isfinite(se_gamma)) else np.nan
    logL = float(-best.fun)
    return {
        "n_hosts": int(n),
        "H_app": H_app,
        "Gamma_X": float(Gamma_hat),
        "Gamma_X_err": float(se_gamma),
        "Gamma_X_profile_low": float(prof_lo),
        "Gamma_X_profile_high": float(prof_hi),
        "Gamma_X_sig_wald": float(abs(Gamma_hat) / se_gamma) if (np.isfinite(se_gamma) and se_gamma > 0) else np.nan,
        "Gamma_X_lrt_sig": lrt_sig,
        "delta_2logL_vs_null": d2ll,
        "sigma_int_v": s_int,
        "kappa_equiv": float(kappa_equiv),
        "kappa_equiv_err": float(kappa_equiv_err),
        "logL": logL,
        "logL_null": float(-best_null.fun),
        "AIC": float(-2.0 * logL + 6.0),
        "BIC": float(-2.0 * logL + 3.0 * np.log(n)),
        "status": "converged" if best.success else "fallback",
    }


def fit_differential_kappa_eiv(
    dmu: np.ndarray,
    dmu_err: np.ndarray,
    X_nodes: np.ndarray,
    log_w: np.ndarray,
) -> dict:
    """Exact marginalized TRGB-Cepheid differential likelihood:
        dmu_i = a - kappa_Cep * X_i(sigma_i) + eps_i.
    """
    dmu = np.asarray(dmu, dtype=float)
    dmu_err = np.asarray(dmu_err, dtype=float)
    X_nodes = np.asarray(X_nodes, dtype=float)
    log_w = np.asarray(log_w, dtype=float)
    K_SCALE = 1e5

    def nll(p):
        a, k_p = p[0], p[1]
        mod = a - (k_p * K_SCALE) * X_nodes
        lt = -0.5 * ((dmu[:, None] - mod) / dmu_err[:, None]) ** 2 + log_w
        m = np.max(lt, axis=1)
        return float(-np.sum(m + np.log(np.sum(np.exp(lt - m[:, None]), axis=1))))

    res = optimize.minimize(nll, [float(np.mean(dmu)), 2.5], method="BFGS")
    rn = optimize.minimize_scalar(lambda a: nll([a, 0.0]), bounds=(-1.0, 1.0), method="bounded")
    d2ll = float(max(0.0, 2.0 * (rn.fun - res.fun)))
    k_hat = float(res.x[1] * K_SCALE)
    lrt_sig = float(np.sign(k_hat) * np.sqrt(d2ll))

    target = res.fun + 0.5
    def prof(kp):
        return float(optimize.minimize_scalar(lambda a: nll([a, kp]), bounds=(-1.0, 1.0), method="bounded").fun)

    lo_p = float(optimize.brentq(lambda x: prof(x) - target, -30.0, float(res.x[1])))
    hi_p = float(optimize.brentq(lambda x: prof(x) - target, float(res.x[1]), 40.0))
    se_k = 0.5 * (hi_p - lo_p) * K_SCALE
    return {
        "N_hosts": int(len(dmu)),
        "a_offset": float(res.x[0]),
        "kappa_Cep": k_hat,
        "kappa_Cep_err": float(se_k),
        "kappa_Cep_profile_low": float(lo_p * K_SCALE),
        "kappa_Cep_profile_high": float(hi_p * K_SCALE),
        "kappa_Cep_sig_wald": float(abs(k_hat) / se_k) if se_k > 0 else np.nan,
        "kappa_Cep_lrt_sig": lrt_sig,
        "delta_2logL_vs_null": d2ll,
    }


def fit_ladder_joint_eiv(
    L: np.ndarray,
    y: np.ndarray,
    C: np.ndarray,
    q: np.ndarray,
    y_source: np.ndarray,
    carr_p: np.ndarray,
    carr_z: np.ndarray,
    host_sigma: dict[str, float],
    host_screening: dict[str, float],
    sigma_ref: float,
    project_root: Path,
    anchor_convention: str = "anchor_screened_physical",
    f_sys_stellar: float = CANONICAL_F_SYS_STELLAR,
    f_sys_hi: float = CANONICAL_F_SYS_HI,
    n_mc: int = 12000,
    seed: int = 10302,
    fit_z: bool = True,
) -> dict:
    """Exact full-covariance 3,490-row SH0ES marginal likelihood over latent host
    dispersions via QR/Schur Gram projection.
    """
    err_map, meth_map, _ = load_host_sigma_uncertainty_maps(project_root)

    Lc = np.linalg.cholesky(C)
    A_w = linalg.solve_triangular(Lc, L, lower=True, check_finite=False)
    y_w = linalg.solve_triangular(Lc, y, lower=True, check_finite=False)
    Q_aw, _ = np.linalg.qr(A_w, mode="reduced")
    y_perp = y_w - Q_aw @ (Q_aw.T @ y_w)
    chi2_base = float(y_perp @ y_perp)

    mu_indices = [i for i, p in enumerate(q) if p.startswith("mu_")]
    mu_names = [q[i] for i in mu_indices]
    anchor_hosts = {"N4258", "LMC", "M31", "MW", "SMC"}

    # Classify Cepheid rows identically to FullLadderLikelihood.build_tep_columns
    row_hosts = []
    for i in range(len(y)):
        nonzero = np.where(np.abs(L[i]) > 0.01)[0]
        params = [q[j] for j in nonzero]
        if "MHW1" not in params:
            row_hosts.append(None)
            continue
        h = None
        if y_source is not None:
            src = str(y_source[i])
            if src.startswith("LMC_"):
                h = "LMC"
            elif src.startswith("MHW1_"):
                h = "MW"
            elif src and src not in {"nan", "None"}:
                h = src
        for idx, mp in zip(mu_indices, mu_names):
            if h is None and abs(L[i, idx]) > 0.01:
                h = mp.replace("mu_", "")
                break
        row_hosts.append(h)

    unique_hosts = sorted(set(h for h in row_hosts if h is not None and h in host_sigma))
    H_cnt = len(unique_hosts)

    # Fit SN-host empirical-Bayes priors cleanly on non-anchor hosts
    sn_hosts = [h for h in unique_hosts if h not in anchor_hosts and h in err_map]
    sn_sigs = np.array([host_sigma[h] for h in sn_hosts], dtype=float)
    sn_errs = np.array([err_map[h] for h in sn_hosts], dtype=float)
    sn_meths = [meth_map[h] for h in sn_hosts]
    sn_etot = compute_total_sigma_error(sn_sigs, sn_errs, sn_meths, f_sys_stellar, f_sys_hi)
    _, _, prior_info = fit_method_priors(sn_sigs, sn_etot, sn_meths, prior_mode="method_specific")
    mu_st = prior_info["stellar_absorption"]["mu_ln_sigma"]
    tau_st = prior_info["stellar_absorption"]["tau_ln_sigma"]
    mu_hi = prior_info["hi_linewidth_proxy"]["mu_ln_sigma"]
    tau_hi = prior_info["hi_linewidth_proxy"]["tau_ln_sigma"]

    X_SCALE = 1e6
    Vp = np.zeros((len(y), H_cnt), dtype=float)
    Vz = np.zeros((len(y), H_cnt), dtype=float)
    for hi, h in enumerate(unique_hosts):
        m = np.array([rh == h for rh in row_hosts])
        Vp[m, hi] = -carr_p[m] * X_SCALE
        if fit_z:
            Vz[m, hi] = -carr_z[m] * X_SCALE

    Vp_w = linalg.solve_triangular(Lc, Vp, lower=True, check_finite=False)
    Vp_p = Vp_w - Q_aw @ (Q_aw.T @ Vp_w)
    gp = Vp_p.T @ y_perp
    Gpp = Vp_p.T @ Vp_p

    if fit_z:
        Vz_w = linalg.solve_triangular(Lc, Vz, lower=True, check_finite=False)
        Vz_p = Vz_w - Q_aw @ (Q_aw.T @ Vz_w)
        gz = Vz_p.T @ y_perp
        Gpz = Vp_p.T @ Vz_p
        Gzz = Vz_p.T @ Vz_p

    # Exact baseline vector for verification/init
    X_ex = np.zeros(H_cnt, dtype=float)
    for hi, h in enumerate(unique_hosts):
        if h in anchor_hosts and anchor_convention == "anchor_reference_zero":
            X_ex[hi] = 0.0
        else:
            S_h = host_screening.get(h, 1.0)
            X_ex[hi] = (S_h * host_sigma[h] ** 2 - sigma_ref ** 2) / C_SQUARED_KM_S

    # Sample latent X_draws from exact per-host posterior CDFs
    rng = np.random.default_rng(seed)
    X_draws = np.zeros((n_mc, H_cnt), dtype=float)
    for hi, h in enumerate(unique_hosts):
        if h in anchor_hosts and anchor_convention == "anchor_reference_zero":
            X_draws[:, hi] = 0.0
            continue
        S_h = host_screening.get(h, 1.0)
        if h in anchor_hosts:
            s0, ec, mt = ANCHOR_SIGMA_SPEC[h]
            et = float(np.sqrt(ec ** 2 + (f_sys_stellar * s0) ** 2))
            sd = sample_host_sigma_posterior(s0, et, None, None, n_mc, rng)
        else:
            s0 = float(host_sigma[h])
            ec = float(err_map.get(h, 0.10 * s0))
            mt = meth_map.get(h, "stellar absorption")
            fsys = f_sys_hi if "HI" in mt else f_sys_stellar
            et = float(np.sqrt(ec ** 2 + (fsys * s0) ** 2))
            mu_p, tau_p = (mu_hi, tau_hi) if "HI" in mt else (mu_st, tau_st)
            sd = sample_host_sigma_posterior(s0, et, mu_p, tau_p, n_mc, rng)
        X_draws[:, hi] = (S_h * sd ** 2 - sigma_ref ** 2) / C_SQUARED_KM_S

    q_gp = X_draws @ gp
    q_pp = np.einsum("ij,jk,ik->i", X_draws, Gpp, X_draws)

    if not fit_z:
        k_init = float((X_ex @ gp) / max(X_ex @ Gpp @ X_ex, 1e-18))

        def marg_nll_1d(kp):
            dchi2 = -2.0 * kp * q_gp + (kp ** 2) * q_pp
            ll_i = -0.5 * dchi2
            m = np.max(ll_i)
            return float(-(m + np.log(np.mean(np.exp(ll_i - m)))))

        r1 = optimize.minimize(lambda x: marg_nll_1d(x[0]), [k_init], method="BFGS")
        kp_hat = float(r1.x[0])
        h = max(abs(kp_hat) * 1e-3, 1e-5)
        h2 = (marg_nll_1d(kp_hat + h) - 2.0 * r1.fun + marg_nll_1d(kp_hat - h)) / (h ** 2)
        se_kp = float(1.0 / np.sqrt(max(h2, 1e-12)))
        d2ll = float(max(0.0, 2.0 * (marg_nll_1d(0.0) - r1.fun)))
        return {
            "anchor_convention": anchor_convention,
            "kappaP_eiv": float(kp_hat * X_SCALE),
            "kappaP_eiv_err": float(se_kp * X_SCALE),
            "kappaP_eiv_wald_sig": float(abs(kp_hat) / se_kp),
            "kappaP_eiv_lrt_sig": float(np.sign(kp_hat) * np.sqrt(d2ll)),
            "delta_2logL_vs_null": d2ll,
            "chi2_base": chi2_base,
            "n_mc": int(n_mc),
        }

    q_gz = X_draws @ gz
    q_pz = np.einsum("ij,jk,ik->i", X_draws, Gpz, X_draws)
    q_zz = np.einsum("ij,jk,ik->i", X_draws, Gzz, X_draws)

    M2 = np.array([
        [X_ex @ Gpp @ X_ex, X_ex @ Gpz @ X_ex],
        [X_ex @ Gpz @ X_ex, X_ex @ Gzz @ X_ex],
    ])
    rhs2 = np.array([X_ex @ gp, X_ex @ gz])
    k_init = np.linalg.solve(M2, rhs2)

    def marg_nll_2d(p):
        kp, kz = float(p[0]), float(p[1])
        dchi2 = (
            -2.0 * kp * q_gp
            - 2.0 * kz * q_gz
            + (kp ** 2) * q_pp
            + 2.0 * kp * kz * q_pz
            + (kz ** 2) * q_zz
        )
        ll_i = -0.5 * dchi2
        m = np.max(ll_i)
        return float(-(m + np.log(np.mean(np.exp(ll_i - m)))))

    r2 = optimize.minimize(marg_nll_2d, k_init, method="BFGS")
    f0 = float(r2.fun)
    h_step = np.maximum(np.abs(r2.x) * 1e-3, 1e-4)
    H_mat = np.zeros((2, 2), dtype=float)
    for a in range(2):
        for b in range(2):
            if a == b:
                e = np.zeros(2)
                e[a] = h_step[a]
                H_mat[a, a] = (marg_nll_2d(r2.x + e) - 2.0 * f0 + marg_nll_2d(r2.x - e)) / (h_step[a] ** 2)
            else:
                ea = np.zeros(2)
                eb = np.zeros(2)
                ea[a] = h_step[a]
                eb[b] = h_step[b]
                H_mat[a, b] = (
                    marg_nll_2d(r2.x + ea + eb)
                    - marg_nll_2d(r2.x + ea - eb)
                    - marg_nll_2d(r2.x - ea + eb)
                    + marg_nll_2d(r2.x - ea - eb)
                ) / (4.0 * h_step[a] * h_step[b])
    cov_m = np.linalg.inv(H_mat)
    se_m = np.sqrt(np.maximum(np.diag(cov_m), 1e-18))
    corr_pz = float(cov_m[0, 1] / (se_m[0] * se_m[1]))

    r_kz_only = optimize.minimize_scalar(lambda z: marg_nll_2d([0.0, z]), bounds=(-15.0, 15.0), method="bounded")
    r_kp_only = optimize.minimize_scalar(lambda p: marg_nll_2d([p, 0.0]), bounds=(-15.0, 15.0), method="bounded")
    d2ll_kp = float(max(0.0, 2.0 * (r_kz_only.fun - f0)))
    d2ll_kz = float(max(0.0, 2.0 * (r_kp_only.fun - f0)))
    d2ll_joint = float(max(0.0, 2.0 * (marg_nll_2d([0.0, 0.0]) - f0)))

    return {
        "anchor_convention": anchor_convention,
        "kappaP_eiv": float(r2.x[0] * X_SCALE),
        "kappaP_eiv_err": float(se_m[0] * X_SCALE),
        "kappaP_eiv_wald_sig": float(abs(r2.x[0]) / se_m[0]),
        "kappaP_eiv_lrt_sig": float(np.sign(r2.x[0]) * np.sqrt(d2ll_kp)),
        "kappaZ_eiv": float(r2.x[1] * X_SCALE),
        "kappaZ_eiv_err": float(se_m[1] * X_SCALE),
        "kappaZ_eiv_wald_sig": float(abs(r2.x[1]) / se_m[1]),
        "kappaZ_eiv_lrt_sig": float(np.sign(r2.x[1]) * np.sqrt(d2ll_kz)),
        "corr_kappaP_kappaZ_eiv": corr_pz,
        "delta_2logL_joint_vs_null": d2ll_joint,
        "delta_2logL_kappaP_given_kappaZ": d2ll_kp,
        "delta_2logL_kappaZ_given_kappaP": d2ll_kz,
        "chi2_base": chi2_base,
        "n_mc": int(n_mc),
    }


def run_injection_recovery_eiv(
    sigma_base: np.ndarray,
    err_cat: np.ndarray,
    methods,
    S_arr: np.ndarray,
    d_obs: np.ndarray,
    mu_err: np.ndarray,
    sigma_ref: float,
    sigma_v: float = 250.0,
    gammas_true: tuple[float, ...] = (0.0, 2.0e7, 4.0e7),
    n_trials: int = 100,
    seed: int = 10301,
    f_sys_stellar: float = CANONICAL_F_SYS_STELLAR,
    f_sys_hi: float = CANONICAL_F_SYS_HI,
) -> dict:
    """Validate unbiased recovery of Gamma_X under the exact nonlinear
    sigma^2 errors-in-variables measurement model across the empirical
    method-specific error distribution.
    """
    from scripts.steps.step_39_environment_slope_decomposition import fit_gamma

    sig_base = np.asarray(sigma_base, dtype=float)
    ec = np.asarray(err_cat, dtype=float)
    S_arr = np.asarray(S_arr, dtype=float)
    d_obs = np.asarray(d_obs, dtype=float)
    mu_err = np.asarray(mu_err, dtype=float)
    hi = is_hi_proxy(methods)
    err_tot = compute_total_sigma_error(sig_base, ec, methods, f_sys_stellar, f_sys_hi)
    frac_err = err_tot / sig_base
    mu_i, tau_i, prior_info = fit_method_priors(sig_base, err_tot, methods, prior_mode="method_specific")
    mu_st = prior_info["stellar_absorption"]["mu_ln_sigma"]
    tau_st = prior_info["stellar_absorption"]["tau_ln_sigma"]
    mu_hi = prior_info["hi_linewidth_proxy"]["mu_ln_sigma"]
    tau_hi = prior_info["hi_linewidth_proxy"]["tau_ln_sigma"]

    rng = np.random.default_rng(seed)
    H_true = 68.5
    out = {
        "n_trials_per_case": int(n_trials),
        "sigma_v_kms": float(sigma_v),
        "f_sys_stellar": float(f_sys_stellar),
        "f_sys_hi": float(f_sys_hi),
        "cases": {},
    }

    for g_true in gammas_true:
        g_ex_list, g_eiv_list, lrt_eiv_list = [], [], []
        for _ in range(n_trials):
            u_true = np.where(hi, rng.normal(mu_hi, tau_hi, len(sig_base)), rng.normal(mu_st, tau_st, len(sig_base)))
            s_true = np.exp(u_true)
            e_trial = frac_err * s_true
            s_obs = s_true + rng.normal(0.0, e_trial)
            for _retry in range(20):
                bad = s_obs <= 5.0
                if not np.any(bad):
                    break
                s_obs[bad] = s_true[bad] + rng.normal(0.0, e_trial[bad])
            s_obs = np.maximum(s_obs, 5.0)

            X_true = (S_arr * s_true ** 2 - sigma_ref ** 2) / C_SQUARED_KM_S
            X_true_c = X_true - np.mean(X_true)
            cz_true = d_obs * (H_true + g_true * X_true_c)
            sd_cz = np.sqrt(sigma_v ** 2 + (LN10_OVER_5 * np.abs(cz_true) * mu_err) ** 2)
            cz_sim = cz_true + rng.normal(0.0, sd_cz)

            X_obs = (S_arr * s_obs ** 2 - sigma_ref ** 2) / C_SQUARED_KM_S
            X_obs_c = X_obs - np.mean(X_obs)
            re = fit_gamma(cz_sim, d_obs, X_obs_c, mu_err, sigma_v, compute_uncertainty=False)
            g_ex_list.append(re["Gamma_X"])

            mu_tr, tau_tr, _ = fit_method_priors(s_obs, e_trial, methods, prior_mode="method_specific")
            u_n, lw_n = build_posterior_quadrature(s_obs, e_trial, mu_tr, tau_tr)
            X_n = (S_arr[:, None] * np.exp(2.0 * u_n) - sigma_ref ** 2) / C_SQUARED_KM_S - float(np.mean(X_obs))
            r_eiv = fit_velocity_eiv(cz_sim, d_obs, X_n, lw_n, mu_err, sigma_v, compute_profile=False)
            g_eiv_list.append(r_eiv["Gamma_X"])
            lrt_eiv_list.append(r_eiv["Gamma_X_lrt_sig"])

        g_ex = np.asarray(g_ex_list, dtype=float)
        g_eiv = np.asarray(g_eiv_list, dtype=float)
        lrt_eiv = np.asarray(lrt_eiv_list, dtype=float)
        key = f"gamma_{g_true:.1e}"
        out["cases"][key] = {
            "gamma_true": float(g_true),
            "exact_mean": float(np.mean(g_ex)),
            "exact_median": float(np.median(g_ex)),
            "exact_std": float(np.std(g_ex)),
            "exact_recovery_ratio": float(np.mean(g_ex) / g_true) if g_true != 0 else None,
            "eiv_mean": float(np.mean(g_eiv)),
            "eiv_median": float(np.median(g_eiv)),
            "eiv_std": float(np.std(g_eiv)),
            "eiv_recovery_ratio": float(np.mean(g_eiv) / g_true) if g_true != 0 else None,
            "eiv_false_positive_2sigma": float(np.mean(np.abs(lrt_eiv) >= 2.0)) if g_true == 0 else None,
        }
    return out
