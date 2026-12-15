"""Regression tests for Step 62 SH0ES Cepheid period decoding (#102 / #123)."""
import json
from pathlib import Path
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
STEP_62_JSON = REPO_ROOT / "results" / "outputs" / "step_62_q_structure_derivation.json"
STEP_62_SCRIPT = REPO_ROOT / "scripts" / "steps" / "step_62_q_structure_derivation.py"


def test_step_62_uncenters_bW_column_by_adding_one():
    """bW in the R22 design matrix is log10(P/1 d) - 1; Step 62 must add +1.0."""
    src = STEP_62_SCRIPT.read_text(encoding="utf-8")
    assert "logP_centered + 1.0" in src, "Step 62 must add +1.0 to centered bW column"
    assert "P = np.where(cep_mask, 10.0 ** logP_true, 0.0)" in src


def test_step_62_json_has_corrected_lambda0_and_product_constraint():
    """Verify factor-100 period decoding fix in committed Step 62 output."""
    d = json.loads(STEP_62_JSON.read_text(encoding="utf-8"))
    part_d = d["part_D_bidirectional_rhoT_cross_validation"]

    # Fitted |kappa_P2| must be ~1.352e4 mag (not 1.352e6 mag) under symmetric two-factor anchor screening
    kappa_abs = float(part_d["kappa_P2_fitted_abs_mag"])
    assert 1.0e4 < kappa_abs < 1.6e4, f"Unexpected |kappa_P2|={kappa_abs}"

    # Constrained product lambda0 * rho_T must be ~0.226 ± 0.084 g cm^-3
    prod = float(part_d["lambda0_rho_T_product_g_cm3"])
    prod_err = float(part_d["lambda0_rho_T_product_err_g_cm3"])
    assert np.isclose(prod, 0.22607, rtol=0.02), f"Unexpected lambda0*rho_T={prod}"
    assert np.isclose(prod_err, 0.08365, rtol=0.02), f"Unexpected err={prod_err}"

    # Implied lambda0 at rho_T = 20 g cm^-3 must be ~0.01130 (not ~1.130)
    lam20 = float(part_d["implied_lambda0_across_GNSS_window_band"]["rho_T_20_g_cm3"])
    assert np.isclose(lam20, 0.011304, rtol=0.02), f"Unexpected implied_lambda0={lam20}"
    assert lam20 < 0.05, "Factor-100 period-decoding artifact regression detected"
