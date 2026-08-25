"""
Faz 3 son -- DUZELTILMIS (simetrik) final test sonuclarindan LightGBM vs
XGBoost pratik onem sayilarini (mutlak TP/TN/FP/FN + net kazanc) yeniden
uretir. 11b_bootstrap_practical_significance.py ile AYNI yontem, YENI
(fair-HP, simetrik) tahminlerle.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import confusion_matrix, f1_score

from pipeline import load_splits

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
MODELS_DIR = ROOT / "results" / "models"


def main():
    train, val, test, feature_cols = load_splits()
    y_test = test["binary_label"].values
    n = len(y_test)

    fair_hp = pd.read_csv(TABLES_DIR / "phase2_2_fair_hp_search_results.csv")
    scaler = joblib.load(MODELS_DIR / "robust_scaler_fair_hp.joblib")
    test_scaled = pd.DataFrame(scaler.transform(test[feature_cols]), columns=feature_cols, index=test.index)

    preds = {}
    for name in ["LightGBM", "XGBoost"]:
        model = joblib.load(MODELS_DIR / f"{name}_fair_hp.joblib")
        threshold = fair_hp.loc[fair_hp["model"] == name, "esik"].values[0]
        proba = model.predict_proba(test_scaled)[:, 1]
        preds[name] = (proba >= threshold).astype(int)

    cm_lgbm = confusion_matrix(y_test, preds["LightGBM"])
    cm_xgb = confusion_matrix(y_test, preds["XGBoost"])
    tn_l, fp_l, fn_l, tp_l = cm_lgbm.ravel()
    tn_x, fp_x, fn_x, tp_x = cm_xgb.ravel()

    print(f"LightGBM (fair-HP): TP={tp_l:,} TN={tn_l:,} FP={fp_l:,} FN={fn_l:,} F1={f1_score(y_test, preds['LightGBM']):.4f}")
    print(f"XGBoost  (fair-HP): TP={tp_x:,} TN={tn_x:,} FP={fp_x:,} FN={fn_x:,} F1={f1_score(y_test, preds['XGBoost']):.4f}")
    print(f"\nFN farkı (LightGBM-XGBoost): {fn_l - fn_x:+,}")
    print(f"FP farkı (LightGBM-XGBoost): {fp_l - fp_x:+,}")

    lgbm_correct = (preds["LightGBM"] == y_test)
    xgb_correct = (preds["XGBoost"] == y_test)
    lgbm_only = int((lgbm_correct & ~xgb_correct).sum())
    xgb_only = int((xgb_correct & ~lgbm_correct).sum())
    net_gain = lgbm_only - xgb_only

    print(f"\nSadece LightGBM'in doğru bildiği satır: {lgbm_only:,}")
    print(f"Sadece XGBoost'un doğru bildiği satır: {xgb_only:,}")
    print(f"NET KAZANÇ (LightGBM lehine): {net_gain:,} satır / {n:,} = %{100*net_gain/n:.4f}")

    pd.Series({
        "tp_lgbm": tp_l, "tn_lgbm": tn_l, "fp_lgbm": fp_l, "fn_lgbm": fn_l,
        "tp_xgb": tp_x, "tn_xgb": tn_x, "fp_xgb": fp_x, "fn_xgb": fn_x,
        "fn_farki": fn_l - fn_x, "fp_farki": fp_l - fp_x,
        "sadece_lightgbm_dogru": lgbm_only, "sadece_xgboost_dogru": xgb_only,
        "net_kazanc_satir": net_gain, "net_kazanc_oran": net_gain / n,
    }).to_csv(TABLES_DIR / "phase3_practical_significance_final.csv", header=["deger"])

    print("\nTAMAMLANDI.")


if __name__ == "__main__":
    main()
