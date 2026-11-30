# -*- coding: utf-8 -*-
"""
v2 - Adim 24: ALTI MODEL icin PR-AUC ve ROC-AUC guven araliklari, B=10{,}000.

Adim 21 sayim-tabanli olcutleri (F1 vb.) B=100{,}000 ile uretti. Siralama
tabanli olcutler (PR-AUC, ROC-AUC) yeniden orneklem basina siralama
gerektirdigi icin cok daha pahalidir; bunlar B=10{,}000 ile uretilir.
Her yeniden orneklemde AYNI indeksler alti modele birden uygulanir.

Cikti, Sekil 6'nin (fig06) hata cubuklarini ve Tablo III'un PR-AUC/ROC-AUC
sutunlarini besleyecek guncel bir v2_final_test_full_metrics.csv uretir.
Model egitimi veya esik secimi YOKTUR.
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from v2_pipeline import load_splits, fit_transform_scaler, TABLES_DIR, MODELS_DIR

B = 10_000
SEED = 42
MODELS = ["LightGBM", "XGBoost", "CatBoost", "RandomForest", "MLP",
          "LogisticRegression"]


def main():
    t0 = time.time()
    train, val, test, fc = load_splits()
    y = test.binary_label.values.astype(np.int8)
    _, (tr_s, va_s, te_s) = fit_transform_scaler(train, val, test, feature_cols=fc)

    proba = {}
    for m in MODELS:
        mdl = joblib.load(MODELS_DIR / f"{m}_FINAL.joblib")
        proba[m] = mdl.predict_proba(te_s)[:, 1]
    print(f"modeller okundu ({time.time()-t0:.0f}s)", flush=True)

    n = len(y)
    rng = np.random.default_rng(SEED)
    pr = {m: np.empty(B) for m in MODELS}
    rc = {m: np.empty(B) for m in MODELS}
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.min() == yb.max():
            for m in MODELS:
                pr[m][b] = rc[m][b] = np.nan
            continue
        for m in MODELS:
            pb = proba[m][idx]
            pr[m][b] = average_precision_score(yb, pb)
            rc[m][b] = roc_auc_score(yb, pb)
        if (b + 1) % 1000 == 0:
            print(f"   {b+1:,}/{B:,}  ({time.time()-t0:.0f}s)", flush=True)

    sp = pd.read_csv(TABLES_DIR / "v2_single_pass_metrics.csv").set_index("model")
    hb = json.load(open(TABLES_DIR / "v2_highB_bootstrap.json", encoding="utf-8"))

    rows = []
    for m in MODELS:
        a = pr[m][~np.isnan(pr[m])]
        c = rc[m][~np.isnan(rc[m])]
        pl, ph = np.percentile(a, [2.5, 97.5])
        rl, rh = np.percentile(c, [2.5, 97.5])
        g = hb["f1_per_model"][m]["ga"]
        rows.append({
            "model": m,
            "f1_nokta": float(sp.loc[m, "f1"]),
            "f1_ga_alt": g[0], "f1_ga_ust": g[1],
            "pr_auc_nokta": float(sp.loc[m, "pr_auc"]),
            "pr_auc_ga_alt": float(pl), "pr_auc_ga_ust": float(ph),
            "roc_auc_nokta": float(sp.loc[m, "roc_auc"]),
            "roc_auc_ga_alt": float(rl), "roc_auc_ga_ust": float(rh),
            "precision_nokta": float(sp.loc[m, "precision"]),
            "recall_nokta": float(sp.loc[m, "recall"]),
            "fpr_nokta": float(sp.loc[m, "fpr"]),
            "esik": float(sp.loc[m, "esik"]),
        })
        print(f"  {m:20s} PR-AUC={sp.loc[m,'pr_auc']:.4f} [{pl:.4f}, {ph:.4f}]  "
              f"ROC={sp.loc[m,'roc_auc']:.4f} [{rl:.4f}, {rh:.4f}]", flush=True)

    d = pd.DataFrame(rows)
    p = TABLES_DIR / "v2_final_test_highB.csv"
    d.to_csv(p, index=False)
    print(f"\nYAZILDI: {p}  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
