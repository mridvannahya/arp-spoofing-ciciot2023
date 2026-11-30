# -*- coding: utf-8 -*-
"""
v2 - Adim 23: Tablo III icin TEK-GECIS nokta kestirimleri.

Adim 21 (B=100{,}000) gosterdi ki bootstrap ORTALAMASI ile tek-gecis degeri
dort ondalikta ARTIK AYNI. Bu, Tablo III'un "her deger 1{,}000 yeniden
orneklemin ortalamasidir, tek-gecisten 4. ondalikta ayrilabilir" seklindeki
dipnotunu gereksiz kiliyor.

Bu betik, tablonun nokta kestirimlerini B'den TAMAMEN bagimsiz hale getirmek
icin her olcutun tek-gecis (tam test bolumu, yeniden orneklemesiz) degerini
hesaplar. Guven araliklari Adim 21'in B=100{,}000 kosumundan gelir.

Model egitimi veya esik secimi YOKTUR.
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (f1_score, precision_score, recall_score,
                             average_precision_score, roc_auc_score,
                             confusion_matrix)

from v2_pipeline import load_splits, fit_transform_scaler, TABLES_DIR, MODELS_DIR

MODELS = ["LightGBM", "XGBoost", "CatBoost", "RandomForest", "MLP",
          "LogisticRegression"]


def main():
    train, val, test, fc = load_splits()
    y = test.binary_label.values
    _, (tr_s, va_s, te_s) = fit_transform_scaler(train, val, test, feature_cols=fc)
    with open(TABLES_DIR / "v2_final_configs.json") as f:
        cfg = json.load(f)

    rows = []
    for m in MODELS:
        mdl = joblib.load(MODELS_DIR / f"{m}_FINAL.joblib")
        p = mdl.predict_proba(te_s)[:, 1]
        thr = float(cfg[m]["esik"])
        yh = (p >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, yh).ravel()
        rows.append({
            "model": m, "esik": thr,
            "f1": f1_score(y, yh),
            "precision": precision_score(y, yh),
            "recall": recall_score(y, yh),
            "pr_auc": average_precision_score(y, p),
            "roc_auc": roc_auc_score(y, p),
            "fpr": fp / (fp + tn),
        })
    d = pd.DataFrame(rows)
    d.to_csv(TABLES_DIR / "v2_single_pass_metrics.csv", index=False)

    hb = json.load(open(TABLES_DIR / "v2_highB_bootstrap.json", encoding="utf-8"))
    print(f"{'model':20s} {'F1':>8s} {'GA (B=100k)':>22s} "
          f"{'Prec':>7s} {'Rec':>7s} {'PR-AUC':>8s} {'ROC':>7s} {'FPR':>7s}")
    for _, r in d.iterrows():
        ga = hb["f1_per_model"][r.model]["ga"]
        print(f"{r.model:20s} {r.f1:8.4f} [{ga[0]:.4f}, {ga[1]:.4f}]   "
              f"{r.precision:7.4f} {r.recall:7.4f} {r.pr_auc:8.4f} "
              f"{r.roc_auc:7.4f} {r.fpr:7.4f}")

    print("\n--- ESKI (B=1000 bootstrap ortalamasi) ile karsilastirma ---")
    old = pd.read_csv(TABLES_DIR / "v2_final_test_full_metrics.csv").set_index("model")
    for _, r in d.iterrows():
        o = old.loc[r.model]
        print(f"  {r.model:20s} F1 tek-gecis={r.f1:.4f}  eski={o.f1_nokta:.4f}  "
              f"{'AYNI' if round(r.f1,4)==round(o.f1_nokta,4) else 'DEGISTI'}")
    print(f"\nYAZILDI: {TABLES_DIR / 'v2_single_pass_metrics.csv'}")


if __name__ == "__main__":
    main()
