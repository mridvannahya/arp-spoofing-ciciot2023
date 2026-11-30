# -*- coding: utf-8 -*-
"""
v2 - Adim 17: CatBoost bootstrap_type TUTARSIZLIGI (hakem maddesi B8'den turedi).

BULGU: v2_03_hp_search.py CatBoost'u bootstrap_type="Bernoulli" ile kuruyor,
ama v2_04_finalize_test.py'nin build_model'i bu argumani GECIRMIYOR; CatBoost
bu durumda kendi varsayilanina (MVS) dusuyor. Yani CatBoost'un hiperparametreleri
Bernoulli altinda secilmis, raporlanan nihai model ise MVS altinda egitilmis.

Bu script farkin buyuklugunu olcer: ayni nihai parametreler ve ayni esik ile
CatBoost, (a) MVS (raporlanan hali) ve (b) Bernoulli (aramanin kullandigi) ile
yeniden egitilip test bolumunde skorlanir. Hicbir secim karari alinmaz.
"""
import json

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score, average_precision_score, roc_auc_score

from v2_pipeline import load_splits, fit_transform_scaler, TABLES_DIR, MODELS_DIR


def main():
    train, val, test, fc = load_splits()
    y_tr, y_te = train.binary_label.values, test.binary_label.values
    _, (tr_s, va_s, te_s) = fit_transform_scaler(train, val, test, feature_cols=fc)

    with open(TABLES_DIR / "v2_final_configs.json") as f:
        cfg = json.load(f)["CatBoost"]
    params, thr = cfg["params"], float(cfg["esik"])
    print(f"CatBoost nihai parametreler + esik={thr}", flush=True)

    rows = []
    for label, kw in (("MVS (raporlanan nihai)", {}),
                      ("Bernoulli (aramanin kullandigi)",
                       {"bootstrap_type": "Bernoulli"})):
        m = CatBoostClassifier(**params, random_state=42, verbose=0,
                               thread_count=-1, **kw)
        m.fit(tr_s, y_tr)
        p = m.predict_proba(te_s)[:, 1]
        pred = (p >= thr).astype(int)
        r = {"varyant": label,
             "fiili_bootstrap_type": m.get_all_params().get("bootstrap_type"),
             "test_f1": f1_score(y_te, pred),
             "test_pr_auc": average_precision_score(y_te, p),
             "test_roc_auc": roc_auc_score(y_te, p)}
        rows.append(r)
        print(f"  {label:34s} bootstrap={r['fiili_bootstrap_type']:10s} "
              f"F1={r['test_f1']:.6f}  PR-AUC={r['test_pr_auc']:.6f}", flush=True)

    out = pd.DataFrame(rows)
    out["f1_fark_vs_MVS"] = out.test_f1 - out.test_f1.iloc[0]
    out.to_csv(TABLES_DIR / "v2_catboost_bootstrap_check.csv", index=False)
    print("\n=== SONUC ===", flush=True)
    print(out.to_string(index=False), flush=True)
    d = abs(out.test_f1.iloc[1] - out.test_f1.iloc[0])
    print(f"\n|fark| = {d:.6f}  (4 haneye yuvarlanmis: {round(d,4):.4f})", flush=True)
    print(f"Tablo III'teki CatBoost F1 = 0.9165; siralamayi etkiler mi? "
          f"LightGBM 0.9190 / XGBoost 0.9182 ile arasindaki mesafeye bak.", flush=True)


if __name__ == "__main__":
    main()
