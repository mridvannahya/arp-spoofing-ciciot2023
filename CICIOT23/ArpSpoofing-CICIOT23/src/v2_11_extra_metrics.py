# -*- coding: utf-8 -*-
"""
v2 - Adim 11: HAKEM TALEPLERI ICIN EK OLCUTLER (yeniden egitim YOK).

Kaydedilmis NIHAI modeller ve nihai olceklendirici yeniden kullanilir; hicbir
model yeniden egitilmez, hicbir karar yeniden verilmez -- yalnizca zaten
dondurulmus konfigurasyonlarin ek ozetleri hesaplanir.

Uretilenler:
  (1) Gozlenen (tek-gecis) nokta tahminleri  -> bootstrap ortalamasiyla yan yana
      konabilmesi icin (hakem D1: "bootstrap ortalamasi yanli tahmincidir").
  (2) SABIT YANLIS-POZITIF ORANINDA duyarlilik: esik VALIDATION uzerinde
      FPR=%0.1 ve %1 olacak sekilde secilir, sonra TEST'te duyarlilik olculur.
      Esigin test uzerinde secilmemesi kritiktir (test'e ayar yapilmaz).
  (3) MCC ve dengeli dogruluk (nihai esikte).
  (4) ARP oznitelinin KENDI tek-degiskenli skoru (ROC-AUC + Cliff's delta),
      "gorev tek bir ARP bayragiyla onemsiz degildir" iddiasini sayilastirmak icin.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import (f1_score, precision_score, recall_score,
                             matthews_corrcoef, balanced_accuracy_score,
                             roc_auc_score, confusion_matrix)

from v2_pipeline import load_splits, TABLES_DIR, MODELS_DIR


def fpr_of(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return fp / (fp + tn)


def thr_at_fpr(y_val, proba_val, target):
    """VALIDATION uzerinde FPR <= target saglayan EN DUSUK esik (en yuksek duyarlilik)."""
    order = np.unique(proba_val)[::-1]
    lo, hi = 0, len(order) - 1
    best = 1.0
    for t in np.quantile(order, np.linspace(0, 1, 400)):
        if fpr_of(y_val, (proba_val >= t).astype(int)) <= target:
            best = min(best, t)
    return float(best)


def main():
    print("=== v2 Adim 11: ek olcutler (yeniden egitim yok) ===", flush=True)
    train, val, test, feature_cols = load_splits()
    y_train = train["binary_label"].values
    y_val, y_test = val["binary_label"].values, test["binary_label"].values

    scaler = joblib.load(MODELS_DIR / "robust_scaler_final.joblib")
    val_s = pd.DataFrame(scaler.transform(val[feature_cols]), columns=feature_cols)
    test_s = pd.DataFrame(scaler.transform(test[feature_cols]), columns=feature_cols)

    with open(TABLES_DIR / "v2_final_configs.json") as f:
        cfg = json.load(f)

    rows = []
    for name in ["LightGBM", "XGBoost", "CatBoost", "RandomForest", "MLP", "LogisticRegression"]:
        mdl = joblib.load(MODELS_DIR / f"{name}_FINAL.joblib")
        thr = float(cfg[name]["esik"])
        p_val = mdl.predict_proba(val_s)[:, 1]
        p_test = mdl.predict_proba(test_s)[:, 1]
        pred = (p_test >= thr).astype(int)

        r = {"model": name, "esik": thr,
             "gozlenen_f1": f1_score(y_test, pred),
             "gozlenen_kesinlik": precision_score(y_test, pred),
             "gozlenen_duyarlilik": recall_score(y_test, pred),
             "gozlenen_fpr": fpr_of(y_test, pred),
             "mcc": matthews_corrcoef(y_test, pred),
             "dengeli_dogruluk": balanced_accuracy_score(y_test, pred),
             "test_roc_auc": roc_auc_score(y_test, p_test)}
        for tgt, lab in ((0.001, "001"), (0.01, "01")):
            t = thr_at_fpr(y_val, p_val, tgt)
            pr = (p_test >= t).astype(int)
            r[f"esik_fpr{lab}"] = t
            r[f"duyarlilik_fpr{lab}"] = recall_score(y_test, pr)
            r[f"gerceklesen_test_fpr{lab}"] = fpr_of(y_test, pr)
        rows.append(r)
        print(f"  {name}: F1={r['gozlenen_f1']:.4f} MCC={r['mcc']:.4f} "
              f"rec@FPR0.1%={r['duyarlilik_fpr001']:.4f} rec@FPR1%={r['duyarlilik_fpr01']:.4f}",
              flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "v2_extra_metrics.csv", index=False)

    # --- (4) ARP oznitelinin kendi tek-degiskenli gucu (egitim bolumu) ---
    x = train["ARP"].values.astype(float)
    auc = roc_auc_score(y_train, x)
    a, b = x[y_train == 0], x[y_train == 1]
    u = mannwhitneyu(a, b, alternative="two-sided").statistic
    delta = 2 * u / (len(a) * len(b)) - 1
    arp = {"oznitelik": "ARP", "roc_auc_yonsuz": max(auc, 1 - auc),
           "cliffs_delta": float(delta), "mutlak_cliffs_delta": abs(float(delta))}
    with open(TABLES_DIR / "v2_arp_feature_univariate.json", "w") as f:
        json.dump(arp, f, indent=2)
    print(f"\n  ARP oznitelik: yonsuz ROC-AUC={arp['roc_auc_yonsuz']:.4f} "
          f"|Cliff's delta|={arp['mutlak_cliffs_delta']:.4f}", flush=True)
    print("\nYazildi: v2_extra_metrics.csv, v2_arp_feature_univariate.json", flush=True)


if __name__ == "__main__":
    main()
