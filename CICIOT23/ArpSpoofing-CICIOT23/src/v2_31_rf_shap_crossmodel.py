# -*- coding: utf-8 -*-
"""
v2 - Adim 31: RANDOM FOREST icin TreeSHAP + LightGBM ile capraz-model uyum.

Amac: capraz-model aciklanabilirlik uyumu simdiye kadar yalnizca iki BOOSTING
cercevesi (LightGBM vs XGBoost) arasinda olculmustu. Random Forest mimari
olarak farkli bir aile (bagging + tam agaclar). Uyum orada da yuksek cikarsa
iddia mimari SINIFA genisler; dusuk cikarsa bu da durust ve ilginc bir bulgu.

Ayarlar LightGBM/XGBoost ile AYNI:
  * shap.TreeExplainer(model), arka plan verisi VERILMEZ
    -> feature_perturbation = tree_path_dependent
  * ayni tabakali n=1000 dogrulama ornegi (random_state=42)
  * siralama: ortalama |phi| (mutlak Shapley degeri)

Model egitimi veya esik secimi YOKTUR.
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
import shap
from scipy.stats import kendalltau, weightedtau
from sklearn.model_selection import train_test_split

from v2_pipeline import load_splits, fit_transform_scaler, TABLES_DIR, MODELS_DIR

N_SAMPLE, SEED = 1000, 42


def jac(a, b, k):
    A, B = set(a[:k]), set(b[:k])
    return len(A & B) / len(A | B)


def main():
    t0 = time.time()
    train, val, test, fc = load_splits()
    _, (tr_s, va_s, te_s) = fit_transform_scaler(train, val, test, feature_cols=fc)
    idx, _ = train_test_split(np.arange(len(va_s)), train_size=N_SAMPLE,
                              stratify=val.binary_label.values, random_state=SEED)
    X = va_s.values[idx]
    print(f"ornek {X.shape}  ({time.time()-t0:.0f}s)", flush=True)

    rf = joblib.load(MODELS_DIR / "RandomForest_FINAL.joblib")
    ex = shap.TreeExplainer(rf)
    print(f"TreeExplainer kuruldu, feature_perturbation="
          f"{getattr(ex, 'feature_perturbation', None)}  ({time.time()-t0:.0f}s)",
          flush=True)

    sv = ex.shap_values(X, check_additivity=False)
    if isinstance(sv, list):          # eski API: sinif basina liste
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:                  # (n, feature, class)
        sv = sv[:, :, 1]
    imp = np.abs(sv).mean(axis=0)
    print(f"SHAP degerleri hesaplandi {sv.shape}  ({time.time()-t0:.0f}s)", flush=True)

    rf_rank = pd.Series(imp, index=fc).rank(ascending=False)
    out = {"n_ornek": N_SAMPLE, "feature_perturbation": "tree_path_dependent",
           "rf_ilk10": list(rf_rank.sort_values().index[:10])}

    pd.DataFrame({"oznitelik": fc, "shap_deger": imp,
                  "shap_sira": rf_rank.values}
                 ).sort_values("shap_sira").to_csv(
        TABLES_DIR / "v2_shap_importance_RandomForest.csv", index=False)

    for other, fn in (("LightGBM", "v2_shap_importance_LightGBM.csv"),
                      ("XGBoost", "v2_shap_importance_XGBoost.csv")):
        try:
            o = pd.read_csv(TABLES_DIR / fn)
        except FileNotFoundError:
            print(f"  ({fn} yok, atlandi)", flush=True)
            continue
        sc = [c for c in o.columns if 'sira' in c][0]
        fcol = [c for c in o.columns if 'oznitelik' in c or 'feature' in c][0]
        r2 = o.set_index(fcol)[sc].astype(float).reindex(fc)
        kt = kendalltau(rf_rank.values, r2.values)
        wt = float(weightedtau(-rf_rank.values, -r2.values).statistic)
        out[f"rf_vs_{other}"] = {
            "tau": float(kt.statistic), "p": float(kt.pvalue),
            "agirlikli_tau": wt,
            "top10_jaccard": jac(list(rf_rank.sort_values().index),
                                 list(r2.sort_values().index), 10),
            "ortak_ilk10": sorted(set(rf_rank.sort_values().index[:10])
                                  & set(r2.sort_values().index[:10]))}
        v = out[f"rf_vs_{other}"]
        print(f"\n  RF vs {other}:  tau={v['tau']:+.4f} (p={v['p']:.3g})  "
              f"agirlikli={v['agirlikli_tau']:+.4f}  "
              f"ilk10 Jaccard={v['top10_jaccard']:.4f}", flush=True)
        print(f"    ortak ilk-10: {v['ortak_ilk10']}", flush=True)

    print(f"\n  RF ilk-10: {out['rf_ilk10']}", flush=True)
    with open(TABLES_DIR / "v2_rf_shap_crossmodel.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nYAZILDI  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
