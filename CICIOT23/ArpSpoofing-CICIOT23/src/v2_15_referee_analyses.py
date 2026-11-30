# -*- coding: utf-8 -*-
"""
v2 - Adim 15: HAKEM TALEPLERI (P4) -- ek analizler.

  (1) Lojistik regresyonu YAKINSAYANA kadar yeniden egit (saga, max_iter=5000,
      standart olcekleme) -- "yakinsamamis kontrol modeli" itirazini kapatir.
  (2) CatBoost'un FIILEN kullandigi boosting_type degerini uydurulmus modelden oku.
  (3) LightGBM-XGBoost PR-AUC farki icin eslestirilmis bootstrap GA.
  (4) Sabit-FPR (%0.1 ve %1) duyarlilik degerleri icin bootstrap GA.
  (5) MDE: F1 farki icin eslestirilmis bootstrap GA yari-genisligi.
  (6) Agirlikli Kendall tau (scipy weightedtau) -- ust siralara agirlik verir.

Yeniden model SECIMI yapilmaz; kaydedilmis NIHAI modeller kullanilir
(LR haric: o, itiraza cevap olarak bilerek yeniden egitilir ve sonucu
kontrol grubunun yakinsamis halini raporlamak icin kullanilir).
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, weightedtau
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (f1_score, average_precision_score, recall_score,
                             confusion_matrix)
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
import warnings

from v2_pipeline import load_splits, fit_transform_scaler, TABLES_DIR, MODELS_DIR

N_BOOT, SEED = 1000, 42
out = {}


def fpr_of(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p).ravel()
    return fp / (fp + tn)


def main():
    train, val, test, fc = load_splits()
    y_tr, y_va, y_te = (train.binary_label.values, val.binary_label.values,
                        test.binary_label.values)

    # ---------- (1) yakinsamis lojistik regresyon ----------
    print("=== (1) Lojistik regresyon: saga, max_iter=5000, standart olcekleme ===",
          flush=True)
    sc = StandardScaler().fit(train[fc])
    Xtr, Xva, Xte = sc.transform(train[fc]), sc.transform(val[fc]), sc.transform(test[fc])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        lr = LogisticRegression(solver="saga", max_iter=5000, C=100, n_jobs=-1,
                                random_state=42)
        lr.fit(Xtr, y_tr)
        conv = not any(issubclass(x.category, ConvergenceWarning) for x in w)
    n_iter = int(np.max(lr.n_iter_))
    # esik: DOGRULAMA uzerinde F1-optimal (test'e ayar yapilmaz)
    pv = lr.predict_proba(Xva)[:, 1]
    ths = np.quantile(np.unique(pv), np.linspace(0.001, 0.999, 400))
    thr = float(max(ths, key=lambda t: f1_score(y_va, (pv >= t).astype(int))))
    f1_va = f1_score(y_va, (pv >= thr).astype(int))
    pt = lr.predict_proba(Xte)[:, 1]
    f1_te = f1_score(y_te, (pt >= thr).astype(int))
    out["lr_converged"] = bool(conv)
    out["lr_n_iter"] = n_iter
    out["lr_threshold"] = thr
    out["lr_val_f1"] = float(f1_va)
    out["lr_test_f1"] = float(f1_te)
    print(f"  yakinsadi={conv}  n_iter={n_iter}  esik={thr:.4f}  "
          f"val F1={f1_va:.4f}  test F1={f1_te:.4f}", flush=True)

    # ---------- (2) CatBoost'un fiili boosting_type'i ----------
    print("\n=== (2) CatBoost boosting_type (uydurulmus modelden) ===", flush=True)
    cb = joblib.load(MODELS_DIR / "CatBoost_FINAL.joblib")
    ap = cb.get_all_params()
    out["catboost_boosting_type"] = str(ap.get("boosting_type"))
    out["catboost_bootstrap_type"] = str(ap.get("bootstrap_type"))
    print(f"  boosting_type={ap.get('boosting_type')}  "
          f"bootstrap_type={ap.get('bootstrap_type')}", flush=True)

    # ---------- (3)+(4)+(5) bootstrap ----------
    print("\n=== (3-5) Eslestirilmis bootstrap: PR-AUC, sabit-FPR, MDE ===", flush=True)
    scaler = joblib.load(MODELS_DIR / "robust_scaler_final.joblib")
    Xte_r = pd.DataFrame(scaler.transform(test[fc]), columns=fc)
    Xva_r = pd.DataFrame(scaler.transform(val[fc]), columns=fc)
    with open(TABLES_DIR / "v2_final_configs.json") as f:
        cfg = json.load(f)

    names = ["LightGBM", "XGBoost", "CatBoost", "RandomForest", "MLP",
             "LogisticRegression"]
    proba_te, pred_te, thr_fpr = {}, {}, {}
    for m in names:
        mdl = joblib.load(MODELS_DIR / f"{m}_FINAL.joblib")
        proba_te[m] = mdl.predict_proba(Xte_r)[:, 1]
        pred_te[m] = (proba_te[m] >= float(cfg[m]["esik"])).astype(int)
        pv2 = mdl.predict_proba(Xva_r)[:, 1]
        for tgt, lab in ((0.001, "001"), (0.01, "01")):
            best = 1.0
            for t in np.quantile(np.unique(pv2), np.linspace(0, 1, 400)):
                if fpr_of(y_va, (pv2 >= t).astype(int)) <= tgt:
                    best = min(best, t)
            thr_fpr[(m, lab)] = float(best)

    rng = np.random.default_rng(SEED)
    n = len(y_te)
    prauc_diff = np.empty(N_BOOT)
    f1_diff = np.empty(N_BOOT)
    rec = {(m, lab): np.empty(N_BOOT) for m in names for lab in ("001", "01")}
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        yb = y_te[idx]
        prauc_diff[b] = (average_precision_score(yb, proba_te["LightGBM"][idx]) -
                         average_precision_score(yb, proba_te["XGBoost"][idx]))
        f1_diff[b] = (f1_score(yb, pred_te["LightGBM"][idx]) -
                      f1_score(yb, pred_te["XGBoost"][idx]))
        for m in names:
            for lab in ("001", "01"):
                rec[(m, lab)][b] = recall_score(
                    yb, (proba_te[m][idx] >= thr_fpr[(m, lab)]).astype(int))
        if (b + 1) % 250 == 0:
            print(f"    {b+1}/{N_BOOT}", flush=True)

    lo, hi = np.percentile(prauc_diff, [2.5, 97.5])
    out["prauc_diff_mean"] = float(prauc_diff.mean())
    out["prauc_diff_ci"] = [float(lo), float(hi)]
    out["prauc_excludes_zero"] = bool(lo > 0 or hi < 0)
    print(f"\n  PR-AUC farki = {prauc_diff.mean():+.4f} "
          f"%95 GA [{lo:+.4f}, {hi:+.4f}]  "
          f"{'ANLAMLI' if (lo>0 or hi<0) else 'anlamli degil'}", flush=True)

    flo, fhi = np.percentile(f1_diff, [2.5, 97.5])
    out["f1_diff_ci"] = [float(flo), float(fhi)]
    out["mde_half_width"] = float((fhi - flo) / 2)
    print(f"  F1 farki GA genisligi -> MDE yari-genisligi = "
          f"{(fhi-flo)/2:.5f}", flush=True)

    recs = {}
    for m in names:
        for lab in ("001", "01"):
            a, bnd = np.percentile(rec[(m, lab)], [2.5, 97.5])
            recs[f"{m}_fpr{lab}"] = {"ort": float(rec[(m, lab)].mean()),
                                     "ga": [float(a), float(bnd)]}
    out["recall_fixed_fpr_ci"] = recs
    for m in names:
        r1, r2 = recs[f"{m}_fpr001"], recs[f"{m}_fpr01"]
        print(f"  {m:20s} rec@0.1%={r1['ort']:.4f} [{r1['ga'][0]:.4f},{r1['ga'][1]:.4f}]"
              f"  rec@1%={r2['ort']:.4f} [{r2['ga'][0]:.4f},{r2['ga'][1]:.4f}]", flush=True)

    # ---------- (6) agirlikli Kendall tau ----------
    print("\n=== (6) Agirlikli Kendall tau ===", flush=True)
    sh = pd.read_csv(TABLES_DIR / "v2_shap_importance_LightGBM.csv")
    li = pd.read_csv(TABLES_DIR / "v2_lime_importance_winner.csv")
    xg = pd.read_csv(TABLES_DIR / "v2_shap_importance_XGBoost.csv")
    fcol = [c for c in sh.columns if 'oznitelik' in c or 'feature' in c][0]

    def score_map(df):
        f = [c for c in df.columns if 'oznitelik' in c or 'feature' in c][0]
        v = [c for c in df.columns if c != f and df[c].dtype.kind in 'fi'
             and 'sira' not in c][0]
        return dict(zip(df[f], df[v].abs()))

    S, L, X = score_map(sh), score_map(li), score_map(xg)
    feats = sorted(set(S) & set(L) & set(X))
    a = np.array([S[f] for f in feats]); b_ = np.array([L[f] for f in feats])
    c = np.array([X[f] for f in feats])
    for nm, u, v in (("SHAP vs LIME", a, b_), ("LightGBM vs XGBoost SHAP", a, c)):
        t = kendalltau(u, v)
        wt = weightedtau(u, v)
        out[f"tau_{nm}"] = float(t.statistic)
        out[f"weightedtau_{nm}"] = float(wt.statistic)
        print(f"  {nm:26s} tau={t.statistic:+.4f}  agirlikli tau={wt.statistic:+.4f}",
              flush=True)
    out["n_ortak_oznitelik"] = len(feats)

    with open(TABLES_DIR / "v2_referee_analyses.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nYazildi: v2_referee_analyses.json", flush=True)


if __name__ == "__main__":
    main()
