# -*- coding: utf-8 -*-
"""
v2 - Adim 20: R13 turu icin gereken OLCUMLER.

  (1) Gecikme oranlari: %31 iddiasinin yeniden hesabi (1.6).
  (2) Agirlikli Kendall tau + p-degeri: konfigurasyon-arasi SHAP ve LIME (2.1, 2.2).
  (3) CatBoost Bernoulli refit altinda LightGBM'e karsi fark (2.6).
  (4) Phi(-1.60) ve gozlenen ters-donme orani (2.10).
  (5) MLP nihai modelinin yakinsama durumu: n_iter_ vs max_iter (3.1).
  (6) Lojistik regresyon yakinsama kontrolu, ROBUST olceklemeyle -- boylece
      solver tek degisken olur (2.5).

Model SECIMI yapilmaz; kaydedilmis nihai modeller ve kayitli bolmeler kullanilir.
"""
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, weightedtau, norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from v2_pipeline import load_splits, fit_transform_scaler, TABLES_DIR, MODELS_DIR

out = {}


# ---------------------------------------------------------------- (1) gecikme
def latency():
    m = pd.read_csv(TABLES_DIR / "v2_final_test_full_metrics.csv").set_index("model")
    lg = float(m.loc["LightGBM", "gecikme_ms_1000satir"])
    xg = float(m.loc["XGBoost", "gecikme_ms_1000satir"])
    o = {
        "lgbm_ham_ms": lg,
        "xgb_ham_ms": xg,
        # cikti hizi (throughput) orani: XGBoost'un hizi LightGBM'inkinin kac kati
        "throughput_orani": lg / xg,
        "throughput_yuzde_fazla": (lg / xg - 1) * 100,
        # gecen sure orani: XGBoost 1000 satiri ne kadar daha az surede isliyor
        "sure_yuzde_az": (lg - xg) / lg * 100,
        # yuvarlanmis degerlerden okuyucunun bulacagi
        "yuvarlanmis_throughput_yuzde": (7.15 / 5.36 - 1) * 100,
        "yuvarlanmis_sure_yuzde_az": (7.15 - 5.36) / 7.15 * 100,
    }
    print("=== (1) gecikme ===")
    for k, v in o.items():
        print(f"   {k:28s} {v:.4f}")
    out["gecikme"] = o


# ------------------------------------------------------------- (2) agirlikli tau
def wtau(a, b):
    """sira 1 = en onemli; weightedtau YUKSEK degere agirlik verir -> negatif al."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(weightedtau(-a, -b).statistic)


def taus():
    print("=== (2) agirlikli tau ===")
    o = {}
    for nm, fn, ca, cb, beklenen in [
        ("shap_konfig", "v2_shap_config_sensitivity.csv",
         "shap_sira_el", "shap_sira_nihai", 0.7652),
        ("lime_konfig", "v2_lime_config_sensitivity.csv",
         "lime_sira_el", "lime_sira_nihai", 0.8516),
    ]:
        d = pd.read_csv(TABLES_DIR / fn)
        kt = kendalltau(d[ca], d[cb])
        rec = {
            "n": int(len(d)),
            "tau": float(kt.statistic),
            "tau_p": float(kt.pvalue),
            "tau_beklenen": beklenen,
            "tau_uyuyor": abs(round(float(kt.statistic), 4) - beklenen) < 1e-9,
            "agirlikli_tau": wtau(d[ca], d[cb]),
        }
        o[nm] = rec
        print(f"   {nm}: n={rec['n']} tau={rec['tau']:.4f} "
              f"(beklenen {beklenen}, uyuyor={rec['tau_uyuyor']}) "
              f"agirlikli={rec['agirlikli_tau']:.4f}")

    # weightedtau p-degeri uretmez -- bunu acikca kaydet
    d = pd.read_csv(TABLES_DIR / "v2_shap_config_sensitivity.csv")
    w = weightedtau(-d["shap_sira_el"].values.astype(float),
                    -d["shap_sira_nihai"].values.astype(float))
    o["weightedtau_p_var_mi"] = bool(np.isfinite(w.pvalue)) if hasattr(w, "pvalue") else False
    o["weightedtau_pvalue_ham"] = (float(w.pvalue) if hasattr(w, "pvalue")
                                   and w.pvalue is not None
                                   and np.isfinite(w.pvalue) else None)
    print(f"   weightedtau p-degeri donduruyor mu: {o['weightedtau_p_var_mi']} "
          f"({o['weightedtau_pvalue_ham']})")
    out["taus"] = o


# ------------------------------------------------------- (3) CatBoost Bernoulli
def catboost_bernoulli():
    print("=== (3) CatBoost Bernoulli refit farki ===")
    cb = pd.read_csv(TABLES_DIR / "v2_catboost_bootstrap_check.csv")
    mvs = float(cb.loc[cb.varyant.str.startswith("MVS"), "test_f1"].iloc[0])
    ber = float(cb.loc[cb.varyant.str.startswith("Bernoulli"), "test_f1"].iloc[0])
    pd_ = pd.read_csv(TABLES_DIR / "v2_pairdiff_vs_winner.csv")
    print(pd_.to_string())
    lgbm = float(pd.read_csv(TABLES_DIR / "v2_final_test_full_metrics.csv"
                             ).set_index("model").loc["LightGBM", "f1_nokta"])
    o = {
        "mvs_f1": mvs, "bernoulli_f1": ber,
        "lgbm_f1_nokta": lgbm,
        # Tablo IV'teki +0.0025 MVS modeline karsi eslestirilmis bootstrap ortalamasi;
        # Bernoulli icin eslestirilmis bootstrap YOK, sadece nokta farki hesaplanabilir
        "nokta_fark_mvs": lgbm - mvs,
        "nokta_fark_bernoulli": lgbm - ber,
    }
    for k, v in o.items():
        print(f"   {k:24s} {v:.6f}" if isinstance(v, float) else f"   {k}: {v}")
    out["catboost"] = o


# ------------------------------------------------------------------- (4) 1.60
def ratio160():
    print("=== (4) Phi(-1.60) ===")
    d = pd.read_csv(TABLES_DIR / "v2_seed_paired_difference.csv").fark.values
    r = d.mean() / d.std(ddof=1)
    o = {
        "oran": float(r),
        "phi_eksi_oran": float(norm.cdf(-r)),
        "phi_eksi_160": float(norm.cdf(-1.60)),
        "gozlenen_ters_donme": int((d <= 0).sum()),
        "n_tohum": int(len(d)),
        "gozlenen_oran": float((d <= 0).sum() / len(d)),
    }
    for k, v in o.items():
        print(f"   {k:24s} {v}")
    out["oran160"] = o


# --------------------------------------------------------------- (5) MLP n_iter
def mlp_convergence():
    print("=== (5) MLP yakinsama ===")
    o = {}
    try:
        m = joblib.load(MODELS_DIR / "MLP_FINAL.joblib")
        o = {
            "n_iter_": int(getattr(m, "n_iter_", -1)),
            "max_iter": int(getattr(m, "max_iter", -1)),
            "early_stopping": bool(getattr(m, "early_stopping", False)),
            "n_iter_no_change": int(getattr(m, "n_iter_no_change", -1)),
            "tol": float(getattr(m, "tol", float("nan"))),
            "best_validation_score": (float(m.best_validation_score_)
                                      if hasattr(m, "best_validation_score_") else None),
        }
        o["erken_durdu"] = o["n_iter_"] < o["max_iter"]
    except Exception as e:                                   # noqa: BLE001
        o = {"hata": str(e)}
    for k, v in o.items():
        print(f"   {k:24s} {v}")
    out["mlp"] = o


# ------------------------------------------------- (6) LR: saga + ROBUST olcekleme
def lr_robust():
    print("=== (6) LR saga + robust olcekleme (tek degiskenli kontrol) ===",
          flush=True)
    train, val, test, fc = load_splits()
    y_tr, y_va, y_te = (train.binary_label.values, val.binary_label.values,
                        test.binary_label.values)
    _, (Xtr, Xva, Xte) = fit_transform_scaler(train, val, test, feature_cols=fc)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        lr = LogisticRegression(solver="saga", max_iter=5000, C=100,
                                n_jobs=-1, random_state=42)
        lr.fit(Xtr, y_tr)
        conv = not any(issubclass(x.category, ConvergenceWarning) for x in w)
    n_iter = int(np.max(lr.n_iter_))
    pv = lr.predict_proba(Xva)[:, 1]
    grid = np.linspace(0.05, 0.95, 181)
    f1s = [f1_score(y_va, (pv >= t).astype(int)) for t in grid]
    thr = float(grid[int(np.argmax(f1s))])
    val_f1 = float(np.max(f1s))
    test_f1 = float(f1_score(y_te, (lr.predict_proba(Xte)[:, 1] >= thr).astype(int)))
    o = {"yakinsadi": bool(conv), "n_iter": n_iter, "esik": thr,
         "val_f1": val_f1, "test_f1": test_f1, "olcekleme": "robust",
         "solver": "saga"}
    for k, v in o.items():
        print(f"   {k:24s} {v}")
    out["lr_robust"] = o


if __name__ == "__main__":
    latency()
    taus()
    catboost_bernoulli()
    ratio160()
    mlp_convergence()
    lr_robust()
    p = TABLES_DIR / "v2_r13_measurements.json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nYAZILDI: {p}")
