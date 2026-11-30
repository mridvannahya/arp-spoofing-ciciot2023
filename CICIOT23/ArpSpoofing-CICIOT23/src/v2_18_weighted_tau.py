# -*- coding: utf-8 -*-
"""
v2 - Adim 18: AGIRLIKLI KENDALL TAU (hakem maddesi C5).

Makale, IV-F'de "tau 39 oznitelik uzerinden hesaplandigi icin ~24 seyrek bayrak
oznitelii korelasyonu domine ediyor" diyor; ama SHAP-LIME uyusmazligini da ayni
39 oznitelik uzerinden raporluyor. Bu script, makalenin KENDI tau'sunu birebir
yeniden uretir ve yaninda ust siralara agirlik veren weightedtau'yu hesaplar.
Boylece "olcek tutarli mi" itirazi olculebilir hale gelir.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, weightedtau

from v2_pipeline import TABLES_DIR


def load_ranks(fn):
    """Makale tau'yu SIRA sutunlari uzerinden hesapliyor (v2_06_explainability.py);
    burada birebir ayni temel kullanilir."""
    d = pd.read_csv(TABLES_DIR / fn)
    fcol = [c for c in d.columns if 'oznitelik' in c or 'feature' in c][0]
    rcol = [c for c in d.columns if 'sira' in c][0]
    return dict(zip(d[fcol], d[rcol].astype(float))), rcol


def compare(name, fa, fb, stored_tau):
    A, ra = load_ranks(fa)
    Bm, rb = load_ranks(fb)
    feats = sorted(set(A) & set(Bm))
    a = np.array([A[f] for f in feats])
    b = np.array([Bm[f] for f in feats])
    t = kendalltau(a, b)
    # weightedtau YUKSEK degere agirlik verir; sira 1 = en onemli, o yuzden negatif
    wt = weightedtau(-a, -b)
    ok = abs(t.statistic - stored_tau) < 5e-4
    print(chr(10) + name)
    print(f"  ortak oznitelik            : {len(feats)}  (sira sutunlari: {ra} / {rb})")
    print(f"  Kendall tau (yeniden)      : {t.statistic:+.6f}  p={t.pvalue:.4g}")
    print(f"  makalede kayitli tau       : {stored_tau:+.6f}   "
          f"{'ESLESIYOR' if ok else '!!! ESLESMIYOR'}")
    print(f"  AGIRLIKLI tau (ust-agirlik): {wt.statistic:+.6f}")
    return {"n": len(feats), "tau": float(t.statistic), "p": float(t.pvalue),
            "tau_stored": stored_tau, "matches": bool(ok),
            "weighted_tau": float(wt.statistic)}


def main():
    print("=== Agirlikli Kendall tau ===", flush=True)
    out = {}
    out["shap_vs_lime"] = compare(
        "SHAP (LightGBM) vs LIME (LightGBM)",
        "v2_shap_importance_LightGBM.csv", "v2_lime_importance_winner.csv",
        -0.009446693657219972)
    out["shap_cross_model"] = compare(
        "SHAP LightGBM vs SHAP XGBoost",
        "v2_shap_importance_LightGBM.csv", "v2_shap_importance_XGBoost.csv",
        0.8920377867746289)
    with open(TABLES_DIR / "v2_weighted_tau.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nYazildi: v2_weighted_tau.json", flush=True)


if __name__ == "__main__":
    main()
