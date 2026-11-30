# -*- coding: utf-8 -*-
"""
v2 - Adim 14: EsLESTIRILMIS BOOTSTRAP FARKLARI + BONFERRONI DUZELTILMIS ARALIK.

Hakem maddesi D4: bes ikili karsilastirma icin coklu-karsilastirma duzeltmesi
yok. Bu script ayni eslestirilmis bootstrap'i (1000 yeniden orneklem, modeller
arasinda ozdes indeksler) yeniden calistirir ve her fark icin HEM %95 HEM DE
Bonferroni ile duzeltilmis %99 (alpha=0.05/5) araligi raporlar. Yeniden egitim
yok; kaydedilmis NIHAI modeller kullanilir.
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from v2_pipeline import load_splits, TABLES_DIR, MODELS_DIR

N_BOOT = 1000
SEED = 42
REF = "LightGBM"
OTHERS = ["XGBoost", "CatBoost", "RandomForest", "MLP", "LogisticRegression"]


def main():
    print("=== v2 Adim 14: Bonferroni duzeltilmis eslestirilmis bootstrap ===", flush=True)
    train, val, test, feature_cols = load_splits()
    y = test["binary_label"].values
    scaler = joblib.load(MODELS_DIR / "robust_scaler_final.joblib")
    Xte = pd.DataFrame(scaler.transform(test[feature_cols]), columns=feature_cols)

    with open(TABLES_DIR / "v2_final_configs.json") as f:
        cfg = json.load(f)

    preds = {}
    for m in [REF] + OTHERS:
        mdl = joblib.load(MODELS_DIR / f"{m}_FINAL.joblib")
        thr = float(cfg[m]["esik"])
        preds[m] = (mdl.predict_proba(Xte)[:, 1] >= thr).astype(int)
        print(f"  {m}: tahminler hazir (esik={thr})", flush=True)

    rng = np.random.default_rng(SEED)
    n = len(y)
    diffs = {m: np.empty(N_BOOT) for m in OTHERS}
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)          # her yinelemede TUM modellere ayni indeks
        yb = y[idx]
        f_ref = f1_score(yb, preds[REF][idx])
        for m in OTHERS:
            diffs[m][b] = f_ref - f1_score(yb, preds[m][idx])
        if (b + 1) % 200 == 0:
            print(f"    {b+1}/{N_BOOT}", flush=True)

    k = len(OTHERS)
    rows = []
    for m in OTHERS:
        d = diffs[m]
        lo95, hi95 = np.percentile(d, [2.5, 97.5])
        # Bonferroni: alpha' = 0.05/k -> %99 aralik (k=5)
        a = 0.05 / k
        lo_b, hi_b = np.percentile(d, [100 * a / 2, 100 * (1 - a / 2)])
        rows.append({
            "rakip": m, "fark_ortalama": d.mean(),
            "ga95_alt": lo95, "ga95_ust": hi95,
            "ga95_sifiri_disliyor": bool(lo95 > 0 or hi95 < 0),
            "bonferroni_seviye": f"{100*(1-a):.1f}%",
            "ga_bonf_alt": lo_b, "ga_bonf_ust": hi_b,
            "bonf_sifiri_disliyor": bool(lo_b > 0 or hi_b < 0),
        })
        print(f"  {m}: fark={d.mean():+.4f}  %95=[{lo95:+.4f},{hi95:+.4f}]  "
              f"Bonf=[{lo_b:+.4f},{hi_b:+.4f}]  "
              f"{'ANLAMLI' if (lo_b>0 or hi_b<0) else 'anlamli degil'} (duzeltilmis)",
              flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(TABLES_DIR / "v2_bonferroni_pairdiff.csv", index=False)
    print("\nYazildi: v2_bonferroni_pairdiff.csv", flush=True)


if __name__ == "__main__":
    main()
