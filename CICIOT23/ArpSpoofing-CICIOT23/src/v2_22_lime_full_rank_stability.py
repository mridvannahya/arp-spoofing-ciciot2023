# -*- coding: utf-8 -*-
"""
v2 - Adim 22: LIME'in TAM 39-OZNITELIK SIRALAMASININ tohumlar-arasi kararliligi.

NEDEN: Bolum II-E, literaturdeki bosluk olarak "SHAP-LIME uyusmazliginin
LIME'in kendi kararsizligiyla karisip karismadigi ayirt edilemiyor" diyor ve
bu calismanin tasariminin bunu cozmek uzere kuruldugunu soyluyor. Ama
raporlanan kararlilik olcusu (0.3743) ornek basina ILK-5 KUME ortusmesi;
SHAP-LIME uyusmazligi ise eksiksiz 39 oznitelikli TOPLU siralama uzerinden
Kendall tau. Iki olcu ayni olcekte olmadigi icin II-E'nin vaadi fiilen
karsilanmiyordu (IV-G ve V-C bunu zaten itiraf ediyor).

BU BETIK O BOSLUGU KAPATIR: ayni tabakali n=1000 dogrulama orneklemi
uzerinde, LIME 20 farkli tohumla yeniden calistirilir; her tohum icin
TOPLU siralama (ortalama mutlak vekil katsayi) uretilir; 20 siralamanin
ikili Kendall tau'lari hesaplanir. Sonuc, SHAP-LIME tau'su (-0.0094) ile
BIREBIR AYNI olcektedir.

Hicbir model yeniden egitilmez; kaydedilmis kazanan model kullanilir.
"""
import json
import time
from itertools import combinations

import joblib
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import kendalltau, weightedtau
from sklearn.model_selection import train_test_split

from v2_pipeline import load_splits, fit_transform_scaler, TABLES_DIR, MODELS_DIR

UNIFIED_SAMPLE_SIZE = 1000     # v2_06 ile AYNI
NUM_SAMPLES = 500              # v2_06 ile AYNI
N_SEEDS = 20                   # kararlilik olcumuyle AYNI
SPLIT_SEED = 42                # v2_06 ile AYNI ornekleme


def main():
    t0 = time.time()
    train, val, test, fc = load_splits()
    _, (tr_s, va_s, te_s) = fit_transform_scaler(train, val, test, feature_cols=fc)
    model = joblib.load(MODELS_DIR / "LightGBM_FINAL.joblib")

    idx_sample, _ = train_test_split(
        np.arange(len(va_s)), train_size=UNIFIED_SAMPLE_SIZE,
        stratify=val.binary_label.values, random_state=SPLIT_SEED)
    X = va_s.values[idx_sample]
    print(f"ornek: {X.shape[0]} satir, {X.shape[1]} oznitelik", flush=True)

    rankings = {}
    for s in range(N_SEEDS):
        expl = LimeTabularExplainer(
            tr_s.values, feature_names=fc, class_names=["benign", "attack"],
            discretize_continuous=True, random_state=s)
        acc = np.zeros(len(fc))
        for i in range(len(X)):
            e = expl.explain_instance(X[i], model.predict_proba,
                                      num_features=len(fc), num_samples=NUM_SAMPLES)
            for fi, w in e.as_map()[1]:
                acc[fi] += abs(w)
        imp = acc / len(X)
        # sira 1 = en onemli
        rankings[s] = pd.Series(imp, index=fc).rank(ascending=False).values
        print(f"  tohum {s:2d} bitti  ({time.time()-t0:.0f}s)", flush=True)

    R = np.vstack([rankings[s] for s in range(N_SEEDS)])
    taus, wtaus = [], []
    for a, b in combinations(range(N_SEEDS), 2):
        taus.append(float(kendalltau(R[a], R[b]).statistic))
        wtaus.append(float(weightedtau(-R[a], -R[b]).statistic))
    taus, wtaus = np.array(taus), np.array(wtaus)

    out = {
        "n_ornek": int(len(X)), "n_tohum": N_SEEDS, "num_samples": NUM_SAMPLES,
        "n_cift": int(len(taus)),
        "tau_ort": float(taus.mean()), "tau_sd": float(taus.std(ddof=1)),
        "tau_min": float(taus.min()), "tau_max": float(taus.max()),
        "agirlikli_tau_ort": float(wtaus.mean()),
        "agirlikli_tau_sd": float(wtaus.std(ddof=1)),
    }
    print("\n=== LIME tam-siralama tohumlar-arasi kararliligi ===", flush=True)
    for k, v in out.items():
        print(f"  {k:22s} {v}", flush=True)
    print("\n  KARSILASTIRMA: SHAP-LIME tau = -0.0094 (ayni olcek, 39 oznitelik)",
          flush=True)

    pd.DataFrame(R, index=[f"tohum{s}" for s in range(N_SEEDS)],
                 columns=fc).to_csv(TABLES_DIR / "v2_lime_seed_rankings.csv")
    with open(TABLES_DIR / "v2_lime_full_rank_stability.json", "w",
              encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nYAZILDI  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
