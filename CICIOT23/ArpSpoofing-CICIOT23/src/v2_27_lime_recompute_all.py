# -*- coding: utf-8 -*-
"""
v2 - Adim 27: LIME'DAN TUREYEN HER SEYI DOGRU TOPLULASTIRMAYLA YENIDEN URET.

HATA (Adim 26'da olculdu): v2_06 ve v2_06b, LIME agirliklarini
`exp.as_list()` tanimlayicilarini oznitelik adiyla `startswith`
eslestirerek topluyordu. discretize_continuous=True iken tanimlayicilar
'0.00 < Max <= 0.52' bicimini de alir; bunlar oznitelik adiyla BASLAMAZ ve
terim SESSIZCE DUSER (olculen kayip: 39,000 terimin 9,629'u = %24.7).
Kayip surekli oznitelikleri asagi, seyrek ikili bayraklari yukari iter.

Ayni hata ilk-5 KARARLILIK olcumunde daha da agir: orada once |agirlik|'a
gore ilk 5 aliniyor, SONRA eslesmeyenler dusuruluyor; sonuc kume 5'ten kucuk
kalabiliyor ve Jaccard asagi yanli cikiyor.

Bu betik her seyi `exp.as_map()` (oznitelik INDEKSI) ile yeniden hesaplar.

HIZ NOTU: v2_06 her aciklama icin YENI bir LimeTabularExplainer kuruyordu.
Kurulum 921,446 x 39'luk egitim bolumunde ceyrek ayriklastiricisini
hesapladigi icin ~9.2 s suruyor; 1,200 kurulum ~3 saat eder. Kurulum tohuma
bagli DEGILDIR: tohum yalnizca ornekleme sirasinda kullanilir. Bu yuzden
explainer konfigurasyon basina BIR KEZ kurulur ve her tohum icin
random_state enjekte edilir. lime'da explainer ile discretizer AYNI
RandomState nesnesini paylastigi icin enjeksiyonda da tek nesne verilir;
bu haliyle sonuc yeniden kurulumla BIT DUZEYINDE OZDESTIR (scratchpad/
seedinject2.py ile 3 tohum x 2 ornek uzerinde dogrulandi, fark 0.0).

Model egitimi veya esik secimi YOKTUR.
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import kendalltau, weightedtau
from sklearn.model_selection import train_test_split
from sklearn.utils import check_random_state

from v2_pipeline import load_splits, fit_transform_scaler, TABLES_DIR, MODELS_DIR

N_SAMPLE, NUM_SAMPLES, SEED = 1000, 500, 42
STAB_INSTANCES, STAB_SEEDS, TOP_K = 30, 20, 5


def jac(a, b, k):
    A, B = set(a[:k]), set(b[:k])
    return len(A & B) / len(A | B)


def set_seed(ex, seed):
    """Yeniden kurulumla ozdes olmasi icin TEK RandomState nesnesi paylastir."""
    rs = check_random_state(seed)
    ex.random_state = rs
    if getattr(ex, "discretizer", None) is not None:
        ex.discretizer.random_state = rs


def main():
    t0 = time.time()
    train, val, test, fc = load_splits()
    _, (tr_s, va_s, te_s) = fit_transform_scaler(train, val, test, feature_cols=fc)
    idx, _ = train_test_split(np.arange(len(va_s)), train_size=N_SAMPLE,
                              stratify=val.binary_label.values, random_state=SEED)
    X = va_s.values[idx]
    rng = np.random.default_rng(SEED)
    stab_idx = rng.choice(np.arange(N_SAMPLE), size=STAB_INSTANCES, replace=False)

    print("explainer BIR KEZ kuruluyor...", flush=True)
    EX = LimeTabularExplainer(training_data=tr_s.values, feature_names=fc,
                              class_names=["Benign", "ARP"], mode="classification",
                              random_state=SEED, discretize_continuous=True)
    print(f"  kurulum bitti ({time.time()-t0:.0f}s)", flush=True)

    out = {"n_ornek": N_SAMPLE, "num_samples": NUM_SAMPLES,
           "toplulastirma": "as_map (oznitelik indeksi) -- hicbir terim dusmez"}
    imp, stab = {}, {}
    for tag, fn in (("nihai", "LightGBM_FINAL.joblib"),
                    ("el_secilmis", "LightGBM.joblib")):
        model = joblib.load(MODELS_DIR / fn)

        set_seed(EX, SEED)
        acc = np.zeros(len(fc))
        for i in range(len(X)):
            e = EX.explain_instance(X[i], model.predict_proba,
                                    num_features=len(fc), num_samples=NUM_SAMPLES)
            for fi, w in e.as_map()[1]:
                acc[fi] += abs(w)
        imp[tag] = acc / len(X)
        print(f"[{tag}] toplu siralama bitti ({time.time()-t0:.0f}s)", flush=True)

        rows = []
        for inst in stab_idx:
            tops = []
            for s in range(STAB_SEEDS):
                set_seed(EX, s)
                e = EX.explain_instance(X[inst], model.predict_proba,
                                        num_features=len(fc),
                                        num_samples=NUM_SAMPLES)
                tops.append({fi for fi, _ in
                             sorted(e.as_map()[1], key=lambda t: -abs(t[1]))[:TOP_K]})
            js = [len(a & b) / len(a | b)
                  for i2, a in enumerate(tops) for b in tops[i2 + 1:] if (a or b)]
            rows.append({"instance_idx": int(idx[inst]),
                         "jaccard_kararliligi": float(np.mean(js))})
        st = pd.DataFrame(rows)
        stab[tag] = st
        out[f"kararlilik_{tag}"] = {
            "ort": float(st.jaccard_kararliligi.mean()),
            "sd": float(st.jaccard_kararliligi.std(ddof=1))}
        print(f"[{tag}] kararlilik {st.jaccard_kararliligi.mean():.4f} "
              f"+- {st.jaccard_kararliligi.std(ddof=1):.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    r_nihai = pd.Series(imp["nihai"], index=fc).rank(ascending=False)
    r_el = pd.Series(imp["el_secilmis"], index=fc).rank(ascending=False)

    shap_imp = pd.read_csv(TABLES_DIR / "v2_shap_importance_LightGBM.csv")
    scol = [c for c in shap_imp.columns if 'sira' in c][0]
    fcol = [c for c in shap_imp.columns if 'oznitelik' in c or 'feature' in c][0]
    rs_ = shap_imp.set_index(fcol)[scol].astype(float).reindex(fc)

    kt = kendalltau(rs_.values, r_nihai.values)
    out["shap_lime"] = {
        "tau": float(kt.statistic), "p": float(kt.pvalue),
        "agirlikli_tau": float(weightedtau(-rs_.values, -r_nihai.values).statistic),
        "top10_jaccard": jac(list(rs_.sort_values().index),
                             list(r_nihai.sort_values().index), 10),
        "top15_jaccard": jac(list(rs_.sort_values().index),
                             list(r_nihai.sort_values().index), 15)}
    ktc = kendalltau(r_el.values, r_nihai.values)
    out["lime_konfig"] = {
        "tau": float(ktc.statistic), "p": float(ktc.pvalue),
        "agirlikli_tau": float(weightedtau(-r_el.values, -r_nihai.values).statistic)}
    out["lime_ilk15_nihai"] = list(r_nihai.sort_values().index[:15])
    out["shap_ilk15"] = list(rs_.sort_values().index[:15])
    out["ortak_ilk15"] = sorted(set(out["lime_ilk15_nihai"]) & set(out["shap_ilk15"]))
    out["ortak_ilk10"] = sorted(set(list(r_nihai.sort_values().index[:10]))
                                & set(list(rs_.sort_values().index[:10])))

    print("\n=== YENIDEN URETILEN DEGERLER ===")
    for k, v in out["shap_lime"].items():
        print(f"  SHAP-LIME {k:18s} {v}")
    for k, v in out["lime_konfig"].items():
        print(f"  LIME konfig {k:16s} {v}")
    print(f"  LIME ilk-15 (nihai): {out['lime_ilk15_nihai']}")
    print(f"  ortak ilk-10       : {out['ortak_ilk10']}")
    print(f"  ortak ilk-15       : {out['ortak_ilk15']}")

    pd.DataFrame({"oznitelik": fc,
                  "lime_agirlik_nihai": imp["nihai"],
                  "lime_sira_nihai": r_nihai.values,
                  "lime_agirlik_el": imp["el_secilmis"],
                  "lime_sira_el": r_el.values}
                 ).to_csv(TABLES_DIR / "v2_lime_importance_fixed.csv", index=False)
    stab["nihai"].to_csv(TABLES_DIR / "v2_lime_stability.csv", index=False)
    pd.Series({"ortalama_jaccard_kararliligi": out["kararlilik_nihai"]["ort"],
               "std_jaccard_kararliligi": out["kararlilik_nihai"]["sd"],
               "n_ornek": STAB_INSTANCES, "n_tohum": STAB_SEEDS}
              ).to_csv(TABLES_DIR / "v2_lime_stability_summary.csv", header=["deger"])
    with open(TABLES_DIR / "v2_lime_recompute_all.json", "w",
              encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nYAZILDI  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
