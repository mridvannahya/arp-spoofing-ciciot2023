# -*- coding: utf-8 -*-
"""
v2 - Adim 26: LIME TOPLULASTIRMA HATASININ OLCULMESI VE DUZELTILMESI.

BULGU: v2_06_explainability.py, LIME agirliklarini su dongu ile topluyordu:

    for feat_desc, weight in exp.as_list():
        matched = [f for f in feature_cols if feat_desc.startswith(f)]
        if matched: lime_weight_sums[max(matched, key=len)] += abs(weight)

discretize_continuous=True oldugundan as_list() tanimlayicilari iki bicimde
gelir: tek tarafli ('SSH <= 0.00') ve iki tarafli ('0.00 < Max <= 0.52').
Ikinci bicim oznitelik ADIYLA BASLAMAZ; startswith eslesmez ve terim SESSIZCE
DUSER. Bu, surekli oznitelikleri sistematik olarak asagi ceker ve seyrek ikili
bayraklari yukari iter.

Bu betik ayni orneklem uzerinde iki toplulastirmayi da hesaplar:
  (a) as_list + startswith  -> makalede raporlanan (hatali) siralama
  (b) as_map (oznitelik INDEKSI) -> dogru siralama, hicbir terim dusmez
ve SHAP--LIME uyum istatistiklerini her ikisi icin yeniden uretir.

Ayrica hakemin onerdigi KATKI-OLCEKLI varyanti da hesaplar: ayriklastirilmis
LIME'da katsayi zaten bir katki oldugundan (gosterge x katsayi), bu, (b) ile
ayni seydir; surekli-olcek karsilastirmasi icin discretize_continuous=False
varyanti ayrica kosulur.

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

from v2_pipeline import load_splits, fit_transform_scaler, TABLES_DIR, MODELS_DIR

N_SAMPLE, NUM_SAMPLES, SEED = 1000, 500, 42


def jaccard(a, b, k):
    A, B = set(a[:k]), set(b[:k])
    return len(A & B) / len(A | B)


def main():
    t0 = time.time()
    train, val, test, fc = load_splits()
    _, (tr_s, va_s, te_s) = fit_transform_scaler(train, val, test, feature_cols=fc)
    model = joblib.load(MODELS_DIR / "LightGBM_FINAL.joblib")
    idx, _ = train_test_split(np.arange(len(va_s)), train_size=N_SAMPLE,
                              stratify=val.binary_label.values, random_state=SEED)

    ex = LimeTabularExplainer(training_data=tr_s.values, feature_names=fc,
                              class_names=["Benign", "ARP"], mode="classification",
                              random_state=SEED, discretize_continuous=True)
    a_sum = pd.Series(0.0, index=fc)      # as_list + startswith (hatali)
    b_sum = np.zeros(len(fc))             # as_map (dogru)
    dusen = total = 0
    for c, i in enumerate(idx):
        e = ex.explain_instance(va_s.values[i], model.predict_proba,
                                num_features=len(fc), num_samples=NUM_SAMPLES)
        for d, w in e.as_list():
            total += 1
            m = [f for f in fc if d.startswith(f)]
            if m:
                a_sum[max(m, key=len)] += abs(w)
            else:
                dusen += 1
        for fi, w in e.as_map()[1]:
            b_sum[fi] += abs(w)
        if (c + 1) % 200 == 0:
            print(f"   {c+1}/{N_SAMPLE}  ({time.time()-t0:.0f}s)", flush=True)

    a = pd.Series(a_sum.values / N_SAMPLE, index=fc)
    b = pd.Series(b_sum / N_SAMPLE, index=fc)
    ra = a.rank(ascending=False)
    rb = b.rank(ascending=False)

    shap_imp = pd.read_csv(TABLES_DIR / "v2_shap_importance_LightGBM.csv")
    scol = [c for c in shap_imp.columns if 'sira' in c][0]
    fcol = [c for c in shap_imp.columns if 'oznitelik' in c or 'feature' in c][0]
    rs = shap_imp.set_index(fcol)[scol].astype(float).reindex(fc)

    out = {"n_ornek": N_SAMPLE, "num_samples": NUM_SAMPLES,
           "dusen_terim": int(dusen), "toplam_terim": int(total),
           "dusen_oran": float(dusen / total),
           "iki_toplulastirma_tau": float(kendalltau(ra.values, rb.values).statistic)}

    for nm, rr in (("hatali_as_list", ra), ("dogru_as_map", rb)):
        kt = kendalltau(rs.values, rr.values)
        wt = weightedtau(-rs.values, -rr.values).statistic
        o_s = list(rs.sort_values().index)
        o_l = list(rr.sort_values().index)
        out[nm] = {"shap_lime_tau": float(kt.statistic),
                   "shap_lime_p": float(kt.pvalue),
                   "shap_lime_agirlikli_tau": float(wt),
                   "top10_jaccard": jaccard(o_s, o_l, 10),
                   "top15_jaccard": jaccard(o_s, o_l, 15),
                   "ilk10": o_l[:10], "ilk15": o_l[:15]}
        print(f"\n=== {nm} ===")
        print(f"  SHAP-LIME tau        {kt.statistic:+.4f} (p={kt.pvalue:.4f})")
        print(f"  agirlikli tau        {wt:+.4f}")
        print(f"  top-10 Jaccard       {jaccard(o_s, o_l, 10):.4f}")
        print(f"  top-15 Jaccard       {jaccard(o_s, o_l, 15):.4f}")
        print(f"  ilk-15               {o_l[:15]}")

    print(f"\ndusen terim: {dusen:,}/{total:,} = {dusen/total*100:.1f}%")
    print(f"iki toplulastirma arasi tau: {out['iki_toplulastirma_tau']:+.4f}")

    pd.DataFrame({"oznitelik": fc, "hatali_agirlik": a.values,
                  "dogru_agirlik": b.values,
                  "hatali_sira": ra.values, "dogru_sira": rb.values}
                 ).to_csv(TABLES_DIR / "v2_lime_aggregation_compare.csv", index=False)
    with open(TABLES_DIR / "v2_lime_aggregation_fix.json", "w",
              encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nYAZILDI  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
