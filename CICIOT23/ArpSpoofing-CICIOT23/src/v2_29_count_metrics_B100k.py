# -*- coding: utf-8 -*-
"""
v2 - Adim 29: SAYIM-TABANLI olcutleri B=100{,}000'de uret (hizli yol).

Adim 25 her seyi tek kosumda uretiyor ama siralama-tabanli kisim (PR-AUC,
ROC-AUC) cok pahali. Oysa makaledeki B=1{,}000 artiklarindan IKISI yalnizca
SAYIM-tabanli: Ek A'daki Bonferroni denetimi ve IV-E'deki DOGRULAMA bolmesi
karsilastirmasi. Bunlar saniyeler icinde uretilebilir.

Yontem: her satir alti modelde bir kategoriye (TN/FP/FN/TP) duser; satirin
ortak "hucre" kimligi uzerinden cekilis TAM OLARAK Multinomial(n, p)'dir.
(B x n) indeks matrisi gerekmez, eslestirme birebir korunur.

Model egitimi veya esik secimi YOKTUR.
"""
import json
import time

import joblib
import numpy as np

from v2_pipeline import load_splits, fit_transform_scaler, TABLES_DIR, MODELS_DIR

B, CHUNK, SEED = 100_000, 5000, 42
MODELS = ["LightGBM", "XGBoost", "CatBoost", "RandomForest", "MLP",
          "LogisticRegression"]


def f1_from_counts(c):
    tn, fp, fn, tp = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
    pr = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0)
    rc = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 0.0)
    return np.where(pr + rc > 0, 2 * pr * rc / np.maximum(pr + rc, 1e-12), 0.0)


def cells(cat_list, n):
    key = np.zeros(n, dtype=np.int64)
    for i, c in enumerate(cat_list):
        key += c.astype(np.int64) * (4 ** i)
    hu, sa = np.unique(key, return_counts=True)
    IND = []
    for i in range(len(cat_list)):
        cm = (hu // (4 ** i)) % 4
        M = np.zeros((len(hu), 4))
        M[np.arange(len(hu)), cm] = 1.0
        IND.append(M)
    return sa / n, IND


def draw(pcell, IND, n, nmod):
    rng = np.random.default_rng(SEED)
    out = [np.empty(B) for _ in range(nmod)]
    done = 0
    while done < B:
        k = min(CHUNK, B - done)
        cc = rng.multinomial(n, pcell, size=k).astype(np.float64)
        for i in range(nmod):
            out[i][done:done + k] = f1_from_counts(cc @ IND[i])
        done += k
    return out


def main():
    t0 = time.time()
    train, val, test, fc = load_splits()
    y_te, y_va = test.binary_label.values, val.binary_label.values
    _, (tr_s, va_s, te_s) = fit_transform_scaler(train, val, test, feature_cols=fc)
    with open(TABLES_DIR / "v2_final_configs.json") as f:
        cfg = json.load(f)
    out = {"B": B, "seed": SEED}

    # ---------- TEST bolumu: F1 + farklar (%95 ve Bonferroni %99) ----------
    cat = []
    for m in MODELS:
        mdl = joblib.load(MODELS_DIR / f"{m}_FINAL.joblib")
        p = mdl.predict_proba(te_s)[:, 1]
        yh = (p >= float(cfg[m]["esik"])).astype(np.int8)
        cat.append((yh + 2 * y_te.astype(np.int8)).astype(np.int8))
    n = len(y_te)
    pc, IND = cells(cat, n)
    print(f"test hucre sayisi {len(pc)}  ({time.time()-t0:.0f}s)", flush=True)
    f1s = draw(pc, IND, n, len(MODELS))
    out["n_test"] = int(n)
    out["f1_ga"] = {m: [float(np.percentile(f1s[i], 2.5)),
                        float(np.percentile(f1s[i], 97.5))]
                    for i, m in enumerate(MODELS)}
    diffs = {}
    for i, m in enumerate(MODELS[1:], start=1):
        d = f1s[0] - f1s[i]
        lo, hi = np.percentile(d, [2.5, 97.5])
        blo, bhi = np.percentile(d, [0.5, 99.5])       # Bonferroni alpha=0.05/5
        diffs[m] = {"ort": float(d.mean()), "ga95": [float(lo), float(hi)],
                    "ga99_bonf": [float(blo), float(bhi)],
                    "ga95_disliyor": bool(lo > 0 or hi < 0),
                    "bonf_disliyor": bool(blo > 0 or bhi < 0),
                    "yari_genislik": float((hi - lo) / 2)}
        print(f"  {m:20s} {d.mean():+.5f}  95%[{lo:+.5f},{hi:+.5f}]  "
              f"99%[{blo:+.5f},{bhi:+.5f}]  "
              f"{'BONF DISLIYOR' if diffs[m]['bonf_disliyor'] else 'bonf icermiyor'}",
              flush=True)
    out["f1_diff"] = diffs
    out["cozunurluk_yari_genislik"] = diffs["XGBoost"]["yari_genislik"]

    # ---------- DOGRULAMA bolmesi: el-secilmis vs arama-bulgusu ----------
    hp = joblib.load(MODELS_DIR / "LightGBM.joblib")
    sf = joblib.load(MODELS_DIR / "LightGBM_fair_hp.joblib")
    catv = []
    for mdl, thr in ((hp, 0.4712), (sf, 0.4307)):
        pv = mdl.predict_proba(va_s)[:, 1]
        yh = (pv >= thr).astype(np.int8)
        catv.append((yh + 2 * y_va.astype(np.int8)).astype(np.int8))
    nv = len(y_va)
    pcv, INDv = cells(catv, nv)
    fv = draw(pcv, INDv, nv, 2)
    dv = fv[1] - fv[0]
    lo, hi = np.percentile(dv, [2.5, 97.5])
    out["validation_decision"] = {
        "n_val": int(nv),
        "el_secilmis_f1": float(fv[0].mean()), "arama_bulgusu_f1": float(fv[1].mean()),
        "fark": float(dv.mean()), "ga": [float(lo), float(hi)],
        "sifiri_disliyor": bool(lo > 0 or hi < 0)}
    print(f"\n  dogrulama farki {dv.mean():+.5f} [{lo:+.5f}, {hi:+.5f}]  "
          f"(el {fv[0].mean():.4f} / arama {fv[1].mean():.4f})", flush=True)

    p = TABLES_DIR / "v2_count_metrics_B100k.json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nYAZILDI: {p}  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
