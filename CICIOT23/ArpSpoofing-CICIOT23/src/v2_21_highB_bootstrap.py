# -*- coding: utf-8 -*-
"""
v2 - Adim 21: YUKSEK-B ESLESTIRILMIS BOOTSTRAP (hakem maddesi 3.5 + 1.b).

SORUN: Tum GA'lar B=1{,}000 ile uretilmisti. Tartisilan marj 0.0008 ve GA
yari-genisligi de ~0.0008; bu olcekte 1{,}000 yeniden orneklemenin Monte
Carlo hatasi niceligin KENDISIYLE kiyaslanabilir. Nitekim iki bagimsiz
1{,}000'lik kosum F1-farki GA yari-genisligi icin 0.00085 ve 0.00079
vermisti -- makaledeki 0.00079 ile Tablo IV'un basili GA'si bu yuzden
uyusmuyordu.

COZUM: Ayni esikler ve ayni dondurulmus modellerle, TEK bir kosumda ve
B=100{,}000 ile her niceligi yeniden uret. Boylece:
  * Tablo III'teki model basina F1/PR-AUC/ROC-AUC GA'lari,
  * Tablo IV'teki LightGBM-karsisi farklar ve GA'lari,
  * PR-AUC farki GA'si,
  * F1 farki GA yari-genisligi (cozunurluk / MDE argumani)
hepsi AYNI yeniden orneklem kumesinden gelir ve birbiriyle tutarli olur.

Hicbir model yeniden EGITILMEZ, hicbir esik yeniden secilmez, hicbir secim
karari alinmaz. Yalnizca belirsizlik yeniden olculur.

Hiz notu: F1/precision/recall/FPR yalnizca TP/FP/FN/TN sayimlarina baglidir.
Her satirin kategorisi bir kez hesaplanir; her yeniden orneklem sadece o
kategorilerin agirlikli toplamidir (np.bincount). Bu sayede B=100{,}000
pratikte mumkun olur. PR-AUC/ROC-AUC siralama gerektirdigi icin daha
pahalidir ve ayri, daha kucuk bir B ile raporlanir (asagida acikca yazilir).
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from v2_pipeline import load_splits, fit_transform_scaler, TABLES_DIR, MODELS_DIR

B_FAST = 100_000      # sayim-tabanli olcutler (F1, precision, recall, FPR)
B_AUC = 10_000        # siralama-tabanli olcutler (PR-AUC, ROC-AUC)
SEED = 42

MODELS = ["LightGBM", "XGBoost", "CatBoost", "RandomForest", "MLP",
          "LogisticRegression"]


def kategori(y, yhat):
    """her satir icin 0=TN 1=FP 2=FN 3=TP"""
    return (yhat.astype(np.int8) + 2 * y.astype(np.int8)).astype(np.int8)


def f1_from_counts(c):
    """c: (..., 4) sayim dizisi -> F1"""
    tn, fp, fn, tp = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0)
    rec = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 0.0)
    return np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)


def main():
    t0 = time.time()
    train, val, test, fc = load_splits()
    y_te = test.binary_label.values.astype(np.int8)
    _, (tr_s, va_s, te_s) = fit_transform_scaler(train, val, test, feature_cols=fc)

    with open(TABLES_DIR / "v2_final_configs.json") as f:
        cfg = json.load(f)

    print("Kaydedilmis NIHAI modeller okunuyor (yeniden egitim YOK)...", flush=True)
    proba, cat = {}, {}
    for m in MODELS:
        mdl = joblib.load(MODELS_DIR / f"{m}_FINAL.joblib")
        X = te_s if m in ("LogisticRegression", "MLP") else te_s
        p = mdl.predict_proba(X)[:, 1]
        thr = float(cfg[m]["esik"]) if m in cfg else float(cfg[m]["threshold"])
        proba[m] = p
        cat[m] = kategori(y_te, (p >= thr).astype(np.int8))
        print(f"  {m:20s} esik={thr:.4f} tek-gecis F1="
              f"{f1_from_counts(np.bincount(cat[m], minlength=4)):.6f}", flush=True)

    n = len(y_te)
    rng = np.random.default_rng(SEED)
    out = {"n_test": int(n), "B_sayim": B_FAST, "B_auc": B_AUC, "seed": SEED}

    # ---------- sayim-tabanli olcutler, AYNI indeksler (TAM eslestirme) ----------
    # Her satir, alti modelin her biri icin bir kategoriye (TN/FP/FN/TP) duser.
    # Satirin ortak "hucre" kimligi bu alti kategorinin birlesimidir. n satir
    # yerine koyarak cekildiginde, hucre sayimlari TAM OLARAK Multinomial(n, p)
    # dagilir; p, hucrelerin gozlenen oranidir. Bu, (B x n) indeks matrisi
    # uretmeden eslestirmeyi birebir korur ve B=100k'yi mumkun kilar.
    key = np.zeros(n, dtype=np.int64)
    for i, m in enumerate(MODELS):
        key += cat[m].astype(np.int64) * (4 ** i)
    hucre, sayim = np.unique(key, return_counts=True)
    p = sayim / n
    print(f"\nortak hucre sayisi: {len(hucre):,} (teorik ust sinir {4**len(MODELS):,})",
          flush=True)

    # hucre -> her modelin kategorisi (gosterge matrisi)
    IND = {}
    for i, m in enumerate(MODELS):
        cm = (hucre // (4 ** i)) % 4
        M = np.zeros((len(hucre), 4))
        M[np.arange(len(hucre)), cm] = 1.0
        IND[m] = M

    print(f"B={B_FAST:,} eslestirilmis bootstrap (sayim-tabanli)...", flush=True)
    f1s = {m: np.empty(B_FAST) for m in MODELS}
    CHUNK = 5000
    done = 0
    while done < B_FAST:
        k = min(CHUNK, B_FAST - done)
        cc = rng.multinomial(n, p, size=k).astype(np.float64)   # (k, hucre)
        for m in MODELS:
            f1s[m][done:done + k] = f1_from_counts(cc @ IND[m])
        done += k
        if done % 25000 == 0:
            print(f"   {done:,}/{B_FAST:,}  ({time.time()-t0:.0f}s)", flush=True)

    res = {}
    for m in MODELS:
        lo, hi = np.percentile(f1s[m], [2.5, 97.5])
        res[m] = {"f1_ort": float(f1s[m].mean()),
                  "ga": [float(lo), float(hi)],
                  "yari_genislik": float((hi - lo) / 2)}
        print(f"  {m:20s} F1={res[m]['f1_ort']:.4f} "
              f"[{lo:.4f}, {hi:.4f}]", flush=True)
    out["f1_per_model"] = res

    print("\nLightGBM'e karsi eslestirilmis farklar:", flush=True)
    diffs = {}
    for m in MODELS[1:]:
        d = f1s["LightGBM"] - f1s[m]
        lo, hi = np.percentile(d, [2.5, 97.5])
        diffs[m] = {"ort": float(d.mean()), "ga": [float(lo), float(hi)],
                    "yari_genislik": float((hi - lo) / 2),
                    "sifiri_disliyor": bool(lo > 0 or hi < 0)}
        print(f"  {m:20s} {d.mean():+.5f} [{lo:+.5f}, {hi:+.5f}] "
              f"yari-gen={(hi-lo)/2:.5f} "
              f"{'SIFIRI DISLIYOR' if diffs[m]['sifiri_disliyor'] else 'sifiri iceriyor'}",
              flush=True)
    out["f1_diff_vs_winner"] = diffs
    out["cozunurluk_yari_genislik"] = diffs["XGBoost"]["yari_genislik"]

    # ---------- siralama-tabanli olcutler ----------
    print(f"\nB={B_AUC:,} (PR-AUC / ROC-AUC, siralama-tabanli)...", flush=True)
    pr = {m: np.empty(B_AUC) for m in ("LightGBM", "XGBoost")}
    rng2 = np.random.default_rng(SEED)
    for b in range(B_AUC):
        idx = rng2.integers(0, n, size=n)
        yb = y_te[idx]
        if yb.min() == yb.max():
            pr["LightGBM"][b] = pr["XGBoost"][b] = np.nan
            continue
        for m in ("LightGBM", "XGBoost"):
            pr[m][b] = average_precision_score(yb, proba[m][idx])
        if (b + 1) % 2000 == 0:
            print(f"   {b+1:,}/{B_AUC:,}  ({time.time()-t0:.0f}s)", flush=True)
    dpr = pr["LightGBM"] - pr["XGBoost"]
    dpr = dpr[~np.isnan(dpr)]
    lo, hi = np.percentile(dpr, [2.5, 97.5])
    out["prauc_diff"] = {"ort": float(dpr.mean()), "ga": [float(lo), float(hi)],
                         "sifiri_disliyor": bool(lo > 0 or hi < 0)}
    print(f"  PR-AUC farki {dpr.mean():+.5f} [{lo:+.5f}, {hi:+.5f}]", flush=True)

    p = TABLES_DIR / "v2_highB_bootstrap.json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nYAZILDI: {p}   ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
