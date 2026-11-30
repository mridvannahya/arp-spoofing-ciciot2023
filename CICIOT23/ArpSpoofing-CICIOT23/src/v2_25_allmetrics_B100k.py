# -*- coding: utf-8 -*-
"""
v2 - Adim 25: Makalede B=1{,}000 kalan HER SEYI B=100{,}000'de yeniden uret.

Kalan dort yer:
  (1) Bolum III-G'nin bootstrap TANIMI ("b = 1,...,1000"),
  (2) IV-E'deki PR-AUC farki ("the same 1,000 resampled index sets"),
  (3) Ek A'daki Bonferroni (%99) denetimi,
  (4) IV-E'deki DOGRULAMA-bolmesi karsilastirmasi (el-secilmis vs arama-bulgusu).
Bir yerde B=1{,}000'in Monte Carlo hatasini gerekce gosterip baska bir yerde
B=1{,}000 sonucu rasyonalize etmek tutarsizdir.

IKI AYRI YORDAM:
  A) SAYIM-TABANLI (F1, %95 ve Bonferroni %99 farklari, dogrulama karsilastirmasi):
     her satir alti modelde bir kategoriye duser; satirin ortak "hucre" kimligi
     uzerinden cekilis TAM OLARAK Multinomial(n, p)'dir. (B x n) indeks matrisi
     gerekmez; B=100{,}000 saniyeler surer ve eslestirme birebir korunur.
  B) SIRALAMA-TABANLI (PR-AUC, ROC-AUC): olasiliklar sabit oldugundan siralama
     BIR KEZ yapilir; her yeniden orneklem yalnizca satir cokluklarini degistirir
     ve olcut, sabit sirada agirlikli kumulatif toplamlara indirger. Esit
     olasilikli baglar bir kez grup sinirlarina cevrilir.

Model egitimi veya esik secimi YOKTUR.
"""
import json
import time

import joblib
import numpy as np

from v2_pipeline import load_splits, fit_transform_scaler, TABLES_DIR, MODELS_DIR

B = 100_000
CHUNK_CNT = 5000      # sayim-tabanli
CHUNK_RNK = 200       # siralama-tabanli
SEED = 42
MODELS = ["LightGBM", "XGBoost", "CatBoost", "RandomForest", "MLP",
          "LogisticRegression"]
TRAPZ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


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


def main():
    t0 = time.time()
    train, val, test, fc = load_splits()
    y_te = test.binary_label.values
    y_va = val.binary_label.values
    _, (tr_s, va_s, te_s) = fit_transform_scaler(train, val, test, feature_cols=fc)
    with open(TABLES_DIR / "v2_final_configs.json") as f:
        cfg = json.load(f)

    out = {"B": B, "seed": SEED}

    # ================= A) SAYIM-TABANLI =================
    proba, cat = {}, {}
    for m in MODELS:
        mdl = joblib.load(MODELS_DIR / f"{m}_FINAL.joblib")
        p = mdl.predict_proba(te_s)[:, 1].astype(np.float64)
        proba[m] = p
        yh = (p >= float(cfg[m]["esik"])).astype(np.int8)
        cat[m] = (yh + 2 * y_te.astype(np.int8)).astype(np.int8)
    n = len(y_te)
    out["n_test"] = int(n)
    pcell, IND = cells([cat[m] for m in MODELS], n)
    print(f"A) hucre sayisi {len(pcell)}  ({time.time()-t0:.0f}s)", flush=True)

    rng = np.random.default_rng(SEED)
    f1s = {m: np.empty(B) for m in MODELS}
    done = 0
    while done < B:
        k = min(CHUNK_CNT, B - done)
        cc = rng.multinomial(n, pcell, size=k).astype(np.float64)
        for i, m in enumerate(MODELS):
            f1s[m][done:done + k] = f1_from_counts(cc @ IND[i])
        done += k
    print(f"A) F1 bitti  ({time.time()-t0:.0f}s)", flush=True)

    diffs = {}
    for m in MODELS[1:]:
        d = f1s["LightGBM"] - f1s[m]
        lo, hi = np.percentile(d, [2.5, 97.5])
        blo, bhi = np.percentile(d, [0.5, 99.5])      # Bonferroni alpha=0.05/5
        diffs[m] = {"ort": float(d.mean()), "ga95": [float(lo), float(hi)],
                    "ga99_bonf": [float(blo), float(bhi)],
                    "ga95_disliyor": bool(lo > 0 or hi < 0),
                    "bonf_disliyor": bool(blo > 0 or bhi < 0),
                    "yari_genislik": float((hi - lo) / 2)}
        print(f"   {m:20s} {d.mean():+.5f} 95%[{lo:+.5f},{hi:+.5f}] "
              f"99%[{blo:+.5f},{bhi:+.5f}]", flush=True)
    out["f1_diff"] = diffs
    out["cozunurluk_yari_genislik"] = diffs["XGBoost"]["yari_genislik"]
    out["f1_ga"] = {m: [float(np.percentile(f1s[m], 2.5)),
                        float(np.percentile(f1s[m], 97.5))] for m in MODELS}

    # ---- (4) DOGRULAMA bolmesi: el-secilmis vs arama-bulgusu LightGBM ----
    print("A) dogrulama bolmesi karsilastirmasi...", flush=True)
    hp = joblib.load(MODELS_DIR / "LightGBM.joblib")          # el-secilmis
    sf = joblib.load(MODELS_DIR / "LightGBM_fair_hp.joblib")  # arama-bulgusu
    cat_v = []
    for mdl, thr in ((hp, 0.4712), (sf, 0.4307)):
        pv = mdl.predict_proba(va_s)[:, 1]
        yh = (pv >= thr).astype(np.int8)
        cat_v.append((yh + 2 * y_va.astype(np.int8)).astype(np.int8))
    nv = len(y_va)
    pcv, INDv = cells(cat_v, nv)
    rng2 = np.random.default_rng(SEED)
    fv = [np.empty(B), np.empty(B)]
    done = 0
    while done < B:
        k = min(CHUNK_CNT, B - done)
        cc = rng2.multinomial(nv, pcv, size=k).astype(np.float64)
        for i in (0, 1):
            fv[i][done:done + k] = f1_from_counts(cc @ INDv[i])
        done += k
    dv = fv[1] - fv[0]
    lo, hi = np.percentile(dv, [2.5, 97.5])
    out["validation_decision"] = {
        "n_val": int(nv), "el_secilmis_f1": float(fv[0].mean()),
        "arama_bulgusu_f1": float(fv[1].mean()),
        "fark": float(dv.mean()), "ga": [float(lo), float(hi)],
        "sifiri_disliyor": bool(lo > 0 or hi < 0)}
    print(f"   dogrulama farki {dv.mean():+.5f} [{lo:+.5f}, {hi:+.5f}]  "
          f"(el {fv[0].mean():.4f}, arama {fv[1].mean():.4f})", flush=True)

    # ================= B) SIRALAMA-TABANLI =================
    print(f"B) PR-AUC / ROC-AUC, B={B:,} ...", flush=True)
    srt, ys, lasts = {}, {}, {}
    for m in MODELS:
        o = np.argsort(-proba[m], kind="mergesort")
        ps = proba[m][o]
        la = np.flatnonzero(np.diff(ps))
        lasts[m] = np.append(la, len(ps) - 1)
        srt[m] = o
        ys[m] = y_te[o].astype(np.float32)
    aps = {m: np.empty(B) for m in MODELS}
    rocs = {m: np.empty(B) for m in MODELS}
    rng3 = np.random.default_rng(SEED)
    done = 0
    while done < B:
        k = min(CHUNK_RNK, B - done)
        W = np.empty((k, n), dtype=np.float32)
        idx = rng3.integers(0, n, size=(k, n))
        for j in range(k):
            W[j] = np.bincount(idx[j], minlength=n)
        del idx
        for m in MODELS:
            Wm = W[:, srt[m]]
            yv = ys[m]
            tp = np.cumsum(Wm * yv, axis=1)[:, lasts[m]]
            fp = np.cumsum(Wm, axis=1)[:, lasts[m]] - tp
            P = tp[:, -1:]
            N = fp[:, -1:]
            rec = tp / np.maximum(P, 1e-12)
            prec = tp / np.maximum(tp + fp, 1e-12)
            aps[m][done:done + k] = (np.diff(rec, axis=1, prepend=0.0)
                                     * prec).sum(axis=1)
            tpr = np.concatenate([np.zeros((k, 1), np.float32), rec], axis=1)
            fpr = np.concatenate([np.zeros((k, 1), np.float32),
                                  fp / np.maximum(N, 1e-12)], axis=1)
            rocs[m][done:done + k] = TRAPZ(tpr, fpr, axis=1)
        done += k
        if done % 5000 == 0:
            print(f"   {done:,}/{B:,}  ({time.time()-t0:.0f}s)", flush=True)

    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    out["per_model"] = {m: {"f1_ga": out["f1_ga"][m],
                            "pr_auc_ort": float(aps[m].mean()),
                            "pr_auc_ga": q(aps[m]),
                            "roc_auc_ort": float(rocs[m].mean()),
                            "roc_auc_ga": q(rocs[m])} for m in MODELS}
    for m in MODELS:
        print(f"   {m:20s} PR-AUC {q(aps[m])}  ROC {q(rocs[m])}", flush=True)

    dpr = aps["LightGBM"] - aps["XGBoost"]
    lo, hi = np.percentile(dpr, [2.5, 97.5])
    out["prauc_diff"] = {"ort": float(dpr.mean()), "ga": [float(lo), float(hi)],
                         "sifiri_disliyor": bool(lo > 0 or hi < 0)}
    print(f"   PR-AUC farki {dpr.mean():+.6f} [{lo:+.6f}, {hi:+.6f}]", flush=True)

    p = TABLES_DIR / "v2_allmetrics_B100k.json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nYAZILDI: {p}  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
