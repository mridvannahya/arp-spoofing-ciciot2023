# -*- coding: utf-8 -*-
"""
v2 - Adim 13: YINELENEN-SATIR TEMIZLIGI ABLASYONU (hakem maddesi A3).

SORU: Makale, "diger calismalarin yuksek F1'i muhtemelen daha zayif denetimden
geliyor" diyor ama bunu OLCMUYOR. Bu script o bosluu kapatir: ayni boru hatti,
ayni LightGBM nihai konfigurasyonu ve ayni esik altinda UC protokol varyanti
calistirilir ve raporlanan test F1'leri karsilastirilir.

  (A) BOLME ONCESI temizlik  -> makalenin fiilen kullandigi protokol
  (B) TEMIZLIK YOK           -> yinelenen satirlar hic cikarilmaz
  (C) BOLME SONRASI temizlik -> once bolunur, sonra her bolum KENDI icinde
                                tekillestirilir (bolumler arasi ortusme kalir)

Uc varyantin da egitim/dogrulama/test bolmesi ayni tabakali 70/15/15 ve ayni
RANDOM_STATE ile yapilir; tek degisken temizligin NE ZAMAN uygulandigidir.
Cikti: her varyant icin test F1 + bolumler arasi ortusme sayilari.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

from v2_pipeline import TABLES_DIR, RANDOM_STATE

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "CIC2023_FULL_MERGED.csv"
LABEL_COL, BIN_COL = "multiclass_label", "binary_label"
TARGET_CLASSES = ["BENIGN", "MITM-ARPSPOOFING"]
CHUNK = 2_000_000


def load_binary_subset():
    """v2_01 ile ayni filtre: hedef siniflar + bozuk/eksik satirlar atilir."""
    t0 = time.time()
    parts, n = [], 0
    for chunk in pd.read_csv(RAW_PATH, chunksize=CHUNK, low_memory=False):
        n += len(chunk)
        bad = chunk[LABEL_COL].isna() | chunk.isna().any(axis=1)
        parts.append(chunk[chunk[LABEL_COL].isin(TARGET_CLASSES) & ~bad])
        print(f"    ...{n:,} satir tarandi ({time.time()-t0:.0f}s)", flush=True)
    df = pd.concat(parts, ignore_index=True)
    print(f"  ikili alt kume (temizlik oncesi): {len(df):,} satir", flush=True)
    return df


def split3(df, feature_cols):
    tv, te = train_test_split(df, test_size=0.15, stratify=df[BIN_COL],
                              random_state=RANDOM_STATE)
    tr, va = train_test_split(tv, test_size=0.15 / 0.85, stratify=tv[BIN_COL],
                              random_state=RANDOM_STATE)
    return tr, va, te


def overlap_counts(tr, va, te, feature_cols):
    def h(d):
        return set(pd.util.hash_pandas_object(d[feature_cols + [BIN_COL]], index=False))
    a, b, c = h(tr), h(va), h(te)
    return {"train_val": len(a & b), "train_test": len(a & c), "val_test": len(b & c)}


def run_variant(name, tr, va, te, feature_cols, params, thr):
    sc = RobustScaler().fit(tr[feature_cols])
    Xtr = sc.transform(tr[feature_cols]); Xte = sc.transform(te[feature_cols])
    m = LGBMClassifier(**params, random_state=RANDOM_STATE, n_jobs=-1, verbosity=-1)
    m.fit(Xtr, tr[BIN_COL].values)
    proba = m.predict_proba(Xte)[:, 1]
    f1 = f1_score(te[BIN_COL].values, (proba >= thr).astype(int))
    ov = overlap_counts(tr, va, te, feature_cols)
    print(f"  [{name}] train={len(tr):,} test={len(te):,} test F1={f1:.6f} "
          f"ortusme(train-test)={ov['train_test']:,}", flush=True)
    return {"varyant": name, "n_train": len(tr), "n_val": len(va), "n_test": len(te),
            "test_f1": f1, **{f"ortusme_{k}": v for k, v in ov.items()}}


def main():
    print("=== v2 Adim 13: yinelenen-satir temizligi ablasyonu ===", flush=True)
    with open(TABLES_DIR / "v2_final_configs.json") as f:
        cfg = json.load(f)["LightGBM"]
    params, thr = cfg["params"], float(cfg["esik"])
    print(f"  LightGBM nihai konfig + esik={thr} (uc varyantta da AYNI)", flush=True)

    df = load_binary_subset()
    feature_cols = [c for c in df.columns if c not in (LABEL_COL, BIN_COL)]
    key = feature_cols + [BIN_COL]

    rows = []

    # (A) bolme oncesi temizlik -- makalenin protokolu
    dedup = df.drop_duplicates(subset=key, keep="first")
    print(f"  (A) temizlik sonrasi: {len(dedup):,} satir "
          f"({len(df)-len(dedup):,} cikarildi, %{100*(len(df)-len(dedup))/len(df):.2f})",
          flush=True)
    rows.append(run_variant("A_bolme_oncesi_temizlik", *split3(dedup, feature_cols),
                            feature_cols, params, thr))

    # (B) hic temizlik yok
    rows.append(run_variant("B_temizlik_yok", *split3(df, feature_cols),
                            feature_cols, params, thr))

    # (C) bolme sonrasi, bolum-ici temizlik
    tr, va, te = split3(df, feature_cols)
    tr2 = tr.drop_duplicates(subset=key, keep="first")
    va2 = va.drop_duplicates(subset=key, keep="first")
    te2 = te.drop_duplicates(subset=key, keep="first")
    rows.append(run_variant("C_bolme_sonrasi_temizlik", tr2, va2, te2,
                            feature_cols, params, thr))

    out = pd.DataFrame(rows)
    out.to_csv(TABLES_DIR / "v2_dedup_ablation.csv", index=False)
    base = out.loc[out.varyant.str.startswith("A"), "test_f1"].values[0]
    out["fark_vs_A"] = out.test_f1 - base
    print("\n=== SONUC ===", flush=True)
    print(out.to_string(index=False), flush=True)
    out.to_csv(TABLES_DIR / "v2_dedup_ablation.csv", index=False)


if __name__ == "__main__":
    main()
