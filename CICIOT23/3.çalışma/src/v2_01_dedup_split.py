# -*- coding: utf-8 -*-
"""
v2 - Adim 1: KOKTEN SIZINTI ONLEME.

NEDEN (kullanicinin B maddesi): v1 pipeline'da split ONCE yapiliyor, tekillik
denetimi SONRA yapiliyordu -- bu, ayni satirin (39 oznitelik + etiket bakimindan
BIREBIR ayni) train/val/test arasinda dagilmasina izin veriyordu (v1'de olculen
%2.36 satir-duzeyi ortusme, disclosed limitation olarak raporlandi). v2'de bu
yapisal olarak IMKANSIZ hale getiriliyor: dedup ONCE, split SONRA.

TANIM (dedup birimi): "ayni satir" = 39 oznitelik sutunu + binary_label BIREBIR
ayni olan satir (bir olayin birden fazla kez kaydedilmis hali). Bu tanim
BILINCLI olarak "ayni oznitelik, FARKLI etiket" durumundan (v1'de ayrica olculen
"etiket-belirsizligi" olgusu, 1.60%) AYRI tutulur: iki satirin ozniteligi ozdes
ama etiketi farkliysa, bu bir kopya-satir/sizinti sorunu degil, veri kumesinin
kendi ayirt edicilik tavanina isaret eden BASKA bir olgudur (bkz. asagida
etiket-belirsizligi olcumu, KALDIRILMAZ, sadece raporlanir).

ADIM SIRASI:
  1) Ham 45M satirlik dosyayi CHUNKED oku, BENIGN + MITM-ARPSPOOFING filtrele
     (v1 ile AYNI mantik, bkz. 01_prepare_data.py).
  2) DEDUP: 39 oznitelik + etiket uzerinde hash hesapla (pd.util.hash_pandas_object,
     vektorize, ~1.3M satir icin pratik), ilk gorulen kopyayi TUT, sonrakileri AT.
     Bu adim RAW POPULASYON uzerinde, split'ten ONCE yapilir.
  3) Ayrica (sadece RAPORLAMA icin, silme YOK) 39-oznitelik-SADECE hash'i ile
     "etiket-belirsizligi" satirlarini (ayni oznitelik, farkli etiket) say.
  4) Deduplike edilmis populasyon uzerinde stratified 70/15/15 split (RANDOM_STATE=42,
     v1 ile AYNI oran/tohum -- degisen SADECE split'ten ONCE dedup yapilmasi).
  5) DOGRULAMA: uc bolum arasinda (39-oznitelik+etiket hash'i uzerinden) capraz
     kontrol -- kesisim KUMESI BOS OLMALI. assert ile dogrulanir, sonuc tabloya
     yazilir. Bu adim basarisiz olursa script HATA VERIR (sessizce gecmez).
"""
import time
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "CIC2023_FULL_MERGED.csv"
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "processed_v2"
TABLES_DIR = Path(__file__).resolve().parents[1] / "results" / "tables_v2"
TARGET_CLASSES = ["BENIGN", "MITM-ARPSPOOFING"]
CHUNK_SIZE = 1_000_000
LABEL_COL = "multiclass_label"
BIN_COL = "binary_label"

OUT_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def filter_binary_subset():
    """v1 (01_prepare_data.py) ile AYNI chunked filtreleme mantigi."""
    chunks_kept = []
    total_rows_seen = 0
    malformed_rows = 0
    t0 = time.time()
    reader = pd.read_csv(RAW_PATH, chunksize=CHUNK_SIZE, low_memory=False)
    for i, chunk in enumerate(reader):
        total_rows_seen += len(chunk)
        malformed_mask = chunk[LABEL_COL].isna() | chunk.isna().any(axis=1)
        malformed_rows += int(malformed_mask.sum())
        keep = chunk[chunk[LABEL_COL].isin(TARGET_CLASSES) & ~malformed_mask]
        if len(keep):
            chunks_kept.append(keep)
        if (i + 1) % 10 == 0:
            print(f"  ...{total_rows_seen:,} satir tarandi ({time.time()-t0:.1f}s)", flush=True)
    df = pd.concat(chunks_kept, ignore_index=True)
    print(f"Toplam taranan satir: {total_rows_seen:,}", flush=True)
    print(f"Bozuk/eksik satir (atlandi): {malformed_rows:,}", flush=True)
    print(f"Ikili alt-kume boyutu (dedup ONCESI): {len(df):,}", flush=True)
    return df, total_rows_seen, malformed_rows


def main():
    print("=== v2 Adim 1a: Ikili alt-kume filtreleme (chunked okuma, v1 ile ayni mantik) ===", flush=True)
    df, total_rows_seen, malformed_rows = filter_binary_subset()

    feature_cols = [c for c in df.columns if c not in (LABEL_COL, BIN_COL)]
    print(f"Oznitelik sayisi: {len(feature_cols)}", flush=True)

    print("\n=== v2 Adim 1b: Split-ONCESI dedup (39 oznitelik + etiket hash'i) ===", flush=True)
    t0 = time.time()
    # Etiket-dahil hash (dedup birimi: "gercekten ayni satir")
    hash_with_label = pd.util.hash_pandas_object(df[feature_cols + [BIN_COL]], index=False)
    df = df.assign(_row_hash_with_label=hash_with_label.values)
    n_before = len(df)
    dup_mask = df.duplicated(subset="_row_hash_with_label", keep="first")
    n_dup = int(dup_mask.sum())
    df_dedup = df.loc[~dup_mask].drop(columns="_row_hash_with_label").reset_index(drop=True)
    print(f"  Dedup ONCESI: {n_before:,} satir", flush=True)
    print(f"  Tam kopya (39 oznitelik+etiket ozdes) olarak cikarilan: {n_dup:,} satir "
          f"({100*n_dup/n_before:.2f}%)", flush=True)
    print(f"  Dedup SONRASI (split'e giren populasyon): {len(df_dedup):,} satir "
          f"({time.time()-t0:.1f}s)", flush=True)

    # Sinif bazinda kac kopya cikarildi
    dup_by_class = df.loc[dup_mask, LABEL_COL].value_counts()
    print(f"  Sinif bazinda cikarilan kopya sayisi:\n{dup_by_class}", flush=True)

    print("\n=== v2 Adim 1c: Etiket-belirsizligi olcumu (raporlama amacli, SILINMEZ) ===", flush=True)
    # Ayni 39 oznitelik, FARKLI etiket -- dedup SONRASI (kalan) populasyon uzerinde.
    hash_features_only = pd.util.hash_pandas_object(df_dedup[feature_cols], index=False)
    df_dedup = df_dedup.assign(_feat_hash=hash_features_only.values)
    grp = df_dedup.groupby("_feat_hash")[BIN_COL].nunique()
    ambiguous_hashes = grp[grp > 1].index
    n_ambiguous_rows = int(df_dedup["_feat_hash"].isin(ambiguous_hashes).sum())
    print(f"  Ayni oznitelik, farkli etiketli satir sayisi (dedup SONRASI populasyonda): "
          f"{n_ambiguous_rows:,} ({100*n_ambiguous_rows/len(df_dedup):.2f}%)", flush=True)
    df_dedup = df_dedup.drop(columns="_feat_hash")

    print("\n=== v2 Adim 1d: Stratified 70/15/15 split (dedup SONRASI populasyon uzerinde) ===", flush=True)
    y = df_dedup[BIN_COL]
    df_trainval, df_test = train_test_split(
        df_dedup, test_size=0.15, stratify=y, random_state=RANDOM_STATE
    )
    df_train, df_val = train_test_split(
        df_trainval, test_size=0.15 / 0.85,
        stratify=df_trainval[BIN_COL], random_state=RANDOM_STATE,
    )

    for name, split_df in [("train", df_train), ("validation", df_val), ("test", df_test)]:
        out_path = OUT_DIR / f"{name}.csv"
        split_df.to_csv(out_path, index=False)
        print(f"  {name}: {len(split_df):,} satir -> {out_path}", flush=True)

    print("\n=== v2 Adim 1e: DOGRULAMA -- uc bolum arasinda capraz-kontrol (kesisim BOS OLMALI) ===", flush=True)
    hashes = {}
    for name, split_df in [("train", df_train), ("validation", df_val), ("test", df_test)]:
        h = pd.util.hash_pandas_object(split_df[feature_cols + [BIN_COL]], index=False)
        hashes[name] = set(h.values.tolist())

    overlap_train_val = hashes["train"] & hashes["validation"]
    overlap_train_test = hashes["train"] & hashes["test"]
    overlap_val_test = hashes["validation"] & hashes["test"]

    verify_rows = [
        {"cift": "train-validation", "kesisen_satir_sayisi": len(overlap_train_val)},
        {"cift": "train-test", "kesisen_satir_sayisi": len(overlap_train_test)},
        {"cift": "validation-test", "kesisen_satir_sayisi": len(overlap_val_test)},
    ]
    verify_df = pd.DataFrame(verify_rows)
    verify_df.to_csv(TABLES_DIR / "v2_overlap_verification.csv", index=False)
    print(verify_df.to_string(index=False), flush=True)

    total_overlap = len(overlap_train_val) + len(overlap_train_test) + len(overlap_val_test)
    assert total_overlap == 0, (
        f"HATA: split-sonrasi capraz-kontrolde {total_overlap} kesisen satir bulundu -- "
        f"dedup mantiginda bir hata var, script durduruldu (sessizce gecilmedi)."
    )
    print("\nDOGRULANDI: uc bolum arasinda SIFIR ortusme (yapisal olarak garanti edildi).", flush=True)

    # --- Split ozet tablosu (v1 ile ayni format) ---
    summary_rows = []
    for name, split_df in [("train", df_train), ("validation", df_val), ("test", df_test)]:
        vc = split_df[LABEL_COL].value_counts()
        n = len(split_df)
        summary_rows.append({
            "split": name, "n_total": n,
            "n_benign": int(vc.get("BENIGN", 0)), "pct_benign": round(100 * vc.get("BENIGN", 0) / n, 2),
            "n_arp": int(vc.get("MITM-ARPSPOOFING", 0)), "pct_arp": round(100 * vc.get("MITM-ARPSPOOFING", 0) / n, 2),
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(TABLES_DIR / "v2_split_summary.csv", index=False)
    print("\nSplit ozeti:\n", summary_df, flush=True)

    # --- Kaynak kunyesi + dedup ozeti ---
    with open(Path(__file__).resolve().parents[1] / "data" / "raw" / "CIC2023_FULL_MERGED.csv.sha256") as f:
        sha_line = f.read().strip()
    sha256_hash = sha_line.split()[0]

    kunye = {
        "kaynak_dosya": str(RAW_PATH.name), "sha256": sha256_hash,
        "toplam_satir_ham": total_rows_seen, "bozuk_satir": malformed_rows,
        "ikili_alt_kume_dedup_oncesi": n_before,
        "tam_kopya_cikarilan": n_dup,
        "tam_kopya_orani_pct": round(100 * n_dup / n_before, 4),
        "ikili_alt_kume_dedup_sonrasi": len(df_dedup),
        "etiket_belirsizligi_satir_dedup_sonrasi": n_ambiguous_rows,
        "etiket_belirsizligi_orani_pct": round(100 * n_ambiguous_rows / len(df_dedup), 4),
        "split_random_state": RANDOM_STATE, "split_orani": "70/15/15 (train/val/test), stratified, DEDUP-SONRASI",
        "capraz_bolum_ortusme_sonrasi": total_overlap,
    }
    pd.Series(kunye).to_csv(TABLES_DIR / "v2_kaynak_kunyesi.csv", header=["deger"])
    print("\nv2 Kaynak kunyesi:\n", pd.Series(kunye), flush=True)
    print("\nTAMAMLANDI (v2 Adim 1: dedup-once-split).", flush=True)


if __name__ == "__main__":
    main()
