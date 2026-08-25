"""
Faz 1 - Adım 1: Ham veriden ikili (BENIGN vs MITM-ARPSPOOFING) alt-kümeyi
cikarma ve train/validation/test olarak ayirma.

NEDEN BU SCRIPT GEREKLI:
CIC2023_FULL_MERGED.csv 45 milyon satir, 8.9 GB ve saglayici tarafindan
train/test/validation olarak ONCEDEN AYRILMAMIS (bkz. docs/phase_0_report.md).
Tum dosyayi pandas ile tek seferde belleğe okumak (45M satir x 41 sutun,
~15 GB) pratik degil; bu yuzden CHUNKED okuma ile once ikili alt-kume
filtrelenir (Benign + MITM-ArpSpoofing -> ~1.35M satir, ~430 MB), sonra bu
kucuk alt-kume uzerinde split yapilir.

SPLIT ORANI KARARI: %70 train / %15 validation / %15 test, stratified
(binary_label'a gore), random_state=42.
GEREKCE: (a) Test seti sadece Faz 7'de TEK SEFERLIK kullanilacagi icin
literatur pratiginde %15 yeterli buyuklukte (bu veri setinde ~202K satir,
guvenilir bir nokta tahmini icin cok fazla). (b) Validation, hem esik
secimi hem SHAP/LIME hem de k-secimi (Faz 6) icin kullanilacagindan
train'den ayri ama test kadar kucuk tutulmasi gerekmez -> %15 makul bir
denge. (c) 5-katli CV zaten train uzerinde yapilacagi icin train payinin
buyuk (%70) olmasi CV'nin istatistiksel gucunu artirir.
Bu karar docs/decisions.md'ye kaydedilir.
"""
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "CIC2023_FULL_MERGED.csv"
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
TABLES_DIR = Path(__file__).resolve().parents[1] / "results" / "tables"
TARGET_CLASSES = ["BENIGN", "MITM-ARPSPOOFING"]
CHUNK_SIZE = 1_000_000

OUT_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def filter_binary_subset() -> pd.DataFrame:
    """Ham dosyayi CHUNKED okuyup sadece BENIGN / MITM-ARPSPOOFING satirlarini
    tutar. Bozuk satirlar (multiclass_label bos/NaN olanlar) otomatik olarak
    elenir (hicbir TARGET_CLASSES degeriyle eslesmezler)."""
    chunks_kept = []
    total_rows_seen = 0
    malformed_rows = 0
    t0 = time.time()
    reader = pd.read_csv(RAW_PATH, chunksize=CHUNK_SIZE, low_memory=False)
    for i, chunk in enumerate(reader):
        total_rows_seen += len(chunk)
        # Bozuk satir tespiti: multiclass_label NaN VEYA herhangi bir sayisal
        # sutun NaN olan satirlar (Faz 0'da 9 adet bulunmustu).
        malformed_mask = chunk["multiclass_label"].isna() | chunk.isna().any(axis=1)
        malformed_rows += int(malformed_mask.sum())
        keep = chunk[chunk["multiclass_label"].isin(TARGET_CLASSES) & ~malformed_mask]
        if len(keep):
            chunks_kept.append(keep)
        if (i + 1) % 10 == 0:
            print(f"  ...{total_rows_seen:,} satir tarandi ({time.time()-t0:.1f}s)")
    df = pd.concat(chunks_kept, ignore_index=True)
    print(f"Toplam taranan satir: {total_rows_seen:,}")
    print(f"Bozuk/eksik satir (atlandi): {malformed_rows:,}")
    print(f"Ikili alt-kume boyutu: {len(df):,}")
    return df, total_rows_seen, malformed_rows


def main():
    print("=== Adim 1: Ikili alt-kume filtreleme (chunked okuma) ===")
    df, total_rows_seen, malformed_rows = filter_binary_subset()

    class_counts = df["multiclass_label"].value_counts()
    print("\nSinif dagilimi (filtrelenmis):")
    print(class_counts)

    print("\n=== Adim 2: Stratified train/validation/test split ===")
    y = df["binary_label"]
    # Once test'i ayir (%15), sonra kalanin icinden validation'i ayir (%15/%85 ~ %17.65)
    df_trainval, df_test = train_test_split(
        df, test_size=0.15, stratify=y, random_state=RANDOM_STATE
    )
    df_train, df_val = train_test_split(
        df_trainval,
        test_size=0.15 / 0.85,
        stratify=df_trainval["binary_label"],
        random_state=RANDOM_STATE,
    )

    for name, split_df in [("train", df_train), ("validation", df_val), ("test", df_test)]:
        out_path = OUT_DIR / f"{name}.csv"
        split_df.to_csv(out_path, index=False)
        print(f"  {name}: {len(split_df):,} satir -> {out_path}")

    # --- Split ozet tablosu ---
    summary_rows = []
    for name, split_df in [("train", df_train), ("validation", df_val), ("test", df_test)]:
        vc = split_df["multiclass_label"].value_counts()
        n = len(split_df)
        summary_rows.append({
            "split": name,
            "n_total": n,
            "n_benign": int(vc.get("BENIGN", 0)),
            "pct_benign": round(100 * vc.get("BENIGN", 0) / n, 2),
            "n_arp": int(vc.get("MITM-ARPSPOOFING", 0)),
            "pct_arp": round(100 * vc.get("MITM-ARPSPOOFING", 0) / n, 2),
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(TABLES_DIR / "phase1_split_summary.csv", index=False)
    print("\nSplit ozeti:\n", summary_df)

    # --- Sizinti taramasi: split'ler arasi tam-satir ornekleri (once, kucuk maliyetli) ---
    # Not: Tam-satir hash karsilastirmasi 02_eda.py icinde ayrintili yapilacak
    # (bu script sadece veri hazirlamadan sorumlu).

    # --- Kaynak kunyesi ---
    with open(Path(__file__).resolve().parents[1] / "data" / "raw" / "CIC2023_FULL_MERGED.csv.sha256") as f:
        sha_line = f.read().strip()
    sha256_hash = sha_line.split()[0]

    kunye = {
        "kaynak_dosya": str(RAW_PATH.name),
        "sha256": sha256_hash,
        "dosya_boyutu_bytes": RAW_PATH.stat().st_size,
        "toplam_satir_ham": total_rows_seen,
        "bozuk_satir": malformed_rows,
        "ikili_alt_kume_satir": len(df),
        "n_benign_toplam": int(class_counts.get("BENIGN", 0)),
        "n_arp_toplam": int(class_counts.get("MITM-ARPSPOOFING", 0)),
        "split_random_state": RANDOM_STATE,
        "split_orani": "70/15/15 (train/val/test), stratified",
    }
    pd.Series(kunye).to_csv(TABLES_DIR / "phase1_kaynak_kunyesi.csv", header=["deger"])
    print("\nKaynak kunyesi:\n", pd.Series(kunye))
    print("\nTAMAMLANDI.")


if __name__ == "__main__":
    main()
