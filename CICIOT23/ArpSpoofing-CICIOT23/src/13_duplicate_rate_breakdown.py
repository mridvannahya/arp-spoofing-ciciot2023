"""
Faz 2.5 EK -- [B4] (Adewole ve ark. 2025) referansinin CICIoT2023'un TAM
halinde (45.019.234 satir, 33 saldiri turu) bulunan %53.34 tekrar oranina
karsi bizim ikili alt-kumemizdeki (BENIGN+MITM-ArpSpoofing, 2 sinif) %2.36
oraninin NEDEN bu kadar dusuk oldugunu SORGULAYAN, SAVUNMACI DEGIL,
ARASTIRICI bir kontrol. Kullanici talimati: "cevap ne cikarsa cikcik
makaleye girsin."

3 SORUYA CEVAP ARANIYOR:
 1. Tekrar orani SINIF BAZINDA nasil dagiliyor (Benign ici, ARP ici,
    siniflar arasi -- son madde potansiyel ETIKET GURULTUSU isareti)?
 2. Ikili alt-kume cikariminin (34 siniftan 2'sini secmenin) tekrar oranini
    nasil DEGISTIRDIGI -- hangi sinif(lar)in tekrarlari elendi?
 3. [B4]'un tekrar TANIMI bizimkiyle AYNI MI? (WebFetch ile kontrol edildi --
    [B4]'un kendi makalesi bu detayi VERMIYOR, bu da ayrica raporlanacak.)

YONTEM (Faz 1'deki KUSURLU set-kesisimi YONTEMI DEGIL -- o yontem tekrarlanan
satirlari TEKIL sayiyordu, bkz. decisions.md Faz 2.5 satiri): train+val+test
BIRLESTIRILIP orijinal ikili alt-kume yeniden olusturulur (bu ucu zaten TEK
bir on-ayirma isleminin parcalaridir, birlestirince tam alt-kume geri gelir).
Her satirin FEATURE_COLS-only hash'i hesaplanir (etiket HARIC -- boylece
"ayni oznitelikler, FARKLI etiket" durumu AYRI bir soru olarak
incelenebilir). "Tekrar" = bir hash DEGERININ alt-kumede BIRDEN FAZLA
satirda gorulmesi (COUNT tabanli, SET-kesisimi DEGIL -- boylece coklugu
KORUR, Faz 1'in kusurunu TEKRARLAMAZ).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import load_splits

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"


def dup_stats(df, feature_cols, label="TÜMÜ"):
    h = pd.util.hash_pandas_object(df[feature_cols], index=False)
    counts = h.value_counts()
    n = len(df)
    per_row_count = h.map(counts)
    n_dup_rows = int((per_row_count > 1).sum())  # >=2 kez gorulen HER satir (coklukla)
    n_dup_groups = int((counts > 1).sum())  # kac FARKLI hash degeri tekrarlanmis
    return {
        "grup": label, "n_satir": n,
        "tekrar_eden_satir_sayisi": n_dup_rows,
        "tekrar_eden_satir_orani": round(n_dup_rows / n, 4) if n else np.nan,
        "farkli_tekrar_eden_hash_sayisi": n_dup_groups,
        "ortalama_coklik_tekrarlarda": round(n_dup_rows / n_dup_groups, 2) if n_dup_groups else np.nan,
    }


def main():
    train, val, test, feature_cols = load_splits()
    full = pd.concat([train, val, test], ignore_index=True)
    print(f"Ikili alt-kume (train+val+test birlesimi): {len(full):,} satir")
    print(f"Sinif dagilimi:\n{full['multiclass_label'].value_counts()}\n")

    rows = []

    # --- 1) TUM ikili alt-kumede (oznitelik-only hash, coklukla) ---
    rows.append(dup_stats(full, feature_cols, "İkili alt-küme (TÜMÜ, BENIGN+ARP birlikte)"))

    # --- 2) SINIF BAZINDA (Benign ici, ARP ici AYRI AYRI) ---
    for cls_val, cls_name in [(0, "BENIGN (yalnız kendi içinde)"), (1, "MITM-ArpSpoofing (yalnız kendi içinde)")]:
        subset = full[full["binary_label"] == cls_val]
        rows.append(dup_stats(subset, feature_cols, cls_name))

    # --- 3) SINIFLAR ARASI: ayni oznitelik, FARKLI etiket (potansiyel etiket gurultusu) ---
    print("Sınıflar arası çapraz-tekrar (aynı öznitelik, FARKLI etiket) taranıyor...")
    h_full = pd.util.hash_pandas_object(full[feature_cols], index=False)
    full_tmp = full.copy()
    full_tmp["_h"] = h_full
    label_counts_per_hash = full_tmp.groupby("_h")["binary_label"].nunique()
    cross_class_hashes = label_counts_per_hash[label_counts_per_hash > 1].index
    n_cross_class_rows = int(full_tmp["_h"].isin(cross_class_hashes).sum())
    print(f"  Aynı öznitelik kombinasyonuna sahip ama FARKLI etiket taşıyan satır sayısı: {n_cross_class_rows:,} "
          f"({n_cross_class_rows/len(full):.4%})")
    rows.append({
        "grup": "SINIFLAR ARASI (aynı öznitelik, FARKLI etiket -- olası etiket gürültüsü)",
        "n_satir": len(full), "tekrar_eden_satir_sayisi": n_cross_class_rows,
        "tekrar_eden_satir_orani": round(n_cross_class_rows / len(full), 4),
        "farkli_tekrar_eden_hash_sayisi": len(cross_class_hashes),
        "ortalama_coklik_tekrarlarda": round(n_cross_class_rows / len(cross_class_hashes), 2) if len(cross_class_hashes) else np.nan,
    })

    result_df = pd.DataFrame(rows)
    result_df.to_csv(TABLES_DIR / "phase2_5_duplicate_rate_breakdown.csv", index=False)
    print("\n=== SONUÇ TABLOSU ===")
    print(result_df.to_string(index=False))

    # --- 4) train-test ORTUSME'yi (asil %2.36 metrigi) COKLUKLA (dogru yontemle) YENIDEN uret ---
    print("\n=== Train-Test örtüşme (COKLUKLA, Faz 1'in set-kesişimi HATASI OLMADAN) ===")
    h_train = pd.util.hash_pandas_object(train[feature_cols], index=False)
    h_test = pd.util.hash_pandas_object(test[feature_cols], index=False)
    train_hash_set = set(h_train)
    test_is_dup = h_test.isin(train_hash_set)
    n_test_dup = int(test_is_dup.sum())
    print(f"  Test satırlarından train'de AYNI öznitelik kombinasyonuna sahip olan: {n_test_dup:,} / {len(test):,} "
          f"= %{100*n_test_dup/len(test):.2f}")
    print(f"  (Faz 1'in HATALI set-kesişimi yöntemi: %0.69 -- bu YENİ, çokluk-korumalı yöntem farklı çıkabilir, "
          f"karşılaştırma için kaydediliyor)")
    pd.Series({
        "n_test": len(test), "n_test_train_ile_ortusen_cokluklu": n_test_dup,
        "oran_cokluklu": n_test_dup / len(test),
    }).to_csv(TABLES_DIR / "phase2_5_train_test_overlap_recount.csv", header=["deger"])

    print("\nTAMAMLANDI.")


if __name__ == "__main__":
    main()
