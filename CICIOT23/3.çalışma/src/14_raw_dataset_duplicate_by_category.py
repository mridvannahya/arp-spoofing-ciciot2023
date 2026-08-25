"""
Faz 2.5 EK (devam) -- [B4]'un TAM veri setinde (45.019.234 satir, 33 saldiri
turu) buldugu %53.34 tekrar oraniyla bizim ikili alt-kumemizdeki %2.36/2.50
arasindaki FARKIN kaynagini DOGRUDAN olcerek test eder (spekulasyon degil).

HIPOTEZ: fark, olcum yontemi FARKLILIGINDAN degil, ATAK TURU BILESIMINDEN
kaynaklaniyor -- sel-tipi (flooding) ataklar (DDoS/DoS) protokol-duzeyinde
COK TEKRARLI trafik uretir (ayni paket deseni saniyede binlerce kez);
CICIoT2023'un TAM halinde bu 2 kategori TEK BASINA ~42M/45M satirin (~%93'u)
kaynagidir. Bizim ikili alt-kumemiz bu kategorileri HIC ICERMIYOR (sadece
BENIGN + MITM-ArpSpoofing).

YONTEM: 8.9 GB ham dosya (data/raw/CIC2023_FULL_MERGED.csv) CHUNK'lar halinde
okunur (bellek verimliligi icin), her chunk'ta HER satirin oznitelik-only
hash'i hesaplanir ve 3 genis kategoriye (BENIGN / DDoS+DoS / DIGER) gore
ayri ayri bir Counter'da BIRIKTIRILIR (coklukla, tekil sayilmadan). Tum
dosya tarandiktan sonra HER kategori icin tekrar oranin hesaplanir.
"""
from pathlib import Path
from collections import Counter
import time

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "CIC2023_FULL_MERGED.csv"
TABLES_DIR = ROOT / "results" / "tables"

FEATURE_COLS = [
    "Header_Length", "Protocol Type", "Time_To_Live", "Rate", "fin_flag_number",
    "syn_flag_number", "rst_flag_number", "psh_flag_number", "ack_flag_number",
    "ece_flag_number", "cwr_flag_number", "ack_count", "syn_count", "fin_count",
    "rst_count", "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "TCP",
    "UDP", "DHCP", "ARP", "ICMP", "IGMP", "IPv", "LLC", "Tot sum", "Min", "Max",
    "AVG", "Std", "Tot size", "IAT", "Number", "Variance",
]
CHUNKSIZE = 500_000


def categorize(label):
    # DUZELTME: ham dosyada etiketler BUYUK HARFLE ("DDOS-...", "DOS-...", "MITM-ARPSPOOFING")
    # -- ilk denemede kucuk/karisik harfle eslesme arandigi icin DDoS+DoS kategorisi
    # YANLISLIKLA 0 satir buldu (bug, gercek bulgu degildi). Duzeltilip TUM ana
    # kategoriler ayri ayri olculuyor.
    if not isinstance(label, str):
        return "DIGER"
    if label == "BENIGN":
        return "BENIGN"
    if label == "MITM-ARPSPOOFING":
        return "MITM-ArpSpoofing (bizim ikili alt-kumemiz)"
    if label.startswith("DDOS-"):
        return "DDoS (sel-tipi)"
    if label.startswith("DOS-"):
        return "DoS (sel-tipi)"
    if label.startswith("MIRAI-"):
        return "Mirai (botnet)"
    if label.startswith("RECON-"):
        return "Recon (kesif)"
    return "DIGER (Web/BruteForce/DNS_Spoofing/vb.)"


def main():
    t0 = time.time()
    cat_names = ["BENIGN", "MITM-ArpSpoofing (bizim ikili alt-kumemiz)", "DDoS (sel-tipi)", "DoS (sel-tipi)",
                 "Mirai (botnet)", "Recon (kesif)", "DIGER (Web/BruteForce/DNS_Spoofing/vb.)"]
    counters = {c: Counter() for c in cat_names}
    n_rows = {c: 0 for c in cat_names}
    total = 0

    usecols = FEATURE_COLS + ["multiclass_label"]
    reader = pd.read_csv(RAW_PATH, usecols=usecols, chunksize=CHUNKSIZE, low_memory=False)
    for i, chunk in enumerate(reader):
        chunk = chunk.dropna()
        cats = chunk["multiclass_label"].map(categorize)
        h = pd.util.hash_pandas_object(chunk[FEATURE_COLS], index=False)
        for cat_name in counters:
            mask = cats == cat_name
            n_rows[cat_name] += int(mask.sum())
            counters[cat_name].update(h[mask.values].tolist())
        total += len(chunk)
        if (i + 1) % 10 == 0:
            print(f"  ...{total:,} satır işlendi ({time.time()-t0:.0f}s)", flush=True)

    print(f"\nToplam işlenen satır: {total:,} ({time.time()-t0:.0f}s)\n")

    rows = []
    for cat_name, counter in counters.items():
        n = n_rows[cat_name]
        n_dup = sum(c for c in counter.values() if c > 1)
        n_dup_groups = sum(1 for c in counter.values() if c > 1)
        rows.append({
            "kategori": cat_name, "n_satir": n,
            "tekrar_eden_satir_sayisi": n_dup,
            "tekrar_eden_satir_orani": round(n_dup / n, 4) if n else np.nan,
            "farkli_tekrar_eden_hash_sayisi": n_dup_groups,
            "ortalama_coklik": round(n_dup / n_dup_groups, 2) if n_dup_groups else np.nan,
        })
        print(f"  {cat_name}: n={n:,} tekrar={n_dup:,} (%{100*n_dup/n:.2f})" if n else f"  {cat_name}: n=0")

    result_df = pd.DataFrame(rows)
    result_df.to_csv(TABLES_DIR / "phase2_5_raw_dataset_duplicate_by_category.csv", index=False)
    print("\n=== SONUÇ TABLOSU ===")
    print(result_df.to_string(index=False))

    total_n = sum(n_rows.values())
    total_dup = result_df["tekrar_eden_satir_sayisi"].sum()
    print(f"\nGENEL (3 kategori toplamı, satır-eksik/NaN filtrelenmiş): n={total_n:,} tekrar_oranı=%{100*total_dup/total_n:.2f}")
    print("([B4]'ün raporladığı %53.34 ile karşılaştırılabilir -- NaN filtreleme farkı nedeniyle birebir aynı olmayabilir)")

    print("\nTAMAMLANDI.")


if __name__ == "__main__":
    main()
