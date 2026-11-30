# -*- coding: utf-8 -*-
"""
v2 - Adim 16: EKSIK-DEGERLI SATIRLARIN KATEGORI DAGILIMI (hakem maddesi B1).

Makale, kategori kirilimindaki yedi sayinin 45,018,564'e toplandigini ve
korpusun 45,019,243 satir oldugunu soyluyor; fark 679. Ayni 679, ikili alt
kumeden de cikariliyor. Bu, "679'un TAMAMI benign/MITM-ArpSpoofing icinde"
demeye gelir -- ama bu hicbir yerde OLCULMEMISTI. Bu script olcer.
"""
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "CIC2023_FULL_MERGED.csv"
LABEL = "multiclass_label"
CHUNK = 2_000_000
BINARY = {"BENIGN", "MITM-ARPSPOOFING"}


def top_level(lbl):
    s = str(lbl).upper()
    if s == "BENIGN":
        return "BENIGN"
    if s == "MITM-ARPSPOOFING":
        return "MITM-ArpSpoofing"
    if s.startswith("DDOS"):
        return "DDoS"
    if s.startswith("DOS"):
        return "DoS"
    if "MIRAI" in s:
        return "Mirai"
    if "RECON" in s or "SCAN" in s:
        return "Recon"
    return "Other"


def main():
    t0 = time.time()
    tot = bad_tot = 0
    bad_by_cat = {}
    bad_unknown_label = 0
    for ch in pd.read_csv(RAW, chunksize=CHUNK, low_memory=False):
        tot += len(ch)
        bad = ch[LABEL].isna() | ch.isna().any(axis=1)
        nb = int(bad.sum())
        bad_tot += nb
        if nb:
            sub = ch[bad]
            lab_na = int(sub[LABEL].isna().sum())
            bad_unknown_label += lab_na
            for k, v in sub.loc[~sub[LABEL].isna(), LABEL].map(top_level) \
                            .value_counts().items():
                bad_by_cat[k] = bad_by_cat.get(k, 0) + int(v)
        print(f"  ...{tot:,} satir ({time.time()-t0:.0f}s)", flush=True)

    print(f"\nToplam satir            : {tot:,}")
    print(f"Eksik/bozuk satir       : {bad_tot:,}")
    print(f"  etiketi de NaN olan   : {bad_unknown_label:,}")
    print("\nKategoriye gore eksik satirlar:")
    for k, v in sorted(bad_by_cat.items(), key=lambda x: -x[1]):
        print(f"  {k:20s} {v:>6,}")
    inb = sum(v for k, v in bad_by_cat.items()
              if k in ("BENIGN", "MITM-ArpSpoofing"))
    print(f"\nbenign/MITM-ArpSpoofing icindeki eksik satir : {inb:,}")
    print(f"bu alt kumenin DISINDAKI eksik satir          : "
          f"{bad_tot - inb - bad_unknown_label:,}")
    print(f"etiketi okunamayan (hicbir kategoriye atanamaz): {bad_unknown_label:,}")
    print(f"\nIDDIA 'tum {bad_tot} satir ikili alt kumede': "
          f"{'DOGRU' if bad_tot == inb else 'YANLIS'}")


if __name__ == "__main__":
    main()
