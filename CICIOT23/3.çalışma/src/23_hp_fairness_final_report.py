"""
Faz 2.2 KAPANIS -- RandomForest de bitince calistirilir. Dort model icin:
 1. Tam HP tablosu (en iyi konfig, CV F1, arama suresi, arama uzayi genisligi,
    ust-10 dagilimi).
 2. PLATO ANALIZI: her modelin İÇ varyasyonu (ust-10 std) ile MODELLER ARASI
    fark oranini hesaplar -- kullanicinin istedigi somut cumle icin:
    "en iyi 10 konfigurasyon arasindaki F1 farki, modeller arasi farktan
    bir kat kucuktur" iddiasini SAYIYLA kurar.
"""
from pathlib import Path
import json

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"

MODELS = ["LightGBM", "XGBoost", "CatBoost", "RandomForest"]


def main():
    final_path = TABLES_DIR / "phase2_2_fair_hp_search_results.csv"
    if not final_path.exists():
        print("HATA: phase2_2_fair_hp_search_results.csv henüz yok -- RF bitmemiş olabilir.")
        return
    final_df = pd.read_csv(final_path).set_index("model")

    rows = []
    top10_by_model = {}
    for m in MODELS:
        top10_path = TABLES_DIR / f"phase2_2_{m}_top10_trials.csv"
        top10 = pd.read_csv(top10_path)
        top10_by_model[m] = top10["cv_f1_mean"].values
        search_space = pd.read_csv(TABLES_DIR / "phase2_2_search_space_definition.csv")
        n_searched = ((search_space.model == m) & (search_space.durum == "Arandi")).sum()
        n_fixed = ((search_space.model == m) & (search_space.durum == "SABIT")).sum()

        rows.append({
            "model": m,
            "en_iyi_konfig": final_df.loc[m, "best_params"],
            "cv_f1_arama": final_df.loc[m, "cv_f1_arama"],
            "val_f1": final_df.loc[m, "val_f1"],
            "esik": final_df.loc[m, "esik"],
            "arama_suresi_sn": final_df.loc[m, "arama_suresi_sn"],
            "egitim_sn": final_df.loc[m, "egitim_sn"],
            "model_boyutu_mb": final_df.loc[m, "model_boyutu_mb"],
            "n_parametre_arandi": n_searched,
            "n_parametre_sabit": n_fixed,
            "ust10_min": round(top10["cv_f1_mean"].min(), 4),
            "ust10_medyan": round(top10["cv_f1_mean"].median(), 4),
            "ust10_maks": round(top10["cv_f1_mean"].max(), 4),
            "ust10_std": round(top10["cv_f1_mean"].std(), 4),
            "ust10_aralik": round(top10["cv_f1_mean"].max() - top10["cv_f1_mean"].min(), 4),
        })

    report_df = pd.DataFrame(rows)
    report_df.to_csv(TABLES_DIR / "phase2_2_final_hp_table.csv", index=False)
    print("=== TAM HP TABLOSU (4 model) ===")
    print(report_df[["model", "cv_f1_arama", "val_f1", "n_parametre_arandi", "n_parametre_sabit",
                      "ust10_min", "ust10_medyan", "ust10_maks", "ust10_std", "arama_suresi_sn"]].to_string(index=False))

    # --- PLATO ANALIZI: ic varyasyon (ust-10 std / aralik) vs modeller-arasi fark ---
    print("\n=== PLATO ANALİZİ: iç varyasyon vs modeller-arası fark ===")
    best_model = report_df.loc[report_df["cv_f1_arama"].idxmax(), "model"]
    best_f1 = report_df["cv_f1_arama"].max()
    plato_rows = []
    for _, row in report_df.iterrows():
        diff_to_best = best_f1 - row["cv_f1_arama"]
        ratio = (row["ust10_aralik"] / diff_to_best) if diff_to_best > 1e-9 else np.nan
        plato_rows.append({
            "model": row["model"], "ic_varyasyon_ust10_aralik": row["ust10_aralik"],
            "en_iyi_modelden_fark": round(diff_to_best, 4),
            "ic_varyasyon_farkin_kati": round(ratio, 2) if not np.isnan(ratio) else "—(kendisi en iyi)",
        })
    plato_df = pd.DataFrame(plato_rows)
    plato_df.to_csv(TABLES_DIR / "phase2_2_plateau_analysis.csv", index=False)
    print(plato_df.to_string(index=False))

    print(f"\nEn iyi model (Faz 2.2 arama CV F1'ine göre): {best_model} ({best_f1:.4f})")
    print("\nTaslak cümle (kullanıcının istediği kalıp):")
    for _, r in plato_df.iterrows():
        if r["model"] == best_model:
            continue
        print(f"  {r['model']}: iç varyasyonu ({r['ic_varyasyon_ust10_aralik']}) ile {best_model}'e farkı "
              f"({r['en_iyi_modelden_fark']}) arasındaki oran = {r['ic_varyasyon_farkin_kati']}")

    print("\nTAMAMLANDI.")


if __name__ == "__main__":
    main()
