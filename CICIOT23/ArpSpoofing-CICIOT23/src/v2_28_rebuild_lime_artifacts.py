# -*- coding: utf-8 -*-
"""
v2 - Adim 28: Duzeltilmis LIME siralamasindan Sekil 11a/11b'yi yeniden ciz.

Adim 27 dogru toplulastirmayla (as_map) hem siralamalari hem ornek-basina
kararliligi yeniden uretip su dosyalari yazdi:
    v2_lime_importance_fixed.csv
    v2_lime_stability.csv  /  v2_lime_stability_summary.csv
Sekiller ise hala ESKI v2_shap_lime_rank_comparison.csv'den ciziliyor.
Bu betik o dosyayi duzeltilmis siralamalarla yeniden yazar ve iki sekli
yeniden cizer (600 DPI, Ingilizce; stil v2_07_figures'in kendi ayari).

Yeni LIME cagrisi YAPILMAZ -- her sey Adim 27'nin ciktisindan gelir.
"""
import shutil
import pandas as pd

from v2_pipeline import TABLES_DIR


def main():
    fixed = pd.read_csv(TABLES_DIR / "v2_lime_importance_fixed.csv")
    shap_imp = pd.read_csv(TABLES_DIR / "v2_shap_importance_LightGBM.csv")
    scol = [c for c in shap_imp.columns if 'sira' in c][0]
    fcol = [c for c in shap_imp.columns if 'oznitelik' in c or 'feature' in c][0]

    cmp_df = (shap_imp[[fcol, scol]]
              .rename(columns={fcol: "oznitelik", scol: "shap_sira"})
              .merge(fixed[["oznitelik", "lime_sira_nihai"]]
                     .rename(columns={"lime_sira_nihai": "lime_sira"}),
                     on="oznitelik"))
    p = TABLES_DIR / "v2_shap_lime_rank_comparison.csv"
    shutil.copy2(p, str(p) + ".ESKI_HATALI")
    cmp_df.to_csv(p, index=False)
    print(f"{p.name} yeniden yazildi ({len(cmp_df)} satir); "
          f"eskisi .ESKI_HATALI olarak saklandi", flush=True)

    top_s = list(cmp_df.sort_values("shap_sira").oznitelik[:10])
    top_l = list(cmp_df.sort_values("lime_sira").oznitelik[:10])
    print(f"  SHAP ilk-10: {top_s}")
    print(f"  LIME ilk-10: {top_l}")
    print(f"  ortak      : {sorted(set(top_s) & set(top_l))}")

    import v2_07_figures as F
    F.fig11_shap_lime_bump_and_stability("LightGBM")
    print("\nSekil 11a/11b yeniden cizildi.", flush=True)


if __name__ == "__main__":
    main()
