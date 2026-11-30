# -*- coding: utf-8 -*-
"""
v2 - Adim 30: Sekil 6'yi (fig06, makalede Sekil 7) B=100{,}000 araliklariyla
yeniden ciz.

Sekil, v2_final_test_full_metrics.csv'nin nokta/GA sutunlarindan cizilir. O
dosya hala B=1{,}000 kosumundan geliyordu. Bu betik:
  * nokta kestirimlerini TEK-GECIS degerlerle (v2_23) degistirir,
  * F1 araliklarini B=100{,}000 sayim-tabanli kosumdan (v2_29/v2_21),
  * PR-AUC ve ROC-AUC araliklarini B=100{,}000 siralama-tabanli kosumdan (v2_25)
    alir, sonra sekli yeniden cizer.
Eski dosya .ESKI_B1000 olarak saklanir. Yeni olcum YAPILMAZ.
"""
import json
import shutil

import pandas as pd

from v2_pipeline import TABLES_DIR

MODELS = ["LightGBM", "XGBoost", "CatBoost", "RandomForest", "MLP",
          "LogisticRegression"]


def main():
    p = TABLES_DIR / "v2_final_test_full_metrics.csv"
    shutil.copy2(p, str(p) + ".ESKI_B1000")
    d = pd.read_csv(p).set_index("model")

    sp = pd.read_csv(TABLES_DIR / "v2_single_pass_metrics.csv").set_index("model")
    hb = json.load(open(TABLES_DIR / "v2_allmetrics_B100k.json", encoding="utf-8"))
    cm = json.load(open(TABLES_DIR / "v2_count_metrics_B100k.json", encoding="utf-8"))

    for m in MODELS:
        d.loc[m, "f1_nokta"] = sp.loc[m, "f1"]
        d.loc[m, "f1_ga_alt"], d.loc[m, "f1_ga_ust"] = cm["f1_ga"][m]
        d.loc[m, "precision_nokta"] = sp.loc[m, "precision"]
        d.loc[m, "recall_nokta"] = sp.loc[m, "recall"]
        d.loc[m, "fpr_nokta"] = sp.loc[m, "fpr"]
        d.loc[m, "pr_auc_nokta"] = sp.loc[m, "pr_auc"]
        d.loc[m, "pr_auc_ga_alt"], d.loc[m, "pr_auc_ga_ust"] = \
            hb["per_model"][m]["pr_auc_ga"]
        d.loc[m, "roc_auc_nokta"] = sp.loc[m, "roc_auc"]
        d.loc[m, "roc_auc_ga_alt"], d.loc[m, "roc_auc_ga_ust"] = \
            hb["per_model"][m]["roc_auc_ga"]

    d.reset_index().to_csv(p, index=False)
    print(f"{p.name} guncellendi (eskisi .ESKI_B1000)", flush=True)
    print(f"\n{'model':20s} {'F1':>8s} {'F1 GA':>20s} {'PR-AUC':>8s} {'PR-AUC GA':>20s}")
    for m in MODELS:
        r = d.loc[m]
        print(f"{m:20s} {r.f1_nokta:8.4f} "
              f"[{r.f1_ga_alt:.4f}, {r.f1_ga_ust:.4f}] "
              f"{r.pr_auc_nokta:8.4f} [{r.pr_auc_ga_alt:.4f}, {r.pr_auc_ga_ust:.4f}]")

    import v2_07_figures as F
    F.fig06_bootstrap_comparison()
    print("\nSekil 6 (makalede Sekil 7) yeniden cizildi.", flush=True)


if __name__ == "__main__":
    main()
