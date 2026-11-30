# -*- coding: utf-8 -*-
"""
v2 - Adim 19: Sekil 4'u KANONIK test-F1 sirasinda yeniden uret (hakem maddesi C7).

Onceki hali kutulari 5-katlamali CD medyanina gore siraliyordu; bu, makaledeki
diger her sekil ve tablonun kullandigi test-F1 sirasindan farkliydi ve sekil
basligi bu farki uzun bir notla aciklamak zorunda kaliyordu. Burada sira,
Tablo III'un test-F1 sirasina sabitlenir ve o not gereksiz hale gelir.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style_ieee import apply_ieee_style, save_both, DOUBLE_COL_IN
from v2_pipeline import TABLES_DIR, FIGURES_DIR

LABELS = {"LogisticRegression": "Logistic Regr.", "RandomForest": "Random Forest"}


def main():
    apply_ieee_style()
    cv = pd.read_csv(TABLES_DIR / "v2_cv_results.csv").set_index("model")
    ft = pd.read_csv(TABLES_DIR / "v2_final_test_full_metrics.csv")
    order = list(ft.sort_values("f1_nokta", ascending=False)["model"])
    print("kanonik test-F1 sirasi:", order, flush=True)

    data, labels = [], []
    for m in order:
        data.append([float(v) for v in cv.loc[m, "f1_fold_values"].split(";")])
        labels.append(LABELS.get(m, m))

    fig, ax = plt.subplots(figsize=(DOUBLE_COL_IN, 3.0))
    ax.boxplot(data, tick_labels=labels)
    ax.set_ylabel("F1 (5-fold CV)")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    save_both(fig, str(FIGURES_DIR / "fig04_cv_boxplot"))
    plt.close(fig)
    print("fig04 kanonik sirada yeniden uretildi.", flush=True)


if __name__ == "__main__":
    main()
