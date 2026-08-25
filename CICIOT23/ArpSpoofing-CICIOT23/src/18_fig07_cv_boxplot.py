"""
Sekil 7 -- 5-fold CV box plot (modeller arasi fold dagilimi). Tek sutun
(3.5in). Kaynak: phase4_cv_results.csv (f1_fold_values, ;-ayrilmis).
NOT: Bu sekil Faz 4'un (eski, 5-katli CV, el-secilmis HP) sonuclarini
kullanir -- RandomForest'in Faz 2.2 aramasina BAGIMLI DEGILDIR.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style_ieee import apply_ieee_style, save_both, SINGLE_COL_IN, MODEL_COLORS

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
OUT_DIR = ROOT / "results" / "figures_ieee"

ORDER = ["LightGBM", "XGBoost", "RandomForest", "CatBoost", "MLP", "LogisticRegression"]
LABELS = {"LightGBM": "LightGBM", "XGBoost": "XGBoost", "RandomForest": "Random\nForest",
          "CatBoost": "CatBoost", "MLP": "MLP", "LogisticRegression": "Logistic\nRegression"}


def main():
    apply_ieee_style()
    df = pd.read_csv(TABLES_DIR / "phase4_cv_results.csv").set_index("model")
    data = [np.array([float(v) for v in df.loc[m, "f1_fold_values"].split(";")]) for m in ORDER]

    # Kirik y-ekseni: ust panel (5 model, 0.895-0.925 yakinlastirilmis),
    # alt panel (LR, F1~0.57) -- LR'in uzakligi digerlerinin varyansini
    # gorunmez kilmasin diye (bkz. bootstrap forest plot'taki AYNI cozum).
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(SINGLE_COL_IN, 3.4), sharex=True,
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08},
    )
    for ax in (ax_top, ax_bot):
        bp = ax.boxplot(data, patch_artist=True, widths=0.6, showmeans=True,
                         meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="black", markersize=3.5))
        for box, m in zip(bp["boxes"], ORDER):
            box.set_facecolor(MODEL_COLORS[m])
            box.set_alpha(0.9)
            box.set_edgecolor("black"); box.set_linewidth(0.8)
        for med in bp["medians"]:
            med.set_color("black"); med.set_linewidth(1.1)
        for whisk in bp["whiskers"] + bp["caps"]:
            whisk.set_linewidth(0.8)

    ax_top.set_ylim(0.895, 0.925)
    ax_bot.set_ylim(0.560, 0.582)
    ax_top.spines["bottom"].set_visible(False)
    ax_bot.spines["top"].set_visible(False)
    ax_top.tick_params(labelbottom=False, bottom=False)
    ax_bot.set_xticks(range(1, len(ORDER) + 1))
    ax_bot.set_xticklabels([LABELS[m] for m in ORDER], rotation=30, ha="right")

    # Kirik-eksen isaretleri (diyagonal cizgiler)
    d = 0.4
    kwargs = dict(marker=[(-1, -d), (1, d)], markersize=8, linestyle="none",
                  color="k", mec="k", mew=0.8, clip_on=False)
    ax_top.plot([0, 1], [0, 0], transform=ax_top.transAxes, **kwargs)
    ax_bot.plot([0, 1], [1, 1], transform=ax_bot.transAxes, **kwargs)

    ax_top.set_ylabel("F1 score (5-fold CV)", y=0.25)
    ax_top.annotate("lowest\nvariance", xy=(1, df.loc["LightGBM", "f1_mean"]),
                     xytext=(2.3, 0.902), fontsize=8, ha="center",
                     arrowprops=dict(arrowstyle="-|>", lw=0.7, color="black"))

    fig.tight_layout()
    save_both(fig, str(OUT_DIR / "fig07_cv_boxplot"))
    plt.close(fig)
    print("Şekil 7 kaydedildi.")


if __name__ == "__main__":
    main()
