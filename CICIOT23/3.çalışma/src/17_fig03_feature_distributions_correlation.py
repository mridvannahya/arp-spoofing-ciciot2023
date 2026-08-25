"""
Sekil 3 -- (a) Class-wise distribution of top-8 discriminative features
(box plot, 1st-99th percentile clipped) + (b) Top-15 feature Spearman
correlation heatmap. Cift sutun (7.16in), iki panel yan yana.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style_ieee import apply_ieee_style, save_both, DOUBLE_COL_IN, COLOR_BENIGN, COLOR_ARP
from pipeline import load_splits

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
OUT_DIR = ROOT / "results" / "figures_ieee"


def main():
    apply_ieee_style()
    train, val, test, feature_cols = load_splits()
    # Feature selection for this figure uses the univariate Cliff's delta
    # ranking computed during data preparation (phase1_class_separation_map),
    # not the SHAP ranking (computed later, on the final model) -- this keeps
    # the figure's feature selection chronologically prior to any model
    # having been trained.
    sep_map = pd.read_csv(TABLES_DIR / "phase1_class_separation_map.csv")
    sep_map = sep_map.sort_values("abs_cliffs_delta", ascending=False)
    top8 = sep_map["oznitelik"].head(8).tolist()
    top15 = sep_map["oznitelik"].head(15).tolist()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DOUBLE_COL_IN, 3.4), gridspec_kw={"width_ratios": [1.15, 1]})

    # --- Panel (a): class-wise box plots (top-8, train, 1st-99th pctl clip) ---
    y_benign = train.loc[train["binary_label"] == 0]
    y_arp = train.loc[train["binary_label"] == 1]
    positions_b, positions_a, data_b, data_a = [], [], [], []
    for i, feat in enumerate(top8):
        lo, hi = train[feat].quantile([0.01, 0.99])
        data_b.append(y_benign[feat].clip(lo, hi))
        data_a.append(y_arp[feat].clip(lo, hi))

    # Her ozniteligi kendi olcegine getirmek icin min-max normalize (0-1) -- SADECE gorsellestirme icin
    data_b_norm, data_a_norm = [], []
    for feat, db, da in zip(top8, data_b, data_a):
        lo, hi = train[feat].quantile([0.01, 0.99])
        rng = (hi - lo) if hi > lo else 1.0
        data_b_norm.append((db - lo) / rng)
        data_a_norm.append((da - lo) / rng)

    n = len(top8)
    pos_b = np.arange(n) * 2.2
    pos_a = pos_b + 0.9
    bp1 = ax1.boxplot(data_b_norm, positions=pos_b, widths=0.75, patch_artist=True, showfliers=False)
    bp2 = ax1.boxplot(data_a_norm, positions=pos_a, widths=0.75, patch_artist=True, showfliers=False)
    for box in bp1["boxes"]:
        box.set_facecolor(COLOR_BENIGN); box.set_alpha(0.85)
    for box in bp2["boxes"]:
        box.set_facecolor(COLOR_ARP); box.set_alpha(0.85); box.set_hatch("//")
    for bp in (bp1, bp2):
        for med in bp["medians"]:
            med.set_color("black"); med.set_linewidth(1.0)

    ax1.set_xticks(pos_b + 0.45)
    ax1.set_xticklabels(top8, rotation=35, ha="right")
    ax1.set_ylabel("Min-max normalized value\n(1st-99th pctl range)")
    ax1.legend([bp1["boxes"][0], bp2["boxes"][0]], ["Benign", "ARP Spoofing"],
               frameon=False, loc="upper right", fontsize=8)

    # --- Panel (b): top-15 Spearman correlation heatmap ---
    corr = pd.read_csv(TABLES_DIR / "phase1_spearman_correlation.csv", index_col=0)
    corr15 = corr.loc[top15, top15]
    im = ax2.imshow(corr15.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax2.set_xticks(range(len(top15)))
    ax2.set_yticks(range(len(top15)))
    ax2.set_xticklabels(top15, rotation=90, fontsize=8)
    ax2.set_yticklabels(top15, fontsize=8)
    ax2.grid(False)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Spearman ρ", fontsize=8)
    cbar.ax.tick_params(labelsize=8)

    fig.tight_layout()
    save_both(fig, str(OUT_DIR / "fig03_feature_distributions_correlation"))
    plt.close(fig)
    print("Şekil 3 kaydedildi. Top-8 (dağılım):", top8)
    print("Top-15 (korelasyon):", top15)


if __name__ == "__main__":
    main()
