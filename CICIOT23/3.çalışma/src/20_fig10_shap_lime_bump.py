"""
Sekil 10 -- IKI PANEL: (a) SHAP vs LIME ranking comparison (bump/slope
chart) + (b) LIME stability distribution (multi-seed top-5 Jaccard).
Cift sutun (7.16in). Kullanici talimati: ayrisma (a) TEK BASINA birakilirsa
hakem "aciklamalardan hangisine guvenelim" sorusunu sorabilir; (b) bu soruyu
ONDEN kapatir -- ayrismanin kaynagi iki yontemin ESDEGER bicimde FARKLI
gormesi degil, LIME'in KENDI ICINDE kararsiz olmasidir (SHAP boyle bir
kararsizlik SERGILEMEZ, TreeSHAP exact/deterministiktir).
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style_ieee import apply_ieee_style, save_both, DOUBLE_COL_IN

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
OUT_DIR = ROOT / "results" / "figures_ieee"

TOP_N = 10


def main():
    apply_ieee_style()
    df = pd.read_csv(TABLES_DIR / "phase3_0_rank_comparison_final.csv")
    top_shap = set(df.nsmallest(TOP_N, "shap_sira")["oznitelik"])
    top_lime = set(df.nsmallest(TOP_N, "lime_sira")["oznitelik"])
    union_feats = top_shap | top_lime
    sub = df[df["oznitelik"].isin(union_feats)].copy()

    max_rank = int(max(sub["shap_sira"].max(), sub["lime_sira"].max())) + 1

    fig, (ax, ax_stab) = plt.subplots(1, 2, figsize=(DOUBLE_COL_IN, 6.4), gridspec_kw={"width_ratios": [1.35, 1]})
    for _, row in sub.iterrows():
        feat, r_shap, r_lime = row["oznitelik"], row["shap_sira"], row["lime_sira"]
        both = feat in top_shap and feat in top_lime
        color = "#D55E00" if both else "#999999"
        ls = "-" if both else "--"
        lw = 1.3 if both else 0.8
        ax.plot([0, 1], [r_shap, r_lime], color=color, linestyle=ls, linewidth=lw, zorder=2 if both else 1)
        ax.plot([0], [r_shap], marker="o", markersize=3, color=color, zorder=3)
        ax.plot([1], [r_lime], marker="o", markersize=3, color=color, zorder=3)
        ax.text(-0.04, r_shap, f"{feat} ({int(r_shap)})", ha="right", va="center", fontsize=8)
        ax.text(1.04, r_lime, f"{feat} ({int(r_lime)})", ha="left", va="center", fontsize=8)

    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(max_rank, 0)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["SHAP rank", "LIME rank"], fontsize=8)
    ax.set_yticks([])
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.grid(False)

    ax.plot([], [], color="#D55E00", linestyle="-", linewidth=1.3, label="In both top-10 lists")
    ax.plot([], [], color="#999999", linestyle="--", linewidth=0.8, label="In only one top-10 list")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=1, frameon=False, fontsize=8)
    ax.text(0.0, -0.11, "(a) SHAP vs. LIME top-10 ranking", ha="left", va="top",
            fontsize=8, transform=ax.transAxes)

    # --- Panel (b): LIME kararlilik dagilimi (coklu-seed top-5 Jaccard, N=30 ornek) ---
    stab = pd.read_csv(TABLES_DIR / "phase3_0_lime_stability_final.csv")
    summ = pd.read_csv(TABLES_DIR / "phase3_0_lime_stability_summary_final.csv", index_col=0)
    mean_j = summ.loc["ortalama_jaccard_kararliligi", "deger"]
    std_j = summ.loc["std", "deger"]

    ax_stab.hist(stab["jaccard_kararliligi"], bins=10, color="#999999", edgecolor="black",
                 linewidth=0.6, range=(0, 1))
    ax_stab.axvline(mean_j, color="#D55E00", linestyle="-", linewidth=1.3)
    ax_stab.axvline(1.0, color="black", linestyle=":", linewidth=0.8)
    ax_stab.text(1.0, ax_stab.get_ylim()[1] * 0.9, "perfect\nstability", fontsize=8,
                 ha="right", va="top", color="#444444")
    ax_stab.annotate(f"mean = {mean_j:.4f}\nSD = {std_j:.4f}\n(N=30 instances,\n20 seeds each)",
                      xy=(mean_j, ax_stab.get_ylim()[1] * 0.75), xytext=(mean_j + 0.12, ax_stab.get_ylim()[1] * 0.75),
                      fontsize=8, va="center",
                      arrowprops=dict(arrowstyle="-|>", lw=0.6, color="black"))
    ax_stab.set_xlabel("Top-5 feature Jaccard overlap\nacross 20 LIME seeds")
    ax_stab.set_ylabel("Number of instances")
    ax_stab.set_xlim(0, 1.05)
    ax_stab.text(0.0, -0.30, "(b) LIME seed-stability", ha="left", va="top", fontsize=8, transform=ax_stab.transAxes)

    fig.tight_layout(rect=[0, 0.04, 1, 0.93])
    save_both(fig, str(OUT_DIR / "fig10_shap_lime_bump"))
    plt.close(fig)
    print(f"Şekil 10 kaydedildi. Union top-10 özniteliği: {len(union_feats)}, ortak: {len(top_shap & top_lime)}")
    print(f"LIME kararlılık: ortalama={mean_j:.4f} std={std_j:.4f}")


if __name__ == "__main__":
    main()
