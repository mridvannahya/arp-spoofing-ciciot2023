"""Sekil 2 -- Class distribution (train/val/test). Tek sutun (3.5in)."""
from pathlib import Path
import sys

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style_ieee import apply_ieee_style, save_both, SINGLE_COL_IN, COLOR_BENIGN, COLOR_ARP

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
OUT_DIR = ROOT / "results" / "figures_ieee"


def main():
    apply_ieee_style()
    df = pd.read_csv(TABLES_DIR / "phase1_split_summary.csv")
    splits = ["train", "validation", "test"]
    df = df.set_index("split").loc[splits]

    fig, ax = plt.subplots(figsize=(SINGLE_COL_IN, 2.6))
    x = np.arange(len(splits))
    width = 0.38

    b1 = ax.bar(x - width / 2, df["n_benign"] / 1000, width, label="Benign",
                color=COLOR_BENIGN, edgecolor="black", linewidth=0.5, hatch="")
    b2 = ax.bar(x + width / 2, df["n_arp"] / 1000, width, label="ARP Spoofing",
                color=COLOR_ARP, edgecolor="black", linewidth=0.5, hatch="//")

    for bars, pct_col in [(b1, "pct_benign"), (b2, "pct_arp")]:
        for bar, pct in zip(bars, df[pct_col]):
            ax.annotate(f"{pct:.1f}%", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        textcoords="offset points", xytext=(0, 2), ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(["Train\n(n=942,034)", "Validation\n(n=201,865)", "Test\n(n=201,865)"])
    ax.set_ylabel("Number of flows (thousands)")
    ax.legend(frameon=False, loc="upper right")
    ax.set_ylim(0, df[["n_benign", "n_arp"]].values.max() / 1000 * 1.18)

    fig.tight_layout()
    save_both(fig, str(OUT_DIR / "fig02_class_distribution"))
    plt.close(fig)
    print("Şekil 2 kaydedildi.")


if __name__ == "__main__":
    main()
