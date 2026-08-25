# -*- coding: utf-8 -*-
"""
v2 - Adim 8 (Revizyon Gorev 4b): Yakinsama egrisi -- her model ailesi icin,
40-denemelik esit-butceli TPE aramasi boyunca en-iyi-bulunan CV F1'in
(running best = np.maximum.accumulate) deneme sayisiyla nasil evrildigini
gosteren tek bir 4-cizgili sekil.

Girdi: results/tables_v2/v2_{model}_all_trials.csv (trial, params, cv_f1_mean)
       -- her biri 40 satir (trial 0-39), zaten mevcut/dogrulanmis (DURUM A).

Cikti: results/figures_v2/fig_convergence.{pdf,png} (600 DPI, IEEE stili,
       plot_style_ieee.py ile TUTARLI -- diger tum v2 sekilleriyle ayni
       modul/kurallar).

Not: Bu script SADECE gorsellestirme uretir; hicbir sayisal SONUC
(F1, Top-10-range, vb.) degistirmez veya yeniden hesaplamaz -- CSV'lerdeki
ham cv_f1_mean degerleri degistirilmeden okunur.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style_ieee import apply_ieee_style, save_both, DOUBLE_COL_IN, MODEL_COLORS, MODEL_MARKERS
from v2_pipeline import TABLES_DIR, FIGURES_DIR

MODEL_NAMES = ["LightGBM", "XGBoost", "CatBoost", "RandomForest"]
LABELS = {"LightGBM": "LightGBM", "XGBoost": "XGBoost", "CatBoost": "CatBoost",
          "RandomForest": "Random Forest"}


def main():
    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(DOUBLE_COL_IN, 3.0))

    best_trial_report = []
    for model in MODEL_NAMES:
        df = pd.read_csv(TABLES_DIR / f"v2_{model}_all_trials.csv")
        df = df.sort_values("trial").reset_index(drop=True)
        running_best = np.maximum.accumulate(df["cv_f1_mean"].values)
        ax.plot(df["trial"].values, running_best, color=MODEL_COLORS[model],
                marker=MODEL_MARKERS[model], markersize=3, markevery=4,
                lw=1.2, label=LABELS[model])
        # first trial index at which the final best-found value was reached
        final_best = running_best[-1]
        first_hit = int(np.argmax(running_best >= final_best))
        best_trial_report.append((model, final_best, first_hit))

    ax.set_xlabel("Trial")
    ax.set_ylabel("Running-best CV F1 (equal-budget search)")
    ax.legend(frameon=False, fontsize=6, loc="lower right")
    fig.tight_layout()
    save_both(fig, str(FIGURES_DIR / "fig_convergence"))
    plt.close(fig)

    print("Fig_convergence saved.")
    print("model, final_best_cv_f1, trial_index_first_reaching_final_best (0-indexed)")
    for model, fb, fh in best_trial_report:
        print(f"  {model}: {fb:.4f}, trial {fh}")


if __name__ == "__main__":
    main()
