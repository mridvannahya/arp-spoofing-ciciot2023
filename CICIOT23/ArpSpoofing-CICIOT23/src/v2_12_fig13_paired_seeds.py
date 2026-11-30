# -*- coding: utf-8 -*-
"""
v2 - Adim 12: Sekil 13'u YENIDEN URET -- artik iki modelin de 20-tohum dagilimi.

NEDEN: onceki hali 20 LightGBM kosusunu XGBoost'un TEK seed=42 degerine karsi
ciziyordu; bu, iki-model marjini tek modelin gurultusuyle karsilastirmak
demekti. v2_10 ayni 20 tohumu XGBoost'a da uyguladi; bu script sekli
eslestirilmis hale getirir. YALNIZCA fig13 yeniden uretilir, diger 15 sekle
dokunulmaz.
"""
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style_ieee import apply_ieee_style, save_both, SINGLE_COL_IN
from v2_pipeline import TABLES_DIR, FIGURES_DIR

WIN_C, RUN_C = "#0072B2", "#D55E00"   # Okabe-Ito, mevcut sekillerle ayni


def main():
    apply_ieee_style()
    m = pd.read_csv(TABLES_DIR / "v2_seed_paired_difference.csv")
    win_mean, run_mean = m.f1_test_win.mean(), m.f1_test_run.mean()

    fig, ax = plt.subplots(figsize=(SINGLE_COL_IN, 2.9))
    ax.scatter(m.seed, m.f1_test_win, color=WIN_C, s=15, zorder=3,
               label="LightGBM (20 seeds)")
    ax.scatter(m.seed, m.f1_test_run, color=RUN_C, s=15, marker="s", zorder=3,
               label="XGBoost (same 20 seeds)")
    # ayni tohumu birlestiren ince cizgiler: eslestirmeyi gorunur kilar
    for _, r in m.iterrows():
        ax.plot([r.seed, r.seed], [r.f1_test_run, r.f1_test_win],
                color="0.75", lw=0.6, zorder=1)
    ax.axhline(win_mean, color=WIN_C, ls="-", lw=1.0, zorder=2,
               label=f"LightGBM seed-mean ({win_mean:.4f})")
    ax.axhline(run_mean, color=RUN_C, ls="--", lw=1.0, zorder=2,
               label=f"XGBoost seed-mean ({run_mean:.4f})")

    ys = list(m.f1_test_win) + list(m.f1_test_run)
    lo, hi = min(ys), max(ys)
    span = hi - lo
    # altta gosterim kutusu icin bos bant birak, ustte az pay
    ax.set_ylim(lo - span * 0.52, hi + span * 0.10)
    ax.set_xlabel("Random seed (training only)")
    ax.set_ylabel("Test F1")
    ax.legend(frameon=False, fontsize=5.4, loc="lower center", ncol=2,
              handletextpad=0.4, columnspacing=1.2, borderaxespad=0.3)
    fig.tight_layout()
    save_both(fig, str(FIGURES_DIR / "fig13_seed_variance"))
    plt.close(fig)

    print(f"fig13 yeniden uretildi.  LightGBM ort={win_mean:.6f}  "
          f"XGBoost ort={run_mean:.6f}  fark ort={m.fark.mean():.6f}", flush=True)


if __name__ == "__main__":
    main()
