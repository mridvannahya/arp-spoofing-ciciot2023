"""
Sekil 11 -- Threshold-F1 curve (secilen esik isaretli). Tek sutun (3.5in).
LightGBM (final model) icin validation'da (TEST DEGIL) F1'in esige gore
degisimi; secilen esik (0.4633, phase4_model_comparison.csv) isaretlenir.
SADECE validation kullanilir -- test'e dokunulmaz.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style_ieee import apply_ieee_style, save_both, SINGLE_COL_IN, COLOR_ARP
from pipeline import load_splits

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
MODELS_DIR = ROOT / "results" / "models"
OUT_DIR = ROOT / "results" / "figures_ieee"


def main():
    apply_ieee_style()
    model = joblib.load(MODELS_DIR / "LightGBM_final.joblib")
    scaler = joblib.load(MODELS_DIR / "robust_scaler_final.joblib")
    final_info = pd.read_csv(TABLES_DIR / "phase3_final_model_info.csv", index_col=0)
    chosen_threshold = float(final_info.loc["esik", "deger"])

    _train, val, _test, feature_cols = load_splits()
    y_val = val["binary_label"].values
    val_scaled = pd.DataFrame(scaler.transform(val[feature_cols]), columns=feature_cols, index=val.index)
    proba = model.predict_proba(val_scaled)[:, 1]

    prec, rec, thr = precision_recall_curve(y_val, proba)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    f1 = f1[:-1]  # precision_recall_curve N+1 nokta dondurur, son nokta esiksiz

    chosen_idx = int(np.argmin(np.abs(thr - chosen_threshold)))
    chosen_f1 = f1[chosen_idx]

    fig, ax = plt.subplots(figsize=(SINGLE_COL_IN, 2.6))
    ax.plot(thr, f1, color=COLOR_ARP, linewidth=1.1)
    ax.axvline(chosen_threshold, color="#333333", linestyle="--", linewidth=0.8)
    ax.plot([chosen_threshold], [chosen_f1], marker="o", markersize=4,
            markerfacecolor="white", markeredgecolor="black", markeredgewidth=1.0, zorder=5)
    ax.annotate(f"selected threshold = {chosen_threshold:.4f}\nF1 = {chosen_f1:.4f}",
                xy=(chosen_threshold, chosen_f1), xytext=(chosen_threshold + 0.08, chosen_f1 - 0.12),
                fontsize=8, arrowprops=dict(arrowstyle="-|>", lw=0.6, color="black"))
    ax.axvline(0.5, color="#999999", linestyle=":", linewidth=0.8)
    ax.text(0.5, 0.05, "default=0.5", fontsize=8, color="#666666", rotation=90, va="bottom", ha="right")

    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("F1 score (validation)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.0)

    fig.tight_layout()
    save_both(fig, str(OUT_DIR / "fig11_threshold_f1"))
    plt.close(fig)
    print(f"Şekil 11 kaydedildi. Seçilen eşik={chosen_threshold:.4f} F1={chosen_f1:.4f}")


if __name__ == "__main__":
    main()
