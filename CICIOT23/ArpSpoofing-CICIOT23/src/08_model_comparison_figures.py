"""Faz 4: Model karsilastirma gorselleri (confusion matrix + ROC/PR egrileri)."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve

from plot_style import apply_style, CLASS_COLORS

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"
apply_style()

# dataviz kategorik palet: 6 model icin sabit sirali 6 renk (palette.md slot 1-6)
MODEL_COLORS = {
    "LogisticRegression": "#2a78d6",  # blue
    "RandomForest": "#eb6834",        # orange
    "XGBoost": "#1baf7a",             # aqua
    "LightGBM": "#eda100",            # yellow
    "CatBoost": "#e87ba4",            # magenta
    "MLP": "#4a3aa7",                 # violet
}

comp = pd.read_csv(TABLES_DIR / "phase4_model_comparison.csv")
npz = np.load(TABLES_DIR / "phase4_roc_pr_raw.npz")
y_true = npz["y_true"]

# --- Sekil: 4 temel metrik bar chart ---
fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
metrics = ["f1", "precision", "recall", "roc_auc"]
titles = ["F1", "Precision", "Recall", "ROC-AUC"]
models = comp["model"].tolist()
colors = [MODEL_COLORS[m] for m in models]
for ax, metric, title in zip(axes, metrics, titles):
    ax.bar(models, comp[metric], color=colors)
    ax.set_title(title)
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=45)
fig.suptitle("Model comparison — 4 core metrics (validation)")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "phase4_01_model_comparison_metrics.png")
plt.close(fig)

# --- Sekil: kaynak tuketimi (egitim suresi, boyut, gecikme) ---
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
axes[0].bar(models, comp["egitim_sn"], color=colors)
axes[0].set_title("Training time (s)")
axes[0].set_yscale("log")
axes[1].bar(models, comp["model_boyutu_mb"], color=colors)
axes[1].set_title("Model size (MB, log scale)")
axes[1].set_yscale("log")
axes[2].bar(models, comp["gecikme_ms_1000satir"], color=colors)
axes[2].set_title("Inference latency (ms/1000 rows, log scale)")
axes[2].set_yscale("log")
for ax in axes:
    ax.tick_params(axis="x", rotation=45)
fig.suptitle("Resource usage comparison (6 models)")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "phase4_02_resource_usage.png")
plt.close(fig)

# --- Sekil: confusion matrix'ler (6 model, 2x3) ---
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
for ax, (_, row) in zip(axes.flat, comp.iterrows()):
    model_name = row["model"]
    proba = npz[f"{model_name}_proba"]
    pred = (proba >= row["esik"]).astype(int)
    cm = confusion_matrix(y_true, pred)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(f"{model_name} (threshold={row['esik']:.3f})", fontsize=10)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Benign", "ARP"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Benign", "ARP"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
fig.suptitle("Confusion matrix comparison (6 models, validation)")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "phase4_03_confusion_matrices.png")
plt.close(fig)

# --- Sekil: ROC egrileri ---
fig, ax = plt.subplots(figsize=(7, 6))
for _, row in comp.iterrows():
    model_name = row["model"]
    proba = npz[f"{model_name}_proba"]
    fpr, tpr, _ = roc_curve(y_true, proba)
    ax.plot(fpr, tpr, label=f"{model_name} (AUC={row['roc_auc']:.3f})", color=MODEL_COLORS[model_name], linewidth=1.8)
ax.plot([0, 1], [0, 1], linestyle="--", color="#c3c2b7", linewidth=1)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC curves (6 models, validation)")
ax.legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "phase4_04_roc_curves.png")
plt.close(fig)

# --- Sekil: PR egrileri ---
fig, ax = plt.subplots(figsize=(7, 6))
for _, row in comp.iterrows():
    model_name = row["model"]
    proba = npz[f"{model_name}_proba"]
    prec, rec, _ = precision_recall_curve(y_true, proba)
    ax.plot(rec, prec, label=f"{model_name} (PR-AUC={row['pr_auc']:.3f})", color=MODEL_COLORS[model_name], linewidth=1.8)
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall curves (6 models, validation)")
ax.legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "phase4_05_pr_curves.png")
plt.close(fig)

print("TAMAMLANDI.")
