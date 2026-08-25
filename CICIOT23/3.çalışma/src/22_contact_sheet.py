"""Uretilen TUM IEEE sekillerinin kucuk onizlemesini TEK sayfada toplar."""
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results" / "figures_ieee"

FIGS = [
    ("fig01_methodology_flowchart.png", "Fig. 1 — Methodology flowchart"),
    ("fig02_class_distribution.png", "Fig. 2 — Class distribution"),
    ("fig03_feature_distributions_correlation.png", "Fig. 3 — Feature distributions + correlation"),
    ("fig04_model_comparison_bootstrap.png", "Fig. 4 — Model comparison + bootstrap CI"),
    ("fig05_confusion_matrices.png", "Fig. 5 — Confusion matrices (top-3)"),
    ("fig06_pr_roc_curves.png", "Fig. 6 — PR + ROC curves"),
    ("fig07_cv_boxplot.png", "Fig. 7 — 5-fold CV box plot"),
    ("fig08_shap_summary.png", "Fig. 8 — SHAP summary"),
    ("fig09_shap_dependence.png", "Fig. 9 — SHAP dependence (top-2)"),
    ("fig10_shap_lime_bump.png", "Fig. 10 — SHAP vs LIME ranking + stability"),
    ("fig11_threshold_f1.png", "Fig. 11 — Threshold-F1 curve"),
]


def main():
    n = len(FIGS)
    ncols = 2
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 4.2 * nrows))
    axes = axes.flatten()
    for ax, (fname, title) in zip(axes, FIGS):
        path = FIG_DIR / fname
        if path.exists():
            img = mpimg.imread(str(path))
            ax.imshow(img)
        else:
            ax.text(0.5, 0.5, "EKSİK: " + fname, ha="center", va="center", color="red")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    for ax in axes[len(FIGS):]:
        ax.axis("off")
    fig.suptitle("IEEE Figures — Contact Sheet (Faz 6, ara kontrol)", fontsize=13)
    fig.tight_layout()
    fig.savefig(str(FIG_DIR / "_contact_sheet.png"), dpi=150)
    plt.close(fig)
    print("Kontak sayfası kaydedildi:", FIG_DIR / "_contact_sheet.png")


if __name__ == "__main__":
    main()
