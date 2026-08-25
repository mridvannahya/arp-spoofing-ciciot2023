"""Phase 4: 5-fold CV F1 comparison figure (English, regenerated for IEEE
formatting -- originally created inline; saved here as a proper script)."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plot_style import apply_style

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"
apply_style()

MODEL_COLORS = {
    "LogisticRegression": "#2a78d6", "RandomForest": "#eb6834", "XGBoost": "#1baf7a",
    "LightGBM": "#eda100", "CatBoost": "#e87ba4", "MLP": "#4a3aa7",
}

cv = pd.read_csv(TABLES_DIR / "phase4_cv_results.csv")
cv = cv.sort_values("f1_mean", ascending=False)
fig, ax = plt.subplots(figsize=(8, 5))
colors = [MODEL_COLORS[m] for m in cv["model"]]
ax.bar(cv["model"], cv["f1_mean"], yerr=cv["f1_std"], capsize=5, color=colors)
ax.set_ylabel("F1 (5-fold CV, mean ± std)")
ax.set_title("5-fold stratified CV F1 comparison (train.csv)")
ax.tick_params(axis="x", rotation=30)
ax.set_ylim(0, 1.0)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "phase4_06_cv_f1_comparison.png")
print("OK")
