"""
Sekil 8 (SHAP summary/beeswarm, top-15) ve Sekil 9 (SHAP dependence, top-2)
IEEE spesifikasyonunda YENIDEN uretilir (Faz 2.4'teki 150dpi/Turkce onizleme
degil). SHAP kutuphanesinin kendi cizim fonksiyonlari TAM rcParams'a uymadigi
icin boyut/DPI/font AYRICA zorlanir. AYNI unified N=1000 orneklem (Faz 2.4
ile TUTARLI) kullanilir -- SHAP hesaplama ucuz oldugu icin yeniden calistirmak
sorun degil (Altin Kural #6 ihlali degil: sonuc AYNI, sadece gorsel yeniden
uretiliyor).
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import joblib
import shap
from sklearn.model_selection import train_test_split

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style_ieee import apply_ieee_style, save_both, DOUBLE_COL_IN
from pipeline import load_splits, RANDOM_STATE

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
MODELS_DIR = ROOT / "results" / "models"
OUT_DIR = ROOT / "results" / "figures_ieee"

UNIFIED_SAMPLE_SIZE = 1000


def main():
    apply_ieee_style()
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8})

    model = joblib.load(MODELS_DIR / "LightGBM_final.joblib")
    scaler = joblib.load(MODELS_DIR / "robust_scaler_final.joblib")
    train, val, _test, feature_cols = load_splits()
    y_val = val["binary_label"].values
    val_scaled = pd.DataFrame(scaler.transform(val[feature_cols]), columns=feature_cols, index=val.index)

    idx_sample, _ = train_test_split(
        np.arange(len(val_scaled)), train_size=UNIFIED_SAMPLE_SIZE, stratify=y_val, random_state=RANDOM_STATE
    )
    X_unified = val_scaled.iloc[idx_sample]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_unified)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    # English feature names icin kolon adlarini olduğu gibi kullaniyoruz (zaten Ingilizce/protokol-terimi)
    feat_names_en = feature_cols

    # --- Sekil 8: SHAP summary (beeswarm), top-15 ---
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 3.6))
    shap.summary_plot(shap_values, X_unified, feature_names=feat_names_en, show=False, max_display=15, plot_size=None)
    fig = plt.gcf()
    fig.set_size_inches(DOUBLE_COL_IN, 3.6)
    for ax in fig.axes:
        ax.tick_params(labelsize=8)
        ax.set_xlabel(ax.get_xlabel(), fontsize=8)
    save_both(fig, str(OUT_DIR / "fig08_shap_summary"))
    plt.close(fig)
    print("Şekil 8 kaydedildi.")

    # --- Sekil 9: SHAP dependence, top-2 ---
    shap_imp = pd.read_csv(TABLES_DIR / "phase3_0_shap_importance_final.csv")
    top2 = shap_imp["oznitelik"].head(2).tolist()
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL_IN, 2.6))
    for ax, feat in zip(axes, top2):
        shap.dependence_plot(feat, shap_values, X_unified, feature_names=feat_names_en, ax=ax, show=False)
        ax.tick_params(labelsize=8)
        ax.set_xlabel(ax.get_xlabel(), fontsize=8)
        ax.set_ylabel(ax.get_ylabel(), fontsize=8)
    fig.tight_layout()
    save_both(fig, str(OUT_DIR / "fig09_shap_dependence"))
    plt.close(fig)
    print("Şekil 9 kaydedildi.")


if __name__ == "__main__":
    main()
