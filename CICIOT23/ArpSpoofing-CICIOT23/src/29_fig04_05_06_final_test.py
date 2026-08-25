"""
Sekil 4 (model comparison, F1+PR-AUC bar + bootstrap %95 GA, 2 panel:
tam eksen + yakinlastirilmis), Sekil 5 (confusion matrices, ust-3 model),
Sekil 6 (PR + ROC egrileri, 2 panel). Final test degerlendirmesi (Faz 3)
sonuclarini kullanir -- test setine YENIDEN DOKUNMAZ, sadece 28_final_
test_evaluation.py'nin ZATEN urettigi tahminleri/olcumleri gorsellestirir
(predict_proba deterministik, ayni model dosyalari -- yeniden CAGIRMAK
yeni bir "dokunus" SAYILMAZ, sadece onceki sonucun GORSELLESTIRILMESIDIR).
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style_ieee import apply_ieee_style, save_both, DOUBLE_COL_IN, MODEL_COLORS, MODEL_MARKERS
from pipeline import load_splits

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
MODELS_DIR = ROOT / "results" / "models"
OUT_DIR = ROOT / "results" / "figures_ieee"

MODEL_NAMES = ["LightGBM", "XGBoost", "RandomForest", "CatBoost", "MLP", "LogisticRegression"]
OTHER_MODELS = ["LogisticRegression", "RandomForest", "XGBoost", "CatBoost", "MLP"]
LABELS = {"LightGBM": "LightGBM", "XGBoost": "XGBoost", "RandomForest": "Random Forest",
          "CatBoost": "CatBoost", "MLP": "MLP", "LogisticRegression": "Logistic Regression"}


FAIR_HP_MODELS = ["LightGBM", "XGBoost", "CatBoost", "RandomForest"]
UNCHANGED_MODELS = ["MLP", "LogisticRegression"]


def get_preds_probas():
    """30_final_test_evaluation_symmetric.py ile BİREBİR AYNI yükleme mantığı
    -- 4 ağaç-topluluk modeli KENDİ fair-HP konfigürasyonuyla, LR/MLP
    (Faz 2.2 kapsamı dışı) el-seçilmiş konfigürasyonuyla."""
    comp = pd.read_csv(TABLES_DIR / "phase4_model_comparison.csv")
    _train, _val, test, feature_cols = load_splits()
    y_test = test["binary_label"].values

    preds, probas = {}, {}

    scaler_fair = joblib.load(MODELS_DIR / "robust_scaler_fair_hp.joblib")
    test_scaled_fair = pd.DataFrame(scaler_fair.transform(test[feature_cols]), columns=feature_cols, index=test.index)
    fair_hp = pd.read_csv(TABLES_DIR / "phase2_2_fair_hp_search_results.csv")
    for name in FAIR_HP_MODELS:
        model = joblib.load(MODELS_DIR / f"{name}_fair_hp.joblib")
        threshold = fair_hp.loc[fair_hp["model"] == name, "esik"].values[0]
        proba = model.predict_proba(test_scaled_fair)[:, 1]
        preds[name] = (proba >= threshold).astype(int)
        probas[name] = proba

    scaler_old = joblib.load(MODELS_DIR / "robust_scaler.joblib")
    test_scaled_old = pd.DataFrame(scaler_old.transform(test[feature_cols]), columns=feature_cols, index=test.index)
    for name in UNCHANGED_MODELS:
        model = joblib.load(MODELS_DIR / f"{name}.joblib")
        threshold = comp.loc[comp["model"] == name, "esik"].values[0]
        proba = model.predict_proba(test_scaled_old)[:, 1]
        preds[name] = (proba >= threshold).astype(int)
        probas[name] = proba

    return y_test, preds, probas


def fig04(metrics_df):
    apply_ieee_style()
    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(DOUBLE_COL_IN, 3.4), gridspec_kw={"width_ratios": [1.15, 1]})
    x = np.arange(len(MODEL_NAMES))
    width = 0.38
    mdf = metrics_df.set_index("model")

    # --- Panel (a): TUM modeller, bar (genel resim -- degismedi) ---
    f1_pt = mdf.loc[MODEL_NAMES, "f1_nokta"].values
    f1_err = np.vstack([f1_pt - mdf.loc[MODEL_NAMES, "f1_ga_alt"].values,
                         mdf.loc[MODEL_NAMES, "f1_ga_ust"].values - f1_pt])
    pr_pt = mdf.loc[MODEL_NAMES, "pr_auc_nokta"].values
    pr_err = np.vstack([pr_pt - mdf.loc[MODEL_NAMES, "pr_auc_ga_alt"].values,
                         mdf.loc[MODEL_NAMES, "pr_auc_ga_ust"].values - pr_pt])
    ax_full.bar(x - width / 2, f1_pt, width, yerr=f1_err, capsize=2.5, label="F1",
                color="#D55E00", edgecolor="black", linewidth=0.5, error_kw=dict(linewidth=0.7))
    ax_full.bar(x + width / 2, pr_pt, width, yerr=pr_err, capsize=2.5, label="PR-AUC",
                color="#0072B2", edgecolor="black", linewidth=0.5, hatch="//", error_kw=dict(linewidth=0.7))
    ax_full.set_xticks(x)
    ax_full.set_xticklabels([LABELS[m] for m in MODEL_NAMES], rotation=35, ha="right", fontsize=8)
    ax_full.set_ylim(0, 1.02)
    ax_full.set_ylabel("Score (test, 95% bootstrap CI)")
    ax_full.set_title("(a) All models, full axis", fontsize=8, y=-0.42)
    ax_full.legend(frameon=True, framealpha=0.9, edgecolor="none", loc="upper right", fontsize=8)

    # --- Panel (b): SADECE F1, nokta+GA (forest plot), top-4 agac-toplulugu
    # modeli, COK dar eksen -- LightGBM-XGBoost farkinin (+0.0010) GORULEBILMESI icin
    # bar-grafik yerine nokta-tahmin gosterimi kullanildi (bar'larin sabit sifir
    # tabani, kucuk farklari eziyordu).
    top4 = ["LightGBM", "XGBoost", "CatBoost", "RandomForest"]
    y_pos = np.arange(len(top4))[::-1]
    for yi, m in zip(y_pos, top4):
        pt = mdf.loc[m, "f1_nokta"]
        lo, hi = mdf.loc[m, "f1_ga_alt"], mdf.loc[m, "f1_ga_ust"]
        color = MODEL_COLORS[m]
        ax_zoom.errorbar([pt], [yi], xerr=[[pt - lo], [hi - pt]], fmt=MODEL_MARKERS[m],
                          color=color, markersize=6, capsize=3, linewidth=1.3, markeredgecolor="black",
                          markeredgewidth=0.6)
    ax_zoom.set_yticks(y_pos)
    ax_zoom.set_yticklabels([LABELS[m] for m in top4], fontsize=8)
    ax_zoom.set_xlim(0.910, 0.926)
    ax_zoom.set_xlabel("F1 (test, 95% bootstrap CI)")
    ax_zoom.set_title("(b) Top-4 tree ensembles, F1 only\n(narrow axis)", fontsize=8, y=-0.50)
    ax_zoom.grid(True, axis="x")
    ax_zoom.grid(False, axis="y")

    fig.tight_layout(rect=[0, 0.08, 1, 1])
    save_both(fig, str(OUT_DIR / "fig04_model_comparison_bootstrap"))
    plt.close(fig)
    print("Şekil 4 kaydedildi.")


def fig05(y_test, preds):
    apply_ieee_style()
    top3 = ["LightGBM", "XGBoost", "RandomForest"]
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COL_IN, 2.6))
    for ax, name in zip(axes, top3):
        cm = confusion_matrix(y_test, preds[name], labels=[0, 1])
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_pct = cm / row_sums * 100
        im = ax.imshow(cm, cmap="Blues", vmin=0)
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                pct = cm_pct[i, j]
                color = "white" if val > cm.max() / 2 else "black"
                ax.text(j, i, f"{val:,}\n({pct:.1f}%)", ha="center", va="center", fontsize=8, color=color)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Benign", "ARP"], fontsize=8)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Benign", "ARP"], fontsize=8)
        ax.set_xlabel("Predicted", fontsize=8)
        ax.set_ylabel("Actual", fontsize=8)
        ax.grid(False)
        ax.set_title(LABELS[name], fontsize=8, y=-0.32)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    save_both(fig, str(OUT_DIR / "fig05_confusion_matrices"))
    plt.close(fig)
    print("Şekil 5 kaydedildi.")


def fig06(y_test, probas):
    apply_ieee_style()
    fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(DOUBLE_COL_IN, 3.2))
    for name in MODEL_NAMES:
        prec, rec, _ = precision_recall_curve(y_test, probas[name])
        ax_pr.plot(rec, prec, color=MODEL_COLORS[name], linewidth=1.0, label=LABELS[name],
                   marker=MODEL_MARKERS[name], markevery=0.15, markersize=3)
        fpr, tpr, _ = roc_curve(y_test, probas[name])
        ax_roc.plot(fpr, tpr, color=MODEL_COLORS[name], linewidth=1.0, label=LABELS[name],
                    marker=MODEL_MARKERS[name], markevery=0.15, markersize=3)
    ax_roc.plot([0, 1], [0, 1], color="#999999", linestyle=":", linewidth=0.7)
    ax_pr.set_xlabel("Recall"); ax_pr.set_ylabel("Precision")
    ax_pr.set_title("(a) Precision-Recall", fontsize=8, y=-0.34)
    ax_roc.set_xlabel("False Positive Rate"); ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("(b) ROC", fontsize=8, y=-0.34)
    ax_pr.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    save_both(fig, str(OUT_DIR / "fig06_pr_roc_curves"))
    plt.close(fig)
    print("Şekil 6 kaydedildi.")


def main():
    metrics_df = pd.read_csv(TABLES_DIR / "phase3_final_test_full_metrics.csv")
    y_test, preds, probas = get_preds_probas()
    fig04(metrics_df)
    fig05(y_test, preds)
    fig06(y_test, probas)


if __name__ == "__main__":
    main()
