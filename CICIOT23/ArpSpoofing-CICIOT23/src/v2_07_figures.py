# -*- coding: utf-8 -*-
"""
v2 - Adim 7: TUM sekiller v2 (dedup-once-split) sonuclarindan YENIDEN uretilir.
600 DPI (plot_style_ieee.py), TUM metin INGILIZCE, HER sekil FARKLI/TEKIL bir
bulguyu gosterir (kullanicinin E maddesi -- birbirini tekrar eden sekil YOK).

Sekil listesi (13 uretilen + Fig.1 TikZ akis semasi ayri, main.tex'te):
  Fig02  class distribution (splits)
  Fig03  feature distributions + correlation heatmap
  Fig04  5-fold CV boxplot, 6 models
  Fig05  threshold-selection curve, winner
  Fig06  test bootstrap comparison (F1+PR-AUC, all 6 + zoom top tree ensembles)
  Fig07  confusion matrices, top 3
  Fig08  PR + ROC curves, all 6
  Fig09  SHAP summary, winner
  Fig10  SHAP dependence, winner top-2
  Fig11  SHAP-vs-LIME (same model) bump chart + LIME stability histogram
  Fig12  cross-model SHAP (winner vs runner-up) bump chart [YENI, D.2]
  Fig13  seed-variance distribution vs runner-up margin [YENI, D.1]
  Fig14  HPO robustness: seed42 vs seed43 best-CV-F1 per model [YENI, D.3]
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve
from sklearn.model_selection import train_test_split

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style_ieee import apply_ieee_style, save_both, DOUBLE_COL_IN, SINGLE_COL_IN, MODEL_COLORS, MODEL_MARKERS
from v2_pipeline import load_splits, fit_transform_scaler, RANDOM_STATE, TABLES_DIR, MODELS_DIR, FIGURES_DIR

# Single fixed model order used by every figure below (matches Table III /
# Table IV / Fig. 7(b)'s test-F1 ranking: LightGBM > XGBoost > CatBoost >
# RandomForest > MLP > LogisticRegression). Fig. 4 (CV boxplot) is the one
# deliberate exception: it is sorted by its own five-fold CV median instead
# (see fig04_cv_boxplot), which the paper's caption notes can differ from
# this test-F1 order.
MODEL_NAMES = ["LightGBM", "XGBoost", "CatBoost", "RandomForest", "MLP", "LogisticRegression"]
LABELS = {"LightGBM": "LightGBM", "XGBoost": "XGBoost", "RandomForest": "Random Forest",
          "CatBoost": "CatBoost", "MLP": "MLP", "LogisticRegression": "Logistic Regression"}


def fig02_class_distribution(train, val, test):
    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(SINGLE_COL_IN, 2.6))
    splits = [("Train", train), ("Validation", val), ("Test", test)]
    x = np.arange(3)
    benign = [ (s["binary_label"] == 0).sum() for _, s in splits]
    arp = [ (s["binary_label"] == 1).sum() for _, s in splits]
    ax.bar(x, benign, label="Benign", color="#0072B2")
    ax.bar(x, arp, bottom=benign, label="ARP Spoofing", color="#D55E00")
    ax.set_xticks(x); ax.set_xticklabels([n for n, _ in splits])
    ax.set_ylabel("Row count")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save_both(fig, str(FIGURES_DIR / "fig02_class_distribution"))
    plt.close(fig)
    print("Fig02 saved.", flush=True)


def fig03_feature_dist_corr(train, feature_cols):
    apply_ieee_style()
    ranked = pd.read_csv(TABLES_DIR / "v2_candidate_features.csv") if (TABLES_DIR / "v2_candidate_features.csv").exists() else None
    # Basit siralama: mutlak korelasyon ile etiket arasi (Spearman) -- gorsellestirme icin yeterli
    y = train["binary_label"]
    # NaN-korelasyonlu (tamamen sabit) oznitelikleri sirlamadan ONCE at --
    # aksi halde Telnet/SMTP gibi sabit ozniteliklerin NaN anahtar degeri
    # sorted(..., reverse=True) sirasinda ongorulemez sekilde herhangi bir
    # konuma (top-8/top-15 dahil) dusebilir, cunku NaN karsilastirmalari
    # daima False dondurur ve toplam siralamayi bozar.
    corrs = {}
    for f in feature_cols:
        c = train[f].corr(y, method="spearman")
        if pd.notna(c):
            corrs[f] = abs(c)
    top8 = sorted(corrs, key=corrs.get, reverse=True)[:8]
    top15 = sorted(corrs, key=corrs.get, reverse=True)[:15]

    fig, axes = plt.subplots(2, 4, figsize=(DOUBLE_COL_IN, 3.8))
    class_colors = {0: "#0072B2", 1: "#D55E00"}
    for ax, feat in zip(axes.flat, top8):
        lo, hi = train[feat].quantile([0.01, 0.99])
        for cls, color in class_colors.items():
            vals = train.loc[train.binary_label == cls, feat].clip(lo, hi)
            ax.hist(vals, bins=25, alpha=0.55, color=color, density=True)
        ax.set_title(feat, fontsize=7)
        ax.tick_params(labelsize=6)
    legend_handles = [plt.Rectangle((0, 0), 1, 1, fc=class_colors[0], alpha=0.55),
                       plt.Rectangle((0, 0), 1, 1, fc=class_colors[1], alpha=0.55)]
    fig.legend(legend_handles, ["Benign", "ARP Spoofing"], loc="upper center",
               ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.04))
    fig.text(0.01, 0.98, "(a)", fontsize=10, fontweight="bold", ha="left", va="top")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_both(fig, str(FIGURES_DIR / "fig03a_feature_distributions"))
    plt.close(fig)

    corr_mat = train[top15].corr(method="spearman")
    fig2, ax2 = plt.subplots(figsize=(SINGLE_COL_IN + 2.2, SINGLE_COL_IN + 2.2))
    fig2.text(0.01, 0.99, "(b)", fontsize=10, fontweight="bold", ha="left", va="top")
    im = ax2.imshow(corr_mat, cmap="RdBu_r", vmin=-1, vmax=1)
    ax2.set_xticks(range(len(top15))); ax2.set_xticklabels(top15, rotation=90, fontsize=10)
    ax2.set_yticks(range(len(top15))); ax2.set_yticklabels(top15, fontsize=10)
    cbar = fig2.colorbar(im, ax=ax2, shrink=0.8)
    cbar.ax.tick_params(labelsize=9)
    fig2.tight_layout()
    save_both(fig2, str(FIGURES_DIR / "fig03b_correlation_heatmap"))
    plt.close(fig2)
    print("Fig03 saved.", flush=True)


def fig04_cv_boxplot():
    apply_ieee_style()
    cv = pd.read_csv(TABLES_DIR / "v2_cv_results.csv")
    fig, ax = plt.subplots(figsize=(DOUBLE_COL_IN, 3.0))
    data, labels = [], []
    for _, row in cv.sort_values("f1_mean", ascending=False).iterrows():
        vals = [float(v) for v in row["f1_fold_values"].split(";")]
        data.append(vals)
        labels.append(LABELS.get(row["model"], row["model"]))
    ax.boxplot(data, tick_labels=labels)
    ax.set_ylabel("F1 (5-fold CV)")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    save_both(fig, str(FIGURES_DIR / "fig04_cv_boxplot"))
    plt.close(fig)
    print("Fig04 saved.", flush=True)


def fig05_threshold_curve(winner, val, feature_cols):
    apply_ieee_style()
    with open(TABLES_DIR / "v2_final_configs.json") as f:
        cfg = json.load(f)[winner]
    scaler = joblib.load(MODELS_DIR / "robust_scaler_final.joblib")
    val_s = pd.DataFrame(scaler.transform(val[feature_cols]), columns=feature_cols, index=val.index)
    model = joblib.load(MODELS_DIR / f"{winner}_FINAL.joblib")
    proba = model.predict_proba(val_s)[:, 1]
    prec, rec, thr = precision_recall_curve(val["binary_label"].values, proba)
    f1s = 2 * prec * rec / (prec + rec + 1e-12)
    fig, ax = plt.subplots(figsize=(SINGLE_COL_IN, 2.6))
    ax.plot(thr, f1s[:-1], color="#0072B2", lw=1.2)
    ax.axvline(float(cfg["esik"]), color="#D55E00", ls="--", lw=1.0)
    ax.set_xlabel("Decision threshold"); ax.set_ylabel("F1 (validation)")
    fig.tight_layout()
    save_both(fig, str(FIGURES_DIR / "fig05_threshold_curve"))
    plt.close(fig)
    print("Fig05 saved.", flush=True)


def fig06_bootstrap_comparison():
    apply_ieee_style()
    m = pd.read_csv(TABLES_DIR / "v2_final_test_full_metrics.csv").set_index("model")
    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(DOUBLE_COL_IN, 3.4), gridspec_kw={"width_ratios": [1.15, 1]})
    x = np.arange(len(MODEL_NAMES)); width = 0.38
    f1_pt = m.loc[MODEL_NAMES, "f1_nokta"].values
    f1_err = np.vstack([f1_pt - m.loc[MODEL_NAMES, "f1_ga_alt"].values, m.loc[MODEL_NAMES, "f1_ga_ust"].values - f1_pt])
    pr_pt = m.loc[MODEL_NAMES, "pr_auc_nokta"].values
    pr_err = np.vstack([pr_pt - m.loc[MODEL_NAMES, "pr_auc_ga_alt"].values, m.loc[MODEL_NAMES, "pr_auc_ga_ust"].values - pr_pt])
    ax_full.bar(x - width/2, f1_pt, width, yerr=f1_err, capsize=2.5, label="F1", color="#D55E00", edgecolor="black", linewidth=0.5)
    ax_full.bar(x + width/2, pr_pt, width, yerr=pr_err, capsize=2.5, label="PR-AUC", color="#0072B2", edgecolor="black", linewidth=0.5, hatch="//")
    ax_full.set_xticks(x); ax_full.set_xticklabels([LABELS[k] for k in MODEL_NAMES], rotation=35, ha="right", fontsize=7)
    ax_full.set_ylabel("Score (test, 95% bootstrap CI)"); ax_full.legend(frameon=True, fontsize=7, loc="upper right")

    top4 = MODEL_NAMES[:4]  # LightGBM, XGBoost, CatBoost, RandomForest -- same fixed list as panel (a)
    y_pos = np.arange(len(top4))[::-1]
    for yi, mm in zip(y_pos, top4):
        pt, lo, hi = m.loc[mm, "f1_nokta"], m.loc[mm, "f1_ga_alt"], m.loc[mm, "f1_ga_ust"]
        ax_zoom.errorbar([pt], [yi], xerr=[[pt-lo], [hi-pt]], fmt=MODEL_MARKERS[mm], color=MODEL_COLORS[mm],
                          markersize=6, capsize=3, markeredgecolor="black", markeredgewidth=0.6)
    ax_zoom.set_yticks(y_pos); ax_zoom.set_yticklabels([LABELS[k] for k in top4], fontsize=7)
    ax_zoom.set_xlabel("F1 (test, 95% bootstrap CI)")
    fig.tight_layout()
    save_both(fig, str(FIGURES_DIR / "fig06_model_comparison_bootstrap"))
    plt.close(fig)
    print("Fig06 saved.", flush=True)


def fig07_confusion_matrices(test):
    apply_ieee_style()
    m = pd.read_csv(TABLES_DIR / "v2_final_test_full_metrics.csv")
    top3 = m.sort_values("f1_nokta", ascending=False).head(3)["model"].tolist()
    y_test = test["binary_label"].values
    with open(TABLES_DIR / "v2_final_configs.json") as f:
        cfgs = json.load(f)
    scaler = joblib.load(MODELS_DIR / "robust_scaler_final.joblib")
    feature_cols = [c for c in test.columns if c not in ("multiclass_label", "binary_label")]
    test_s = pd.DataFrame(scaler.transform(test[feature_cols]), columns=feature_cols, index=test.index)

    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COL_IN, 2.6))
    for ax, name in zip(axes, top3):
        model = joblib.load(MODELS_DIR / f"{name}_FINAL.joblib")
        proba = model.predict_proba(test_s)[:, 1]
        pred = (proba >= float(cfgs[name]["esik"])).astype(int)
        cm = confusion_matrix(y_test, pred, labels=[0, 1])
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100
        ax.imshow(cm, cmap="Blues", vmin=0)
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > cm.max() / 2 else "black"
                ax.text(j, i, f"{cm[i,j]:,}\n({cm_pct[i,j]:.1f}%)", ha="center", va="center", fontsize=7, color=color)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Benign", "ARP"], fontsize=7)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Benign", "ARP"], fontsize=7)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title(LABELS[name], fontsize=7, y=-0.32)
    fig.tight_layout()
    save_both(fig, str(FIGURES_DIR / "fig07_confusion_matrices"))
    plt.close(fig)
    print("Fig07 saved.", flush=True)


def fig08_pr_roc(test):
    apply_ieee_style()
    y_test = test["binary_label"].values
    with open(TABLES_DIR / "v2_final_configs.json") as f:
        cfgs = json.load(f)
    scaler = joblib.load(MODELS_DIR / "robust_scaler_final.joblib")
    feature_cols = [c for c in test.columns if c not in ("multiclass_label", "binary_label")]
    test_s = pd.DataFrame(scaler.transform(test[feature_cols]), columns=feature_cols, index=test.index)
    fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(DOUBLE_COL_IN, 3.2))
    for name in MODEL_NAMES:
        model = joblib.load(MODELS_DIR / f"{name}_FINAL.joblib")
        proba = model.predict_proba(test_s)[:, 1]
        prec, rec, _ = precision_recall_curve(y_test, proba)
        ax_pr.plot(rec, prec, color=MODEL_COLORS[name], lw=1.0, label=LABELS[name], marker=MODEL_MARKERS[name], markevery=0.15, markersize=3)
        fpr, tpr, _ = roc_curve(y_test, proba)
        ax_roc.plot(fpr, tpr, color=MODEL_COLORS[name], lw=1.0, label=LABELS[name], marker=MODEL_MARKERS[name], markevery=0.15, markersize=3)
    ax_roc.plot([0, 1], [0, 1], color="#999999", ls=":", lw=0.7)
    ax_pr.set_xlabel("Recall"); ax_pr.set_ylabel("Precision")
    ax_roc.set_xlabel("False Positive Rate"); ax_roc.set_ylabel("True Positive Rate")
    ax_pr.legend(frameon=False, fontsize=6, loc="lower left")
    fig.tight_layout()
    save_both(fig, str(FIGURES_DIR / "fig08_pr_roc_curves"))
    plt.close(fig)
    print("Fig08 saved.", flush=True)


def fig09_10_shap(winner):
    apply_ieee_style()
    shap_vals = np.load(TABLES_DIR / "v2_shap_values_winner.npy")
    imp = pd.read_csv(TABLES_DIR / f"v2_shap_importance_{winner}.csv")
    train, val, test, feature_cols = load_splits()
    _, (_, val_s) = fit_transform_scaler(train, val, feature_cols=feature_cols)
    y_val = val["binary_label"].values
    idx_sample, _ = train_test_split(np.arange(len(val_s)), train_size=1000, stratify=y_val, random_state=RANDOM_STATE)
    X_unified = val_s.iloc[idx_sample]

    import shap
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 3.6))
    shap.summary_plot(shap_vals, X_unified, feature_names=feature_cols, show=False, max_display=15, plot_size=None)
    fig = plt.gcf(); fig.set_size_inches(DOUBLE_COL_IN, 3.6)
    for ax in fig.axes:
        ax.tick_params(labelsize=7)
    save_both(fig, str(FIGURES_DIR / "fig09_shap_summary"))
    plt.close(fig)

    top2 = imp["oznitelik"].head(2).tolist()
    fig2, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL_IN, 2.6))
    for ax, feat in zip(axes, top2):
        shap.dependence_plot(feat, shap_vals, X_unified, feature_names=feature_cols, ax=ax, show=False)
        ax.tick_params(labelsize=6)
        # shap's default ylabel template ("SHAP value for\n%s") hardcodes a
        # line break that wraps onto two lines in this narrow, two-panel
        # layout; override with a single-line label at a size that fits the
        # panel's vertical extent.
        ax.set_ylabel(f"SHAP value for {feat}", fontsize=9)
    fig2.tight_layout()
    save_both(fig2, str(FIGURES_DIR / "fig10_shap_dependence"))
    plt.close(fig2)
    print("Fig09/10 saved.", flush=True)


def _bump_chart(ax, merged, col_a, col_b, name_a, name_b, top_shap, top_other):
    max_rank = int(max(merged[col_a].max(), merged[col_b].max())) + 1
    for _, row in merged.iterrows():
        feat, ra, rb = row["oznitelik"], row[col_a], row[col_b]
        both = feat in top_shap and feat in top_other
        color = "#D55E00" if both else "#999999"
        ax.plot([0, 1], [ra, rb], color=color, ls="-" if both else "--", lw=1.3 if both else 0.8)
        ax.plot([0], [ra], marker="o", ms=3, color=color)
        ax.plot([1], [rb], marker="o", ms=3, color=color)
        ax.text(-0.04, ra, f"{feat} ({int(ra)})", ha="right", va="center", fontsize=8)
        ax.text(1.04, rb, f"{feat} ({int(rb)})", ha="left", va="center", fontsize=8)
    ax.set_xlim(-0.75, 1.75); ax.set_ylim(max_rank, 0)
    ax.set_xticks([0, 1]); ax.set_xticklabels([name_a, name_b], fontsize=8)
    ax.set_yticks([])
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)


def fig11_shap_lime_bump_and_stability(winner):
    apply_ieee_style()
    merged = pd.read_csv(TABLES_DIR / "v2_shap_lime_rank_comparison.csv")
    top_shap = set(merged.sort_values("shap_sira").head(10)["oznitelik"])
    top_lime = set(merged.sort_values("lime_sira").head(10)["oznitelik"])
    union_feats = top_shap | top_lime
    sub = merged[merged["oznitelik"].isin(union_feats)]

    stab = pd.read_csv(TABLES_DIR / "v2_lime_stability.csv")
    summ = pd.read_csv(TABLES_DIR / "v2_lime_stability_summary.csv", index_col=0)
    mean_j = summ.loc["ortalama_jaccard_kararliligi", "deger"]

    fig, ax = plt.subplots(1, 1, figsize=(DOUBLE_COL_IN, 4.6))
    _bump_chart(ax, sub, "shap_sira", "lime_sira", "SHAP rank", "LIME rank", top_shap, top_lime)
    fig.tight_layout()
    save_both(fig, str(FIGURES_DIR / "fig11a_bump_chart"))
    plt.close(fig)

    fig2, ax_stab = plt.subplots(1, 1, figsize=(SINGLE_COL_IN + 0.6, 2.6))
    ax_stab.hist(stab["jaccard_kararliligi"], bins=10, color="#999999", edgecolor="black", linewidth=0.6, range=(0, 1))
    ax_stab.axvline(mean_j, color="#D55E00", lw=1.3)
    ax_stab.set_xlabel("Top-5 Jaccard overlap\nacross 20 LIME seeds")
    ax_stab.set_ylabel("Number of instances")
    fig2.tight_layout()
    save_both(fig2, str(FIGURES_DIR / "fig11b_stability"))
    plt.close(fig2)
    print("Fig11 saved.", flush=True)


def fig12_cross_model_shap(winner, runner_up):
    apply_ieee_style()
    merged = pd.read_csv(TABLES_DIR / f"v2_shap_importance_{winner}.csv")[["oznitelik", "shap_sira"]].merge(
        pd.read_csv(TABLES_DIR / f"v2_shap_importance_{runner_up}.csv")[["oznitelik", "shap_sira"]],
        on="oznitelik", suffixes=(f"_{winner}", f"_{runner_up}"))
    top_a = set(merged.sort_values(f"shap_sira_{winner}").head(10)["oznitelik"])
    top_b = set(merged.sort_values(f"shap_sira_{runner_up}").head(10)["oznitelik"])
    sub = merged[merged["oznitelik"].isin(top_a | top_b)]
    fig, ax = plt.subplots(figsize=(SINGLE_COL_IN + 0.8, 5.0))
    _bump_chart(ax, sub, f"shap_sira_{winner}", f"shap_sira_{runner_up}", f"{winner}\nSHAP rank", f"{runner_up}\nSHAP rank", top_a, top_b)
    fig.tight_layout()
    save_both(fig, str(FIGURES_DIR / "fig12_cross_model_shap"))
    plt.close(fig)
    print("Fig12 saved.", flush=True)


def fig13_seed_variance():
    apply_ieee_style()
    sv = pd.read_csv(TABLES_DIR / "v2_seed_variance.csv")
    summ = pd.read_csv(TABLES_DIR / "v2_seed_variance_summary.csv", index_col=0)["deger"]
    fig, ax = plt.subplots(figsize=(SINGLE_COL_IN, 2.6))
    ax.scatter(sv["seed"], sv["f1_test"], color="#0072B2", s=14, zorder=3)
    mean_f1 = float(summ["f1_ortalama"])
    ax.axhline(mean_f1, color="#0072B2", ls="-", lw=1.0, label=f"{summ['kazanan_model']} seed-mean")
    runner_f1 = float(summ["en_yakin_rakip_f1"])
    ax.axhline(runner_f1, color="#D55E00", ls="--", lw=1.2, label=f"{summ['en_yakin_rakip']} (seed=42)")
    all_y = list(sv["f1_test"].values) + [mean_f1, runner_f1]
    y_lo, y_hi = min(all_y), max(all_y)
    pad = (y_hi - y_lo) * 0.08 or 0.0008
    ax.set_ylim(y_lo - pad, y_hi + pad)
    ax.set_xlabel("Random seed (training only)"); ax.set_ylabel("Test F1")
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    save_both(fig, str(FIGURES_DIR / "fig13_seed_variance"))
    plt.close(fig)
    print("Fig13 saved.", flush=True)


def fig14_hpo_robustness():
    apply_ieee_style()
    rows = []
    for model in ["LightGBM", "XGBoost", "CatBoost", "RandomForest"]:
        f42 = pd.read_csv(TABLES_DIR / "v2_fair_hp_search_results.csv")
        f43 = pd.read_csv(TABLES_DIR / "v2_fair_hp_search_results_seed43.csv")
        cv42 = f42.loc[f42.model == model, "cv_f1_arama"].values[0]
        cv43 = f43.loc[f43.model == model, "cv_f1_arama"].values[0]
        rows.append((model, cv42, cv43))
    fig, ax = plt.subplots(figsize=(SINGLE_COL_IN, 2.8))
    for i, (model, a, b) in enumerate(rows):
        ax.plot([0, 1], [a, b], color=MODEL_COLORS[model], marker=MODEL_MARKERS[model], markersize=6, lw=1.2, label=LABELS[model])
    ax.set_xticks([0, 1]); ax.set_xticklabels(["seed=42", "seed=43"])
    all_y = [v for _, a, b in rows for v in (a, b)]
    y_lo, y_hi = min(all_y), max(all_y)
    pad = (y_hi - y_lo) * 0.08 or 0.0008
    ax.set_ylim(y_lo - pad, y_hi + pad)
    ax.set_ylabel("Best CV F1 (equal-budget search)")
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=6)
    fig.tight_layout()
    save_both(fig, str(FIGURES_DIR / "fig14_hpo_robustness"))
    plt.close(fig)
    print("Fig14 saved.", flush=True)


def main():
    train, val, test, feature_cols = load_splits()
    final_test = pd.read_csv(TABLES_DIR / "v2_final_test_full_metrics.csv")
    ranked = final_test.sort_values("f1_nokta", ascending=False).reset_index(drop=True)
    winner, runner_up = ranked.loc[0, "model"], ranked.loc[1, "model"]

    fig02_class_distribution(train, val, test)
    fig03_feature_dist_corr(train, feature_cols)
    fig04_cv_boxplot()
    fig05_threshold_curve(winner, val, feature_cols)
    fig06_bootstrap_comparison()
    fig07_confusion_matrices(test)
    fig08_pr_roc(test)
    fig09_10_shap(winner)
    fig11_shap_lime_bump_and_stability(winner)
    fig12_cross_model_shap(winner, runner_up)
    fig13_seed_variance()
    fig14_hpo_robustness()
    print("\nTUM v2 SEKILLERI TAMAMLANDI.", flush=True)


if __name__ == "__main__":
    main()
