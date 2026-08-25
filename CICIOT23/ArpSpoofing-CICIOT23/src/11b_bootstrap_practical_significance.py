"""
Faz 2.1 EK -- Istatistiksel anlamlilik != pratik onem.

+0,0020'lik F1 farkinin (GA sifiri disliyor) OPERASYONEL karsiligini nicellestirir:
 1. LightGBM vs XGBoost: HAM TP/TN/FP/FN sayilari + net "kazanc" (LightGBM'in
    dogru, XGBoost'un yanlis yaptigi satir sayisi - tersi).
 2. Precision/Recall/PR-AUC icin de AYNI eslestirilmis bootstrap protokolu
    (11_bootstrap_ci.py ile AYNI 1000 indeks seti -- yeniden uretilebilirlik
    icin ayni random_state ve ayni dongu sirasi kullanilir).
 3. Iki panelli forest plot: (a) tum modeller tam eksen, (b) ilk 5 model
   yakinlastirilmis eksen.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score, confusion_matrix

from pipeline import load_splits, RANDOM_STATE

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"
MODELS_DIR = ROOT / "results" / "models"

N_BOOTSTRAP = 1000
MODEL_NAMES = ["LogisticRegression", "RandomForest", "XGBoost", "LightGBM", "CatBoost", "MLP"]


def main():
    scaler = joblib.load(MODELS_DIR / "robust_scaler.joblib")
    comp = pd.read_csv(TABLES_DIR / "phase4_model_comparison.csv")
    train, val, test, feature_cols = load_splits()
    y_test = test["binary_label"].values
    test_scaled = pd.DataFrame(scaler.transform(test[feature_cols]), columns=feature_cols, index=test.index)
    n = len(y_test)

    preds, probas = {}, {}
    for name in MODEL_NAMES:
        model = joblib.load(MODELS_DIR / f"{name}.joblib")
        threshold = comp.loc[comp["model"] == name, "esik"].values[0]
        proba = model.predict_proba(test_scaled)[:, 1]
        preds[name] = (proba >= threshold).astype(int)
        probas[name] = proba

    # =====================================================================
    # 1) HAM SAYILAR: LightGBM vs XGBoost
    # =====================================================================
    print("=== 1) PRATIK ONEM: HAM SAYILAR (LightGBM vs XGBoost, test, n=201.865) ===\n")
    lgbm_pred, xgb_pred = preds["LightGBM"], preds["XGBoost"]

    cm_lgbm = confusion_matrix(y_test, lgbm_pred)
    cm_xgb = confusion_matrix(y_test, xgb_pred)
    tn_l, fp_l, fn_l, tp_l = cm_lgbm.ravel()
    tn_x, fp_x, fn_x, tp_x = cm_xgb.ravel()

    print(f"LightGBM: TP={tp_l:,} TN={tn_l:,} FP={fp_l:,} FN={fn_l:,}")
    print(f"XGBoost:  TP={tp_x:,} TN={tn_x:,} FP={fp_x:,} FN={fn_x:,}")
    print(f"\nFN farki (LightGBM - XGBoost): {fn_l - fn_x:+,}  (negatif = LightGBM daha AZ kaciriyor)")
    print(f"FP farki (LightGBM - XGBoost): {fp_l - fp_x:+,}  (negatif = LightGBM daha AZ yanlis alarm veriyor)")

    # Satir-bazinda net kazanc: LightGBM dogru+XGBoost yanlis vs tersi
    lgbm_correct = (lgbm_pred == y_test)
    xgb_correct = (xgb_pred == y_test)
    lgbm_only_correct = int((lgbm_correct & ~xgb_correct).sum())
    xgb_only_correct = int((xgb_correct & ~lgbm_correct).sum())
    net_gain = lgbm_only_correct - xgb_only_correct

    print(f"\nSadece LightGBM'in dogru bildigi satir: {lgbm_only_correct:,}")
    print(f"Sadece XGBoost'un dogru bildigi satir: {xgb_only_correct:,}")
    print(f"NET KAZANC (LightGBM lehine): {net_gain:,} satir (/{n:,} = %{100*net_gain/n:.4f})")

    practical_summary = pd.DataFrame([
        {"model": "LightGBM", "TP": tp_l, "TN": tn_l, "FP": fp_l, "FN": fn_l},
        {"model": "XGBoost", "TP": tp_x, "TN": tn_x, "FP": fp_x, "FN": fn_x},
    ])
    practical_summary.to_csv(TABLES_DIR / "phase2_1b_confusion_counts.csv", index=False)

    pd.Series({
        "fn_farki": fn_l - fn_x, "fp_farki": fp_l - fp_x,
        "sadece_lightgbm_dogru": lgbm_only_correct, "sadece_xgboost_dogru": xgb_only_correct,
        "net_kazanc_satir": net_gain, "net_kazanc_oran": net_gain / n,
    }).to_csv(TABLES_DIR / "phase2_1b_net_gain.csv", header=["deger"])

    # =====================================================================
    # 2) Precision/Recall/PR-AUC icin ayni eslestirilmis bootstrap
    # =====================================================================
    print("\n=== 2) Precision/Recall/PR-AUC bootstrap GA (LightGBM vs XGBoost) ===")
    rng = np.random.RandomState(RANDOM_STATE)  # 11_bootstrap_ci.py ile AYNI seed VE cagri sirasi
    metrics_fns = {
        "precision": lambda yt, yp, pr: precision_score(yt, yp, zero_division=0),
        "recall": lambda yt, yp, pr: recall_score(yt, yp),
        "pr_auc": lambda yt, yp, pr: average_precision_score(yt, pr) if len(np.unique(yt)) > 1 else np.nan,
    }
    boot_vals = {m: {name: np.empty(N_BOOTSTRAP) for name in ["LightGBM", "XGBoost"]} for m in metrics_fns}

    for b in range(N_BOOTSTRAP):
        idx = rng.randint(0, n, size=n)
        y_b = y_test[idx]
        for name in ["LightGBM", "XGBoost"]:
            pred_b = preds[name][idx]
            proba_b = probas[name][idx]
            for mname, fn in metrics_fns.items():
                boot_vals[mname][name][b] = fn(y_b, pred_b, proba_b)

    rows = []
    for mname in metrics_fns:
        for name in ["LightGBM", "XGBoost"]:
            vals = boot_vals[mname][name]
            vals = vals[~np.isnan(vals)]
            lo, hi = np.percentile(vals, [2.5, 97.5])
            rows.append({"metrik": mname, "model": name, "nokta": round(float(vals.mean()), 4),
                         "ga_alt": round(float(lo), 4), "ga_ust": round(float(hi), 4)})
        diff = boot_vals[mname]["LightGBM"] - boot_vals[mname]["XGBoost"]
        diff = diff[~np.isnan(diff)]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        rows.append({"metrik": mname, "model": "FARK (LightGBM-XGBoost)", "nokta": round(float(diff.mean()), 4),
                     "ga_alt": round(float(lo), 4), "ga_ust": round(float(hi), 4)})

    metric_df = pd.DataFrame(rows)
    metric_df.to_csv(TABLES_DIR / "phase2_1b_precision_recall_prauc_ci.csv", index=False)
    print(metric_df.to_string(index=False))

    print("\nYORUM: Fark HANGI bilesenden geliyor?")
    for mname in metrics_fns:
        diff_row = metric_df[(metric_df.metrik == mname) & (metric_df.model.str.startswith("FARK"))].iloc[0]
        excl = (diff_row.ga_alt > 0) or (diff_row.ga_ust < 0)
        print(f"  {mname}: fark={diff_row.nokta:+.4f} GA=[{diff_row.ga_alt:+.4f}, {diff_row.ga_ust:+.4f}] sifiri disliyor={excl}")

    # =====================================================================
    # 3) IKI PANELLI FOREST PLOT
    # =====================================================================
    print("\n=== 3) Iki panelli forest plot uretiliyor ===")
    ci_df = pd.read_csv(TABLES_DIR / "phase2_1_bootstrap_ci_per_model.csv")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_style import apply_style
    apply_style()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Panel (a): tum modeller, tam eksen
    ci_sorted = ci_df.sort_values("f1_nokta_tahmini")
    y_pos = np.arange(len(ci_sorted))
    axes[0].errorbar(ci_sorted["f1_nokta_tahmini"], y_pos,
                      xerr=[ci_sorted["f1_nokta_tahmini"] - ci_sorted["f1_ga_alt"],
                            ci_sorted["f1_ga_ust"] - ci_sorted["f1_nokta_tahmini"]],
                      fmt="o", color="#2a78d6", ecolor="#898781", capsize=4, markersize=7)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(ci_sorted["model"])
    axes[0].set_xlabel("F1 (test, %95 GA)")
    axes[0].set_title("(a) Tüm modeller, tam eksen")

    # Panel (b): ilk 5, yakinlastirilmis
    ci_top5 = ci_sorted[ci_sorted.model != "LogisticRegression"]
    y_pos5 = np.arange(len(ci_top5))
    axes[1].errorbar(ci_top5["f1_nokta_tahmini"], y_pos5,
                      xerr=[ci_top5["f1_nokta_tahmini"] - ci_top5["f1_ga_alt"],
                            ci_top5["f1_ga_ust"] - ci_top5["f1_nokta_tahmini"]],
                      fmt="o", color="#eb6834", ecolor="#898781", capsize=4, markersize=7)
    axes[1].set_yticks(y_pos5)
    axes[1].set_yticklabels(ci_top5["model"])
    axes[1].set_xlabel("F1 (test, %95 GA)")
    axes[1].set_title("(b) İlk 5 model, yakınlaştırılmış eksen")
    axes[1].set_xlim(ci_top5["f1_ga_alt"].min() - 0.001, ci_top5["f1_ga_ust"].max() + 0.001)

    fig.suptitle("Model F1 karşılaştırması — test seti bootstrap %95 güven aralıkları (n=1000)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "phase2_1_bootstrap_forest_plot.png")
    plt.close(fig)

    print("\nTAMAMLANDI.")


if __name__ == "__main__":
    main()
