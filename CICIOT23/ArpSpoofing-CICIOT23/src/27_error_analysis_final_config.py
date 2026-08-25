"""
Faz 3 hazirlik, ADIM 2/2 -- Hata analizi (Cliff's delta + Wasserstein-1),
YENI final model (Optuna konfigurasyonu) ile, VALIDATION uzerinde (TEST'E
DOKUNULMUYOR). Metodoloji BIREBIR 10_error_analysis.py (Faz 2.3) ile AYNI.
Eski (el-secilmis) sonuclari KORUNUYOR (`phase2_3_*`), yeni sonuclar
`phase3_0_*` onekiyle.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from scipy.stats import mannwhitneyu, wasserstein_distance

from pipeline import load_splits

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"
MODELS_DIR = ROOT / "results" / "models"


def cliffs_delta(x, y):
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return np.nan
    try:
        u_stat, _ = mannwhitneyu(x, y, alternative="two-sided")
    except ValueError:
        return 0.0
    return float(2 * u_stat / (n1 * n2) - 1)


def delta_yorum(d):
    ad = abs(d)
    if ad < 0.147:
        return "ihmal edilebilir"
    if ad < 0.33:
        return "kucuk"
    if ad < 0.474:
        return "orta"
    return "buyuk"


def main():
    model = joblib.load(MODELS_DIR / "LightGBM_final.joblib")
    scaler = joblib.load(MODELS_DIR / "robust_scaler_final.joblib")
    final_info = pd.read_csv(TABLES_DIR / "phase3_final_model_info.csv", index_col=0)
    threshold = float(final_info.loc["esik", "deger"])

    train, val, test, feature_cols = load_splits()
    y_val = val["binary_label"].values
    val_scaled = pd.DataFrame(scaler.transform(val[feature_cols]), columns=feature_cols, index=val.index)

    proba = model.predict_proba(val_scaled)[:, 1]
    pred = (proba >= threshold).astype(int)

    group = np.where((y_val == 1) & (pred == 1), "TP",
             np.where((y_val == 0) & (pred == 0), "TN",
             np.where((y_val == 1) & (pred == 0), "FN", "FP")))
    group_counts = pd.Series(group).value_counts().to_dict()
    print("Grup sayıları:", group_counts)

    shap_importance = pd.read_csv(TABLES_DIR / "phase3_0_shap_importance_final.csv")
    top5 = shap_importance["oznitelik"].head(5).tolist()
    print(f"En önemli 5 SHAP özniteliği (final config): {top5}")

    val_raw_reconstructed = pd.DataFrame(
        scaler.inverse_transform(val_scaled[feature_cols]), columns=feature_cols, index=val.index
    )

    rows = []
    for feat in top5:
        row = {"oznitelik": feat}
        for g in ["TP", "FN", "TN", "FP"]:
            mask = group == g
            row[f"medyan_{g}"] = float(val_raw_reconstructed.loc[mask, feat].median())
        rows.append(row)
    error_df = pd.DataFrame(rows)
    error_df.to_csv(TABLES_DIR / "phase3_0_error_analysis_medians_final.csv", index=False)
    print(error_df.to_string(index=False))

    PAIRS = [("FN", "TN"), ("FN", "TP"), ("FP", "TP"), ("FP", "TN")]
    dist_rows = []
    for feat in top5:
        feat_full = val_raw_reconstructed[feat].values
        iqr = np.percentile(feat_full, 75) - np.percentile(feat_full, 25)
        iqr_safe = iqr if iqr > 1e-12 else (feat_full.max() - feat_full.min() + 1e-12)
        for g1, g2 in PAIRS:
            x = val_raw_reconstructed.loc[group == g1, feat].values
            y = val_raw_reconstructed.loc[group == g2, feat].values
            d = cliffs_delta(x, y)
            w1 = float(wasserstein_distance(x, y))
            dist_rows.append({
                "oznitelik": feat, "karsilastirma": f"{g1} vs {g2}", "n1": len(x), "n2": len(y),
                "medyan_1": float(np.median(x)), "medyan_2": float(np.median(y)),
                "cliffs_delta": round(d, 4), "delta_yorum": delta_yorum(d),
                "wasserstein_1": round(w1, 6), "wasserstein_1_norm_iqr": round(w1 / iqr_safe, 4),
            })
    dist_df = pd.DataFrame(dist_rows)
    dist_df.to_csv(TABLES_DIR / "phase3_0_error_analysis_delta_wasserstein_final.csv", index=False)
    print("\n=== CLIFF'S DELTA + WASSERSTEIN-1 (final config) ===")
    print(dist_df.to_string(index=False))

    # --- ESKİ (el-seçilmiş) konfigürasyonla KIYAS ---
    old_dist = pd.read_csv(TABLES_DIR / "phase2_3_error_analysis_delta_wasserstein.csv")
    print("\n=== ESKİ vs YENİ konfigürasyon: hata örüntüsü karşılaştırması ===")
    cmp_rows = []
    for feat in top5:
        old_feat_rows = old_dist[old_dist.oznitelik == feat]
        new_feat_rows = dist_df[dist_df.oznitelik == feat]
        if old_feat_rows.empty:
            continue
        for _, new_row in new_feat_rows.iterrows():
            old_match = old_feat_rows[old_feat_rows.karsilastirma == new_row.karsilastirma]
            if old_match.empty:
                continue
            old_delta = old_match.iloc[0]["cliffs_delta"]
            cmp_rows.append({
                "oznitelik": feat, "karsilastirma": new_row.karsilastirma,
                "delta_eski": old_delta, "delta_yeni": new_row.cliffs_delta,
                "fark": round(new_row.cliffs_delta - old_delta, 4),
            })
    cmp_df = pd.DataFrame(cmp_rows)
    cmp_df.to_csv(TABLES_DIR / "phase3_0_error_pattern_config_sensitivity.csv", index=False)
    print(cmp_df.to_string(index=False))
    max_abs_fark = cmp_df["fark"].abs().max()
    print(f"\nEn büyük |fark|: {max_abs_fark:.4f}")
    if max_abs_fark < 0.05:
        print("YORUM: Hata örüntüsü konfigürasyona karşı BÜYÜK ÖLÇÜDE DAYANIKLI.")
    else:
        print("YORUM: Hata örüntüsünde konfigürasyona duyarlı bazı farklar var -- ayrıca not edilecek.")

    n_fn = int((group == "FN").sum())
    n_fp = int((group == "FP").sum())
    print(f"\nFN (kaçırılan ARP): {n_fn}  FP (yanlış alarm): {n_fp}")
    pd.Series({"n_fn": n_fn, "n_fp": n_fp, "n_tp": int((group == "TP").sum()), "n_tn": int((group == "TN").sum())}).to_csv(
        TABLES_DIR / "phase3_0_error_counts_final.csv", header=["deger"]
    )

    print("\nTAMAMLANDI (Faz 3 hazırlık 2/2). Test dokunuşu için onay bekleniyor.")


if __name__ == "__main__":
    main()
