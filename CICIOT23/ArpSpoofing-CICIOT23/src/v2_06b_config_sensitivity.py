# -*- coding: utf-8 -*-
"""
v2 - Adim 6b (EK, Bolum IV-F ve IV-G'nin metodolojik tamamlayicisi):

  (A) HATA ORUNTUSU ANALIZI (Bolum IV-G icin) -- kazanan modelin (LightGBM,
      NIHAI/arama-konfig) TAM validation tahminleri TP/TN/FN/FP olarak
      gruplanir; SHAP siralamasindaki en onemli 5 ozniteligin HAM degerleri
      bu 4 grup arasinda Cliff's delta + Wasserstein-1 ile karsilastirilir.
      Metodoloji BIREBIR v1'in 10_error_analysis.py / 27_error_analysis_
      final_config.py ile AYNI (4 cift: FN-TN, FN-TP, FP-TP, FP-TN).

  (B) KONFIGURASYON DUYARLILIGI (Bolum IV-F icin) -- kazanan model ailesinin
      (LightGBM) EL-SECILMIS konfigurasyonu (v2_02'nin hand-picked karsilastirma
      sonucu) AYRICA egitilir; SHAP + LIME + LIME-20-tohum-kararliligi + hata-
      oruntusu analizi bu konfigurasyon icin de TEKRARLANIR ve NIHAI (arama-
      konfig, v2_06'da zaten hesaplanmis) sonuclarla KIYASLANIR. Metodoloji
      BIREBIR v1'in 24_config_comparison_lightgbm.py / 26_explainability_
      final_config.py / 27_error_analysis_final_config.py ile AYNI.

VERI KAPSAMI: SADECE validation (Bolum III-H'nin "test aciklanabilirlik/hata-
oruntusu analizinde hic kullanilmaz" kuraliyla tutarli).
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import shap
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import kendalltau, mannwhitneyu, wasserstein_distance
from sklearn.model_selection import train_test_split
from lightgbm import LGBMClassifier

from v2_pipeline import load_splits, fit_transform_scaler, RANDOM_STATE, TABLES_DIR, MODELS_DIR

UNIFIED_SAMPLE_SIZE = 1000
STABILITY_SEEDS = 20
STABILITY_INSTANCES = 30
TOP_K = 5
PAIRS = [("FN", "TN"), ("FN", "TP"), ("FP", "TP"), ("FP", "TN")]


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
        return "negligible"
    if ad < 0.33:
        return "small"
    if ad < 0.474:
        return "medium"
    return "large"


def error_pattern_analysis(model, threshold, val_scaled, val_raw, y_val, top5_feats, tag):
    """TP/TN/FN/FP gruplari + top-5 oznitelik icin Cliff's delta + Wasserstein-1 (IQR-normalize)."""
    proba = model.predict_proba(val_scaled)[:, 1]
    pred = (proba >= threshold).astype(int)
    group = np.where((y_val == 1) & (pred == 1), "TP",
             np.where((y_val == 0) & (pred == 0), "TN",
             np.where((y_val == 1) & (pred == 0), "FN", "FP")))
    counts = pd.Series(group).value_counts().to_dict()
    print(f"  [{tag}] grup sayilari: {counts}", flush=True)

    rows = []
    for feat in top5_feats:
        feat_full = val_raw[feat].values
        iqr = np.percentile(feat_full, 75) - np.percentile(feat_full, 25)
        iqr_safe = iqr if iqr > 1e-12 else (feat_full.max() - feat_full.min() + 1e-12)
        for g1, g2 in PAIRS:
            x = val_raw.loc[group == g1, feat].values
            y = val_raw.loc[group == g2, feat].values
            d = cliffs_delta(x, y)
            w1 = float(wasserstein_distance(x, y))
            rows.append({
                "oznitelik": feat, "karsilastirma": f"{g1} vs {g2}", "n1": len(x), "n2": len(y),
                "medyan_1": float(np.median(x)), "medyan_2": float(np.median(y)),
                "cliffs_delta": round(d, 4), "delta_yorum": delta_yorum(d),
                "wasserstein_1": round(w1, 6), "wasserstein_1_norm_iqr": round(w1 / iqr_safe, 4),
            })
    return pd.DataFrame(rows), counts


def shap_lime_for_config(model, train_s, val_s, idx_sample, feature_cols, tag):
    """SHAP + LIME (unified sample) + LIME 20-seed stability, tek bir model/konfig icin."""
    X_unified = val_s.iloc[idx_sample]

    print(f"  [{tag}] SHAP TreeExplainer...", flush=True)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_unified)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    mean_abs = np.abs(shap_values).mean(axis=0)
    shap_imp = pd.DataFrame({"oznitelik": feature_cols, "mean_abs_shap": mean_abs}).sort_values(
        "mean_abs_shap", ascending=False).reset_index(drop=True)
    shap_imp["shap_sira"] = np.arange(1, len(shap_imp) + 1)

    print(f"  [{tag}] LIME ({UNIFIED_SAMPLE_SIZE} ornek)...", flush=True)
    t0 = time.time()
    lime_explainer = LimeTabularExplainer(
        training_data=train_s.values, feature_names=feature_cols, class_names=["Benign", "ARP"],
        mode="classification", random_state=RANDOM_STATE, discretize_continuous=True)
    lime_weight_sums = pd.Series(0.0, index=feature_cols)
    for count, i in enumerate(idx_sample):
        exp = lime_explainer.explain_instance(val_s.values[i], model.predict_proba, num_features=39, num_samples=500)
        for feat_desc, weight in exp.as_list():
            matched = [f for f in feature_cols if feat_desc.startswith(f)]
            if matched:
                lime_weight_sums[max(matched, key=len)] += abs(weight)
        if (count + 1) % 250 == 0:
            print(f"    ...{count+1}/{UNIFIED_SAMPLE_SIZE} ({time.time()-t0:.1f}s)", flush=True)
    lime_imp = pd.DataFrame({"oznitelik": feature_cols, "mean_abs_lime_weight": (lime_weight_sums / UNIFIED_SAMPLE_SIZE).values}
                             ).sort_values("mean_abs_lime_weight", ascending=False).reset_index(drop=True)
    lime_imp["lime_sira"] = np.arange(1, len(lime_imp) + 1)

    print(f"  [{tag}] LIME kararlilik ({STABILITY_SEEDS} tohum x {STABILITY_INSTANCES} ornek)...", flush=True)
    t0 = time.time()
    rng = np.random.default_rng(RANDOM_STATE)
    stab_idx = rng.choice(idx_sample, size=STABILITY_INSTANCES, replace=False)
    all_seed_top5 = []
    for seed in range(STABILITY_SEEDS):
        exp_this_seed = LimeTabularExplainer(
            training_data=train_s.values, feature_names=feature_cols, class_names=["Benign", "ARP"],
            mode="classification", random_state=seed, discretize_continuous=True)
        seed_sets = []
        for inst_i in stab_idx:
            exp_i = exp_this_seed.explain_instance(val_s.values[inst_i], model.predict_proba, num_features=39, num_samples=500)
            feats_this = []
            for feat_desc, weight in sorted(exp_i.as_list(), key=lambda x: -abs(x[1]))[:TOP_K]:
                matched = [f for f in feature_cols if feat_desc.startswith(f)]
                if matched:
                    feats_this.append(max(matched, key=len))
            seed_sets.append(set(feats_this))
        all_seed_top5.append(seed_sets)
        if (seed + 1) % 5 == 0:
            print(f"    ...seed {seed+1}/{STABILITY_SEEDS} ({time.time()-t0:.1f}s)", flush=True)

    jac_per_instance = []
    for inst_pos in range(STABILITY_INSTANCES):
        sets_across_seeds = [all_seed_top5[s][inst_pos] for s in range(STABILITY_SEEDS)]
        pairwise = []
        for i in range(STABILITY_SEEDS):
            for j in range(i + 1, STABILITY_SEEDS):
                a, b = sets_across_seeds[i], sets_across_seeds[j]
                pairwise.append(len(a & b) / len(a | b) if len(a | b) else 1.0)
        jac_per_instance.append(float(np.mean(pairwise)))
    stability_mean, stability_std = float(np.mean(jac_per_instance)), float(np.std(jac_per_instance))
    print(f"  [{tag}] LIME kararlilik: {stability_mean:.4f} +/- {stability_std:.4f}", flush=True)

    return shap_imp, lime_imp, stability_mean, stability_std


def top_k_jaccard(rank_df, col_a, col_b, k):
    a = set(rank_df.sort_values(col_a).head(k)["oznitelik"])
    b = set(rank_df.sort_values(col_b).head(k)["oznitelik"])
    return len(a & b) / len(a | b)


def main():
    print("=== v2 Adim 6b: hata-oruntusu analizi + konfigurasyon-duyarliligi (LightGBM: el-secilmis vs nihai) ===", flush=True)
    train, val, test, feature_cols = load_splits()
    y_train, y_val = train["binary_label"].values, val["binary_label"].values

    winner = "LightGBM"
    with open(TABLES_DIR / "v2_final_configs.json") as f:
        final_configs = json.load(f)
    comp = pd.read_csv(TABLES_DIR / "v2_model_comparison.csv")
    hand_row = comp.loc[comp.model == winner].iloc[0]
    hand_params, hand_thr = json.loads(hand_row["best_params"]), float(hand_row["esik"])
    final_thr = float(final_configs[winner]["esik"])
    print(f"Kazanan: {winner}  |  el-secilmis esik={hand_thr:.4f}  |  nihai(arama) esik={final_thr:.4f}", flush=True)

    # Nihai (final) scaler -- v2_04'te kaydedilmis, TUM asamalarda tutarlilik icin YENIDEN kullanilir
    scaler_final = joblib.load(MODELS_DIR / "robust_scaler_final.joblib")
    train_s = pd.DataFrame(scaler_final.transform(train[feature_cols]), columns=feature_cols, index=train.index)
    val_s = pd.DataFrame(scaler_final.transform(val[feature_cols]), columns=feature_cols, index=val.index)
    val_raw = pd.DataFrame(scaler_final.inverse_transform(val_s[feature_cols]), columns=feature_cols, index=val.index)

    idx_sample, _ = train_test_split(np.arange(len(val_s)), train_size=UNIFIED_SAMPLE_SIZE,
                                      stratify=y_val, random_state=RANDOM_STATE)

    # --- El-secilmis konfigurasyonu egit (nihai/arama-konfig zaten {winner}_FINAL.joblib olarak kayitli) ---
    print("\n[Egitim] El-secilmis LightGBM konfigurasyonu, tam train uzerinde...", flush=True)
    model_hand = LGBMClassifier(random_state=RANDOM_STATE, n_jobs=-1, verbosity=-1, **hand_params)
    model_hand.fit(train_s, y_train)
    model_final = joblib.load(MODELS_DIR / f"{winner}_FINAL.joblib")

    # =========================================================================
    # (A0) NATIVE GAIN-BASED SIRALAMA -- SHAP ile tutarlilik icin, Bolum IV-G
    # =========================================================================
    print("\n[A0] Native gain-based siralama (nihai/arama-konfig) vs SHAP...", flush=True)
    gain_importance = pd.Series(model_final.feature_importances_, index=feature_cols).sort_values(ascending=False)
    gain_df = pd.DataFrame({"oznitelik": gain_importance.index, "gain": gain_importance.values})
    gain_df["gain_sira"] = np.arange(1, len(gain_df) + 1)
    gain_df.to_csv(TABLES_DIR / "v2_gain_importance_final.csv", index=False)
    shap_final_pre = pd.read_csv(TABLES_DIR / f"v2_shap_importance_{winner}.csv")
    cmp_gain = shap_final_pre[["oznitelik", "shap_sira"]].merge(gain_df[["oznitelik", "gain_sira"]], on="oznitelik")
    tau_gain, p_gain = kendalltau(cmp_gain["shap_sira"], cmp_gain["gain_sira"])
    print(f"  SHAP vs native-gain: Kendall tau={tau_gain:.4f} (p={p_gain:.4f})", flush=True)
    pd.Series({"kendall_tau": tau_gain, "p_deger": p_gain}).to_csv(
        TABLES_DIR / "v2_shap_vs_gain_overlap.csv", header=["deger"])

    # =========================================================================
    # (A) HATA ORUNTUSU ANALIZI -- NIHAI (arama-konfig) icin, Bolum IV-G
    # =========================================================================
    print("\n[A] Hata-oruntusu analizi (nihai/arama-konfig)...", flush=True)
    shap_final = pd.read_csv(TABLES_DIR / f"v2_shap_importance_{winner}.csv")
    top5_final = shap_final["oznitelik"].head(TOP_K).tolist()
    print(f"  En onemli 5 SHAP ozniteligi (nihai): {top5_final}", flush=True)
    err_final_df, counts_final = error_pattern_analysis(model_final, final_thr, val_s, val_raw, y_val, top5_final, "nihai")
    err_final_df.to_csv(TABLES_DIR / "v2_error_analysis_delta_wasserstein_final.csv", index=False)
    pd.Series(counts_final).to_csv(TABLES_DIR / "v2_error_counts_final.csv", header=["deger"])
    print(err_final_df.to_string(index=False), flush=True)

    # =========================================================================
    # (B) KONFIGURASYON DUYARLILIGI -- el-secilmis SHAP+LIME+kararlilik+hata-oruntusu
    # =========================================================================
    print("\n[B] SHAP+LIME+kararlilik (el-secilmis konfigurasyon)...", flush=True)
    shap_hand, lime_hand, stab_hand_mean, stab_hand_std = shap_lime_for_config(
        model_hand, train_s, val_s, idx_sample, feature_cols, "el-secilmis")
    shap_hand.to_csv(TABLES_DIR / "v2_shap_importance_LightGBM_handpicked.csv", index=False)
    lime_hand.to_csv(TABLES_DIR / "v2_lime_importance_LightGBM_handpicked.csv", index=False)
    pd.Series({"ortalama_jaccard_kararliligi": stab_hand_mean, "std": stab_hand_std}).to_csv(
        TABLES_DIR / "v2_lime_stability_summary_handpicked.csv", header=["deger"])

    top5_hand = shap_hand["oznitelik"].head(TOP_K).tolist()
    print(f"  En onemli 5 SHAP ozniteligi (el-secilmis): {top5_hand}", flush=True)
    err_hand_df, counts_hand = error_pattern_analysis(model_hand, hand_thr, val_s, val_raw, y_val, top5_hand, "el-secilmis")
    err_hand_df.to_csv(TABLES_DIR / "v2_error_analysis_delta_wasserstein_handpicked.csv", index=False)

    # --- SHAP siralamasi: el-secilmis vs nihai kiyasi ---
    cmp_shap = shap_hand[["oznitelik", "shap_sira"]].rename(columns={"shap_sira": "shap_sira_el"}).merge(
        shap_final[["oznitelik", "shap_sira"]].rename(columns={"shap_sira": "shap_sira_nihai"}), on="oznitelik")
    tau_cfg, p_cfg = kendalltau(cmp_shap["shap_sira_el"], cmp_shap["shap_sira_nihai"])
    jac10_cfg = top_k_jaccard(cmp_shap, "shap_sira_el", "shap_sira_nihai", 10)
    cmp_shap.to_csv(TABLES_DIR / "v2_shap_config_sensitivity.csv", index=False)
    print(f"\n[KONFIG DUYARLILIGI - SHAP] Kendall tau={tau_cfg:.4f} (p={p_cfg:.4f})  Top10 Jaccard={jac10_cfg:.4f}", flush=True)

    # --- LIME siralamasi: el-secilmis vs nihai (v2_06'nin nihai LIME sonucundan) ---
    lime_final = pd.read_csv(TABLES_DIR / "v2_lime_importance_winner.csv")
    cmp_lime = lime_hand[["oznitelik", "lime_sira"]].rename(columns={"lime_sira": "lime_sira_el"}).merge(
        lime_final[["oznitelik", "lime_sira"]].rename(columns={"lime_sira": "lime_sira_nihai"}), on="oznitelik")
    tau_lime_cfg, p_lime_cfg = kendalltau(cmp_lime["lime_sira_el"], cmp_lime["lime_sira_nihai"])
    cmp_lime.to_csv(TABLES_DIR / "v2_lime_config_sensitivity.csv", index=False)
    print(f"[KONFIG DUYARLILIGI - LIME] Kendall tau={tau_lime_cfg:.4f} (p={p_lime_cfg:.4f})", flush=True)

    # --- Hata-oruntusu (Cliff's delta) kiyasi: el-secilmis vs nihai (ortak oznitelik+karsilastirma satirlari) ---
    cmp_rows = []
    for _, new_row in err_final_df.iterrows():
        old_match = err_hand_df[(err_hand_df.oznitelik == new_row.oznitelik) & (err_hand_df.karsilastirma == new_row.karsilastirma)]
        if old_match.empty:
            continue
        old_delta = old_match.iloc[0]["cliffs_delta"]
        cmp_rows.append({"oznitelik": new_row.oznitelik, "karsilastirma": new_row.karsilastirma,
                          "delta_el_secilmis": old_delta, "delta_nihai": new_row.cliffs_delta,
                          "fark": round(new_row.cliffs_delta - old_delta, 4)})
    cmp_err_df = pd.DataFrame(cmp_rows)
    cmp_err_df.to_csv(TABLES_DIR / "v2_error_pattern_config_sensitivity.csv", index=False)
    max_abs_fark = cmp_err_df["fark"].abs().max() if len(cmp_err_df) else float("nan")
    print(f"\n[KONFIG DUYARLILIGI - HATA ORUNTUSU] en buyuk |fark|={max_abs_fark:.4f}", flush=True)

    # --- Ozet ---
    lime_stab_final = pd.read_csv(TABLES_DIR / "v2_lime_stability_summary.csv", index_col=0)
    summary = pd.Series({
        "shap_vs_gain_kendall_tau_nihai": round(float(tau_gain), 4),
        "shap_kendall_tau_el_vs_nihai": round(float(tau_cfg), 4),
        "shap_top10_jaccard_el_vs_nihai": round(float(jac10_cfg), 4),
        "lime_kendall_tau_el_vs_nihai": round(float(tau_lime_cfg), 4),
        "lime_kararlilik_el_secilmis": round(stab_hand_mean, 4),
        "lime_kararlilik_el_secilmis_std": round(stab_hand_std, 4),
        "lime_kararlilik_nihai": round(float(lime_stab_final.loc["ortalama_jaccard_kararliligi", "deger"]), 4),
        "lime_kararlilik_nihai_std": round(float(lime_stab_final.loc["std", "deger"]), 4),
        "error_pattern_max_abs_fark": round(float(max_abs_fark), 4),
    })
    summary.to_csv(TABLES_DIR / "v2_config_sensitivity_summary.csv", header=["deger"])
    print("\n=== OZET (Bolum IV-F) ===", flush=True)
    print(summary, flush=True)

    print("\nTAMAMLANDI (v2 Adim 6b: hata-oruntusu + konfigurasyon-duyarliligi).", flush=True)


if __name__ == "__main__":
    main()
