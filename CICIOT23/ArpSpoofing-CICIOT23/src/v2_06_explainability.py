# -*- coding: utf-8 -*-
"""
v2 - Adim 6: Aciklanabilirlik -- SHAP (kazanan VE ikinci-sirada model, kullanicinin
D.2 maddesi: capraz-model aciklanabilirlik) + LIME (kazanan) + LIME kararlilik
kontrolu (20 tohum, v1 ile ayni tasarim). Sadece VALIDATION'in tek, katmanli bir
orneklemi uzerinde (test'e bu asamada da dokunulmaz).

CAPRAZ-MODEL KARSILASTIRMA (YENI): kazanan ve ikinci-sirada modelin SHAP
oznitelik siralamalari arasindaki ortusme Jaccard (en-iyi-10) VE Kendall tau
(tam 39-oznitelik sıralaması uzerinde) ile olculur -- ayni aciklamanin TEK bir
modele mi ozgu oldugu yoksa İKI BAGIMSIZ agac-toplulugu MIMARISI arasinda da
TUTARLI mi oldugu sorusuna kanit.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import shap
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import kendalltau
from sklearn.model_selection import train_test_split

from v2_pipeline import load_splits, fit_transform_scaler, RANDOM_STATE, TABLES_DIR, MODELS_DIR

UNIFIED_SAMPLE_SIZE = 1000
STABILITY_SEEDS = 20
STABILITY_INSTANCES = 30
TOP_K = 5


def load_final_model(name):
    return joblib.load(MODELS_DIR / f"{name}_FINAL.joblib")


def top_k_jaccard(rank_df, col_a, col_b, k):
    a = set(rank_df.sort_values(col_a).head(k)["oznitelik"])
    b = set(rank_df.sort_values(col_b).head(k)["oznitelik"])
    return len(a & b) / len(a | b)


def main():
    print("=== v2 Adim 6: Aciklanabilirlik (SHAP capraz-model + LIME + kararlilik) ===", flush=True)
    train, val, test, feature_cols = load_splits()
    _, (train_s, val_s, _test_s) = fit_transform_scaler(train, val, test, feature_cols=feature_cols)
    y_val = val["binary_label"].values

    final_test = pd.read_csv(TABLES_DIR / "v2_final_test_full_metrics.csv")
    ranked = final_test.sort_values("f1_nokta", ascending=False).reset_index(drop=True)
    winner, runner_up = ranked.loc[0, "model"], ranked.loc[1, "model"]
    print(f"Kazanan: {winner}  |  Ikinci sirada (capraz-model SHAP icin): {runner_up}", flush=True)

    idx_sample, _ = train_test_split(np.arange(len(val_s)), train_size=UNIFIED_SAMPLE_SIZE,
                                      stratify=y_val, random_state=RANDOM_STATE)
    X_unified = val_s.iloc[idx_sample]

    # --- SHAP: kazanan VE ikinci-sirada model (capraz-model karsilastirma) ---
    shap_importance = {}
    for model_name in (winner, runner_up):
        print(f"\n[SHAP] {model_name}...", flush=True)
        model = load_final_model(model_name)
        try:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_unified)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
        except Exception as e:
            print(f"  TreeExplainer basarisiz ({e}), KernelExplainer'a dusuluyor (daha yavas)...", flush=True)
            bg = shap.sample(train_s, 100, random_state=RANDOM_STATE)
            f = lambda x: model.predict_proba(pd.DataFrame(x, columns=feature_cols))[:, 1]
            explainer = shap.KernelExplainer(f, bg)
            shap_values = explainer.shap_values(X_unified, nsamples=100)

        mean_abs = np.abs(shap_values).mean(axis=0)
        imp_df = pd.DataFrame({"oznitelik": feature_cols, "mean_abs_shap": mean_abs}).sort_values(
            "mean_abs_shap", ascending=False).reset_index(drop=True)
        imp_df["shap_sira"] = np.arange(1, len(imp_df) + 1)
        imp_df.to_csv(TABLES_DIR / f"v2_shap_importance_{model_name}.csv", index=False)
        shap_importance[model_name] = imp_df
        print(imp_df.head(10).to_string(index=False), flush=True)
        if model_name == winner:
            np.save(TABLES_DIR / "v2_shap_values_winner.npy", shap_values)

    merged = shap_importance[winner][["oznitelik", "shap_sira"]].merge(
        shap_importance[runner_up][["oznitelik", "shap_sira"]], on="oznitelik", suffixes=(f"_{winner}", f"_{runner_up}"))
    tau, pval = kendalltau(merged[f"shap_sira_{winner}"], merged[f"shap_sira_{runner_up}"])
    jac10 = top_k_jaccard(merged, f"shap_sira_{winner}", f"shap_sira_{runner_up}", 10)
    print(f"\n[CAPRAZ-MODEL] {winner} vs {runner_up} SHAP siralama ortusmesi: "
          f"Kendall tau={tau:.4f} (p={pval:.4f})  Jaccard(top10)={jac10:.4f}", flush=True)
    pd.Series({"model_a": winner, "model_b": runner_up, "kendall_tau": tau, "p_deger": pval,
               "top10_jaccard": jac10}).to_csv(TABLES_DIR / "v2_cross_model_shap_overlap.csv", header=["deger"])

    # --- LIME: kazanan model ---
    print(f"\n[LIME] {winner}...", flush=True)
    model = load_final_model(winner)
    lime_explainer = LimeTabularExplainer(
        training_data=train_s.values, feature_names=feature_cols, class_names=["Benign", "ARP"],
        mode="classification", random_state=RANDOM_STATE, discretize_continuous=True)
    lime_weight_sums = pd.Series(0.0, index=feature_cols)
    for i in idx_sample:
        exp = lime_explainer.explain_instance(val_s.values[i], model.predict_proba, num_features=39, num_samples=500)
        for feat_desc, weight in exp.as_list():
            matched = [f for f in feature_cols if feat_desc.startswith(f)]
            if matched:
                lime_weight_sums[max(matched, key=len)] += abs(weight)
    lime_importance = pd.DataFrame({"oznitelik": feature_cols, "mean_abs_lime_weight": (lime_weight_sums / UNIFIED_SAMPLE_SIZE).values}
                                    ).sort_values("mean_abs_lime_weight", ascending=False).reset_index(drop=True)
    lime_importance["lime_sira"] = np.arange(1, len(lime_importance) + 1)
    lime_importance.to_csv(TABLES_DIR / "v2_lime_importance_winner.csv", index=False)
    print(lime_importance.head(10).to_string(index=False), flush=True)

    shap_lime_merged = shap_importance[winner][["oznitelik", "shap_sira"]].merge(
        lime_importance[["oznitelik", "lime_sira"]], on="oznitelik")
    tau_sl, p_sl = kendalltau(shap_lime_merged["shap_sira"], shap_lime_merged["lime_sira"])
    jac10_sl = top_k_jaccard(shap_lime_merged, "shap_sira", "lime_sira", 10)
    print(f"\n[SHAP vs LIME, {winner}] Kendall tau={tau_sl:.4f} (p={p_sl:.4f})  Jaccard(top10)={jac10_sl:.4f}", flush=True)
    shap_lime_merged.to_csv(TABLES_DIR / "v2_shap_lime_rank_comparison.csv", index=False)
    pd.Series({"kendall_tau": tau_sl, "p_deger": p_sl, "top10_jaccard": jac10_sl}).to_csv(
        TABLES_DIR / "v2_shap_lime_overlap_summary.csv", header=["deger"])

    # --- LIME kararlilik (20 tohum, 30 ornek, top-5 Jaccard) ---
    print(f"\n[LIME kararlilik] {STABILITY_SEEDS} tohum x {STABILITY_INSTANCES} ornek...", flush=True)
    rng = np.random.default_rng(RANDOM_STATE)
    stab_idx = rng.choice(idx_sample, size=STABILITY_INSTANCES, replace=False)
    stability_rows = []
    for inst_i in stab_idx:
        top5_by_seed = []
        for seed in range(STABILITY_SEEDS):
            exp_i = LimeTabularExplainer(
                training_data=train_s.values, feature_names=feature_cols, class_names=["Benign", "ARP"],
                mode="classification", random_state=seed, discretize_continuous=True
            ).explain_instance(val_s.values[inst_i], model.predict_proba, num_features=39, num_samples=500)
            feats_this = []
            for feat_desc, weight in sorted(exp_i.as_list(), key=lambda x: -abs(x[1]))[:TOP_K]:
                matched = [f for f in feature_cols if feat_desc.startswith(f)]
                if matched:
                    feats_this.append(max(matched, key=len))
            top5_by_seed.append(set(feats_this))
        pairwise_jaccards = []
        for a in range(len(top5_by_seed)):
            for b in range(a + 1, len(top5_by_seed)):
                sa, sb = top5_by_seed[a], top5_by_seed[b]
                if sa or sb:
                    pairwise_jaccards.append(len(sa & sb) / len(sa | sb))
        stability_rows.append({"instance_idx": int(inst_i), "jaccard_kararliligi": float(np.mean(pairwise_jaccards))})
        print(f"  instance {inst_i}: kararlilik={stability_rows[-1]['jaccard_kararliligi']:.4f}", flush=True)

    stab_df = pd.DataFrame(stability_rows)
    stab_df.to_csv(TABLES_DIR / "v2_lime_stability.csv", index=False)
    mean_j, std_j = stab_df.jaccard_kararliligi.mean(), stab_df.jaccard_kararliligi.std()
    pd.Series({"ortalama_jaccard_kararliligi": mean_j, "std": std_j}).to_csv(
        TABLES_DIR / "v2_lime_stability_summary.csv", header=["deger"])
    print(f"\nLIME kararlilik: ortalama={mean_j:.4f} std={std_j:.4f}", flush=True)

    print("\nTAMAMLANDI (v2 Adim 6: aciklanabilirlik).", flush=True)


if __name__ == "__main__":
    main()
