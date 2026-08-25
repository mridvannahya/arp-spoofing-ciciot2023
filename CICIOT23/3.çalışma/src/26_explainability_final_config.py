"""
Faz 3 hazirlik, ADIM 1/2 (kullanicinin sira talimati: ONCE 2.4, SONRA 2.3,
EN SON test) -- SHAP+LIME+kararlilik, YENI final model (Optuna konfigurasyonu,
LightGBM_final.joblib) ile, VALIDATION uzerinde (TEST'E DOKUNULMUYOR).

Metodoloji BIREBIR 09_explainability.py (Faz 2.4) ile AYNI (unified N=1000,
20-seed x 30-ornek kararlilik) -- SADECE model degisti. Eski (el-secilmis
konfigurasyon) sonuclari `phase2_4_*` dosyalarinda KORUNUYOR (uzerine
YAZILMIYOR) -- boylece "oznitelik siralamasi hiperparametre secimine duyarli
mi" sorusu DOGRUDAN karsilastirilabilir. Yeni sonuclar `phase3_0_*` onekiyle
kaydedilir.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.model_selection import train_test_split
from scipy.stats import kendalltau

from pipeline import load_splits, RANDOM_STATE

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"
MODELS_DIR = ROOT / "results" / "models"

UNIFIED_SAMPLE_SIZE = 1000
STABILITY_INSTANCES = 30
STABILITY_SEEDS = 20


def main():
    print("Final model (Optuna config) ve ölçekleyici yükleniyor...")
    model = joblib.load(MODELS_DIR / "LightGBM_final.joblib")
    scaler = joblib.load(MODELS_DIR / "robust_scaler_final.joblib")

    train, val, test, feature_cols = load_splits()
    y_val = val["binary_label"].values
    val_scaled = pd.DataFrame(scaler.transform(val[feature_cols]), columns=feature_cols, index=val.index)
    train_scaled = pd.DataFrame(scaler.transform(train[feature_cols]), columns=feature_cols, index=train.index)

    idx_sample, _ = train_test_split(
        np.arange(len(val_scaled)), train_size=UNIFIED_SAMPLE_SIZE, stratify=y_val, random_state=RANDOM_STATE
    )
    X_unified = val_scaled.iloc[idx_sample]
    print(f"Ortak örneklem: N={UNIFIED_SAMPLE_SIZE} (Faz 2.4 ile AYNI seed/yöntem, YENİ model)")

    # =====================================================================
    # 1) SHAP TreeExplainer
    # =====================================================================
    print(f"\n[1/4] SHAP TreeExplainer ({UNIFIED_SAMPLE_SIZE} satır)...")
    t0 = time.time()
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_unified)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    print(f"  SHAP hesaplandı ({time.time()-t0:.1f}s)")

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_importance = pd.DataFrame({"oznitelik": feature_cols, "mean_abs_shap": mean_abs_shap})
    shap_importance = shap_importance.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    shap_importance["shap_sira"] = np.arange(1, len(shap_importance) + 1)
    shap_importance.to_csv(TABLES_DIR / "phase3_0_shap_importance_final.csv", index=False)
    print(shap_importance.head(15).to_string(index=False))

    gain_importance = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    gain_df = pd.DataFrame({"oznitelik": gain_importance.index, "gain": gain_importance.values})
    gain_df["gain_sira"] = np.arange(1, len(gain_df) + 1)
    gain_df.to_csv(TABLES_DIR / "phase3_0_gain_importance_final.csv", index=False)

    # =====================================================================
    # 2) LIME (AYNI unified örneklem)
    # =====================================================================
    print(f"\n[2/4] LIME ({UNIFIED_SAMPLE_SIZE} örnek)...")
    t0 = time.time()
    lime_explainer = LimeTabularExplainer(
        training_data=train_scaled.values, feature_names=feature_cols, class_names=["Benign", "ARP"],
        mode="classification", random_state=RANDOM_STATE, discretize_continuous=True,
    )
    lime_weight_abs_sums = pd.Series(0.0, index=feature_cols)
    for count, i in enumerate(idx_sample):
        exp = lime_explainer.explain_instance(val_scaled.values[i], model.predict_proba, num_features=39, num_samples=500)
        for feat_desc, weight in exp.as_list():
            matched = [f for f in feature_cols if feat_desc.startswith(f)]
            if matched:
                fname = max(matched, key=len)
                lime_weight_abs_sums[fname] += abs(weight)
        if (count + 1) % 200 == 0:
            print(f"  ...{count+1}/{UNIFIED_SAMPLE_SIZE} ({time.time()-t0:.1f}s)")

    lime_importance = pd.DataFrame({
        "oznitelik": feature_cols, "mean_abs_lime_weight": (lime_weight_abs_sums / UNIFIED_SAMPLE_SIZE).values,
    }).sort_values("mean_abs_lime_weight", ascending=False).reset_index(drop=True)
    lime_importance["lime_sira"] = np.arange(1, len(lime_importance) + 1)
    lime_importance.to_csv(TABLES_DIR / "phase3_0_lime_importance_final.csv", index=False)
    print(f"\n  LIME tamamlandı ({time.time()-t0:.1f}s)")
    print(lime_importance.head(15).to_string(index=False))

    # =====================================================================
    # 3) Örtüşme + ESKİ (el-seçilmiş) konfigürasyonla KIYAS
    # =====================================================================
    print("\n[3/4] Örtüşme ölçümü + eski konfigürasyonla kıyas...")
    merged = shap_importance[["oznitelik", "shap_sira"]].merge(
        gain_df[["oznitelik", "gain_sira"]], on="oznitelik"
    ).merge(lime_importance[["oznitelik", "lime_sira"]], on="oznitelik")
    merged.to_csv(TABLES_DIR / "phase3_0_rank_comparison_final.csv", index=False)

    def top_k_jaccard(df_, rank_a, rank_b, k):
        set_a = set(df_.sort_values(rank_a).head(k)["oznitelik"])
        set_b = set(df_.sort_values(rank_b).head(k)["oznitelik"])
        return len(set_a & set_b) / len(set_a | set_b)

    overlap_rows = []
    for (a, b) in [("shap_sira", "gain_sira"), ("shap_sira", "lime_sira"), ("gain_sira", "lime_sira")]:
        tau, p = kendalltau(merged[a], merged[b])
        jac10 = top_k_jaccard(merged, a, b, 10)
        overlap_rows.append({"karsilastirma": f"{a} vs {b}", "kendall_tau": round(tau, 4),
                              "p_deger": round(p, 4), "top10_jaccard": round(jac10, 4)})
    overlap_df = pd.DataFrame(overlap_rows)
    overlap_df.to_csv(TABLES_DIR / "phase3_0_rank_overlap_final.csv", index=False)
    print(overlap_df.to_string(index=False))

    # ESKİ (el-seçilmiş, Faz 2.4) SHAP sıralamasıyla YENİ (Optuna) SHAP sıralamasının kıyası
    old_shap = pd.read_csv(TABLES_DIR / "phase2_4_shap_importance_unified.csv")
    cmp_shap = old_shap[["oznitelik", "shap_sira"]].rename(columns={"shap_sira": "shap_sira_eski"}).merge(
        shap_importance[["oznitelik", "shap_sira"]].rename(columns={"shap_sira": "shap_sira_yeni"}), on="oznitelik"
    )
    tau_config, p_config = kendalltau(cmp_shap["shap_sira_eski"], cmp_shap["shap_sira_yeni"])
    top10_eski = set(cmp_shap.sort_values("shap_sira_eski").head(10)["oznitelik"])
    top10_yeni = set(cmp_shap.sort_values("shap_sira_yeni").head(10)["oznitelik"])
    jac10_config = len(top10_eski & top10_yeni) / len(top10_eski | top10_yeni)
    cmp_shap.to_csv(TABLES_DIR / "phase3_0_shap_config_sensitivity.csv", index=False)
    print(f"\n=== KONFİGÜRASYON DUYARLILIĞI: eski (el-seçilmiş) vs yeni (Optuna) SHAP sıralaması ===")
    print(f"Kendall tau={tau_config:.4f} (p={p_config:.4f})  Top-10 Jaccard={jac10_config:.4f}")
    print(f"Eski top-10: {sorted(top10_eski)}")
    print(f"Yeni top-10: {sorted(top10_yeni)}")
    if jac10_config >= 0.7:
        print("YORUM: Sıralama konfigürasyona karşı BÜYÜK ÖLÇÜDE DAYANIKLI (yüksek örtüşme).")
    else:
        print("YORUM: Sıralama konfigürasyona DUYARLI görünüyor -- bu kendi başına raporlanacak bir bulgu.")
    pd.Series({"kendall_tau": tau_config, "p_deger": p_config, "top10_jaccard": jac10_config}).to_csv(
        TABLES_DIR / "phase3_0_shap_config_sensitivity_summary.csv", header=["deger"]
    )

    # =====================================================================
    # 4) LIME KARARLILIK ÖLÇÜMÜ (20 seed x 30 örnek)
    # =====================================================================
    print(f"\n[4/4] LIME kararlılık ölçümü ({STABILITY_SEEDS} seed x {STABILITY_INSTANCES} örnek)...")
    t0 = time.time()
    rng = np.random.RandomState(RANDOM_STATE)
    stability_idx = rng.choice(idx_sample, size=STABILITY_INSTANCES, replace=False)
    stability_instances = val_scaled.values[stability_idx]

    def lime_top5_for_seed(seed):
        explainer = LimeTabularExplainer(
            training_data=train_scaled.values, feature_names=feature_cols, class_names=["Benign", "ARP"],
            mode="classification", random_state=seed, discretize_continuous=True,
        )
        top5_sets = []
        for inst in stability_instances:
            exp = explainer.explain_instance(inst, model.predict_proba, num_features=39, num_samples=500)
            weights = []
            for feat_desc, weight in exp.as_list():
                matched = [f for f in feature_cols if feat_desc.startswith(f)]
                if matched:
                    fname = max(matched, key=len)
                    weights.append((fname, abs(weight)))
            weights.sort(key=lambda x: -x[1])
            top5_sets.append(set(f for f, _ in weights[:5]))
        return top5_sets

    all_seed_top5 = []
    for seed in range(STABILITY_SEEDS):
        all_seed_top5.append(lime_top5_for_seed(seed))
        if (seed + 1) % 5 == 0:
            print(f"  ...seed {seed+1}/{STABILITY_SEEDS} ({time.time()-t0:.1f}s)")

    jaccard_per_instance = []
    for inst_i in range(STABILITY_INSTANCES):
        sets_across_seeds = [all_seed_top5[seed][inst_i] for seed in range(STABILITY_SEEDS)]
        pairwise_jaccards = []
        for i in range(STABILITY_SEEDS):
            for j in range(i + 1, STABILITY_SEEDS):
                a, b = sets_across_seeds[i], sets_across_seeds[j]
                jac = len(a & b) / len(a | b) if len(a | b) else 1.0
                pairwise_jaccards.append(jac)
        jaccard_per_instance.append(np.mean(pairwise_jaccards))

    mean_stability = float(np.mean(jaccard_per_instance))
    std_stability = float(np.std(jaccard_per_instance))
    print(f"\n  Ortalama seed-arası Jaccard kararlılığı: {mean_stability:.4f} +/- {std_stability:.4f}")

    pd.DataFrame({"ornek_idx": stability_idx, "jaccard_kararliligi": jaccard_per_instance}).to_csv(
        TABLES_DIR / "phase3_0_lime_stability_final.csv", index=False
    )
    pd.Series({"ortalama_jaccard_kararliligi": mean_stability, "std": std_stability}).to_csv(
        TABLES_DIR / "phase3_0_lime_stability_summary_final.csv", header=["deger"]
    )

    old_summ = pd.read_csv(TABLES_DIR / "phase2_4_lime_stability_summary.csv", index_col=0)
    old_mean = old_summ.loc["ortalama_jaccard_kararliligi", "deger"]
    old_std = old_summ.loc["std", "deger"]
    print(f"\n=== LIME KARARLILIK KIYASI ===")
    print(f"Eski (el-seçilmiş config): {old_mean:.4f} +/- {old_std:.4f}")
    print(f"Yeni (Optuna config):      {mean_stability:.4f} +/- {std_stability:.4f}")
    print(f"Arşivlenmiş referans (N=2000, eski archived): 0.3486 +/- 0.0434")

    print("\nTAMAMLANDI (Faz 3 hazırlık 1/2). Sıradaki: hata analizi (2/2).")


if __name__ == "__main__":
    main()
