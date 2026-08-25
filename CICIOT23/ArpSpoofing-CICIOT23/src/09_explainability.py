"""
Faz 2.4 (Faz 5'in DUZELTILMIS hali) -- SHAP + LIME Aciklanabilirlik Analizi
(LightGBM final model, SADECE validation verisiyle -- test'e hic dokunulmuyor).

NEDEN IKI YONTEM:
 - SHAP TreeExplainer: agac modeller icin EXACT (yaklasiksiz) Shapley degeri
   hesaplar; aksiyomatik temeli var (local accuracy, missingness, consistency).
   Global tutarlilik verir.
 - LIME: TAMAMEN FARKLI matematik -- yerel perturbasyon + agirlikli dogrusal
   vekil model. Model-agnostik.
 - Gerekce: iki BAGIMSIZ yontemin AYNI ozniteliklere isaret etmesi, aciklamanin
   bir yontem artefakti olmadiginin kanitidir. Tek aciklayiciya guvenmek risktir.

DUZELTME (Faz 2.4, onceki calismadan FARK): Faz 5'in ORIJINAL calistirmasi
SHAP'i 5000, LIME'i 300 FARKLI satirda calistirmisti -- bu, "SHAP ve LIME
FARKLI ozniteliklere isaret ediyor" bulgusunun bir kismini YONTEM ARTEFAKTI
(farkli veri alt-kumesi) ile karistirma riski tasir. Kullanicinin acik
talimatiyla: SHAP VE LIME artik AYNI, TEK bir orneklem uzerinde calistiriliyor.

ORNEKLEM BUYUKLUGU SECIMI: N=1000 (hem SHAP hem LIME icin, AYNI 1000 satir).
Gerekce (hesaplama maliyeti vs kararlilik):
 - SHAP TreeExplainer agac yapisi uzerinden POLYNOMIAL-zamanda EXACT hesap
   yapar; maliyeti neredeyse orneklem sayisiyla DOGRUSAL ve cok DUSUK
   (5000 satirda bile saniyeler mertebesinde) -- N=1000'e inmek SHAP icin
   hicbir pratik fayda saglamaz, sadece LIME ile ORTAK bir N secmek icin
   asagi cekilmistir.
 - LIME'in maliyeti ORNEKLEM x PERTURBASYON (num_samples=500/ornek) ile
   DOGRUSAL artar ve bu calismada ASIL darbogaz LIME'dir. Arsivlenmis bir
   on-kontrolde (bkz. archive/src/26_gapB_lime_robust.py, artik kapsam
   disi ama BULGUSU burada KANIT olarak kullaniliyor) LIME 300 orneklemden
   2000 orneklemebuyutuldugunde UST-5 SIRALAMASI DEGISMEDI (SSH yine 1.
   sirada kaldi) -- yani orneklem sayisini artirmak LIME'in KARARSIZLIGINI
   COZMUYOR, cunku o kararsizlik zaten AYRI bir olcumle (bkz. asagida
   STABILITY blogu) SEED-ARASI varyansa baglanmis durumda, orneklem
   sayisina degil. Bu bulgu N=1000'in (300'den ~3x buyuk, YETERLI bir
   guvenlik marji) 5000'e cikmadan da AGGREGATE siralama icin YETERLI
   olacagini gosteriyor.
 - SONUC: N=1000, SHAP icin fazlasiyla yeterli hassasiyeti korurken LIME
   icin hesaplama maliyetini (300'e kiyasla ~3.3x, 5000'e kiyasla ~5x DAHA
   AZ) makul tutan bir orta nokta olarak SECILDI. AYNI 1000 satir HER IKI
   yontemde de aciklanarak, olasi bir "SHAP-LIME farkliligi" bulgusunun bir
   veri-alt-kumesi artefakti degil, GERCEK bir yontemsel fark oldugu
   garanti altina alinir.

LIME KARARLILIK OLCUMU (yontem KORUNDU, sadece orneklem N=1000'e baglandi):
 20 farkli seed ile, unified-N=1000 orneminin AYNI 30 satirlik alt-kumesi
 icin LIME tekrar tekrar calistirilir; ust-5 oznitelik kumesinin
 seedler-arasi ORTALAMA ikili Jaccard benzerligi raporlanir. Bu, "LIME
 kararsiz" iddiasini VARSAYIM olmaktan cikarip OLCUME donusturur (bkz.
 archive/docs/phase_B_report.md B.4 -- orijinal 300-orneklemli kosuda
 0.3486 +/- 0.0434 bulunmustu; burada AYNI olcum unified-N uzerinde
 TEKRARLANIYOR).

MATEMATIK -- JACCARD BENZERLIGI: iki kume A, B icin J(A,B) = |A ∩ B| / |A ∪ B|
(kesisimin birlesime orani), [0,1] araliginda; J=1 iki kume TAMAMEN AYNI,
J=0 hic ORTAK ELEMAN yok. Burada A, B = iki farkli seed'in ayni ornek icin
urettigi "ust-5 oznitelik" kumeleridir.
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

UNIFIED_SAMPLE_SIZE = 1000  # HEM SHAP HEM LIME icin AYNI N (bkz. yukaridaki gerekce)
STABILITY_INSTANCES = 30
STABILITY_SEEDS = 20


def main():
    print("Model ve scaler yukleniyor...")
    model = joblib.load(MODELS_DIR / "LightGBM.joblib")
    scaler = joblib.load(MODELS_DIR / "robust_scaler.joblib")

    train, val, test, feature_cols = load_splits()
    y_val = val["binary_label"].values
    val_scaled = pd.DataFrame(scaler.transform(val[feature_cols]), columns=feature_cols, index=val.index)
    train_scaled = pd.DataFrame(scaler.transform(train[feature_cols]), columns=feature_cols, index=train.index)

    # --- TEK, ORTAK, STRATIFIED orneklem: hem SHAP hem LIME BUNU kullanir ---
    idx_sample, _ = train_test_split(
        np.arange(len(val_scaled)), train_size=UNIFIED_SAMPLE_SIZE, stratify=y_val, random_state=RANDOM_STATE
    )
    X_unified = val_scaled.iloc[idx_sample]
    y_unified = y_val[idx_sample]
    print(f"Ortak orneklem: N={UNIFIED_SAMPLE_SIZE} (stratified, HEM SHAP HEM LIME AYNI satirlari kullanir)")

    # =====================================================================
    # 1) SHAP TreeExplainer
    # =====================================================================
    print(f"\n[1/4] SHAP TreeExplainer ({UNIFIED_SAMPLE_SIZE} satir)...")
    t0 = time.time()
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_unified)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    print(f"  SHAP hesaplandi ({time.time()-t0:.1f}s)")

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_importance = pd.DataFrame({"oznitelik": feature_cols, "mean_abs_shap": mean_abs_shap})
    shap_importance = shap_importance.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    shap_importance["shap_sira"] = np.arange(1, len(shap_importance) + 1)
    shap_importance.to_csv(TABLES_DIR / "phase2_4_shap_importance_unified.csv", index=False)
    print(shap_importance.head(15).to_string(index=False))

    gain_importance = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    gain_df = pd.DataFrame({"oznitelik": gain_importance.index, "gain": gain_importance.values})
    gain_df["gain_sira"] = np.arange(1, len(gain_df) + 1)
    gain_df.to_csv(TABLES_DIR / "phase2_4_gain_importance.csv", index=False)

    print("\n  SHAP gorselleri uretiliyor...")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_style import apply_style
    apply_style()

    plt.figure(figsize=(9, 8))
    shap.summary_plot(shap_values, X_unified, feature_names=feature_cols, show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "phase2_4_01_shap_summary_beeswarm.png", dpi=150)
    plt.close()

    top2 = shap_importance["oznitelik"].head(2).tolist()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, feat in zip(axes, top2):
        shap.dependence_plot(feat, shap_values, X_unified, feature_names=feature_cols, ax=ax, show=False)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "phase2_4_02_shap_dependence_top2.png", dpi=150)
    plt.close()

    # =====================================================================
    # 2) LIME (AYNI unified orneklem)
    # =====================================================================
    print(f"\n[2/4] LIME ({UNIFIED_SAMPLE_SIZE} ornek, SHAP ile AYNI satirlar)...")
    t0 = time.time()
    lime_explainer = LimeTabularExplainer(
        training_data=train_scaled.values,
        feature_names=feature_cols,
        class_names=["Benign", "ARP"],
        mode="classification",
        random_state=RANDOM_STATE,
        discretize_continuous=True,
    )

    lime_weight_abs_sums = pd.Series(0.0, index=feature_cols)
    for count, i in enumerate(idx_sample):
        exp = lime_explainer.explain_instance(
            val_scaled.values[i], model.predict_proba, num_features=39, num_samples=500
        )
        for feat_desc, weight in exp.as_list():
            matched = [f for f in feature_cols if feat_desc.startswith(f)]
            if matched:
                fname = max(matched, key=len)
                lime_weight_abs_sums[fname] += abs(weight)
        if (count + 1) % 100 == 0:
            print(f"  ...{count+1}/{UNIFIED_SAMPLE_SIZE} ({time.time()-t0:.1f}s)")

    lime_importance = pd.DataFrame({
        "oznitelik": feature_cols,
        "mean_abs_lime_weight": (lime_weight_abs_sums / UNIFIED_SAMPLE_SIZE).values,
    }).sort_values("mean_abs_lime_weight", ascending=False).reset_index(drop=True)
    lime_importance["lime_sira"] = np.arange(1, len(lime_importance) + 1)
    lime_importance.to_csv(TABLES_DIR / "phase2_4_lime_importance_unified.csv", index=False)
    print(f"\n  LIME tamamlandi ({time.time()-t0:.1f}s)")
    print(lime_importance.head(15).to_string(index=False))

    # =====================================================================
    # 3) ORTUSME OLCUMU: SHAP vs LIME vs Gain (AYNI N uzerinde, artik ADIL)
    # =====================================================================
    print("\n[3/4] Ortusme olcumu (Kendall's tau + top-k Jaccard)...")
    merged = shap_importance[["oznitelik", "shap_sira"]].merge(
        gain_df[["oznitelik", "gain_sira"]], on="oznitelik"
    ).merge(lime_importance[["oznitelik", "lime_sira"]], on="oznitelik")
    merged.to_csv(TABLES_DIR / "phase2_4_rank_comparison_unified.csv", index=False)

    def top_k_jaccard(rank_a, rank_b, k):
        set_a = set(merged.sort_values(rank_a).head(k)["oznitelik"])
        set_b = set(merged.sort_values(rank_b).head(k)["oznitelik"])
        return len(set_a & set_b) / len(set_a | set_b)

    overlap_rows = []
    for (a, b) in [("shap_sira", "gain_sira"), ("shap_sira", "lime_sira"), ("gain_sira", "lime_sira")]:
        tau, p = kendalltau(merged[a], merged[b])
        jac10 = top_k_jaccard(a, b, 10)
        overlap_rows.append({"karsilastirma": f"{a} vs {b}", "kendall_tau": round(tau, 4),
                              "p_deger": round(p, 4), "top10_jaccard": round(jac10, 4)})
    overlap_df = pd.DataFrame(overlap_rows)
    overlap_df.to_csv(TABLES_DIR / "phase2_4_rank_overlap_unified.csv", index=False)
    print(overlap_df.to_string(index=False))

    # Eski (Faz 5, farkli-N) sonucla kiyasla -- bu N'in kendisinin mi yoksa
    # gercek bir yontem farkinin mi rol oynadigini gostermek icin
    old_overlap_path = TABLES_DIR / "phase5_rank_overlap.csv"
    if old_overlap_path.exists():
        old_overlap = pd.read_csv(old_overlap_path)
        print("\n  --- Eski (SHAP N=5000, LIME N=300, FARKLI satirlar) vs Yeni (AYNI N=1000) ---")
        print(old_overlap.to_string(index=False))

    # =====================================================================
    # 4) LIME KARARLILIK OLCUMU (20 seed x 30 ornek, unified orneklemin alt-kumesi)
    # =====================================================================
    print(f"\n[4/4] LIME kararlilik olcumu ({STABILITY_SEEDS} seed x {STABILITY_INSTANCES} ornek)...")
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
    print(f"\n  Ortalama seed-arasi Jaccard kararliligi: {mean_stability:.4f} +/- {std_stability:.4f}")

    pd.DataFrame({"ornek_idx": stability_idx, "jaccard_kararliligi": jaccard_per_instance}).to_csv(
        TABLES_DIR / "phase2_4_lime_stability.csv", index=False
    )
    pd.Series({"ortalama_jaccard_kararliligi": mean_stability, "std": std_stability}).to_csv(
        TABLES_DIR / "phase2_4_lime_stability_summary.csv", header=["deger"]
    )

    print("\nTAMAMLANDI. Hata analizi icin src/10_error_analysis.py (zaten calistirildi -- Faz 2.3).")


if __name__ == "__main__":
    main()
