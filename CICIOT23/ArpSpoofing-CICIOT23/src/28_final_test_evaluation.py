"""
Faz 3 -- TEST SETININ IKINCI VE FINAL DEGERLENDIRMESI. Bu scriptten SONRA
test setine BIR DAHA DOKUNULMAYACAK (kullanici onayi + teyidi).

Kapsam (kullanici talimati, 4 madde):
 1. Yeni final model (Optuna config LightGBM) icin TUM metrikler + bootstrap
    %95 GA (F1, Precision, Recall, PR-AUC, ROC-AUC, FPR); diger 5 modelle
    ESLESTIRILMIS bootstrap farklari; iki test degerlendirmesinin (ilk:
    el-secilmis, ikinci/birincil: Optuna) karsilastirma tablosu;
    validation-test sapmasi HER IKI degerlendirme icin; egitim suresi/model
    boyutu/cikarim gecikmesi (cift ayakli secim gerekcesi icin).

NOT: Diger 5 model (LR, RF, XGBoost, CatBoost, MLP) DEGISMEDI -- sadece
LightGBM'in konfigurasyonu degisti. Bu 5 model icin test tahminleri Faz
2.1'de zaten uretilmisti (Altin Kural #6 -- yeniden hesaplanmiyor); SADECE
LightGBM_final YENIDEN test edilip TUMU birlikte eslestirilmis bootstrap'a
sokuluyor (aynı 1000 indeks seti, ayni random_state=42 -- Faz 2.1 ile
BIREBIR ayni protokol, boylece iki test turunun sonuclari da metodolojik
olarak karsilastirilabilir).
"""
from pathlib import Path
import time

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import (f1_score, precision_score, recall_score, roc_auc_score,
                              average_precision_score, confusion_matrix)

from pipeline import load_splits, RANDOM_STATE

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"
MODELS_DIR = ROOT / "results" / "models"

N_BOOTSTRAP = 1000
OTHER_MODELS = ["LogisticRegression", "RandomForest", "XGBoost", "CatBoost", "MLP"]


def main():
    print("=== FAZ 3: TEST SETİNİN İKİNCİ VE FİNAL DEĞERLENDİRMESİ ===")
    print("(Bu değerlendirmeden SONRA test setine BİR DAHA DOKUNULMAYACAK.)\n")

    comp = pd.read_csv(TABLES_DIR / "phase4_model_comparison.csv")
    train, val, test, feature_cols = load_splits()
    y_test = test["binary_label"].values
    y_val = val["binary_label"].values
    n = len(y_test)
    print(f"Test seti boyutu: {n:,} satır\n")

    # --- 1) Her model için test tahmini (TEK sefer) ---
    preds, probas, point_f1 = {}, {}, {}
    train_secs, model_mb, latency_ms = {}, {}, {}

    # Diğer 5 model: değişmedi (el-seçilmiş, Faz 4)
    for name in OTHER_MODELS:
        model = joblib.load(MODELS_DIR / f"{name}.joblib")
        scaler = joblib.load(MODELS_DIR / "robust_scaler.joblib")
        threshold = comp.loc[comp["model"] == name, "esik"].values[0]
        test_scaled = pd.DataFrame(scaler.transform(test[feature_cols]), columns=feature_cols, index=test.index)
        proba = model.predict_proba(test_scaled)[:, 1]
        preds[name] = (proba >= threshold).astype(int)
        probas[name] = proba
        point_f1[name] = f1_score(y_test, preds[name])
        train_secs[name] = comp.loc[comp["model"] == name, "egitim_sn"].values[0]
        model_mb[name] = comp.loc[comp["model"] == name, "model_boyutu_mb"].values[0]
        latency_ms[name] = comp.loc[comp["model"] == name, "gecikme_ms_1000satir"].values[0]
        print(f"  {name} (el-seçilmiş, değişmedi): test F1={point_f1[name]:.4f}")

    # LightGBM_final (Optuna config) -- YENİ, İKİNCİ test dokunuşu
    model_final = joblib.load(MODELS_DIR / "LightGBM_final.joblib")
    scaler_final = joblib.load(MODELS_DIR / "robust_scaler_final.joblib")
    final_info = pd.read_csv(TABLES_DIR / "phase3_final_model_info.csv", index_col=0)
    threshold_final = float(final_info.loc["esik", "deger"])
    test_scaled_final = pd.DataFrame(scaler_final.transform(test[feature_cols]), columns=feature_cols, index=test.index)

    t0 = time.time()
    proba_final = model_final.predict_proba(test_scaled_final)[:, 1]
    # Çıkarım gecikmesi: 1000 satırlık alt-örneklem üzerinde ölç
    sample_1000 = test_scaled_final.iloc[:1000]
    t_lat0 = time.time()
    _ = model_final.predict_proba(sample_1000)[:, 1]
    latency_final = (time.time() - t_lat0) * 1000  # ms/1000 satır

    preds["LightGBM"] = (proba_final >= threshold_final).astype(int)
    probas["LightGBM"] = proba_final
    point_f1["LightGBM"] = f1_score(y_test, preds["LightGBM"])
    train_secs["LightGBM"] = 7.06  # phase2_2_final_hp_table.csv (tam veri yeniden-eğitim süresi)
    model_mb["LightGBM"] = 6.245
    latency_ms["LightGBM"] = latency_final
    print(f"  LightGBM_final (Optuna, İKİNCİ/FİNAL dokunuş): test F1={point_f1['LightGBM']:.4f} "
          f"eşik={threshold_final:.4f} (gecikme={latency_final:.2f}ms/1000satır)")

    MODEL_NAMES = ["LightGBM", "XGBoost", "RandomForest", "CatBoost", "MLP", "LogisticRegression"]

    # =====================================================================
    # 2) Eşleştirilmiş bootstrap: 6 metrik x 6 model (AYNI 1000 indeks seti, Faz 2.1 ile BİREBİR protokol)
    # =====================================================================
    print(f"\n{N_BOOTSTRAP} bootstrap yeniden örneklemesi (F1, Precision, Recall, PR-AUC, ROC-AUC, FPR)...")
    rng = np.random.RandomState(RANDOM_STATE)
    metrics_fns = {
        "f1": lambda yt, yp, pr: f1_score(yt, yp, zero_division=0),
        "precision": lambda yt, yp, pr: precision_score(yt, yp, zero_division=0),
        "recall": lambda yt, yp, pr: recall_score(yt, yp, zero_division=0),
        "pr_auc": lambda yt, yp, pr: average_precision_score(yt, pr) if len(np.unique(yt)) > 1 else np.nan,
        "roc_auc": lambda yt, yp, pr: roc_auc_score(yt, pr) if len(np.unique(yt)) > 1 else np.nan,
        "fpr": lambda yt, yp, pr: (confusion_matrix(yt, yp, labels=[0, 1]).ravel()[1] /
                                    max(1, confusion_matrix(yt, yp, labels=[0, 1]).ravel()[:2].sum())),
    }
    boot_vals = {m: {name: np.empty(N_BOOTSTRAP) for name in MODEL_NAMES} for m in metrics_fns}

    for b in range(N_BOOTSTRAP):
        idx = rng.randint(0, n, size=n)
        y_b = y_test[idx]
        for name in MODEL_NAMES:
            pred_b = preds[name][idx]
            proba_b = probas[name][idx]
            for mname, fn in metrics_fns.items():
                boot_vals[mname][name][b] = fn(y_b, pred_b, proba_b)

    per_model_rows = []
    for name in MODEL_NAMES:
        row = {"model": name}
        for mname in metrics_fns:
            vals = boot_vals[mname][name]
            vals = vals[~np.isnan(vals)]
            lo, hi = np.percentile(vals, [2.5, 97.5])
            row[f"{mname}_nokta"] = round(float(vals.mean()), 4)
            row[f"{mname}_ga_alt"] = round(float(lo), 4)
            row[f"{mname}_ga_ust"] = round(float(hi), 4)
        row["egitim_sn"] = train_secs[name]
        row["model_boyutu_mb"] = model_mb[name]
        row["gecikme_ms_1000satir"] = round(latency_ms[name], 3)
        per_model_rows.append(row)
    per_model_df = pd.DataFrame(per_model_rows)
    per_model_df.to_csv(TABLES_DIR / "phase3_final_test_full_metrics.csv", index=False)
    print("\n=== TAM METRİK TABLOSU (final test, 6 model) ===")
    print(per_model_df[["model", "f1_nokta", "f1_ga_alt", "f1_ga_ust", "precision_nokta", "recall_nokta",
                         "pr_auc_nokta", "roc_auc_nokta", "fpr_nokta", "egitim_sn", "model_boyutu_mb",
                         "gecikme_ms_1000satir"]].to_string(index=False))

    # --- Eşleştirilmiş LightGBM(final) vs diğer 5 model farkları (TÜM metrikler) ---
    print("\n=== EŞLEŞTİRİLMİŞ FARK GA'LARI: LightGBM(final) vs diğer 5 model ===")
    pair_rows = []
    for other in OTHER_MODELS:
        for mname in metrics_fns:
            diff = boot_vals[mname]["LightGBM"] - boot_vals[mname][other]
            diff = diff[~np.isnan(diff)]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            excludes_zero = (lo > 0) or (hi < 0)
            pair_rows.append({
                "karsilastirma": f"LightGBM vs {other}", "metrik": mname,
                "fark_nokta": round(float(diff.mean()), 4),
                "fark_ga_alt": round(float(lo), 4), "fark_ga_ust": round(float(hi), 4),
                "sifiri_disliyor_mu": excludes_zero,
            })
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(TABLES_DIR / "phase3_final_test_pairwise_diffs.csv", index=False)
    print(pair_df[pair_df.metrik == "f1"].to_string(index=False))
    print("\n(Tüm metrikler için tam tablo: phase3_final_test_pairwise_diffs.csv)")

    # =====================================================================
    # 3) İKİ TEST DEĞERLENDİRMESİ KIYASI (ilk: el-seçilmiş, ikinci: Optuna)
    # =====================================================================
    print("\n=== İKİ TEST DEĞERLENDİRMESİ KIYASI (LightGBM) ===")
    first_eval = pd.read_csv(TABLES_DIR / "phase2_1_bootstrap_ci_per_model.csv")
    first_lgbm = first_eval[first_eval.model == "LightGBM"].iloc[0]
    second_lgbm = per_model_df[per_model_df.model == "LightGBM"].iloc[0]

    # Faz 4'teki (el-seçilmiş) validation F1
    first_val_f1 = comp.loc[comp["model"] == "LightGBM", "f1"].values[0]
    second_val_f1 = float(final_info.loc["val_f1", "deger"])

    two_eval_df = pd.DataFrame([
        {"degerlendirme": "1. (el-seçilmiş, ön-risk-değerlendirmesi)", "val_f1": first_val_f1,
         "test_f1_nokta": first_lgbm["f1_nokta_tahmini"], "test_ga_alt": first_lgbm["f1_ga_alt"],
         "test_ga_ust": first_lgbm["f1_ga_ust"], "val_test_fark": round(first_lgbm["f1_nokta_tahmini"] - first_val_f1, 4)},
        {"degerlendirme": "2. (Optuna, FİNAL/birincil)", "val_f1": second_val_f1,
         "test_f1_nokta": second_lgbm["f1_nokta"], "test_ga_alt": second_lgbm["f1_ga_alt"],
         "test_ga_ust": second_lgbm["f1_ga_ust"], "val_test_fark": round(second_lgbm["f1_nokta"] - second_val_f1, 4)},
    ])
    two_eval_df.to_csv(TABLES_DIR / "phase3_two_test_evaluations_comparison.csv", index=False)
    print(two_eval_df.to_string(index=False))

    for _, row in two_eval_df.iterrows():
        sapma = abs(row["val_test_fark"])
        yorum = "beklenen küçüklükte (aşırı uyum işareti yok)" if sapma < 0.005 else "DİKKAT: beklenenden büyük, ayrıca yorumlanmalı"
        print(f"  {row['degerlendirme']}: val-test sapması={row['val_test_fark']:+.4f} -> {yorum}")

    print("\nTAMAMLANDI. TEST SETİNE BUNDAN SONRA DOKUNULMAYACAK.")


if __name__ == "__main__":
    main()
