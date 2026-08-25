"""
Faz 3 DUZELTME -- test setinin ILK yurutulmesinde (28_final_test_evaluation.py)
bir ASIMETRI vardi: LightGBM Optuna/fair-HP konfigurasyonuyla test edildi,
ama XGBoost/CatBoost/RandomForest YANLISLIKLA eski el-secilmis (Faz 4)
konfigurasyonlariyla test edildi -- oysa BU UCU DE Faz 2.2'nin ESIT-BUTCELI
aramasindan KENDI en iyi konfigurasyonlarini zaten almisti
(results/models/{XGBoost,CatBoost,RandomForest}_fair_hp.joblib +
phase2_2_fair_hp_search_results.csv). Bu script HATAYI DUZELTIR: 4 agac-
topluluk modelinin (LightGBM, XGBoost, CatBoost, RandomForest) HEPSI kendi
adil-arama konfigurasyonuyla test edilir. LR ve MLP DEGISMEDI -- onlar
Faz 2.2'nin adil aramasina HIC dahil edilmemisti (kapsam disi), bu yuzden
el-secilmis (Faz 4) konfigurasyonlarinda kalmalari ASIMETRI DEGIL, doğru.

BU, TEST SETINE YENI BIR DOKUNUS DEGIL -- kullanicinin acik onayiyla, ONCEKI
dokunusun EKSIK/HATALI kismini TAMAMLIYOR (final konfigurasyonlar zaten
train/validation'da sabitlenmisti, test'e SADECE degerlendirme icin
BAKILIYOR, karar test sonucuna gore verilmedi).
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
MODELS_DIR = ROOT / "results" / "models"

N_BOOTSTRAP = 1000
FAIR_HP_MODELS = ["LightGBM", "XGBoost", "CatBoost", "RandomForest"]  # Faz 2.2 adil aramasina dahil
UNCHANGED_MODELS = ["MLP", "LogisticRegression"]  # Faz 2.2 kapsami DISINDA, el-secilmis KALIYOR


def main():
    print("=== FAZ 3 DÜZELTME: SİMETRİK final test değerlendirmesi ===")
    print("(4 ağaç-topluluk modeli KENDİ adil-arama konfigürasyonuyla; LR/MLP değişmedi)\n")

    comp = pd.read_csv(TABLES_DIR / "phase4_model_comparison.csv")
    fair_hp = pd.read_csv(TABLES_DIR / "phase2_2_fair_hp_search_results.csv")
    train, val, test, feature_cols = load_splits()
    y_test = test["binary_label"].values
    n = len(y_test)
    print(f"Test seti boyutu: {n:,} satır\n")

    preds, probas, train_secs, model_mb, latency_ms = {}, {}, {}, {}, {}

    # --- 4 ağaç-topluluk modeli: KENDİ fair-HP konfigürasyonu (ortak fair-HP scaler) ---
    scaler_fair = joblib.load(MODELS_DIR / "robust_scaler_fair_hp.joblib")
    test_scaled_fair = pd.DataFrame(scaler_fair.transform(test[feature_cols]), columns=feature_cols, index=test.index)
    for name in FAIR_HP_MODELS:
        model = joblib.load(MODELS_DIR / f"{name}_fair_hp.joblib")
        threshold = fair_hp.loc[fair_hp["model"] == name, "esik"].values[0]
        proba = model.predict_proba(test_scaled_fair)[:, 1]
        sample_1000 = test_scaled_fair.iloc[:1000]
        t_lat0 = time.time()
        _ = model.predict_proba(sample_1000)[:, 1]
        latency_ms[name] = (time.time() - t_lat0) * 1000
        preds[name] = (proba >= threshold).astype(int)
        probas[name] = proba
        train_secs[name] = fair_hp.loc[fair_hp["model"] == name, "egitim_sn"].values[0]
        model_mb[name] = fair_hp.loc[fair_hp["model"] == name, "model_boyutu_mb"].values[0]
        f1 = f1_score(y_test, preds[name])
        print(f"  {name} (fair-HP/Optuna): test F1={f1:.4f} eşik={threshold:.4f}")

    # --- LR, MLP: DEĞİŞMEDİ, el-seçilmiş (Faz 4) ---
    scaler_old = joblib.load(MODELS_DIR / "robust_scaler.joblib")
    test_scaled_old = pd.DataFrame(scaler_old.transform(test[feature_cols]), columns=feature_cols, index=test.index)
    for name in UNCHANGED_MODELS:
        model = joblib.load(MODELS_DIR / f"{name}.joblib")
        threshold = comp.loc[comp["model"] == name, "esik"].values[0]
        proba = model.predict_proba(test_scaled_old)[:, 1]
        preds[name] = (proba >= threshold).astype(int)
        probas[name] = proba
        train_secs[name] = comp.loc[comp["model"] == name, "egitim_sn"].values[0]
        model_mb[name] = comp.loc[comp["model"] == name, "model_boyutu_mb"].values[0]
        latency_ms[name] = comp.loc[comp["model"] == name, "gecikme_ms_1000satir"].values[0]
        f1 = f1_score(y_test, preds[name])
        print(f"  {name} (el-seçilmiş, kapsam dışı -- değişmedi): test F1={f1:.4f}")

    MODEL_NAMES = ["LightGBM", "XGBoost", "RandomForest", "CatBoost", "MLP", "LogisticRegression"]

    # =====================================================================
    # Eşleştirilmiş bootstrap (Faz 2.1 ile BİREBİR protokol)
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
        row["fair_hp_arama_dahil_mi"] = name in FAIR_HP_MODELS
        per_model_rows.append(row)
    per_model_df = pd.DataFrame(per_model_rows)
    per_model_df.to_csv(TABLES_DIR / "phase3_final_test_full_metrics.csv", index=False)
    print("\n=== TAM METRİK TABLOSU (final test, SİMETRİK, 6 model) ===")
    print(per_model_df[["model", "f1_nokta", "f1_ga_alt", "f1_ga_ust", "fair_hp_arama_dahil_mi",
                         "egitim_sn", "model_boyutu_mb", "gecikme_ms_1000satir"]].to_string(index=False))

    # --- Eşleştirilmiş LightGBM vs diğer 5 model farkları ---
    print("\n=== EŞLEŞTİRİLMİŞ FARK GA'LARI: LightGBM(final) vs diğer 5 model (SİMETRİK) ===")
    pair_rows = []
    for other in ["LogisticRegression", "RandomForest", "XGBoost", "CatBoost", "MLP"]:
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

    # --- Validation'daki farkla (adil arama, Faz 2.2) kıyas ---
    print("\n=== VALIDATION vs TEST: fark büyüklüğü kıyası (LightGBM vs XGBoost, HER İKİSİ fair-HP) ===")
    val_f1_lgbm = fair_hp.loc[fair_hp.model == "LightGBM", "val_f1"].values[0]
    val_f1_xgb = fair_hp.loc[fair_hp.model == "XGBoost", "val_f1"].values[0]
    val_diff = val_f1_lgbm - val_f1_xgb
    test_diff_row = pair_df[(pair_df.karsilastirma == "LightGBM vs XGBoost") & (pair_df.metrik == "f1")].iloc[0]
    print(f"Validation fark (LightGBM-XGBoost): {val_diff:+.4f}")
    print(f"Test fark (LightGBM-XGBoost, bootstrap nokta): {test_diff_row['fark_nokta']:+.4f} "
          f"GA=[{test_diff_row['fark_ga_alt']:+.4f},{test_diff_row['fark_ga_ust']:+.4f}]")
    print(f"Oran (test/validation): {test_diff_row['fark_nokta']/val_diff:.2f}x")
    pd.Series({
        "val_diff": val_diff, "test_diff_point": test_diff_row["fark_nokta"],
        "test_diff_ga_alt": test_diff_row["fark_ga_alt"], "test_diff_ga_ust": test_diff_row["fark_ga_ust"],
        "oran": test_diff_row["fark_nokta"] / val_diff,
    }).to_csv(TABLES_DIR / "phase3_val_test_diff_comparison.csv", header=["deger"])

    print("\nTAMAMLANDI (asimetri düzeltmesi). TEST SETİNE BUNDAN SONRA DOKUNULMAYACAK.")


if __name__ == "__main__":
    main()
