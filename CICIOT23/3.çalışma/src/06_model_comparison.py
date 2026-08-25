"""
Faz 4: Model karsilastirmasi.

Kurallar:
 - Hepsi AYNI veri (train.csv), AYNI on isleme (RobustScaler, Faz 3), AYNI
   oznitelik kumesi (39, Faz 2) ile egitilir.
 - Hiperparametre aramasi: her modele ESIT butce (5 aday konfigurasyon),
   train'de egitilip validation'da F1@0.5 ile secilir (test'e dokunulmaz).
 - Karar esigi: secilen en iyi konfigurasyon icin validation'da F1-optimal
   esik AYRICA aranir (model-ozel kalibrasyon farkli olabilir).
 - Model ailesi kapsami: LR (dogrusal taban), RF (bagging), XGBoost
   (derinlik-oncelikli boosting), LightGBM (yaprak-oncelikli boosting),
   CatBoost (ordered boosting/farkli regularizasyon), MLP (tablo veride
   derin ogrenmenin agaclari gecip gecemedigi sorusuna kanit).
"""
import time
import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (f1_score, precision_score, recall_score, roc_auc_score,
                              average_precision_score, confusion_matrix, precision_recall_curve,
                              roc_curve)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from pipeline import load_splits, fit_transform_scaler, RANDOM_STATE

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"
MODELS_DIR = ROOT / "results" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

N_BUDGET = 5  # her modele esit HP arama butcesi

HP_GRIDS = {
    "LogisticRegression": [
        {"C": c} for c in [0.01, 0.1, 1, 10, 100]
    ],
    "RandomForest": [
        {"n_estimators": 100, "max_depth": 10},
        {"n_estimators": 150, "max_depth": 15},
        {"n_estimators": 200, "max_depth": 20},
        {"n_estimators": 200, "max_depth": None},
        {"n_estimators": 300, "max_depth": 25},
    ],
    "XGBoost": [
        {"max_depth": 3, "learning_rate": 0.1, "n_estimators": 200},
        {"max_depth": 5, "learning_rate": 0.1, "n_estimators": 200},
        {"max_depth": 5, "learning_rate": 0.05, "n_estimators": 400},
        {"max_depth": 7, "learning_rate": 0.05, "n_estimators": 400},
        {"max_depth": 7, "learning_rate": 0.1, "n_estimators": 300},
    ],
    "LightGBM": [
        {"num_leaves": 31, "learning_rate": 0.1, "n_estimators": 200},
        {"num_leaves": 63, "learning_rate": 0.05, "n_estimators": 400},
        {"num_leaves": 63, "learning_rate": 0.1, "n_estimators": 300},
        {"num_leaves": 127, "learning_rate": 0.05, "n_estimators": 400},
        {"num_leaves": 127, "learning_rate": 0.1, "n_estimators": 200},
    ],
    "CatBoost": [
        {"depth": 4, "learning_rate": 0.1, "iterations": 200},
        {"depth": 6, "learning_rate": 0.1, "iterations": 300},
        {"depth": 6, "learning_rate": 0.05, "iterations": 400},
        {"depth": 8, "learning_rate": 0.05, "iterations": 300},
        {"depth": 8, "learning_rate": 0.1, "iterations": 200},
    ],
    "MLP": [
        {"hidden_layer_sizes": (32,)},
        {"hidden_layer_sizes": (64,)},
        {"hidden_layer_sizes": (64, 32)},
        {"hidden_layer_sizes": (128, 64)},
        {"hidden_layer_sizes": (64, 32, 16)},
    ],
}


def build_model(name, params):
    if name == "LogisticRegression":
        return LogisticRegression(max_iter=2000, random_state=RANDOM_STATE, **params)
    if name == "RandomForest":
        return RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, class_weight=None, **params)
    if name == "XGBoost":
        return XGBClassifier(tree_method="hist", random_state=RANDOM_STATE, n_jobs=-1,
                              eval_metric="logloss", **params)
    if name == "LightGBM":
        return LGBMClassifier(random_state=RANDOM_STATE, n_jobs=-1, verbosity=-1, **params)
    if name == "CatBoost":
        return CatBoostClassifier(random_state=RANDOM_STATE, verbose=0, **params)
    if name == "MLP":
        return MLPClassifier(solver="adam", max_iter=150, early_stopping=True,
                              random_state=RANDOM_STATE, **params)
    raise ValueError(name)


def evaluate_at_threshold(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "f1": f1_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "fpr": fp / (fp + tn),
    }


def main():
    print("Veri yukleniyor ve RobustScaler fit ediliyor (train)...")
    train, val, _test, feature_cols = load_splits()
    # NOT: test seti Altin Kural #3 geregi burada FIT/TRANSFORM bile edilmez --
    # sadece load_splits()'in dondurdugu bir degisken olarak (kullanilmadan)
    # tutulur; Faz 7'ye kadar hicbir islenme/degerlendirme gormez.
    scaler, (train_s, val_s) = fit_transform_scaler(train, val, feature_cols=feature_cols)
    y_train = train["binary_label"].values
    y_val = val["binary_label"].values

    joblib.dump(scaler, MODELS_DIR / "robust_scaler.joblib")

    all_results = []
    roc_pr_data = {}

    for model_name, grid in HP_GRIDS.items():
        print(f"\n=== {model_name}: {N_BUDGET} konfigurasyon aranıyor ===")
        best = None
        for i, params in enumerate(grid):
            t0 = time.time()
            model = build_model(model_name, params)
            model.fit(train_s, y_train)
            fit_time = time.time() - t0
            proba = model.predict_proba(val_s)[:, 1]
            f1_at_05 = f1_score(y_val, (proba >= 0.5).astype(int))
            print(f"  [{i+1}/{N_BUDGET}] {params} -> F1@0.5={f1_at_05:.4f} ({fit_time:.1f}s)")
            if best is None or f1_at_05 > best["f1_at_05"]:
                best = {"params": params, "model": model, "proba": proba, "f1_at_05": f1_at_05, "fit_time": fit_time}

        print(f"  En iyi konfig: {best['params']} (F1@0.5={best['f1_at_05']:.4f})")

        # F1-optimal esik (model-ozel, validation)
        prec, rec, thresholds = precision_recall_curve(y_val, best["proba"])
        f1s = 2 * prec * rec / (prec + rec + 1e-12)
        best_idx = int(np.argmax(f1s[:-1]))
        opt_threshold = float(thresholds[best_idx])

        final_metrics = evaluate_at_threshold(y_val, best["proba"], opt_threshold)

        # Model boyutu
        model_path = MODELS_DIR / f"{model_name}.joblib"
        joblib.dump(best["model"], model_path)
        size_mb = model_path.stat().st_size / (1024 * 1024)

        # Cikarim gecikmesi (1000 satirlik grup medyan, 20 tekrar)
        batch = val_s.iloc[:1000]
        latencies = []
        for _ in range(20):
            t0 = time.time()
            best["model"].predict_proba(batch)
            latencies.append((time.time() - t0) * 1000)  # ms
        latency_ms_per_1000 = float(np.median(latencies))

        result = {
            "model": model_name,
            "best_params": json.dumps(best["params"], default=str),
            "esik": round(opt_threshold, 4),
            **{k: round(v, 4) for k, v in final_metrics.items()},
            "egitim_sn": round(best["fit_time"], 2),
            "model_boyutu_mb": round(size_mb, 3),
            "gecikme_ms_1000satir": round(latency_ms_per_1000, 3),
        }
        all_results.append(result)
        roc_pr_data[model_name] = {"y_true": y_val, "proba": best["proba"]}
        print(f"  -> Esik={opt_threshold:.4f} F1={final_metrics['f1']:.4f} FPR={final_metrics['fpr']:.4f} Boyut={size_mb:.2f}MB Gecikme={latency_ms_per_1000:.3f}ms/1000")

    results_df = pd.DataFrame(all_results)
    results_df.to_csv(TABLES_DIR / "phase4_model_comparison.csv", index=False)
    print("\n\n=== SONUC TABLOSU ===")
    print(results_df[["model", "esik", "f1", "precision", "recall", "roc_auc", "pr_auc", "fpr", "egitim_sn", "model_boyutu_mb", "gecikme_ms_1000satir"]].to_string(index=False))

    # ROC/PR egri verilerini kaydet (gorseller icin ayri script kullanacak)
    np.savez(TABLES_DIR / "phase4_roc_pr_raw.npz", **{
        f"{name}_proba": data["proba"] for name, data in roc_pr_data.items()
    }, y_true=y_val)

    print("\nTAMAMLANDI.")


if __name__ == "__main__":
    main()
