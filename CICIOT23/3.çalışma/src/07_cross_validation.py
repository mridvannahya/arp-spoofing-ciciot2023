"""
Faz 4 - 5-katli Stratified CV (mean+-std). AGIR ISTATISTIK TESTI YOK (Altin
Kural #5) -- sadece "sonuc tek bolunmenin tesadufu degil" diyebilecek kadar.

Her model, Faz 4a'da secilen EN IYI hiperparametre konfigurasyonuyla, train.csv
uzerinde StratifiedKFold(k=5) ile yeniden egitilir. HER fold'da RobustScaler
SADECE o fold'un egitim parcasina yeniden fit edilir (sizinti onlemi, Faz 3/4a
ile AYNI kural). Esik: her modelin Faz 4a'da validation'da bulunan F1-optimal
esigi kullanilir (fold'un kendi test parcasindan degil, bagimsiz validation'dan
geldigi icin sizinti yok).
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from pipeline import load_splits, RANDOM_STATE

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
N_FOLDS = 5


def build_model(name, params):
    if name == "LogisticRegression":
        return LogisticRegression(max_iter=2000, random_state=RANDOM_STATE, **params)
    if name == "RandomForest":
        return RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, **params)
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


def main():
    comp = pd.read_csv(TABLES_DIR / "phase4_model_comparison.csv")
    train, _, _, feature_cols = load_splits()
    y = train["binary_label"].values

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    all_rows = []
    fold_f1_matrix = {}

    for _, row in comp.iterrows():
        model_name = row["model"]
        params = json.loads(row["best_params"])
        threshold = row["esik"]
        print(f"\n=== {model_name} (params={params}, esik={threshold}) 5-katli CV ===")
        fold_f1s = []
        for fold_i, (tr_idx, te_idx) in enumerate(skf.split(train[feature_cols], y)):
            t0 = time.time()
            X_tr, X_te = train[feature_cols].iloc[tr_idx], train[feature_cols].iloc[te_idx]
            y_tr, y_te = y[tr_idx], y[te_idx]

            scaler = RobustScaler()
            X_tr_s = pd.DataFrame(scaler.fit_transform(X_tr), columns=feature_cols, index=X_tr.index)
            X_te_s = pd.DataFrame(scaler.transform(X_te), columns=feature_cols, index=X_te.index)

            model = build_model(model_name, params)
            model.fit(X_tr_s, y_tr)
            proba = model.predict_proba(X_te_s)[:, 1]
            pred = (proba >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
            f1 = f1_score(y_te, pred)
            fold_f1s.append(f1)
            print(f"  fold {fold_i+1}/{N_FOLDS}: F1={f1:.4f} ({time.time()-t0:.1f}s)")

        fold_f1_matrix[model_name] = fold_f1s
        all_rows.append({
            "model": model_name,
            "f1_mean": np.mean(fold_f1s),
            "f1_std": np.std(fold_f1s),
            "f1_fold_values": ";".join(f"{v:.4f}" for v in fold_f1s),
        })
        print(f"  -> F1 mean={np.mean(fold_f1s):.4f} std={np.std(fold_f1s):.4f}")

    cv_df = pd.DataFrame(all_rows)
    cv_df.to_csv(TABLES_DIR / "phase4_cv_results.csv", index=False)
    print("\n=== CV OZET ===")
    print(cv_df[["model", "f1_mean", "f1_std"]].to_string(index=False))
    print("\nTAMAMLANDI.")


if __name__ == "__main__":
    main()
