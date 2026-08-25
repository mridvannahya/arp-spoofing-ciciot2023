# -*- coding: utf-8 -*-
"""
v2 - Adim 3'un TAMAMLANMASI (seed=43): PC kapatilmadan once LightGBM/XGBoost/
CatBoost'un 40 denemelik aramasi zaten bitmis ve diske kaydedilmisti
(v2_{model}_all_trials_seed43.csv / top10_trials_seed43.csv); SADECE
RandomForest'in aramasi yarida kesildi (konsolide ozet dosyasi hic
yazilmadi). Bu script:
  1) LightGBM/XGBoost/CatBoost icin ONCEDEN KAYITLI en-iyi parametreleri
     tekrar ARAMADAN okur, sadece TAM train'de yeniden egitip validation'da
     degerlendirir (v2_03_hp_search.py'nin 2. donguyle BIREBIR ayni mantik) --
     boylece 40x3-katli CV aramasi TEKRAR calistirilmaz (zaman israfi olur).
  2) RandomForest icin 40 deneme, 3-katli CV aramasini BASTAN calistirir
     (kesilen kisim).
  3) Hepsini TEK bir v2_fair_hp_search_results_seed43.csv dosyasinda
     konsolide eder -- v2_03_hp_search.py(43)'un normal TAMAMLANMIS
     ciktisiyla BIREBIR AYNI formatta.
"""
import ast
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import optuna
from optuna.samplers import TPESampler
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import RobustScaler
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score, precision_recall_curve, confusion_matrix, roc_auc_score, average_precision_score
import joblib

from v2_pipeline import load_splits, fit_transform_scaler, TABLES_DIR, MODELS_DIR

SEED = 43
SUFFIX = f"_seed{SEED}"
N_TRIALS = 40
N_CV_FOLDS = 3
optuna.logging.set_verbosity(optuna.logging.WARNING)

ALREADY_DONE = ["LightGBM", "XGBoost", "CatBoost"]  # onceden kayitli, sadece oku


def build_rf(trial, seed):
    return RandomForestClassifier(
        n_estimators=trial.suggest_int("n_estimators", 100, 400),
        max_depth=trial.suggest_int("max_depth", 5, 30),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20),
        max_features=trial.suggest_float("max_features", 0.3, 1.0),
        max_samples=trial.suggest_float("max_samples", 0.5, 1.0),
        min_impurity_decrease=trial.suggest_float("min_impurity_decrease", 0.0, 0.01),
        criterion=trial.suggest_categorical("criterion", ["gini", "entropy", "log_loss"]),
        bootstrap=True, random_state=seed, n_jobs=-1)


def build_model(model_name, params, seed):
    if model_name == "LightGBM":
        return LGBMClassifier(**params, random_state=seed, n_jobs=-1, verbosity=-1)
    if model_name == "XGBoost":
        return XGBClassifier(**params, tree_method="hist", random_state=seed, n_jobs=-1, eval_metric="logloss")
    if model_name == "CatBoost":
        return CatBoostClassifier(**params, bootstrap_type="Bernoulli", random_state=seed, verbose=0, thread_count=-1)
    return RandomForestClassifier(**params, bootstrap=True, random_state=seed, n_jobs=-1)


def parse_params_cell(cell):
    """all_trials CSV'sindeki 'params' sutunu bir dict'in str-repr'i (Python literal)."""
    if isinstance(cell, str):
        return ast.literal_eval(cell)
    return cell


def main():
    print(f"=== v2 Adim 3 TAMAMLAMA (seed={SEED}): LightGBM/XGBoost/CatBoost onceden-kayitli, RandomForest YENIDEN ===", flush=True)
    train, val, _test, feature_cols = load_splits()
    y_train, y_val = train["binary_label"].values, val["binary_label"].values

    best_results = {}

    # --- 1) Onceden bitmis 3 model: kayitli en-iyi parametreleri OKU, ARAMA TEKRARLANMAZ ---
    for model_name in ALREADY_DONE:
        all_trials = pd.read_csv(TABLES_DIR / f"v2_{model_name}_all_trials{SUFFIX}.csv")
        top10 = pd.read_csv(TABLES_DIR / f"v2_{model_name}_top10_trials{SUFFIX}.csv")
        best_row = all_trials.loc[all_trials["cv_f1_mean"].idxmax()]
        best_params = parse_params_cell(best_row["params"])
        best_cv_f1 = float(best_row["cv_f1_mean"])
        top10_range = float(top10["cv_f1_mean"].max() - top10["cv_f1_mean"].min())
        best_results[model_name] = {"best_params": best_params, "cv_f1_search": best_cv_f1, "top10_range": top10_range}
        print(f"  [onceden kayitli] {model_name}: best CV F1={best_cv_f1:.4f} (top10 range={top10_range:.4f})", flush=True)

    # --- 2) RandomForest: 40 deneme, 3-katli CV, BASTAN ---
    print(f"\n--- RandomForest: {N_TRIALS} deneme, {N_CV_FOLDS}-katli CV (yeniden, seed={SEED}) ---", flush=True)
    skf = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
    fold_indices = list(skf.split(train[feature_cols], y_train))
    t0 = time.time()
    trial_records = []

    def objective(trial):
        fold_f1s = []
        for tr_idx, te_idx in fold_indices:
            X_tr_raw, X_te_raw = train[feature_cols].iloc[tr_idx], train[feature_cols].iloc[te_idx]
            y_tr, y_te = y_train[tr_idx], y_train[te_idx]
            sc = RobustScaler()
            X_tr = pd.DataFrame(sc.fit_transform(X_tr_raw), columns=feature_cols, index=X_tr_raw.index)
            X_te = pd.DataFrame(sc.transform(X_te_raw), columns=feature_cols, index=X_te_raw.index)
            model = build_rf(trial, SEED)
            model.fit(X_tr, y_tr)
            proba = model.predict_proba(X_te)[:, 1]
            fold_f1s.append(f1_score(y_te, (proba >= 0.5).astype(int)))
        mean_f1 = float(np.mean(fold_f1s))
        trial_records.append({"trial": trial.number, "params": dict(trial.params), "cv_f1_mean": mean_f1})
        return mean_f1

    study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=SEED))

    def _log_cb(study, trial):
        if (trial.number + 1) % 10 == 0:
            print(f"    [{trial.number+1}/{N_TRIALS}] cv_f1={trial.value:.4f} (best={study.best_value:.4f})", flush=True)

    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False, callbacks=[_log_cb])
    search_time = time.time() - t0
    print(f"  Tamamlandi ({search_time:.1f}s). En iyi CV F1={study.best_value:.4f}", flush=True)

    trials_df = pd.DataFrame(trial_records)
    trials_df.to_csv(TABLES_DIR / f"v2_RandomForest_all_trials{SUFFIX}.csv", index=False)
    top10 = trials_df.sort_values("cv_f1_mean", ascending=False).head(10)
    top10.to_csv(TABLES_DIR / f"v2_RandomForest_top10_trials{SUFFIX}.csv", index=False)
    best_results["RandomForest"] = {"best_params": study.best_params, "cv_f1_search": study.best_value,
                                     "search_time_sn": search_time,
                                     "top10_range": float(top10.cv_f1_mean.max() - top10.cv_f1_mean.min())}
    # onceden-bitmis 3 model icin arama suresi bilinmiyor (o oturum kayboldu) -- NaN, tabloda acikca boş birakilir
    for m in ALREADY_DONE:
        best_results[m]["search_time_sn"] = np.nan

    # --- 3) TAM veride yeniden egitim, validation'da degerlendirme -- 4 model de ---
    print(f"\n--- TAM veride yeniden egitim, validation'da degerlendirme (seed={SEED}) ---", flush=True)
    scaler_full, (train_full_s, val_full_s) = fit_transform_scaler(train, val, feature_cols=feature_cols)

    final_rows = []
    for model_name, res in best_results.items():
        params = dict(res["best_params"])
        t0 = time.time()
        model = build_model(model_name, params, SEED)
        model.fit(train_full_s, y_train)
        fit_time = time.time() - t0
        proba = model.predict_proba(val_full_s)[:, 1]
        prec, rec, thresholds = precision_recall_curve(y_val, proba)
        f1s = 2 * prec * rec / (prec + rec + 1e-12)
        best_idx = int(np.argmax(f1s[:-1]))
        opt_threshold = float(thresholds[best_idx])
        pred = (proba >= opt_threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, pred).ravel()

        final_rows.append({
            "model": model_name, "seed": SEED, "best_params": json.dumps(params, default=str),
            "cv_f1_arama": round(res["cv_f1_search"], 4), "top10_range": round(res["top10_range"], 4),
            "esik": round(opt_threshold, 4), "val_f1": round(f1_score(y_val, pred), 4),
            "val_roc_auc": round(roc_auc_score(y_val, proba), 4), "val_pr_auc": round(average_precision_score(y_val, proba), 4),
            "val_fpr": round(fp / (fp + tn), 4), "egitim_sn": round(fit_time, 2),
            "model_boyutu_mb": "",
            "arama_suresi_sn": round(res["search_time_sn"], 1) if not np.isnan(res["search_time_sn"]) else ""})
        print(f"  {model_name}: val F1={final_rows[-1]['val_f1']:.4f} (CV F1 arama={res['cv_f1_search']:.4f})", flush=True)

    # Sutun sirasini v2_03_hp_search.py'nin normal ciktisiyla AYNI tut
    final_df = pd.DataFrame(final_rows)
    order = ["LightGBM", "XGBoost", "CatBoost", "RandomForest"]
    final_df["model"] = pd.Categorical(final_df["model"], categories=order, ordered=True)
    final_df = final_df.sort_values("model").reset_index(drop=True)
    final_df.to_csv(TABLES_DIR / f"v2_fair_hp_search_results{SUFFIX}.csv", index=False)

    print(f"\n=== OZET (seed={SEED}, tamamlandi) ===", flush=True)
    print(final_df[["model", "cv_f1_arama", "val_f1", "esik", "egitim_sn", "arama_suresi_sn"]].to_string(index=False), flush=True)
    print(f"\nNOT: LightGBM/XGBoost/CatBoost'un arama_suresi_sn degeri bos -- o degerler onceki (kesintiye"
          f" ugrayan) oturumda kaybolmustu; sadece kayitli EN-IYI PARAMETRE ve CV F1 korunmustu, arama-"
          f"suresi olcumu degil (bu, sonuclarin gecerliligini ETKILEMEZ, sadece o tek meta-veri alani icin"
          f" saydam bir bosluk).", flush=True)
    print(f"\nTAMAMLANDI (v2 HPO, seed={SEED}, iki-oturumlu tamamlama).", flush=True)


if __name__ == "__main__":
    main()
