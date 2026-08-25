# -*- coding: utf-8 -*-
"""
v2 - Adim 3: Esit-butceli hiperparametre aramasi (40 deneme, 3-katli CV,
TPE/Optuna), v1 (12_fair_hp_search.py) ile AYNI arama uzayi/mantik,
v2 (dedup-once-split) verisi uzerinde. train v2 SADECE (Altin Kural #1).

PARAMETRELESTIRME (kullanicinin D.3 maddesi -- HPO saglamlik kontrolu):
Bu script --seed CLI argumanini alir. Birincil arama SEED=42 (RANDOM_STATE) ile,
saglamlik-kontrolu arama SEED=43 ile CAGRILIR (ayni script, farkli seed, farkli
cikti dosyasi son-eki). Ikisi arasindaki en-iyi-konfigurasyon/skor farki
v2_04_finalize_test.py'de karsilastirilip raporlanir.

Kullanim: python v2_03_hp_search.py 42   veya   python v2_03_hp_search.py 43
"""
import sys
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

N_TRIALS = 40
N_CV_FOLDS = 3
optuna.logging.set_verbosity(optuna.logging.WARNING)


def build_lgbm(trial, seed):
    return LGBMClassifier(
        n_estimators=trial.suggest_int("n_estimators", 100, 400),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        num_leaves=trial.suggest_int("num_leaves", 15, 255),
        max_depth=trial.suggest_int("max_depth", 3, 15),
        min_child_samples=trial.suggest_int("min_child_samples", 5, 100),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        random_state=seed, n_jobs=-1, verbosity=-1)


def build_xgb(trial, seed):
    return XGBClassifier(
        n_estimators=trial.suggest_int("n_estimators", 100, 400),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        max_depth=trial.suggest_int("max_depth", 3, 12),
        min_child_weight=trial.suggest_int("min_child_weight", 1, 20),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        tree_method="hist", random_state=seed, n_jobs=-1, eval_metric="logloss")


def build_cat(trial, seed):
    return CatBoostClassifier(
        iterations=trial.suggest_int("iterations", 100, 400),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        depth=trial.suggest_int("depth", 3, 10),
        l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        random_strength=trial.suggest_float("random_strength", 1e-8, 10.0, log=True),
        border_count=trial.suggest_int("border_count", 32, 255),
        rsm=trial.suggest_float("rsm", 0.6, 1.0),
        bootstrap_type="Bernoulli", random_state=seed, verbose=0, thread_count=-1)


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


BUILDERS = {"LightGBM": build_lgbm, "XGBoost": build_xgb, "CatBoost": build_cat, "RandomForest": build_rf}


def main(seed):
    suffix = "" if seed == 42 else f"_seed{seed}"
    print(f"=== v2 Adim 3: Esit-butceli HPO (seed={seed}{'  [birincil]' if seed == 42 else '  [saglamlik kontrolu]'}) ===", flush=True)
    train, val, _test, feature_cols = load_splits()
    y_train, y_val = train["binary_label"].values, val["binary_label"].values

    skf = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=seed)
    fold_indices = list(skf.split(train[feature_cols], y_train))

    best_results = {}
    for model_name, builder in BUILDERS.items():
        print(f"\n--- {model_name}: {N_TRIALS} deneme, {N_CV_FOLDS}-katli CV ---", flush=True)
        t0 = time.time()
        trial_records = []

        def objective(trial, builder=builder, model_name=model_name):
            fold_f1s = []
            for tr_idx, te_idx in fold_indices:
                X_tr_raw, X_te_raw = train[feature_cols].iloc[tr_idx], train[feature_cols].iloc[te_idx]
                y_tr, y_te = y_train[tr_idx], y_train[te_idx]
                sc = RobustScaler()
                X_tr = pd.DataFrame(sc.fit_transform(X_tr_raw), columns=feature_cols, index=X_tr_raw.index)
                X_te = pd.DataFrame(sc.transform(X_te_raw), columns=feature_cols, index=X_te_raw.index)
                model = builder(trial, seed)
                model.fit(X_tr, y_tr)
                proba = model.predict_proba(X_te)[:, 1]
                fold_f1s.append(f1_score(y_te, (proba >= 0.5).astype(int)))
            mean_f1 = float(np.mean(fold_f1s))
            trial_records.append({"trial": trial.number, "params": dict(trial.params), "cv_f1_mean": mean_f1})
            return mean_f1

        study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=seed))

        def _log_cb(study, trial):
            if (trial.number + 1) % 10 == 0:
                print(f"    [{trial.number+1}/{N_TRIALS}] cv_f1={trial.value:.4f} (best={study.best_value:.4f})", flush=True)

        study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False, callbacks=[_log_cb])
        search_time = time.time() - t0
        print(f"  Tamamlandi ({search_time:.1f}s). En iyi CV F1={study.best_value:.4f}", flush=True)

        trials_df = pd.DataFrame(trial_records)
        trials_df.to_csv(TABLES_DIR / f"v2_{model_name}_all_trials{suffix}.csv", index=False)
        top10 = trials_df.sort_values("cv_f1_mean", ascending=False).head(10)
        top10.to_csv(TABLES_DIR / f"v2_{model_name}_top10_trials{suffix}.csv", index=False)
        best_results[model_name] = {"best_params": study.best_params, "cv_f1_search": study.best_value,
                                     "search_time_sn": search_time, "top10_range": float(top10.cv_f1_mean.max() - top10.cv_f1_mean.min())}

    print(f"\n--- TAM veride yeniden egitim, validation'da degerlendirme (seed={seed}) ---", flush=True)
    scaler_full, (train_full_s, val_full_s) = fit_transform_scaler(train, val, feature_cols=feature_cols)

    final_rows = []
    for model_name, res in best_results.items():
        params = dict(res["best_params"])
        t0 = time.time()
        if model_name == "LightGBM":
            model = LGBMClassifier(**params, random_state=seed, n_jobs=-1, verbosity=-1)
        elif model_name == "XGBoost":
            model = XGBClassifier(**params, tree_method="hist", random_state=seed, n_jobs=-1, eval_metric="logloss")
        elif model_name == "CatBoost":
            model = CatBoostClassifier(**params, bootstrap_type="Bernoulli", random_state=seed, verbose=0, thread_count=-1)
        else:
            model = RandomForestClassifier(**params, bootstrap=True, random_state=seed, n_jobs=-1)
        model.fit(train_full_s, y_train)
        fit_time = time.time() - t0
        proba = model.predict_proba(val_full_s)[:, 1]
        prec, rec, thresholds = precision_recall_curve(y_val, proba)
        f1s = 2 * prec * rec / (prec + rec + 1e-12)
        best_idx = int(np.argmax(f1s[:-1]))
        opt_threshold = float(thresholds[best_idx])
        pred = (proba >= opt_threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, pred).ravel()

        if seed == 42:
            model_path = MODELS_DIR / f"{model_name}_fair_hp.joblib"
            joblib.dump(model, model_path)
            size_mb = model_path.stat().st_size / (1024 * 1024)
        else:
            size_mb = np.nan

        final_rows.append({
            "model": model_name, "seed": seed, "best_params": json.dumps(params, default=str),
            "cv_f1_arama": round(res["cv_f1_search"], 4), "top10_range": round(res["top10_range"], 4),
            "esik": round(opt_threshold, 4), "val_f1": round(f1_score(y_val, pred), 4),
            "val_roc_auc": round(roc_auc_score(y_val, proba), 4), "val_pr_auc": round(average_precision_score(y_val, proba), 4),
            "val_fpr": round(fp / (fp + tn), 4), "egitim_sn": round(fit_time, 2),
            "model_boyutu_mb": round(size_mb, 3) if not np.isnan(size_mb) else "",
            "arama_suresi_sn": round(res["search_time_sn"], 1)})
        print(f"  {model_name}: val F1={final_rows[-1]['val_f1']:.4f} (CV F1 arama={res['cv_f1_search']:.4f})", flush=True)

    final_df = pd.DataFrame(final_rows)
    final_df.to_csv(TABLES_DIR / f"v2_fair_hp_search_results{suffix}.csv", index=False)
    if seed == 42:
        joblib.dump(scaler_full, MODELS_DIR / "robust_scaler_fair_hp.joblib")
    print(f"\n=== OZET (seed={seed}) ===", flush=True)
    print(final_df[["model", "cv_f1_arama", "val_f1", "esik", "egitim_sn"]].to_string(index=False), flush=True)
    print(f"\nTAMAMLANDI (v2 HPO, seed={seed}).", flush=True)


if __name__ == "__main__":
    seed_arg = int(sys.argv[1]) if len(sys.argv) > 1 else 42
    main(seed_arg)
