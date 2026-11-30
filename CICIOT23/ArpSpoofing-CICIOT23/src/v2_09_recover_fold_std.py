# -*- coding: utf-8 -*-
"""
v2 - Adim 9 (EK, Tablo II'nin CV F1 std sutunu icin): v2_03_hp_search.py'nin
EN IYI denemesinin 3 katindaki F1 skorlari, orijinal aramada hesaplanmis ama
sadece ORTALAMASI kaydedilmisti (trial_records yalnizca cv_f1_mean tutuyor).

Bu script YENI BIR DENEY DEGILDIR: ayni sabit fold bolunmesi (StratifiedKFold,
n_splits=3, shuffle=True, random_state=42), ayni fold-ici RobustScaler,
ayni model tohumu ve v2_fair_hp_search_results.csv'de KAYITLI en-iyi
parametrelerle SADECE o tek denemeyi yeniden calistirip atilan fold
skorlarini geri kazanir.

DOGRULAMA: geri kazanilan 3 fold'un ortalamasi, kayitli cv_f1_arama degerine
4 ondalik basamakta ESIT olmalidir. Esit degilse deger KULLANILMAZ.
"""
import json
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

from v2_pipeline import load_splits, TABLES_DIR, RANDOM_STATE

N_CV_FOLDS = 3
SEED = RANDOM_STATE  # 42


def make_model(name, p, seed):
    if name == "LightGBM":
        return LGBMClassifier(random_state=seed, n_jobs=-1, verbosity=-1, **p)
    if name == "XGBoost":
        return XGBClassifier(tree_method="hist", random_state=seed, n_jobs=-1,
                              eval_metric="logloss", **p)
    if name == "CatBoost":
        return CatBoostClassifier(bootstrap_type="Bernoulli", random_state=seed,
                                   verbose=0, thread_count=-1, **p)
    if name == "RandomForest":
        return RandomForestClassifier(bootstrap=True, random_state=seed, n_jobs=-1, **p)
    raise ValueError(name)


def main():
    train, _val, _test, feature_cols = load_splits()
    y_train = train["binary_label"].values

    skf = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
    fold_indices = list(skf.split(train[feature_cols], y_train))

    search = pd.read_csv(TABLES_DIR / "v2_fair_hp_search_results.csv")
    search = search[search.seed == SEED]

    rows = []
    for _, r in search.iterrows():
        name = r["model"]
        params = json.loads(r["best_params"])
        recorded_mean = float(r["cv_f1_arama"])
        print(f"\n--- {name}: en iyi denemenin {N_CV_FOLDS} katini geri kazan ---", flush=True)
        fold_f1s = []
        for k, (tr_idx, te_idx) in enumerate(fold_indices, 1):
            X_tr_raw, X_te_raw = train[feature_cols].iloc[tr_idx], train[feature_cols].iloc[te_idx]
            y_tr, y_te = y_train[tr_idx], y_train[te_idx]
            sc = RobustScaler()
            X_tr = pd.DataFrame(sc.fit_transform(X_tr_raw), columns=feature_cols, index=X_tr_raw.index)
            X_te = pd.DataFrame(sc.transform(X_te_raw), columns=feature_cols, index=X_te_raw.index)
            model = make_model(name, params, SEED)
            model.fit(X_tr, y_tr)
            proba = model.predict_proba(X_te)[:, 1]
            f1 = f1_score(y_te, (proba >= 0.5).astype(int))
            fold_f1s.append(float(f1))
            print(f"    fold {k}/{N_CV_FOLDS}: F1={f1:.6f}", flush=True)

        mean_f1 = float(np.mean(fold_f1s))
        std_f1 = float(np.std(fold_f1s))          # populasyon std (np.mean ile tutarli)
        std_f1_sample = float(np.std(fold_f1s, ddof=1))
        ok = round(mean_f1, 4) == round(recorded_mean, 4)
        print(f"  ortalama={mean_f1:.6f}  kayitli={recorded_mean:.4f}  "
              f"ESLESME={'EVET' if ok else 'HAYIR'}  std(pop)={std_f1:.6f}  std(ornek)={std_f1_sample:.6f}",
              flush=True)
        rows.append({"model": name, "fold1": fold_f1s[0], "fold2": fold_f1s[1], "fold3": fold_f1s[2],
                      "recovered_mean": mean_f1, "recorded_mean": recorded_mean,
                      "mean_matches_4dp": ok, "std_pop": std_f1, "std_sample": std_f1_sample})

    out = pd.DataFrame(rows)
    out.to_csv(TABLES_DIR / "v2_cv_fold_std_recovered.csv", index=False)
    print("\n=== OZET ===", flush=True)
    print(out.to_string(index=False), flush=True)
    print(f"\nTUM ORTALAMALAR ESLESTI: {bool(out.mean_matches_4dp.all())}", flush=True)


if __name__ == "__main__":
    main()
