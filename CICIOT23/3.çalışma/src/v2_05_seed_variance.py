# -*- coding: utf-8 -*-
"""
v2 - Adim 5 (YENI, kullanicinin D.1 maddesi): EGITIM-TOHUMU VARYANSI.

NEDEN: v1/v2'nin raporladigi belirsizlik araliklari (5-katli CV, test-bootstrap)
VERI-orneklemesi varyansini yakalar ama SABIT veri uzerinde modelin kendi ic
rastgeleligi (agac toplulugu icin: bootstrap orneklem sirasi, oznitelik
alt-kumesi secimi, RandomForest/CatBoost/XGBoost/LightGBM'in dahili rastgele
init'leri) FARKLI tohumlarla ne kadar degisir, bu OLCULMEMISTIR. Bu script bu
boslugu kapatir: kazanan modelin NIHAI konfigurasyonu, VERI (split) SABIT
tutularak, SADECE modelin kendi random_state'i 20 farkli deger alacak sekilde
yeniden egitilir; F1 ortalama+-std raporlanir ve en yakin rakiple aradaki farkin
bu varyans icinde kaybolup kaybolmadigi tartisilir (bkz. cikti konsolu).

VERI KAPSAMI: train (egitim) + validation (esik -- SABIT, nihai esik degismez)
+ TEST (SADECE olcum icin, degerlendirme -- bu, pipeline dondurulduktan SONRAKI
bir ek-analiz oldugu icin test'in "tek seferlik" kullanimini ihlal etmez; her
bir yeniden-egitim ayni nihai konfigurasyonun VARYANSINI olcer, YENI bir karar
uretmez -- Bolum V-C'de bu ayrim acikca belirtilecektir).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from v2_pipeline import load_splits, fit_transform_scaler, TABLES_DIR

N_SEEDS = 20
SEEDS = list(range(1, N_SEEDS + 1))  # 1..20 (RANDOM_STATE=42 haric tutuldu -- o zaten "birincil" sonuc)


def build_model(name, params, seed):
    if name == "LogisticRegression":
        return LogisticRegression(max_iter=2000, random_state=seed, **params)
    if name == "RandomForest":
        return RandomForestClassifier(random_state=seed, n_jobs=-1, **params)
    if name == "XGBoost":
        return XGBClassifier(tree_method="hist", random_state=seed, n_jobs=-1, eval_metric="logloss", **params)
    if name == "LightGBM":
        return LGBMClassifier(random_state=seed, n_jobs=-1, verbosity=-1, **params)
    if name == "CatBoost":
        return CatBoostClassifier(random_state=seed, verbose=0, **params)
    if name == "MLP":
        return MLPClassifier(solver="adam", max_iter=150, early_stopping=True, random_state=seed, **params)
    raise ValueError(name)


def main():
    print("=== v2 Adim 5: Egitim-tohumu varyansi (20 farkli random_state, nihai konfigurasyon) ===", flush=True)
    train, val, test, feature_cols = load_splits()
    y_train, y_test = train["binary_label"].values, test["binary_label"].values

    with open(TABLES_DIR / "v2_final_configs.json") as f:
        final_configs = json.load(f)
    final_test = pd.read_csv(TABLES_DIR / "v2_final_test_full_metrics.csv")
    winner = final_test.sort_values("f1_nokta", ascending=False).iloc[0]["model"]
    runner_up = final_test.sort_values("f1_nokta", ascending=False).iloc[1]["model"]
    print(f"Kazanan (nihai konfig varyansi olculecek): {winner}  |  En yakin rakip: {runner_up}", flush=True)

    winner_params = final_configs[winner]["params"]
    winner_thr = float(final_configs[winner]["esik"])
    _, (train_s, val_s, test_s) = fit_transform_scaler(train, val, test, feature_cols=feature_cols)

    rows = []
    for seed in SEEDS:
        model = build_model(winner, winner_params, seed)
        model.fit(train_s, y_train)
        proba = model.predict_proba(test_s)[:, 1]
        f1 = f1_score(y_test, (proba >= winner_thr).astype(int))
        rows.append({"seed": seed, "f1_test": f1})
        print(f"  seed={seed}: test F1={f1:.4f}", flush=True)

    seed_df = pd.DataFrame(rows)
    seed_df.to_csv(TABLES_DIR / "v2_seed_variance.csv", index=False)

    f1_mean, f1_std = seed_df.f1_test.mean(), seed_df.f1_test.std()
    winner_primary_f1 = final_test.loc[final_test.model == winner, "f1_nokta"].values[0]
    runner_f1 = final_test.loc[final_test.model == runner_up, "f1_nokta"].values[0]
    margin = winner_primary_f1 - runner_f1

    summary = {
        "kazanan_model": winner, "n_tohum": N_SEEDS,
        "f1_ortalama": round(float(f1_mean), 4), "f1_std": round(float(f1_std), 4),
        "f1_min": round(float(seed_df.f1_test.min()), 4), "f1_max": round(float(seed_df.f1_test.max()), 4),
        "birincil_konfig_f1_seed42_bootstrap_nokta": round(float(winner_primary_f1), 4),
        "en_yakin_rakip": runner_up, "en_yakin_rakip_f1": round(float(runner_f1), 4),
        "kazanan_rakip_marji": round(float(margin), 4),
        "marj_tohum_std_orani": round(float(margin / f1_std), 2) if f1_std > 0 else None,
    }
    pd.Series(summary).to_csv(TABLES_DIR / "v2_seed_variance_summary.csv", header=["deger"])
    print("\n=== OZET ===", flush=True)
    print(pd.Series(summary), flush=True)
    if f1_std > 0:
        ratio = margin / f1_std
        yorum = ("marj, tohum-varyansinin ACIKCA UZERINDE (>2 std)" if ratio > 2 else
                 "marj, tohum-varyansiyla AYNI BUYUKLUK MERTEBESINDE -- rakiple farkin "
                 "bir kismi egitim rastgeleligi icinde kayboluyor OLABILIR" if ratio > 0.5 else
                 "marj, tohum-varyansi ICINDE KAYBOLUYOR -- kazananla en yakin rakip arasindaki "
                 "fark egitim rastgeleligiyle ACIKLANABILIR buyuklukte")
        print(f"\nYORUM: kazanan-rakip marji ({margin:.4f}), tohum-std'nin {ratio:.2f} kati. {yorum}", flush=True)
    print("\nTAMAMLANDI (v2 Adim 5: egitim-tohumu varyansi).", flush=True)


if __name__ == "__main__":
    main()
