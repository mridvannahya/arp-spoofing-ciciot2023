# -*- coding: utf-8 -*-
"""
v2 - Adim 10: IKINCI SIRADAKI MODELIN (XGBoost) EGITIM-TOHUMU VARYANSI.

NEDEN: v2_05 yalnizca KAZANAN modelin (LightGBM) tohum varyansini olctu ve
makale "+0.0008'lik marj, LightGBM'in kendi tohum standart sapmasinin 2.81
katidir" dedi. Ancak marj IKI model arasindaki farktir; farkin gurultusu tek
modelin SD'si degil, iki modelin BIRLESIK gurultusudur. Bu script ayni 20 tohumu
XGBoost'a da uygular ve:
  (a) XGBoost'un kendi tohum SD'sini,
  (b) TOHUM-ESLESTIRILMIS fark dagilimini (LGBM_tohum_i - XGB_tohum_i),
  (c) bu farkin ortalamasini, SD'sini ve %95 persentil araligini
raporlar. Boylece "2.81x" iddiasi dogru paydayla yeniden hesaplanabilir.

VERI KAPSAMI: v2_05 ile ayni -- split ve nihai konfigurasyonlar SABIT, yalnizca
model ic tohumu degisiyor; test bolumu YENI bir secim karari icin acilmiyor,
zaten dondurulmus bir konfigurasyonun varyansi olculuyor.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from v2_pipeline import load_splits, fit_transform_scaler, TABLES_DIR

N_SEEDS = 20
SEEDS = list(range(1, N_SEEDS + 1))   # v2_05 ile birebir ayni tohumlar


def build(name, params, seed):
    if name == "XGBoost":
        return XGBClassifier(tree_method="hist", random_state=seed, n_jobs=-1,
                             eval_metric="logloss", **params)
    if name == "LightGBM":
        return LGBMClassifier(random_state=seed, n_jobs=-1, verbosity=-1, **params)
    raise ValueError(name)


def main():
    print("=== v2 Adim 10: ikinci siradaki modelin tohum varyansi ===", flush=True)
    train, val, test, feature_cols = load_splits()
    y_train, y_test = train["binary_label"].values, test["binary_label"].values

    with open(TABLES_DIR / "v2_final_configs.json") as f:
        final_configs = json.load(f)
    final_test = pd.read_csv(TABLES_DIR / "v2_final_test_full_metrics.csv")
    order = final_test.sort_values("f1_nokta", ascending=False)
    winner, runner = order.iloc[0]["model"], order.iloc[1]["model"]
    print(f"Kazanan={winner}  Ikinci={runner}", flush=True)

    _, (train_s, val_s, test_s) = fit_transform_scaler(
        train, val, test, feature_cols=feature_cols)

    rows = []
    for seed in SEEDS:
        m = build(runner, final_configs[runner]["params"], seed)
        m.fit(train_s, y_train)
        proba = m.predict_proba(test_s)[:, 1]
        thr = float(final_configs[runner]["esik"])
        f1 = f1_score(y_test, (proba >= thr).astype(int))
        rows.append({"seed": seed, "f1_test": f1})
        print(f"  {runner} seed={seed}: test F1={f1:.6f}", flush=True)

    run_df = pd.DataFrame(rows)
    run_df.to_csv(TABLES_DIR / "v2_runner_up_seed_variance.csv", index=False)

    # --- kazanan modelin mevcut 20-tohum sonuclariyla ESLESTIR ---
    win_df = pd.read_csv(TABLES_DIR / "v2_seed_variance.csv")
    merged = win_df.merge(run_df, on="seed", suffixes=("_win", "_run"))
    assert len(merged) == N_SEEDS, f"tohum eslesmesi eksik: {len(merged)}"
    merged["fark"] = merged.f1_test_win - merged.f1_test_run

    w_sd, r_sd = win_df.f1_test.std(ddof=1), run_df.f1_test.std(ddof=1)
    d_mean, d_sd = merged.fark.mean(), merged.fark.std(ddof=1)
    lo, hi = np.percentile(merged.fark, [2.5, 97.5])
    combined_sd = float(np.sqrt(w_sd ** 2 + r_sd ** 2))

    summary = {
        "kazanan": winner, "ikinci": runner, "n_tohum": N_SEEDS,
        "kazanan_f1_ort": float(win_df.f1_test.mean()), "kazanan_f1_sd": float(w_sd),
        "ikinci_f1_ort": float(run_df.f1_test.mean()), "ikinci_f1_sd": float(r_sd),
        "eslestirilmis_fark_ort": float(d_mean),
        "eslestirilmis_fark_sd": float(d_sd),
        "eslestirilmis_fark_p2.5": float(lo),
        "eslestirilmis_fark_p97.5": float(hi),
        "farkin_sifirdan_buyuk_oldugu_tohum_sayisi": int((merged.fark > 0).sum()),
        "bagimsizlik_varsayimli_birlesik_sd": combined_sd,
        "oran_eslestirilmis_sd_ile": float(d_mean / d_sd) if d_sd else None,
        "oran_birlesik_sd_ile": float(d_mean / combined_sd) if combined_sd else None,
    }
    with open(TABLES_DIR / "v2_runner_up_seed_variance_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    merged.to_csv(TABLES_DIR / "v2_seed_paired_difference.csv", index=False)

    print("\n=== OZET ===", flush=True)
    for k, v in summary.items():
        print(f"  {k}: {v}", flush=True)


if __name__ == "__main__":
    main()
