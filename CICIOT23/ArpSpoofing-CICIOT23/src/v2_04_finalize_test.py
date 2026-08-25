# -*- coding: utf-8 -*-
"""
v2 - Adim 4: Nihai konfigurasyon karari (SADECE validation uzerinde) + test
bolumunun TEK VE TEK SEFERLIK acilisi (kullanicinin A maddesi -- v1'den daha
siki: v1'de test IKI KEZ acilmisti (bir erken risk-degerlendirmesi + nihai),
v2'de SADECE BIR kez acilir).

KARAR KURALI (v1 ile ayni mantik, SADECE validation'da uygulanir):
  1) v2_02'nin el-secilmis (hand-picked) 6-model karsilastirmasinda validation
     F1'i en yuksek olan model "lider aday" secilir.
  2) Lider aday bir agac-toplulugu ailesiyse: onun el-secilmis konfigurasyonu
     ile v2_03'un (seed=42) bulduğu arama-konfigurasyonu, VALIDATION uzerinde
     eslestirilmis bootstrap (1000 yeniden-orneklem) ile karsilastirilir. Fark
     %95 GA sifiri disliyorsa VE arama-konfigurasyonu lehineyse, arama-konfig
     NIHAI olarak benimsenir; aksi halde el-secilmis konfig NIHAI kalir.
  3) Lider ADAY olmayan diger 3 agac-toplulugu ailesi: DOGRUDAN kendi arama-
     konfigurasyonlarini NIHAI olarak benimser (v1 metodolojisiyle tutarli --
     "her agac-toplulugu kendi esit-butceli-arama konfigurasyonu altinda").
  4) MLP ve LojistikRegresyon: kontrol grubu, el-secilmis konfigurasyon NIHAI
     kalir (HPO aramasina hic girmediler, v1 ile ayni gerekce: Bolum III-F).

Karar tamamlandiktan SONRA: her 6 model TAM train'de nihai konfigla yeniden
egitilir, TEK VE TEK SEFERLIK test degerlendirmesi yapilir (1000 eslestirilmis
bootstrap yeniden orneklem, %95 GA), Tablo III/IV esdegerleri kaydedilir.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import (f1_score, precision_score, recall_score, roc_auc_score,
                              average_precision_score, confusion_matrix, precision_recall_curve)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from v2_pipeline import load_splits, fit_transform_scaler, RANDOM_STATE, TABLES_DIR, MODELS_DIR

TREE_MODELS = ["LightGBM", "XGBoost", "CatBoost", "RandomForest"]
CONTROL_MODELS = ["MLP", "LogisticRegression"]
N_BOOT = 1000
rng = np.random.default_rng(RANDOM_STATE)


def build_model(name, params, seed=RANDOM_STATE):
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


def paired_bootstrap_diff(y_true, proba_a, thr_a, proba_b, thr_b, n_boot=N_BOOT):
    """B - A farkinin eslestirilmis bootstrap dagilimi (F1 uzerinde)."""
    n = len(y_true)
    diffs = np.empty(n_boot)
    pred_a_full = (proba_a >= thr_a).astype(int)
    pred_b_full = (proba_b >= thr_b).astype(int)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        f1_a = f1_score(y_true[idx], pred_a_full[idx])
        f1_b = f1_score(y_true[idx], pred_b_full[idx])
        diffs[i] = f1_b - f1_a
    return diffs, float(np.mean(diffs)), (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)))


def main():
    print("=== v2 Adim 4: Nihai konfigurasyon karari (validation) + TEK SEFERLIK test degerlendirmesi ===", flush=True)
    train, val, test, feature_cols = load_splits()
    y_train, y_val, y_test = train["binary_label"].values, val["binary_label"].values, test["binary_label"].values

    comp = pd.read_csv(TABLES_DIR / "v2_model_comparison.csv")
    hp = pd.read_csv(TABLES_DIR / "v2_fair_hp_search_results.csv")  # seed=42, birincil

    leader_row = comp.sort_values("f1", ascending=False).iloc[0]
    leader = leader_row["model"]
    print(f"\n[Karar 1] El-secilmis 6-model karsilastirmasinda lider aday: {leader} (val F1={leader_row['f1']:.4f})", flush=True)

    final_configs = {}  # model -> (params dict, esik, kaynak)
    for _, row in comp.iterrows():
        final_configs[row["model"]] = (json.loads(row["best_params"]), row["esik"], "el-secilmis")

    decision_log = []
    if leader in TREE_MODELS:
        print(f"\n[Karar 2] {leader} bir agac-toplulugu -- el-secilmis vs arama-konfig VALIDATION bootstrap karsilastirmasi:", flush=True)
        scaler_hp, (train_hp_s, val_hp_s) = fit_transform_scaler(train, val, feature_cols=feature_cols)
        hand_params, hand_thr, _ = final_configs[leader]
        model_hand = build_model(leader, hand_params)
        model_hand.fit(train_hp_s, y_train)
        proba_hand = model_hand.predict_proba(val_hp_s)[:, 1]

        search_row = hp.loc[hp["model"] == leader].iloc[0]
        search_params = json.loads(search_row["best_params"])
        search_thr = search_row["esik"]
        model_search = build_model(leader, search_params)
        model_search.fit(train_hp_s, y_train)
        proba_search = model_search.predict_proba(val_hp_s)[:, 1]

        diffs, mean_diff, ci = paired_bootstrap_diff(y_val, proba_hand, hand_thr, proba_search, search_thr)
        excludes_zero = ci[0] > 0 or ci[1] < 0
        favors_search = mean_diff > 0
        adopt_search = excludes_zero and favors_search
        print(f"  El-secilmis F1={f1_score(y_val, (proba_hand>=hand_thr).astype(int)):.4f}  "
              f"Arama-konfig F1={f1_score(y_val, (proba_search>=search_thr).astype(int)):.4f}  "
              f"fark(arama-el)={mean_diff:+.4f} %95GA=[{ci[0]:+.4f},{ci[1]:+.4f}]  "
              f"-> {'ARAMA-KONFIG NIHAI' if adopt_search else 'EL-SECILMIS NIHAI (korunuyor)'}", flush=True)
        decision_log.append({"model": leader, "karsilastirma": "el-secilmis vs arama-konfig (validation)",
                              "fark_ortalama": mean_diff, "ga_alt": ci[0], "ga_ust": ci[1], "karar": "arama-konfig" if adopt_search else "el-secilmis"})
        if adopt_search:
            final_configs[leader] = (search_params, search_thr, "arama-konfig (validation bootstrap ile dogrulandi)")
    else:
        print(f"\n[Karar 2] Lider aday ({leader}) bir agac-toplulugu degil -- HPO karsilastirmasi atlaniyor, el-secilmis kaliyor.", flush=True)

    print("\n[Karar 3] Lider-olmayan agac-toplulugu aileleri: DOGRUDAN kendi arama-konfigurasyonlarini benimser.", flush=True)
    for m in TREE_MODELS:
        if m == leader:
            continue
        search_row = hp.loc[hp["model"] == m].iloc[0]
        final_configs[m] = (json.loads(search_row["best_params"]), search_row["esik"], "arama-konfig (dogrudan, v1 metodolojisiyle tutarli)")
        print(f"  {m}: arama-konfig benimsendi (CV F1 arama={search_row['cv_f1_arama']:.4f})", flush=True)

    print("\n[Karar 4] MLP ve LojistikRegresyon: kontrol grubu, el-secilmis konfigurasyon korunuyor.", flush=True)

    pd.DataFrame(decision_log).to_csv(TABLES_DIR / "v2_config_decision_log.csv", index=False)
    with open(TABLES_DIR / "v2_final_configs.json", "w") as f:
        json.dump({m: {"params": c[0], "esik": c[1], "kaynak": c[2]} for m, c in final_configs.items()}, f, indent=2, default=str)

    # =========================================================================
    # TEK VE TEK SEFERLIK TEST DEGERLENDIRMESI
    # =========================================================================
    print("\n" + "=" * 70 + "\nTEST BOLUMU SIMDI ACILIYOR -- bu calismada ILK VE TEK dokunus.\n" + "=" * 70, flush=True)
    scaler_final, (train_final_s, val_final_s, test_final_s) = fit_transform_scaler(
        train, val, test, feature_cols=feature_cols)
    joblib.dump(scaler_final, MODELS_DIR / "robust_scaler_final.joblib")

    final_rows, probas, preds = [], {}, {}
    for model_name, (params, threshold, kaynak) in final_configs.items():
        t0 = time.time()
        model = build_model(model_name, params)
        model.fit(train_final_s, y_train)
        fit_time = time.time() - t0
        model_path = MODELS_DIR / f"{model_name}_FINAL.joblib"
        joblib.dump(model, model_path)
        size_mb = model_path.stat().st_size / (1024 * 1024)

        proba_test = model.predict_proba(test_final_s)[:, 1]
        pred_test = (proba_test >= threshold).astype(int)
        probas[model_name], preds[model_name] = proba_test, pred_test

        batch = test_final_s.iloc[:1000]
        lat = []
        for _ in range(20):
            tl = time.time(); model.predict_proba(batch); lat.append((time.time() - tl) * 1000)
        latency_ms = float(np.median(lat))

        tn, fp, fn, tp = confusion_matrix(y_test, pred_test).ravel()
        final_rows.append({
            "model": model_name, "kaynak_konfig": kaynak, "esik": threshold,
            "f1": f1_score(y_test, pred_test), "precision": precision_score(y_test, pred_test, zero_division=0),
            "recall": recall_score(y_test, pred_test), "pr_auc": average_precision_score(y_test, proba_test),
            "roc_auc": roc_auc_score(y_test, proba_test), "fpr": fp / (fp + tn),
            "egitim_sn": round(fit_time, 2), "model_boyutu_mb": round(size_mb, 3),
            "gecikme_ms_1000satir": round(latency_ms, 3), "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)})
        print(f"  {model_name} [{kaynak}]: TEST F1={final_rows[-1]['f1']:.4f} esik={threshold:.4f}", flush=True)

    final_df = pd.DataFrame(final_rows)

    # --- Eslestirilmis bootstrap: 1000 yeniden-orneklem, HER model icin nokta+GA, ve lider'e karsi farklar ---
    n = len(y_test)
    boot_metrics = {m: {"f1": [], "precision": [], "recall": [], "pr_auc": [], "roc_auc": [], "fpr": []} for m in final_configs}
    winner = final_df.sort_values("f1", ascending=False).iloc[0]["model"]
    diff_vs_winner = {m: [] for m in final_configs if m != winner}

    print(f"\nEslestirilmis bootstrap ({N_BOOT} yeniden-orneklem, kazanan={winner})...", flush=True)
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        yt = y_test[idx]
        f1_this = {}
        for m in final_configs:
            pr, re = preds[m][idx], probas[m][idx]
            tn, fp, fn, tp = confusion_matrix(yt, pr, labels=[0, 1]).ravel()
            f1v = f1_score(yt, pr, zero_division=0)
            f1_this[m] = f1v
            boot_metrics[m]["f1"].append(f1v)
            boot_metrics[m]["precision"].append(precision_score(yt, pr, zero_division=0))
            boot_metrics[m]["recall"].append(recall_score(yt, pr, zero_division=0))
            boot_metrics[m]["pr_auc"].append(average_precision_score(yt, re) if yt.sum() > 0 else np.nan)
            boot_metrics[m]["roc_auc"].append(roc_auc_score(yt, re) if len(np.unique(yt)) > 1 else np.nan)
            boot_metrics[m]["fpr"].append(fp / (fp + tn) if (fp + tn) > 0 else np.nan)
        for m in diff_vs_winner:
            diff_vs_winner[m].append(f1_this[winner] - f1_this[m])

    boot_summary = []
    for m in final_configs:
        row = {"model": m}
        for metric, vals in boot_metrics[m].items():
            arr = np.array(vals, dtype=float)
            row[f"{metric}_nokta"] = np.nanmean(arr)
            row[f"{metric}_ga_alt"] = np.nanpercentile(arr, 2.5)
            row[f"{metric}_ga_ust"] = np.nanpercentile(arr, 97.5)
        boot_summary.append(row)
    boot_df = pd.DataFrame(boot_summary)
    full_final_df = final_df.merge(boot_df, on="model")
    full_final_df.to_csv(TABLES_DIR / "v2_final_test_full_metrics.csv", index=False)

    diff_rows = []
    for m, vals in diff_vs_winner.items():
        arr = np.array(vals)
        diff_rows.append({"rakip": m, "kazanan": winner, "fark_ortalama": float(np.mean(arr)),
                           "ga_alt": float(np.percentile(arr, 2.5)), "ga_ust": float(np.percentile(arr, 97.5))})
    diff_df = pd.DataFrame(diff_rows)
    diff_df.to_csv(TABLES_DIR / "v2_pairdiff_vs_winner.csv", index=False)

    print("\n=== NIHAI TEST TABLOSU (v2, tek-seferlik) ===", flush=True)
    print(full_final_df[["model", "kaynak_konfig", "esik", "f1_nokta", "f1_ga_alt", "f1_ga_ust", "precision_nokta",
                          "recall_nokta", "pr_auc_nokta", "roc_auc_nokta", "fpr_nokta", "egitim_sn", "model_boyutu_mb"]].to_string(index=False), flush=True)
    print(f"\nKazanan: {winner}", flush=True)
    print("\n=== KAZANANA KARSI ESLESTIRILMIS FARKLAR ===", flush=True)
    print(diff_df.to_string(index=False), flush=True)
    print("\nTAMAMLANDI (v2 Adim 4: nihai karar + tek-seferlik test degerlendirmesi).", flush=True)


if __name__ == "__main__":
    main()
