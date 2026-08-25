# -*- coding: utf-8 -*-
"""
v2 - Adim 2: Oznitelik muhendisligi ON-TEST + on-isleme kararlari + model
karsilastirmasi + 5-katli CV -- HEPSI v1 ile AYNI formul/hipotez/esiklerle,
SADECE dedup-once-split verisi (v2_pipeline.load_splits()) uzerinde YENIDEN
hesaplanir. Test bolumune bu script boyunca HICBIR yerde dokunulmaz (sadece
load_splits() ile yuklenir, kullanilmaz -- v1'deki Altin Kural #3 ile ayni).

Her alt-adim icin ayri fonksiyon; her fonksiyonun docstring'i (a) neden bu
yontem/esik secildi, (b) formul, (c) hangi veri uzerinde hesaplandigini
belirtir (kullanicinin C maddesi).
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (f1_score, precision_score, recall_score, roc_auc_score,
                              average_precision_score, confusion_matrix, precision_recall_curve,
                              accuracy_score)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import joblib

from v2_pipeline import load_splits, fit_transform_scaler, RANDOM_STATE, TABLES_DIR, MODELS_DIR

EPS = 1e-6
LABEL_COL = "multiclass_label"
BIN_COL = "binary_label"

# ============================================================================
# ADIM 2A -- OZNITELIK MUHENDISLIGI ON-TESTI
# Neden: Faz 2 (v1) hipotezleri korunuyor -- ARP-spoofing davranisina dair
# alan bilgisinden turetilen 6 aday, model kurulmadan ONCE 4 on-kayitli esige
# karsi test edilir (asagida FORMULAS_LATEX). SADECE train (v2) uzerinde.
# ============================================================================
THRESH_ABS_DELTA = 0.15
THRESH_MI = 0.01
THRESH_MAX_SPEARMAN = 0.95
THRESH_ZERO_RATIO = 0.90


def add_candidate_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    carrier_cols = ["HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC",
                     "TCP", "UDP", "DHCP", "ICMP", "IGMP"]
    other_activity = df[carrier_cols].sum(axis=1)
    df["arp_isolation_score"] = (df["ARP"] * (1.0 - (other_activity > 0).astype(np.float32))).astype(np.float32)
    df["arp_without_dhcp"] = ((df["ARP"] > 0) & (df["DHCP"] == 0)).astype(np.int8)
    df["size_cv"] = (df["Std"] / (df["AVG"] + EPS)).astype(np.float32)
    df["ttl_deviation"] = df["Time_To_Live"].apply(
        lambda t: min(abs(t - 64), abs(t - 128), abs(t - 255))
    ).astype(np.float32)
    df["header_to_size_ratio"] = (df["Header_Length"] / (df["AVG"] + EPS)).astype(np.float32)
    df["size_range_ratio"] = ((df["Max"] - df["Min"]) / (df["AVG"] + EPS)).astype(np.float32)
    return df


CANDIDATE_COLS = ["arp_isolation_score", "arp_without_dhcp", "size_cv",
                   "ttl_deviation", "header_to_size_ratio", "size_range_ratio"]


def cliffs_delta(a, b):
    u_stat, _ = stats.mannwhitneyu(a, b, alternative="two-sided")
    return 2 * u_stat / (len(a) * len(b)) - 1


def step_feature_engineering(train):
    print("\n" + "=" * 70 + "\n[2A] Oznitelik muhendisligi on-testi (train v2 SADECE)\n" + "=" * 70, flush=True)
    base_features = [c for c in train.columns if c not in (LABEL_COL, BIN_COL)]
    train_ext = add_candidate_features(train)
    y = train_ext[BIN_COL].values
    benign_mask, arp_mask = y == 0, y == 1
    base_X = train_ext[base_features].replace([np.inf, -np.inf], np.nan).fillna(train_ext[base_features].median())

    rows = []
    for cand in CANDIDATE_COLS:
        s = train_ext[cand].replace([np.inf, -np.inf], np.nan)
        s_filled = s.fillna(s.median())
        a = s.loc[benign_mask].dropna().values
        b = s.loc[arp_mask].dropna().values
        delta = cliffs_delta(a, b)
        mi = mutual_info_classif(s_filled.values.reshape(-1, 1), y, random_state=RANDOM_STATE, n_neighbors=3)[0]
        spearman_vals = [abs(s_filled.corr(train_ext[f], method="spearman")) for f in base_features]
        max_spearman = float(np.nanmax(spearman_vals))
        max_spearman_feature = base_features[int(np.nanargmax(spearman_vals))]
        lr = LinearRegression()
        lr.fit(base_X.values, s_filled.values)
        r2 = min(lr.score(base_X.values, s_filled.values), 0.999999)
        vif = 1.0 / (1.0 - r2)
        zero_ratio = float((s_filled == 0).mean())
        top_ratio = float(s_filled.value_counts(normalize=True).iloc[0])
        const_ratio = max(zero_ratio, top_ratio)
        kabul = (abs(delta) >= THRESH_ABS_DELTA and mi >= THRESH_MI
                 and max_spearman < THRESH_MAX_SPEARMAN and const_ratio < THRESH_ZERO_RATIO)
        rows.append({"oznitelik": cand, "cliffs_delta": round(delta, 4), "mutual_information": round(float(mi), 5),
                      "max_abs_spearman": round(max_spearman, 4), "max_spearman_ile": max_spearman_feature,
                      "vif": round(float(vif), 2), "sabit_deger_orani": round(const_ratio, 4), "KABUL": kabul})
        print(f"  {cand}: delta={delta:.4f} MI={mi:.5f} max|rho|={max_spearman:.4f} const={const_ratio:.4f} -> {'KABUL' if kabul else 'RED'}", flush=True)

    result_df = pd.DataFrame(rows)
    result_df.to_csv(TABLES_DIR / "v2_candidate_features.csv", index=False)
    accepted = result_df.loc[result_df["KABUL"], "oznitelik"].tolist()
    print(f"  Kabul edilenler: {accepted}", flush=True)
    return accepted


def step_ablation(train, val, accepted):
    """Kabul edilen adaylarin marjinal katkisini kontrollu ablasyonla test eder
    (sabit-hiperparametreli LightGBM, train'de egitim, val'de olcum). Nitel
    karar kurali (v1'deki gibi): olcum gurultu-duzeyinde ise (~0.0005 F1 alti)
    eklenmez; sayisal bir onceden-ilan-edilmis esik yoktur (bu, v1 pasindaki
    ayni durum icin de gecerliydi ve makalede boyle aciklanmistir)."""
    print("\n[2A-ablasyon] Kabul edilen adaylarin ablasyon testi (train v2 fit, val v2 olcum)", flush=True)
    if not accepted:
        print("  Kabul edilen aday yok, ablasyon atlaniyor.", flush=True)
        return [], 0.0
    base_features = [c for c in train.columns if c not in (LABEL_COL, BIN_COL)]
    train_ext, val_ext = add_candidate_features(train), add_candidate_features(val)
    y_train, y_val = train_ext[BIN_COL].values, val_ext[BIN_COL].values
    lgbm_params = dict(n_estimators=400, learning_rate=0.05, max_depth=-1, num_leaves=63,
                        random_state=RANDOM_STATE, n_jobs=-1, verbosity=-1)
    results = {}
    for name, feats in [("baseline", base_features), ("extended", base_features + accepted)]:
        model = LGBMClassifier(**lgbm_params)
        model.fit(train_ext[feats], y_train)
        proba = model.predict_proba(val_ext[feats])[:, 1]
        pred = (proba >= 0.5).astype(int)
        results[name] = f1_score(y_val, pred)
    delta_f1 = results["extended"] - results["baseline"]
    print(f"  baseline F1={results['baseline']:.4f}  extended F1={results['extended']:.4f}  deltaF1={delta_f1:+.4f}", flush=True)
    pd.DataFrame([{"varyant": k, "f1": v} for k, v in results.items()]).to_csv(
        TABLES_DIR / "v2_ablation_results.csv", index=False)
    keep = accepted if abs(delta_f1) >= 0.0005 else []
    print(f"  -> {'Eklendi' if keep else 'Eklenmedi (gurultu duzeyinde/nitel karar)'}: {keep}", flush=True)
    return keep, delta_f1


# ============================================================================
# ADIM 2B -- ON ISLEME KARARLARI (olcekleme, dengesizlik, esik) -- train/val SADECE
# ============================================================================
def evaluate_at_threshold(y_true, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {"f1": f1_score(y_true, pred), "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred), "accuracy": accuracy_score(y_true, pred),
            "roc_auc": roc_auc_score(y_true, proba), "fpr": fp / (fp + tn)}


def step_preprocessing(train, val, feature_cols):
    print("\n" + "=" * 70 + "\n[2B] On isleme kararlari (olcekleme, dengesizlik, esik) -- train/val SADECE\n" + "=" * 70, flush=True)
    X_train, y_train = train[feature_cols], train[BIN_COL].values
    X_val, y_val = val[feature_cols], val[BIN_COL].values

    # --- Olcekleme: z=(x-mu)/sigma vs z=(x-medyan)/IQR, Logistic Regression uzerinde ---
    scaling_results = []
    for name, scaler in [("none", None), ("standard", StandardScaler()), ("robust", RobustScaler())]:
        Xtr = scaler.fit_transform(X_train) if scaler else X_train.values
        Xv = scaler.transform(X_val) if scaler else X_val.values
        lr = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
        lr.fit(Xtr, y_train)
        m = evaluate_at_threshold(y_val, lr.predict_proba(Xv)[:, 1], 0.5)
        m["olcekleme"] = name
        scaling_results.append(m)
        print(f"  [olcekleme] {name}: F1={m['f1']:.4f}", flush=True)
    pd.DataFrame(scaling_results).to_csv(TABLES_DIR / "v2_scaling_comparison_lr.csv", index=False)

    # --- Dengesizlik: yok / class_weight='balanced' / SMOTE, LightGBM uzerinde ---
    lgbm_params = dict(n_estimators=400, learning_rate=0.05, max_depth=-1, num_leaves=63,
                        random_state=RANDOM_STATE, n_jobs=-1, verbosity=-1)
    imbalance_results, probas = [], {}
    m0 = LGBMClassifier(**lgbm_params); m0.fit(X_train, y_train)
    probas["yok"] = m0.predict_proba(X_val)[:, 1]
    r0 = evaluate_at_threshold(y_val, probas["yok"], 0.5); r0["strateji"] = "yok"; imbalance_results.append(r0)

    m1 = LGBMClassifier(**lgbm_params, class_weight="balanced"); m1.fit(X_train, y_train)
    probas["class_weight"] = m1.predict_proba(X_val)[:, 1]
    r1 = evaluate_at_threshold(y_val, probas["class_weight"], 0.5); r1["strateji"] = "class_weight"; imbalance_results.append(r1)

    sm = SMOTE(random_state=RANDOM_STATE)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    m2 = LGBMClassifier(**lgbm_params); m2.fit(X_res, y_res)
    probas["smote"] = m2.predict_proba(X_val)[:, 1]
    r2 = evaluate_at_threshold(y_val, probas["smote"], 0.5); r2["strateji"] = "smote"; imbalance_results.append(r2)

    imbalance_df = pd.DataFrame(imbalance_results)
    imbalance_df.to_csv(TABLES_DIR / "v2_imbalance_comparison_lgbm.csv", index=False)
    print(imbalance_df[["strateji", "f1", "recall", "fpr"]].to_string(index=False), flush=True)
    best_strategy = imbalance_df.loc[imbalance_df["f1"].idxmax(), "strateji"]
    print(f"  -> En iyi strateji (F1): {best_strategy}", flush=True)

    # --- Esik: F1-optimal (en iyi dengesizlik stratejisiyle) ---
    best_proba = probas[best_strategy]
    prec, rec, thresholds = precision_recall_curve(y_val, best_proba)
    f1s = 2 * prec * rec / (prec + rec + 1e-12)
    best_idx = int(np.argmax(f1s[:-1]))
    best_threshold = float(thresholds[best_idx])
    print(f"  -> F1-optimal esik: {best_threshold:.4f} (F1={f1s[best_idx]:.4f} vs varsayilan 0.5: F1={evaluate_at_threshold(y_val, best_proba, 0.5)['f1']:.4f})", flush=True)

    naive_pred = np.zeros_like(y_val)
    naive_acc, naive_f1 = accuracy_score(y_val, naive_pred), f1_score(y_val, naive_pred, zero_division=0)
    print(f"  -> Naif 'hep Benign' taban: Accuracy={naive_acc:.4f} F1={naive_f1:.4f}", flush=True)
    pd.Series({"naif_accuracy": naive_acc, "naif_f1": naive_f1, "en_iyi_strateji": best_strategy,
               "esik": best_threshold}).to_csv(TABLES_DIR / "v2_preprocessing_summary.csv", header=["deger"])
    return best_strategy, best_threshold


# ============================================================================
# ADIM 2C -- MODEL KARSILASTIRMASI (6 model, esit 5-konfig butce, hand-picked) -- train/val
# ============================================================================
N_BUDGET = 5
HP_GRIDS = {
    "LogisticRegression": [{"C": c} for c in [0.01, 0.1, 1, 10, 100]],
    "RandomForest": [
        {"n_estimators": 100, "max_depth": 10}, {"n_estimators": 150, "max_depth": 15},
        {"n_estimators": 200, "max_depth": 20}, {"n_estimators": 200, "max_depth": None},
        {"n_estimators": 300, "max_depth": 25}],
    "XGBoost": [
        {"max_depth": 3, "learning_rate": 0.1, "n_estimators": 200},
        {"max_depth": 5, "learning_rate": 0.1, "n_estimators": 200},
        {"max_depth": 5, "learning_rate": 0.05, "n_estimators": 400},
        {"max_depth": 7, "learning_rate": 0.05, "n_estimators": 400},
        {"max_depth": 7, "learning_rate": 0.1, "n_estimators": 300}],
    "LightGBM": [
        {"num_leaves": 31, "learning_rate": 0.1, "n_estimators": 200},
        {"num_leaves": 63, "learning_rate": 0.05, "n_estimators": 400},
        {"num_leaves": 63, "learning_rate": 0.1, "n_estimators": 300},
        {"num_leaves": 127, "learning_rate": 0.05, "n_estimators": 400},
        {"num_leaves": 127, "learning_rate": 0.1, "n_estimators": 200}],
    "CatBoost": [
        {"depth": 4, "learning_rate": 0.1, "iterations": 200},
        {"depth": 6, "learning_rate": 0.1, "iterations": 300},
        {"depth": 6, "learning_rate": 0.05, "iterations": 400},
        {"depth": 8, "learning_rate": 0.05, "iterations": 300},
        {"depth": 8, "learning_rate": 0.1, "iterations": 200}],
    "MLP": [
        {"hidden_layer_sizes": (32,)}, {"hidden_layer_sizes": (64,)},
        {"hidden_layer_sizes": (64, 32)}, {"hidden_layer_sizes": (128, 64)},
        {"hidden_layer_sizes": (64, 32, 16)}],
}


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


def step_model_comparison(train, val, feature_cols):
    print("\n" + "=" * 70 + "\n[2C] Model karsilastirmasi (6 aile, esit 5-konfig butce) -- train/val SADECE\n" + "=" * 70, flush=True)
    scaler, (train_s, val_s) = fit_transform_scaler(train, val, feature_cols=feature_cols)
    joblib.dump(scaler, MODELS_DIR / "robust_scaler.joblib")
    y_train, y_val = train[BIN_COL].values, val[BIN_COL].values

    all_results = []
    for model_name, grid in HP_GRIDS.items():
        best = None
        for params in grid:
            t0 = time.time()
            model = build_model(model_name, params)
            model.fit(train_s, y_train)
            fit_time = time.time() - t0
            proba = model.predict_proba(val_s)[:, 1]
            f1_at_05 = f1_score(y_val, (proba >= 0.5).astype(int))
            if best is None or f1_at_05 > best["f1_at_05"]:
                best = {"params": params, "model": model, "proba": proba, "f1_at_05": f1_at_05, "fit_time": fit_time}
        prec, rec, thresholds = precision_recall_curve(y_val, best["proba"])
        f1s = 2 * prec * rec / (prec + rec + 1e-12)
        best_idx = int(np.argmax(f1s[:-1]))
        opt_threshold = float(thresholds[best_idx])
        final_metrics = evaluate_at_threshold(y_val, best["proba"], opt_threshold)
        model_path = MODELS_DIR / f"{model_name}.joblib"
        joblib.dump(best["model"], model_path)
        size_mb = model_path.stat().st_size / (1024 * 1024)
        result = {"model": model_name, "best_params": json.dumps(best["params"], default=str),
                  "esik": round(opt_threshold, 4), **{k: round(v, 4) for k, v in final_metrics.items()},
                  "egitim_sn": round(best["fit_time"], 2), "model_boyutu_mb": round(size_mb, 3)}
        all_results.append(result)
        print(f"  {model_name}: F1={final_metrics['f1']:.4f} esik={opt_threshold:.4f} ({best['fit_time']:.1f}s)", flush=True)

    results_df = pd.DataFrame(all_results)
    results_df.to_csv(TABLES_DIR / "v2_model_comparison.csv", index=False)
    print(results_df[["model", "esik", "f1", "roc_auc", "egitim_sn"]].to_string(index=False), flush=True)
    return results_df


# ============================================================================
# ADIM 2D -- 5-KATLI CV (hand-picked konfigurasyonlarla, train v2 SADECE)
# ============================================================================
def step_cross_validation(train, feature_cols, comp_df):
    print("\n" + "=" * 70 + "\n[2D] 5-katli stratified CV (train v2 SADECE)\n" + "=" * 70, flush=True)
    y = train[BIN_COL].values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    all_rows = []
    for _, row in comp_df.iterrows():
        model_name, params, threshold = row["model"], json.loads(row["best_params"]), row["esik"]
        fold_f1s = []
        for tr_idx, te_idx in skf.split(train[feature_cols], y):
            X_tr, X_te = train[feature_cols].iloc[tr_idx], train[feature_cols].iloc[te_idx]
            y_tr, y_te = y[tr_idx], y[te_idx]
            scaler = RobustScaler()
            X_tr_s = pd.DataFrame(scaler.fit_transform(X_tr), columns=feature_cols, index=X_tr.index)
            X_te_s = pd.DataFrame(scaler.transform(X_te), columns=feature_cols, index=X_te.index)
            model = build_model(model_name, params)
            model.fit(X_tr_s, y_tr)
            proba = model.predict_proba(X_te_s)[:, 1]
            fold_f1s.append(f1_score(y_te, (proba >= threshold).astype(int)))
        all_rows.append({"model": model_name, "f1_mean": np.mean(fold_f1s), "f1_std": np.std(fold_f1s),
                          "f1_fold_values": ";".join(f"{v:.4f}" for v in fold_f1s)})
        print(f"  {model_name}: F1 mean={np.mean(fold_f1s):.4f} std={np.std(fold_f1s):.4f}", flush=True)
    cv_df = pd.DataFrame(all_rows)
    cv_df.to_csv(TABLES_DIR / "v2_cv_results.csv", index=False)
    return cv_df


def main():
    print("Veri yukleniyor (v2 dedup-once-split)...", flush=True)
    train, val, _test, feature_cols = load_splits()
    print(f"  train={len(train):,}  val={len(val):,}  (test yuklendi ama KULLANILMIYOR)", flush=True)

    accepted = step_feature_engineering(train)
    kept, delta_f1 = step_ablation(train, val, accepted)
    # v1 ile TUTARLI karar: ablasyon marjinal/gurultu-duzeyinde ise 39-oznitelik
    # tabani KORUNUR (bu calismada da ayni sonuc: kept muhtemelen bos olacak).
    best_strategy, best_threshold = step_preprocessing(train, val, feature_cols)
    comp_df = step_model_comparison(train, val, feature_cols)
    cv_df = step_cross_validation(train, feature_cols, comp_df)

    print("\n" + "=" * 70 + "\nv2 Adim 2 TAMAMLANDI.\n" + "=" * 70, flush=True)
    print(f"Oznitelik sayisi (final): {len(feature_cols)} (ablasyon sonucu eklenen: {len(kept)})", flush=True)
    print(f"En iyi dengesizlik stratejisi: {best_strategy}, esik: {best_threshold:.4f}", flush=True)
    print("\nModel karsilastirma sonucu:\n", comp_df[["model", "f1", "esik"]].to_string(index=False), flush=True)
    print("\n5-katli CV sonucu:\n", cv_df[["model", "f1_mean", "f1_std"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
