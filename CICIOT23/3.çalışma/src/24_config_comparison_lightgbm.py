"""
Faz 3 ON-KARAR -- El-secilmis LightGBM konfigurasyonu (Faz 4) ile Optuna'nin
bulduğu konfigurasyon (Faz 2.2) arasindaki fark GERCEK MI yoksa GURULTU
DUZEYINDE MI sorusuna, TERCIH DEGIL OLCUMLE cevap verir. Kullanici talimati:
"Karar (A) mi (B) mi -- bunu ölçüm belirleyecek, senin tercihin değil."

IKI BAGIMSIZ KANIT:
 1. AYNI 5-katli CV protokolu (07_cross_validation.py ile BIREBIR ayni:
    StratifiedKFold(5, shuffle=True, random_state=42), fold-ici RobustScaler,
    train.csv uzerinde) -- iki konfigurasyon icin de.
 2. ESLESTIRILMIS bootstrap GA -- VALIDATION setinde (TEST DEGIL -- test'e
    bu asamada dokunulmuyor). Her iki konfig TAM train'de egitilip validation'da
    degerlendirilir, kendi F1-optimal esigi ile; 1000 bootstrap tekrari AYNI
    indekslerle iki konfigi de yeniden orneklüyerek fark GA'si hesaplanir.

KARAR KURALI: fark GA'si sifiri ICERIYORSA -> el-secilmis konfigurasyon
(sadelik ilkesi) SAVUNULUR. SIFIRI DISLIYORSA -> Optuna konfigurasyonuna
GECILMESI GEREKIR (ve Faz 2.1/2.3/2.4 o modelle YENIDEN yapilir).
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import f1_score, precision_recall_curve
from lightgbm import LGBMClassifier

from pipeline import load_splits, RANDOM_STATE

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
N_FOLDS = 5
N_BOOTSTRAP = 1000

CONFIGS = {
    "hand_picked": {"num_leaves": 127, "learning_rate": 0.05, "n_estimators": 400},
    "optuna": {
        "n_estimators": 291, "learning_rate": 0.13030669697432803, "num_leaves": 216,
        "max_depth": 14, "min_child_samples": 91, "subsample": 0.6593498107728603,
        "colsample_bytree": 0.6666742934066047, "reg_alpha": 1.6973071314380033,
        "reg_lambda": 0.005679520145460026,
    },
}


def build(params):
    return LGBMClassifier(random_state=RANDOM_STATE, n_jobs=-1, verbosity=-1, **params)


def main():
    train, val, _test, feature_cols = load_splits()
    y_train = train["binary_label"].values
    y_val = val["binary_label"].values

    # =====================================================================
    # 1) AYNI 5-katli CV protokolu (07_cross_validation.py ile birebir)
    # =====================================================================
    print("=== 1) 5-katlı CV karşılaştırması (train.csv, aynı fold'lar) ===\n")
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fold_indices = list(skf.split(train[feature_cols], y_train))

    cv_f1 = {name: [] for name in CONFIGS}
    for name, params in CONFIGS.items():
        print(f"--- {name}: {params} ---")
        for fold_i, (tr_idx, te_idx) in enumerate(fold_indices):
            X_tr, X_te = train[feature_cols].iloc[tr_idx], train[feature_cols].iloc[te_idx]
            y_tr, y_te = y_train[tr_idx], y_train[te_idx]
            scaler = RobustScaler()
            X_tr_s = pd.DataFrame(scaler.fit_transform(X_tr), columns=feature_cols, index=X_tr.index)
            X_te_s = pd.DataFrame(scaler.transform(X_te), columns=feature_cols, index=X_te.index)
            model = build(params)
            model.fit(X_tr_s, y_tr)
            proba = model.predict_proba(X_te_s)[:, 1]
            pred = (proba >= 0.5).astype(int)
            f1 = f1_score(y_te, pred)
            cv_f1[name].append(f1)
            print(f"  fold {fold_i+1}/{N_FOLDS}: F1={f1:.4f}")
        print(f"  -> mean={np.mean(cv_f1[name]):.4f} std={np.std(cv_f1[name]):.4f}\n")

    cv_rows = [{"config": name, "f1_mean": np.mean(v), "f1_std": np.std(v),
                "f1_fold_values": ";".join(f"{x:.4f}" for x in v)} for name, v in cv_f1.items()]
    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(TABLES_DIR / "phase3_config_comparison_5fold_cv.csv", index=False)
    print(cv_df[["config", "f1_mean", "f1_std"]].to_string(index=False))

    # =====================================================================
    # 2) ESLESTIRILMIS bootstrap GA -- VALIDATION setinde (TEST DEGIL)
    # =====================================================================
    print("\n=== 2) Eşleştirilmiş bootstrap GA (VALIDATION seti, n={:,}) ===\n".format(len(val)))
    scaler_full = RobustScaler()
    train_full_s = pd.DataFrame(scaler_full.fit_transform(train[feature_cols]), columns=feature_cols, index=train.index)
    val_full_s = pd.DataFrame(scaler_full.transform(val[feature_cols]), columns=feature_cols, index=val.index)

    preds, probas, thresholds = {}, {}, {}
    for name, params in CONFIGS.items():
        t0 = time.time()
        model = build(params)
        model.fit(train_full_s, y_train)
        proba = model.predict_proba(val_full_s)[:, 1]
        prec, rec, thr = precision_recall_curve(y_val, proba)
        f1s = 2 * prec * rec / (prec + rec + 1e-12)
        best_idx = int(np.argmax(f1s[:-1]))
        threshold = float(thr[best_idx])
        pred = (proba >= threshold).astype(int)
        probas[name] = proba
        preds[name] = pred
        thresholds[name] = threshold
        point_f1 = f1_score(y_val, pred)
        print(f"{name}: val F1={point_f1:.4f} eşik={threshold:.4f} ({time.time()-t0:.1f}s)")

    n = len(val)
    rng = np.random.RandomState(RANDOM_STATE)
    boot_f1 = {name: np.empty(N_BOOTSTRAP) for name in CONFIGS}
    for b in range(N_BOOTSTRAP):
        idx = rng.randint(0, n, size=n)
        y_b = y_val[idx]
        for name in CONFIGS:
            pred_b = preds[name][idx]
            boot_f1[name][b] = f1_score(y_b, pred_b, zero_division=0)

    diff = boot_f1["optuna"] - boot_f1["hand_picked"]
    diff_lo, diff_hi = np.percentile(diff, [2.5, 97.5])
    excludes_zero = (diff_lo > 0) or (diff_hi < 0)
    point_diff = f1_score(y_val, preds["optuna"]) - f1_score(y_val, preds["hand_picked"])

    print(f"\nFark (Optuna - El-seçilmiş) nokta tahmini: {point_diff:+.4f}")
    print(f"Fark %95 GA: [{diff_lo:+.4f}, {diff_hi:+.4f}]")
    print(f"SIFIRI DIŞLIYOR MU: {excludes_zero}")

    result = pd.Series({
        "point_diff_optuna_minus_handpicked": point_diff,
        "ga_alt": diff_lo, "ga_ust": diff_hi, "sifiri_disliyor_mu": excludes_zero,
        "handpicked_threshold": thresholds["hand_picked"], "optuna_threshold": thresholds["optuna"],
        "handpicked_val_f1": f1_score(y_val, preds["hand_picked"]),
        "optuna_val_f1": f1_score(y_val, preds["optuna"]),
    })
    result.to_csv(TABLES_DIR / "phase3_config_comparison_bootstrap_verdict.csv", header=["deger"])

    print("\n=== KARAR ===")
    if excludes_zero:
        print("SONUÇ: Fark İSTATİSTİKSEL OLARAK AYIRT EDİLEBİLİR (GA sıfırı dışlıyor).")
        print("ÖNERİ: Optuna konfigürasyonuna GEÇİLMELİ, Faz 2.1/2.3/2.4 o modelle YENİDEN yapılmalı.")
    else:
        print("SONUÇ: Fark %95 güvenle AYIRT EDİLEMİYOR (GA sıfırı içeriyor).")
        print("ÖNERİ: El-seçilmiş konfigürasyon SADELİK ilkesiyle KORUNABİLİR (daha az parametre, "
              "zaten yürütülen 2.1/2.3/2.4 ile tutarlı) -- bu artık savunulabilir bir gerekçe, "
              "'yeniden hesaplamaktan kaçınma' değil.")

    print("\nTAMAMLANDI.")


if __name__ == "__main__":
    main()
