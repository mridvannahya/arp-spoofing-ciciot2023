"""
Faz 3: On isleme kararlari - HER BIRI KIYASLANARAK.

1) Olcekleme: None vs StandardScaler vs RobustScaler -- Logistic Regression ile
   (mesafe/margin-duyarli bir model, tree-based degil; secimin GERCEKTEN etkili
   oldugu bir model uzerinde test edilmesi gerekir). Ek olarak LightGBM ile
   TEK bir hizli kontrol yapilir: agac modelleri olcekten teorik olarak
   BAGIMSIZDIR, bu kontrol o teoriyi ampirik olarak dogrular.
2) Dengesizlik: yok vs class_weight='balanced' vs SMOTE -- LightGBM ile
   (Faz 4'teki ana model adayi).
3) Esik secimi: en iyi denge stratejisiyle validation uzerinde F1-optimal esik.
4) Metrik gerekcesi: naif "hep Benign" accuracy hesaplanir.

SIZINTI KURALI: RobustScaler/StandardScaler/SMOTE HEPSI SADECE train uzerinde
fit edilir; validation sadece transform/degerlendirme icin kullanilir.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix, precision_recall_curve, accuracy_score
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
import time

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
TABLES_DIR = ROOT / "results" / "tables"
RANDOM_STATE = 42
LABEL_COL = "multiclass_label"
BIN_COL = "binary_label"

LGBM_PARAMS = dict(
    n_estimators=400, learning_rate=0.05, max_depth=-1, num_leaves=63,
    random_state=RANDOM_STATE, n_jobs=-1, verbosity=-1,
)


def evaluate_at_threshold(y_true, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "f1": f1_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "accuracy": accuracy_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, proba),
        "fpr": fp / (fp + tn),
    }


def main():
    print("Veri yukleniyor...")
    train = pd.read_csv(DATA_DIR / "train.csv")
    val = pd.read_csv(DATA_DIR / "validation.csv")
    feature_cols = [c for c in train.columns if c not in (LABEL_COL, BIN_COL)]
    X_train, y_train = train[feature_cols], train[BIN_COL].values
    X_val, y_val = val[feature_cols], val[BIN_COL].values

    # =====================================================================
    # 1) OLCEKLEME KIYASLAMASI (Logistic Regression)
    # =====================================================================
    print("\n[1/4] Olcekleme kiyaslamasi (Logistic Regression)...")
    scaling_results = []
    for name, scaler in [("none", None), ("standard", StandardScaler()), ("robust", RobustScaler())]:
        t0 = time.time()
        if scaler is not None:
            Xtr = scaler.fit_transform(X_train)
            Xv = scaler.transform(X_val)
        else:
            Xtr, Xv = X_train.values, X_val.values
        lr = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
        lr.fit(Xtr, y_train)
        proba = lr.predict_proba(Xv)[:, 1]
        m = evaluate_at_threshold(y_val, proba, 0.5)
        m["olcekleme"] = name
        m["sure_sn"] = round(time.time() - t0, 1)
        scaling_results.append(m)
        print(f"  {name}: F1={m['f1']:.4f} Precision={m['precision']:.4f} Recall={m['recall']:.4f} ({m['sure_sn']}s)")
    scaling_df = pd.DataFrame(scaling_results)[["olcekleme", "f1", "precision", "recall", "roc_auc", "fpr", "sure_sn"]]
    scaling_df.to_csv(TABLES_DIR / "phase3_scaling_comparison_lr.csv", index=False)

    # LightGBM olcek-bagimsizlik hizli kontrolu
    print("  LightGBM olcek-bagimsizlik kontrolu...")
    lgbm_none = LGBMClassifier(**LGBM_PARAMS)
    lgbm_none.fit(X_train, y_train)
    f1_none = f1_score(y_val, (lgbm_none.predict_proba(X_val)[:, 1] >= 0.5).astype(int))

    robust = RobustScaler()
    Xtr_r = robust.fit_transform(X_train)
    Xv_r = robust.transform(X_val)
    lgbm_robust = LGBMClassifier(**LGBM_PARAMS)
    lgbm_robust.fit(Xtr_r, y_train)
    f1_robust = f1_score(y_val, (lgbm_robust.predict_proba(Xv_r)[:, 1] >= 0.5).astype(int))
    print(f"  LightGBM F1 (olceksiz)={f1_none:.4f}  F1 (RobustScaler)={f1_robust:.4f}  |fark|={abs(f1_none-f1_robust):.4f}")
    pd.Series({"lgbm_f1_olceksiz": f1_none, "lgbm_f1_robust": f1_robust, "fark": abs(f1_none - f1_robust)}).to_csv(
        TABLES_DIR / "phase3_lgbm_scale_invariance_check.csv", header=["deger"]
    )

    # =====================================================================
    # 2) DENGESIZLIK KIYASLAMASI (LightGBM)
    # =====================================================================
    print("\n[2/4] Dengesizlik kiyaslamasi (LightGBM)...")
    imbalance_results = []

    t0 = time.time()
    m0 = LGBMClassifier(**LGBM_PARAMS)
    m0.fit(X_train, y_train)
    proba0 = m0.predict_proba(X_val)[:, 1]
    r0 = evaluate_at_threshold(y_val, proba0, 0.5)
    r0.update({"strateji": "yok", "sure_sn": round(time.time() - t0, 1)})
    imbalance_results.append(r0)
    print(f"  yok: F1={r0['f1']:.4f} Recall={r0['recall']:.4f} FPR={r0['fpr']:.4f} ({r0['sure_sn']}s)")

    t0 = time.time()
    m1 = LGBMClassifier(**LGBM_PARAMS, class_weight="balanced")
    m1.fit(X_train, y_train)
    proba1 = m1.predict_proba(X_val)[:, 1]
    r1 = evaluate_at_threshold(y_val, proba1, 0.5)
    r1.update({"strateji": "class_weight", "sure_sn": round(time.time() - t0, 1)})
    imbalance_results.append(r1)
    print(f"  class_weight: F1={r1['f1']:.4f} Recall={r1['recall']:.4f} FPR={r1['fpr']:.4f} ({r1['sure_sn']}s)")

    t0 = time.time()
    sm = SMOTE(random_state=RANDOM_STATE)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    print(f"  SMOTE sonrasi: {len(X_res):,} satir ({(time.time()-t0):.1f}s resample)")
    m2 = LGBMClassifier(**LGBM_PARAMS)
    m2.fit(X_res, y_res)
    proba2 = m2.predict_proba(X_val)[:, 1]
    r2 = evaluate_at_threshold(y_val, proba2, 0.5)
    r2.update({"strateji": "smote", "sure_sn": round(time.time() - t0, 1)})
    imbalance_results.append(r2)
    print(f"  smote: F1={r2['f1']:.4f} Recall={r2['recall']:.4f} FPR={r2['fpr']:.4f} ({r2['sure_sn']}s)")

    imbalance_df = pd.DataFrame(imbalance_results)[["strateji", "f1", "precision", "recall", "roc_auc", "fpr", "sure_sn"]]
    imbalance_df.to_csv(TABLES_DIR / "phase3_imbalance_comparison_lgbm.csv", index=False)
    print("\n", imbalance_df.to_string(index=False))

    best_strategy = imbalance_df.loc[imbalance_df["f1"].idxmax(), "strateji"]
    print(f"\nEn iyi dengesizlik stratejisi (F1'e gore): {best_strategy}")

    # =====================================================================
    # 3) ESIK SECIMI (en iyi denge stratejisiyle, F1-optimal, validation)
    # =====================================================================
    print("\n[3/4] Esik secimi (F1-optimal, validation)...")
    best_proba = {"yok": proba0, "class_weight": proba1, "smote": proba2}[best_strategy]
    prec, rec, thresholds = precision_recall_curve(y_val, best_proba)
    f1s = 2 * prec * rec / (prec + rec + 1e-12)
    best_idx = np.argmax(f1s[:-1])  # thresholds bir eleman kisa
    best_threshold = float(thresholds[best_idx])
    best_f1_at_threshold = float(f1s[best_idx])
    m_default = evaluate_at_threshold(y_val, best_proba, 0.5)
    m_optimal = evaluate_at_threshold(y_val, best_proba, best_threshold)
    print(f"  Varsayilan esik (0.5): F1={m_default['f1']:.4f}")
    print(f"  F1-optimal esik ({best_threshold:.4f}): F1={m_optimal['f1']:.4f}")
    threshold_df = pd.DataFrame([
        {"esik": 0.5, **m_default},
        {"esik": best_threshold, **m_optimal},
    ])
    threshold_df.to_csv(TABLES_DIR / "phase3_threshold_selection.csv", index=False)

    # =====================================================================
    # 4) METRIK GEREKCESI: naif "hep Benign" accuracy
    # =====================================================================
    print("\n[4/4] Metrik gerekcesi: naif baseline...")
    naive_pred = np.zeros_like(y_val)
    naive_acc = accuracy_score(y_val, naive_pred)
    naive_f1 = f1_score(y_val, naive_pred, zero_division=0)
    print(f"  Naif 'hep Benign' tahmini: Accuracy={naive_acc:.4f}  F1(ARP sinifi)={naive_f1:.4f}")
    pd.Series({"naif_accuracy": naive_acc, "naif_f1_arp_sinifi": naive_f1}).to_csv(
        TABLES_DIR / "phase3_naive_baseline.csv", header=["deger"]
    )

    print("\nTAMAMLANDI.")


if __name__ == "__main__":
    main()
