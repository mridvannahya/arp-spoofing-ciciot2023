"""
Faz 2 - Adim son: Kabul edilen aday ozniteliklerle ablation.
Baz kume (39 oznitelik) vs Genisletilmis kume (39 + kabul edilenler),
LightGBM (SABIT/varsayilana yakin hiperparametrelerle -- hiperparametre
aramasi Faz 4'e ait, burada AMAC sadece oznitelik kumesinin etkisini
izole etmek), egitim train uzerinde, degerlendirme validation uzerinde
(test setine dokunulmuyor).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
TABLES_DIR = ROOT / "results" / "tables"
RANDOM_STATE = 42
EPS = 1e-6
LABEL_COL = "multiclass_label"
BIN_COL = "binary_label"

# Faz 2'de on-test sonucu KABUL edilen adaylar (bkz. results/tables/phase2_candidate_features.csv)
ACCEPTED_CANDIDATES = ["size_cv", "ttl_deviation", "size_range_ratio"]


def add_candidate_features(df: pd.DataFrame) -> pd.DataFrame:
    """03_feature_engineering.py ile AYNI formuller (tek kaynaktan sapma olmasin
    diye burada da tanimli tutuluyor; ikisi de docs/decisions.md'deki formullerle
    birebir eslesir)."""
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


def evaluate(model, X, y):
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)  # Faz 2'de esik henuz optimize edilmedi (Faz 3/4 konusu) -> 0.5 sabit
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "f1": f1_score(y, pred),
        "precision": precision_score(y, pred),
        "recall": recall_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
        "fpr": fp / (fp + tn),
    }


def main():
    print("Veri yukleniyor...")
    train = pd.read_csv(DATA_DIR / "train.csv")
    val = pd.read_csv(DATA_DIR / "validation.csv")

    base_features = [c for c in train.columns if c not in (LABEL_COL, BIN_COL)]
    train_ext = add_candidate_features(train)
    val_ext = add_candidate_features(val)

    y_train = train_ext[BIN_COL].values
    y_val = val_ext[BIN_COL].values

    extended_features = base_features + ACCEPTED_CANDIDATES

    lgbm_params = dict(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=-1,
        num_leaves=63,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1,
    )

    results = []
    for name, feat_cols in [("baseline_39", base_features), ("genisletilmis_42", extended_features)]:
        print(f"\n=== {name} ({len(feat_cols)} oznitelik) egitiliyor ===")
        model = LGBMClassifier(**lgbm_params)
        model.fit(train_ext[feat_cols], y_train)
        metrics = evaluate(model, val_ext[feat_cols], y_val)
        metrics["varyant"] = name
        metrics["n_oznitelik"] = len(feat_cols)
        results.append(metrics)
        print(f"  F1={metrics['f1']:.4f}  Precision={metrics['precision']:.4f}  Recall={metrics['recall']:.4f}  ROC-AUC={metrics['roc_auc']:.4f}  FPR={metrics['fpr']:.4f}")

    results_df = pd.DataFrame(results)[["varyant", "n_oznitelik", "f1", "precision", "recall", "roc_auc", "fpr"]]
    results_df.to_csv(TABLES_DIR / "phase2_ablation_results.csv", index=False)
    print("\n", results_df.to_string(index=False))

    delta_f1 = results_df.loc[results_df.varyant == "genisletilmis_42", "f1"].values[0] - \
               results_df.loc[results_df.varyant == "baseline_39", "f1"].values[0]
    print(f"\nDelta F1 (genisletilmis - baseline) = {delta_f1:+.4f}")

    print("\nTAMAMLANDI.")


if __name__ == "__main__":
    main()
