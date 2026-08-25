"""
Faz 3'te kararlastirilan ORTAK pipeline: 39 oznitelik (Faz 2), RobustScaler
(train'e fit), dengesizlik stratejisi YOK. Faz 4+ tum scriptler bu modulu
kullanir (tek kaynaktan sapma olmasin diye).
"""
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
LABEL_COL = "multiclass_label"
BIN_COL = "binary_label"
RANDOM_STATE = 42
DEFAULT_THRESHOLD = 0.4417  # Faz 3'te "yok" stratejisiyle bulunan F1-optimal esik


def load_splits():
    train = pd.read_csv(DATA_DIR / "train.csv")
    val = pd.read_csv(DATA_DIR / "validation.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    feature_cols = [c for c in train.columns if c not in (LABEL_COL, BIN_COL)]
    return train, val, test, feature_cols


def fit_transform_scaler(train_df, *other_dfs, feature_cols):
    """RobustScaler'i SADECE train'e fit eder; digerlerine sadece transform uygular.
    DataFrame olarak (sutun adlari korunarak) dondurur -- LightGBM/XGBoost/CatBoost
    uyarilarini onlemek ve okunabilirlik icin."""
    scaler = RobustScaler()
    train_scaled = pd.DataFrame(
        scaler.fit_transform(train_df[feature_cols]), columns=feature_cols, index=train_df.index
    )
    outputs = [train_scaled]
    for df in other_dfs:
        outputs.append(pd.DataFrame(
            scaler.transform(df[feature_cols]), columns=feature_cols, index=df.index
        ))
    return scaler, outputs
