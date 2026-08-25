# -*- coding: utf-8 -*-
"""v2 ortak pipeline modulu -- v1'deki pipeline.py ile AYNI mantik, SADECE
data/processed_v2 (dedup-once-split verisi) ve results/*_v2 dizinlerine isaret
eder. RANDOM_STATE ve DEFAULT_THRESHOLD kavramlari v1 ile tutarli tutulmustur;
DEFAULT_THRESHOLD v2 preprocessing-comparison adiminda YENIDEN hesaplanip
guncellenir (bkz. v2_02_full_pipeline.py)."""
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed_v2"
TABLES_DIR = ROOT / "results" / "tables_v2"
MODELS_DIR = ROOT / "results" / "models_v2"
FIGURES_DIR = ROOT / "results" / "figures_v2"
for d in (TABLES_DIR, MODELS_DIR, FIGURES_DIR):
    d.mkdir(parents=True, exist_ok=True)

LABEL_COL = "multiclass_label"
BIN_COL = "binary_label"
RANDOM_STATE = 42


def load_splits():
    train = pd.read_csv(DATA_DIR / "train.csv")
    val = pd.read_csv(DATA_DIR / "validation.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    feature_cols = [c for c in train.columns if c not in (LABEL_COL, BIN_COL)]
    return train, val, test, feature_cols


def fit_transform_scaler(train_df, *other_dfs, feature_cols):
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
