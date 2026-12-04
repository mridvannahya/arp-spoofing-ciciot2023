"""Revision analysis (Dec 2026) for the SAUCIS submission. See README.md.
Shared loader: partitions + training-only robust scaler.
"""
import numpy as np, pandas as pd, joblib
from pathlib import Path
from sklearn.preprocessing import RobustScaler
ROOT = Path(__file__).resolve().parents[1]
D = str(ROOT / "data" / "processed_v2"); M = str(ROOT / "results" / "models_v2"); T = str(ROOT / "results" / "tables_v2")
OUT = str(ROOT / "results" / "revision_v2"); Path(OUT).mkdir(parents=True, exist_ok=True)
def load():
    """Load the three partitions and fit the robust scaler on the training partition only."""
    tr = pd.read_csv(D + "/train.csv"); va = pd.read_csv(D + "/validation.csv"); te = pd.read_csv(D + "/test.csv")
    fc = [c for c in tr.columns if c not in ("multiclass_label", "binary_label")]
    sc = RobustScaler().fit(tr[fc])
    X = [pd.DataFrame(sc.transform(d[fc]), columns=fc) for d in (tr, va, te)]
    y = [d.binary_label.values for d in (tr, va, te)]
    return X, y, fc
