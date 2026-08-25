"""
Faz 3 hazirlik -- final karar (B yolu, kullanici onayi): Optuna'nin bulduğu
LightGBM konfigurasyonu, VALIDATION'da olculen istatistiksel olarak ayirt
edilebilir ustunlugu nedeniyle (bkz. phase3_config_comparison_bootstrap_verdict.csv,
fark=+0.0022, %95 GA=[+0.0015,+0.0030], sifiri disliyor) FINAL MODEL olarak
sabitlenir. Bu script modeli TAM train'de egitip diske kaydeder -- boylece
sonraki Faz 2.4/2.3 (validation-tabanli, test'e DOKUNMAYAN) yeniden-uretim
scriptleri AYNI modeli tekrar egitmek yerine YUKLER (tutarlilik + hiz).

NOT: Bu asamada TEST SETINE DOKUNULMUYOR -- sadece train (egitim) ve
validation (esik secimi) kullaniliyor, kullanicinin acik sira talimatina
uygun olarak (once 2.4, sonra 2.3, EN SON test/2.1).
"""
from pathlib import Path

import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import precision_recall_curve, f1_score
from lightgbm import LGBMClassifier

from pipeline import load_splits, RANDOM_STATE

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "results" / "models"
TABLES_DIR = ROOT / "results" / "tables"

FINAL_PARAMS = {
    "n_estimators": 291, "learning_rate": 0.13030669697432803, "num_leaves": 216,
    "max_depth": 14, "min_child_samples": 91, "subsample": 0.6593498107728603,
    "colsample_bytree": 0.6666742934066047, "reg_alpha": 1.6973071314380033,
    "reg_lambda": 0.005679520145460026,
}


def main():
    train, val, _test, feature_cols = load_splits()
    y_train = train["binary_label"].values
    y_val = val["binary_label"].values

    scaler = RobustScaler()
    train_s = pd.DataFrame(scaler.fit_transform(train[feature_cols]), columns=feature_cols, index=train.index)
    val_s = pd.DataFrame(scaler.transform(val[feature_cols]), columns=feature_cols, index=val.index)

    model = LGBMClassifier(random_state=RANDOM_STATE, n_jobs=-1, verbosity=-1, **FINAL_PARAMS)
    model.fit(train_s, y_train)

    proba = model.predict_proba(val_s)[:, 1]
    prec, rec, thr = precision_recall_curve(y_val, proba)
    f1s = 2 * prec * rec / (prec + rec + 1e-12)
    best_idx = int(np.argmax(f1s[:-1]))
    threshold = float(thr[best_idx])
    val_f1 = f1_score(y_val, (proba >= threshold).astype(int))

    joblib.dump(model, MODELS_DIR / "LightGBM_final.joblib")
    joblib.dump(scaler, MODELS_DIR / "robust_scaler_final.joblib")
    pd.Series({"esik": threshold, "val_f1": val_f1, "model": "LightGBM_final (Optuna config)"}).to_csv(
        TABLES_DIR / "phase3_final_model_info.csv", header=["deger"]
    )
    print(f"Final model kaydedildi: LightGBM_final.joblib (esik={threshold:.4f}, val F1={val_f1:.4f})")


if __name__ == "__main__":
    main()
