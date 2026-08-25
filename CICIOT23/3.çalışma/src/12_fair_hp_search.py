"""
Faz 2.2 -- Esit butceli (>=40 deneme) hiperparametre aramasi, 3-KATLI CV ile
(tek bolunme DEGIL -- onceki (arsivlenen) arama tek-bolunme kullanmisti, bu
yeni kapsamda YETERSIZ sayildi). 39 OZNITELIK (kapsam disi etkilesim
ozniteligi YOK).

KAPSAM: LightGBM, XGBoost, CatBoost, RandomForest -- DORT model, TAMAMI
aranir. (Ilk taslakta RandomForest "kaynak maliyeti zaten dezavantajli"
gerekcesiyle aramadan disarida birakilmisti -- kullanici bunu REDDETTI:
bir modelin SECILMEMESI kaynak maliyetine dayanabilir, ama ARANMAMASI
dayanamaz. Bootstrap sonuclarinda RF ucuncu sirada (F1=0.9163) ve
LightGBM'e sadece 0.005 uzaklikta -- "zaten rekabet disi" savi zayifti.
Simdi: RF de AYNI protokolle (40 deneme, AYNI 3 fold, AYNI sabit
indeksler) aranir. Ayarlandiktan sonra hala geride kalirsa bu bulgu
ZAYIFLATMAZ -- GUCLENDIRIR: "esit butceyle arandi ve yine de geride
kaldi" once-adil bir iddiadir.)

Her deneme (trial) icin: 3-katli StratifiedKFold, HER fold'da modeli egit,
validation-fold'da F1 olc, 3 fold'un ORTALAMASI o denemenin skoru olur (bu,
Optuna'nin objective fonksiyonudur). Fold indeksleri TUM modeller/denemeler
icin ONCEDEN SABITLENIR (tek bir split(...) cagrisi) -- boylece hem model
ici (40 deneme arasi) hem model arasi (4 model arasi) karsilastirma ayni
egitim/dogrulama bolunmesi uzerinden yapilir. En iyi deneme bulunduktan
sonra TAM train'de yeniden egitilip validation'da (tam) degerlendirilir.

ADALET IDDIASININ IKINCI AYAGI -- ARAMA UZAYI PARITESI: esit deneme sayisi
(40) tek basina adalet degildir; bir modelin 9 parametre uzerinde, digerinin
4 parametre uzerinde aranmasi ayni butceyi ESITSIZ SANSA cevirir. Bu yuzden
asagida SEARCH_SPACE_DOC ile her modelin (a) aranan parametre sayisi,
(b) her parametrenin araligi/dagilimi, (c) SABIT tutulan parametreler VE
NEDENLERI aciktan belgelenir; bu tablo dogrudan phase2_2_search_space_
definition.csv olarak kaydedilip makalede Bolum III.G'ye girecektir.
Parametre sayilari arasindaki kalinti asimetriler (LightGBM 9, digerleri 8)
mimari farklara (histogram yaprak-bazli buyume vs derinlik-bazli buyume)
baglanir ve asagida acikca gerekcelendirilir -- dengelenmeye CALISILMISTIR
(CatBoost'a border_count/rsm/random_strength, RF'ye criterion/max_samples/
min_impurity_decrease eklenerek 8'e cikarilmistir) ama LightGBM'in
num_leaves parametresinin XGBoost/RF/CatBoost'ta DOGRUDAN karsiligi yoktur
(XGBoost varsayilan depthwise buyumede yaprak sayisini degil derinligi
kisitlar) -- bu FARK dengelenmemistir, GEREKCESI yazilmistir.

CIKTI:
  - phase2_2_search_space_definition.csv  (arama uzayi parite tablosu)
  - phase2_2_{model}_all_trials.csv       (40 denemenin tam kaydi)
  - phase2_2_{model}_top10_trials.csv     (plato kontrolu icin ust-10)
  - phase2_2_fair_hp_search_results.csv   (final ozet: model|butce|CV F1|val F1|egitim suresi|boyut)
  - phase2_2_ranking_comparison.csv       (ESKI [tek-bolunme el-secimi VE 5-katli CV el-secimi]
                                            vs YENI [3-katli CV, Optuna] siralama kiyasi --
                                            siralama DEGISTI mi sorusuna kanit)
"""
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import optuna
from optuna.samplers import TPESampler
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import RobustScaler
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score, precision_recall_curve, confusion_matrix, roc_auc_score, average_precision_score
import joblib

from pipeline import load_splits, fit_transform_scaler, RANDOM_STATE

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
MODELS_DIR = ROOT / "results" / "models"

N_TRIALS = 40
N_CV_FOLDS = 3

optuna.logging.set_verbosity(optuna.logging.WARNING)


# =============================================================================
# ARAMA UZAYI TANIMLARI -- kod (suggest_* cagrilari) VE belge (SEARCH_SPACE_DOC)
# elle senkron tutulur; her degisiklikte IKISI DE guncellenmelidir.
# =============================================================================

def build_lgbm(trial):
    return LGBMClassifier(
        n_estimators=trial.suggest_int("n_estimators", 100, 400),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        num_leaves=trial.suggest_int("num_leaves", 15, 255),
        max_depth=trial.suggest_int("max_depth", 3, 15),
        min_child_samples=trial.suggest_int("min_child_samples", 5, 100),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        random_state=RANDOM_STATE, n_jobs=-1, verbosity=-1,
    )


def build_xgb(trial):
    return XGBClassifier(
        n_estimators=trial.suggest_int("n_estimators", 100, 400),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        max_depth=trial.suggest_int("max_depth", 3, 12),
        min_child_weight=trial.suggest_int("min_child_weight", 1, 20),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        tree_method="hist", random_state=RANDOM_STATE, n_jobs=-1, eval_metric="logloss",
    )


def build_cat(trial):
    return CatBoostClassifier(
        iterations=trial.suggest_int("iterations", 100, 400),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        depth=trial.suggest_int("depth", 3, 10),
        l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        random_strength=trial.suggest_float("random_strength", 1e-8, 10.0, log=True),
        border_count=trial.suggest_int("border_count", 32, 255),
        rsm=trial.suggest_float("rsm", 0.6, 1.0),
        bootstrap_type="Bernoulli",  # subsample'i etkinlestirmek icin SABIT (varsayilan Bayesian bootstrap subsample'i desteklemez)
        random_state=RANDOM_STATE, verbose=0, thread_count=-1,
    )


def build_rf(trial):
    return RandomForestClassifier(
        n_estimators=trial.suggest_int("n_estimators", 100, 400),
        max_depth=trial.suggest_int("max_depth", 5, 30),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20),
        max_features=trial.suggest_float("max_features", 0.3, 1.0),
        max_samples=trial.suggest_float("max_samples", 0.5, 1.0),
        min_impurity_decrease=trial.suggest_float("min_impurity_decrease", 0.0, 0.01),
        criterion=trial.suggest_categorical("criterion", ["gini", "entropy", "log_loss"]),
        bootstrap=True,  # max_samples'i etkinlestirmek icin SABIT
        random_state=RANDOM_STATE, n_jobs=-1,
    )


BUILDERS = {"LightGBM": build_lgbm, "XGBoost": build_xgb, "CatBoost": build_cat, "RandomForest": build_rf}


# Arama uzayi belgesi: (model, parametre, tur, dagilim, alt/ust veya kategoriler, sabit_mi, gerekce)
SEARCH_SPACE_DOC = [
    # --- LightGBM (9 arandi) ---
    ("LightGBM", "n_estimators", "int", "uniform", "[100, 400]", "Arandi", ""),
    ("LightGBM", "learning_rate", "float", "log-uniform", "[0.01, 0.2]", "Arandi", ""),
    ("LightGBM", "num_leaves", "int", "uniform", "[15, 255]", "Arandi",
     "Histogram-tabanli yaprak-bazli (leaf-wise) buyumeye OZGU; XGBoost/RF/CatBoost'ta DOGRUDAN karsiligi yok (bkz. asagida XGBoost/RF/CatBoost notlari) -- bu asimetri dengelenmedi, mimari fark oldugu icin gerekceli birakildi"),
    ("LightGBM", "max_depth", "int", "uniform", "[3, 15]", "Arandi", ""),
    ("LightGBM", "min_child_samples", "int", "uniform", "[5, 100]", "Arandi", ""),
    ("LightGBM", "subsample", "float", "uniform", "[0.6, 1.0]", "Arandi", ""),
    ("LightGBM", "colsample_bytree", "float", "uniform", "[0.6, 1.0]", "Arandi", ""),
    ("LightGBM", "reg_alpha", "float", "log-uniform", "[1e-8, 10.0]", "Arandi", ""),
    ("LightGBM", "reg_lambda", "float", "log-uniform", "[1e-8, 10.0]", "Arandi", ""),
    ("LightGBM", "random_state", "int", "-", "42", "SABIT", "Reproducibilite (Altin Kural #7)"),
    ("LightGBM", "verbosity", "int", "-", "-1", "SABIT", "Log gurultusunu onlemek -- model kapasitesini etkilemez"),

    # --- XGBoost (8 arandi) ---
    ("XGBoost", "n_estimators", "int", "uniform", "[100, 400]", "Arandi", ""),
    ("XGBoost", "learning_rate", "float", "log-uniform", "[0.01, 0.2]", "Arandi", ""),
    ("XGBoost", "max_depth", "int", "uniform", "[3, 12]", "Arandi",
     "LightGBM'in num_leaves'ine kismi karsilik: derinlik-bazli (depthwise) buyumede agac karmasikligini kisitlayan ANA parametre"),
    ("XGBoost", "min_child_weight", "int", "uniform", "[1, 20]", "Arandi", "min_child_samples'in XGBoost karsiligi"),
    ("XGBoost", "subsample", "float", "uniform", "[0.6, 1.0]", "Arandi", ""),
    ("XGBoost", "colsample_bytree", "float", "uniform", "[0.6, 1.0]", "Arandi", ""),
    ("XGBoost", "reg_alpha", "float", "log-uniform", "[1e-8, 10.0]", "Arandi", ""),
    ("XGBoost", "reg_lambda", "float", "log-uniform", "[1e-8, 10.0]", "Arandi", ""),
    ("XGBoost", "tree_method", "categorical", "-", "hist", "SABIT",
     "Hesaplama tektonikligi icin (942K satirlik fold'larda 'exact' pratik degil); TUM 40 denemede AYNI sabit deger kullanildigi icin denemeler arasi karsilastirmayi ONYARGILI kilmaz"),
    ("XGBoost", "eval_metric", "categorical", "-", "logloss", "SABIT", "Sadece ic loglama; model kapasitesini etkilemez"),
    ("XGBoost", "random_state", "int", "-", "42", "SABIT", "Reproducibilite (Altin Kural #7)"),

    # --- CatBoost (8 arandi) ---
    ("CatBoost", "iterations", "int", "uniform", "[100, 400]", "Arandi", "n_estimators'in CatBoost karsiligi"),
    ("CatBoost", "learning_rate", "float", "log-uniform", "[0.01, 0.2]", "Arandi", ""),
    ("CatBoost", "depth", "int", "uniform", "[3, 10]", "Arandi", "CatBoost simetrik agaclarda derinligi 10 ile sinirlar (kutuphane kisitlamasi)"),
    ("CatBoost", "l2_leaf_reg", "float", "log-uniform", "[1.0, 20.0]", "Arandi", "reg_lambda'nin CatBoost karsiligi"),
    ("CatBoost", "subsample", "float", "uniform", "[0.6, 1.0]", "Arandi", "subsample'in CatBoost karsiligi (Bernoulli bootstrap gerektirir)"),
    ("CatBoost", "random_strength", "float", "log-uniform", "[1e-8, 10.0]", "Arandi", "reg_alpha'ya kismi karsilik: bolme skoru secimine eklenen rastgelelik"),
    ("CatBoost", "border_count", "int", "uniform", "[32, 255]", "Arandi", "num_leaves'e kismi karsilik: surekli ozniteliklerin histogram kutu (bin) sayisi"),
    ("CatBoost", "rsm", "float", "uniform", "[0.6, 1.0]", "Arandi", "colsample_bytree'nin CatBoost karsiligi (random subspace method)"),
    ("CatBoost", "bootstrap_type", "categorical", "-", "Bernoulli", "SABIT", "subsample parametresini etkinlestirmek icin gerekli (varsayilan Bayesian bootstrap subsample'i desteklemez)"),
    ("CatBoost", "random_state", "int", "-", "42", "SABIT", "Reproducibilite (Altin Kural #7)"),

    # --- RandomForest (8 arandi) ---
    ("RandomForest", "n_estimators", "int", "uniform", "[100, 400]", "Arandi", ""),
    ("RandomForest", "max_depth", "int", "uniform", "[5, 30]", "Arandi", "Bagging agaclari genelde boosting kutuklerinden daha derin buyur; alt sinir boosting'den yuksek tutuldu"),
    ("RandomForest", "min_samples_split", "int", "uniform", "[2, 20]", "Arandi", "min_child_samples/min_child_weight'e kismi karsilik"),
    ("RandomForest", "min_samples_leaf", "int", "uniform", "[1, 20]", "Arandi", ""),
    ("RandomForest", "max_features", "float", "uniform", "[0.3, 1.0]", "Arandi", "colsample_bytree'nin RF karsiligi"),
    ("RandomForest", "max_samples", "float", "uniform", "[0.5, 1.0]", "Arandi", "subsample'in RF karsiligi (bootstrap=True gerektirir)"),
    ("RandomForest", "min_impurity_decrease", "float", "uniform", "[0.0, 0.01]", "Arandi", "reg_lambda/l2_leaf_reg'e kismi karsilik: minimum bolme kazanci esigi"),
    ("RandomForest", "criterion", "categorical", "-", "{gini, entropy, log_loss}", "Arandi", "Bolme kalitesi olcutu; boosting modellerinde karsiligi yok (onlar gradyan tabanli), RF'ye ozgu ek serbestlik derecesi olarak birakildi"),
    ("RandomForest", "bootstrap", "bool", "-", "True", "SABIT", "max_samples parametresini etkinlestirmek icin gerekli"),
    ("RandomForest", "class_weight", "-", "-", "None", "SABIT",
     "Faz 3 karari (decisions.md satir 31) ile TUTARLI: dengesizlik icin HICBIR strateji (ne SMOTE ne class_weight) kullanilmiyor -- bu karar LightGBM'de test edilip TUM modellere ortak pipeline'da uygulandi, burada TEKRAR acilmiyor (Altin Kural #6)"),
    ("RandomForest", "random_state", "int", "-", "42", "SABIT", "Reproducibilite (Altin Kural #7)"),
]


def main():
    train, val, _test, feature_cols = load_splits()
    y_train = train["binary_label"].values
    y_val = val["binary_label"].values
    print(f"Arama uzayi: {len(feature_cols)} oznitelik (kapsam-ici, sadece 1. tur)", flush=True)

    # --- Arama uzayi parite tablosunu kaydet ---
    doc_df = pd.DataFrame(SEARCH_SPACE_DOC, columns=["model", "parametre", "tur", "dagilim", "aralik_veya_deger", "durum", "gerekce"])
    doc_df.to_csv(TABLES_DIR / "phase2_2_search_space_definition.csv", index=False)
    print("\n=== ARAMA UZAYI PARITESI (adalet iddiasinin 2. ayagi) ===", flush=True)
    for model_name in BUILDERS:
        n_searched = ((doc_df.model == model_name) & (doc_df.durum == "Arandi")).sum()
        n_fixed = ((doc_df.model == model_name) & (doc_df.durum == "SABIT")).sum()
        print(f"  {model_name}: {n_searched} parametre ARANDI, {n_fixed} parametre SABIT", flush=True)

    skf = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    # Fold indekslerini ONCEDEN hesapla (her trial VE her model icin AYNI fold'lar kullanilsin)
    fold_indices = list(skf.split(train[feature_cols], y_train))

    best_results = {}

    for model_name, builder in BUILDERS.items():
        print(f"\n{'='*70}\n{model_name}: Optuna arama ({N_TRIALS} deneme, {N_CV_FOLDS}-katli CV/deneme)\n{'='*70}", flush=True)
        t0 = time.time()
        trial_records = []

        def objective(trial, builder=builder, model_name=model_name):
            fold_f1s = []
            for fold_i, (tr_idx, te_idx) in enumerate(fold_indices):
                X_tr_raw, X_te_raw = train[feature_cols].iloc[tr_idx], train[feature_cols].iloc[te_idx]
                y_tr, y_te = y_train[tr_idx], y_train[te_idx]

                sc = RobustScaler()
                X_tr = pd.DataFrame(sc.fit_transform(X_tr_raw), columns=feature_cols, index=X_tr_raw.index)
                X_te = pd.DataFrame(sc.transform(X_te_raw), columns=feature_cols, index=X_te_raw.index)

                model = builder(trial)
                model.fit(X_tr, y_tr)
                proba = model.predict_proba(X_te)[:, 1]
                pred = (proba >= 0.5).astype(int)
                fold_f1s.append(f1_score(y_te, pred))

            mean_f1 = float(np.mean(fold_f1s))
            trial_records.append({"trial": trial.number, "params": dict(trial.params), "cv_f1_mean": mean_f1,
                                   "cv_f1_folds": fold_f1s})
            return mean_f1

        study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=RANDOM_STATE))

        def _log_cb(study, trial):
            print(f"    [trial {trial.number+1}/{N_TRIALS}] cv_f1={trial.value:.4f}  (en iyi so far={study.best_value:.4f})", flush=True)

        study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False, callbacks=[_log_cb])
        search_time = time.time() - t0
        print(f"  Arama tamamlandi ({search_time:.1f}s). En iyi CV F1={study.best_value:.4f}", flush=True)
        print(f"  En iyi params: {study.best_params}", flush=True)

        trials_df = pd.DataFrame(trial_records)
        trials_df.to_csv(TABLES_DIR / f"phase2_2_{model_name}_all_trials.csv", index=False)

        # En iyi 10 denemenin F1 dagilimi (plato kontrolu)
        top10 = trials_df.sort_values("cv_f1_mean", ascending=False).head(10)
        print(f"  Ust-10 deneme F1 dagilimi: min={top10.cv_f1_mean.min():.4f} medyan={top10.cv_f1_mean.median():.4f} "
              f"maks={top10.cv_f1_mean.max():.4f} std={top10.cv_f1_mean.std():.4f}", flush=True)
        top10.to_csv(TABLES_DIR / f"phase2_2_{model_name}_top10_trials.csv", index=False)

        best_results[model_name] = {"best_params": study.best_params, "cv_f1_search": study.best_value,
                                     "search_time_sn": search_time}

    # --- TAM veride yeniden egitim + ortak pipeline scaler, validation'da degerlendirme ---
    print(f"\n{'='*70}\nTAM veride yeniden egitim (39 oznitelik, ortak RobustScaler)\n{'='*70}", flush=True)
    scaler_full, (train_full_s, val_full_s) = fit_transform_scaler(train, val, feature_cols=feature_cols)

    final_rows = []
    for model_name, res in best_results.items():
        params = dict(res["best_params"])
        t0 = time.time()
        if model_name == "LightGBM":
            model = LGBMClassifier(**params, random_state=RANDOM_STATE, n_jobs=-1, verbosity=-1)
        elif model_name == "XGBoost":
            model = XGBClassifier(**params, tree_method="hist", random_state=RANDOM_STATE, n_jobs=-1, eval_metric="logloss")
        elif model_name == "CatBoost":
            model = CatBoostClassifier(**params, bootstrap_type="Bernoulli", random_state=RANDOM_STATE, verbose=0, thread_count=-1)
        else:  # RandomForest
            model = RandomForestClassifier(**params, bootstrap=True, random_state=RANDOM_STATE, n_jobs=-1)
        model.fit(train_full_s, y_train)
        fit_time = time.time() - t0

        proba = model.predict_proba(val_full_s)[:, 1]
        prec, rec, thresholds = precision_recall_curve(y_val, proba)
        f1s = 2 * prec * rec / (prec + rec + 1e-12)
        best_idx = int(np.argmax(f1s[:-1]))
        opt_threshold = float(thresholds[best_idx])
        pred = (proba >= opt_threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, pred).ravel()

        model_path = MODELS_DIR / f"{model_name}_fair_hp.joblib"
        joblib.dump(model, model_path)
        size_mb = model_path.stat().st_size / (1024 * 1024)

        final_rows.append({
            "model": model_name, "n_oznitelik": len(feature_cols), "butce_deneme": N_TRIALS,
            "cv_katlama": N_CV_FOLDS, "best_params": json.dumps(params, default=str),
            "cv_f1_arama": round(res["cv_f1_search"], 4), "esik": round(opt_threshold, 4),
            "val_f1": round(f1_score(y_val, pred), 4), "val_roc_auc": round(roc_auc_score(y_val, proba), 4),
            "val_pr_auc": round(average_precision_score(y_val, proba), 4),
            "val_fpr": round(fp / (fp + tn), 4), "egitim_sn": round(fit_time, 2),
            "model_boyutu_mb": round(size_mb, 3), "arama_suresi_sn": round(res["search_time_sn"], 1),
        })
        print(f"  {model_name}: val F1={final_rows[-1]['val_f1']:.4f} (arama CV F1={res['cv_f1_search']:.4f}) esik={opt_threshold:.4f} ({fit_time:.1f}s)", flush=True)

    final_df = pd.DataFrame(final_rows)
    final_df.to_csv(TABLES_DIR / "phase2_2_fair_hp_search_results.csv", index=False)
    joblib.dump(scaler_full, MODELS_DIR / "robust_scaler_fair_hp.joblib")

    print("\n=== OZET TABLO (model | butce | arama uzayi | en iyi konfig | val F1) ===", flush=True)
    print(final_df[["model", "butce_deneme", "cv_katlama", "cv_f1_arama", "val_f1", "esik", "egitim_sn", "model_boyutu_mb"]].to_string(index=False), flush=True)

    # =====================================================================
    # SIRALAMA KIYASI: ESKI (tek-bolunme el-secimi VE 5-katli CV el-secimi) vs YENI (3-katli CV, Optuna)
    # =====================================================================
    print("\n=== SIRALAMA KIYASI: siralama DEGISTI mi? ===", flush=True)
    old_single = pd.read_csv(TABLES_DIR / "phase4_model_comparison.csv")
    old_cv_path = TABLES_DIR / "phase4_cv_results.csv"
    old_cv = pd.read_csv(old_cv_path) if old_cv_path.exists() else None

    rank_rows = []
    new_sorted = final_df.sort_values("val_f1", ascending=False).reset_index(drop=True)
    for new_rank, row in new_sorted.iterrows():
        model_name = row["model"]
        old_single_f1 = old_single.loc[old_single["model"] == model_name, "f1"].values[0]
        old_single_rank = int((old_single["f1"] > old_single_f1).sum())
        entry = {
            "model": model_name,
            "eski_tek_bolunme_f1": old_single_f1, "eski_tek_bolunme_sira": old_single_rank + 1,
            "yeni_3katli_optuna_f1": row["val_f1"], "yeni_3katli_optuna_sira": new_rank + 1,
        }
        if old_cv is not None and "model" in old_cv.columns:
            f1_col = "f1_ortalama" if "f1_ortalama" in old_cv.columns else [c for c in old_cv.columns if "f1" in c.lower()][0]
            old_cv_f1 = old_cv.loc[old_cv["model"] == model_name, f1_col].values
            if len(old_cv_f1):
                entry["eski_5katli_cv_f1"] = old_cv_f1[0]
                entry["eski_5katli_cv_sira"] = int((old_cv[f1_col] > old_cv_f1[0]).sum()) + 1
        rank_rows.append(entry)

    rank_df = pd.DataFrame(rank_rows)
    rank_df.to_csv(TABLES_DIR / "phase2_2_ranking_comparison.csv", index=False)
    print(rank_df.to_string(index=False), flush=True)

    winner_old = old_single.sort_values("f1", ascending=False).iloc[0]["model"]
    winner_new = new_sorted.iloc[0]["model"]
    if winner_old == winner_new:
        print(f"\nSONUC: Kazanan DEGISMEDI ({winner_new}) -- 3-katli CV + Optuna aramasi, tek-bolunme el-secimiyle AYNI modeli one cikardi. "
              "Bu, kazananin arama protokolune KARSI GURBUZ (robust) oldugunu gosterir.", flush=True)
    else:
        print(f"\nSONUC: Kazanan DEGISTI ({winner_old} -> {winner_new})! Bu basli basina bir bulgudur -- 'tek-bolunmeli arama yaniltici "
              "olabilir' iddiasi bu veriyle DOGRUDAN desteklenir; Faz 3 secim kararı bu YENI sonuca gore GUNCELLENMELIDIR.", flush=True)

    print("\nTAMAMLANDI.", flush=True)


if __name__ == "__main__":
    main()
