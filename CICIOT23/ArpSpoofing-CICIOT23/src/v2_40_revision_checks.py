"""Verification checks requested in the advisor's revision note (items 2 and 4).
No model is trained here; saved models are loaded and evaluated.
Usage: python src/v2_40_revision_checks.py . results/tables_v2/v2_40_revision_checks.json
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.preprocessing import RobustScaler

root = Path(sys.argv[1])
out_path = Path(sys.argv[2])
t0 = time.time()
D = root / "data" / "processed_v2"
M = root / "results" / "models_v2"
T = root / "results" / "tables_v2"
train = pd.read_csv(D / "train.csv")
val = pd.read_csv(D / "validation.csv")
test = pd.read_csv(D / "test.csv")
fc = [c for c in train.columns if c not in ("multiclass_label", "binary_label")]
y_tr, y_va, y_te = (d.binary_label.values for d in (train, val, test))
out = {"n": [len(train), len(val), len(test)], "n_features": len(fc)}
print("loaded", time.time() - t0, flush=True)

# ---------------- item 2: overlap checks ----------------
def h(df, cols):
    return pd.util.hash_pandas_object(df[cols], index=False).values

parts = {"train": train, "val": val, "test": test}
hf = {k: h(v, fc) for k, v in parts.items()}
hfl = {k: h(v, fc + ["binary_label"]) for k, v in parts.items()}
ov = {}
for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
    sf = np.intersect1d(np.unique(hf[a]), np.unique(hf[b]))
    sfl = np.intersect1d(np.unique(hfl[a]), np.unique(hfl[b]))
    rows_b = int(np.isin(hf[b], sf).sum())
    rows_a = int(np.isin(hf[a], sf).sum())
    ov[f"{a}-{b}"] = {"exact_feature_label_vectors": int(len(sfl)),
                      "feature_only_vectors": int(len(sf)),
                      f"rows_in_{a}": rows_a, f"rows_in_{b}": rows_b}
out["overlap"] = ov
# rows of each partition whose feature vector also appears anywhere in another partition
for k in parts:
    others = np.unique(np.concatenate([hf[o] for o in parts if o != k]))
    out.setdefault("feature_only_rows_shared_with_other_partitions", {})[k] = int(np.isin(hf[k], others).sum())
# within-partition label conflicts
allf = np.concatenate([hf[k] for k in parts])
ally = np.concatenate([parts[k].binary_label.values for k in parts])
g = pd.DataFrame({"h": allf, "y": ally}).groupby("h").y.nunique()
conf = set(g[g > 1].index)
out["rows_with_opposite_class_twin_total"] = int(np.isin(allf, list(conf)).sum())
for k in parts:
    out.setdefault("rows_with_opposite_class_twin", {})[k] = int(np.isin(hf[k], list(conf)).sum())
print("overlap done", time.time() - t0, flush=True)

# ---------------- scaler check ----------------
sc = RobustScaler().fit(train[fc])
saved = joblib.load(M / "robust_scaler_final.joblib")
out["scaler_matches_train_fit"] = bool(np.allclose(sc.center_, saved.center_) and np.allclose(sc.scale_, saved.scale_))
Xva = pd.DataFrame(sc.transform(val[fc]), columns=fc)
Xte = pd.DataFrame(sc.transform(test[fc]), columns=fc)

# ---------------- item 4: models ----------------
cfg = json.load(open(T / "v2_final_configs.json"))
models = {"LightGBM": "LightGBM_FINAL", "XGBoost": "XGBoost_FINAL", "RandomForest": "RandomForest_FINAL",
          "CatBoost_MVS": "CatBoost_FINAL", "CatBoost_Bernoulli": "CatBoost_fair_hp"}
thr = {"LightGBM": float(cfg["LightGBM"]["esik"]), "XGBoost": float(cfg["XGBoost"]["esik"]),
       "RandomForest": float(cfg["RandomForest"]["esik"]), "CatBoost_MVS": float(cfg["CatBoost"]["esik"])}
pv, pt = {}, {}
for k, f in models.items():
    mdl = joblib.load(M / f"{f}.joblib")
    if "CatBoost" in k:
        out.setdefault("catboost_bootstrap_type", {})[k] = mdl.get_all_params().get("bootstrap_type")
    pv[k] = mdl.predict_proba(Xva)[:, 1]
    pt[k] = mdl.predict_proba(Xte)[:, 1]
    print("pred", k, time.time() - t0, flush=True)

# Bernoulli threshold, re-derived exactly as in the search script (validation, F1-optimal)
prec, rec, th = precision_recall_curve(y_va, pv["CatBoost_Bernoulli"])
f1s = 2 * prec * rec / (prec + rec + 1e-12)
bi = int(np.argmax(f1s[:-1]))
out["bern_val_threshold_exact"] = float(th[bi])
thr["CatBoost_Bernoulli"] = round(float(th[bi]), 4)
# MVS threshold re-derived on validation for its own model (to document the inconsistency)
prec, rec, th = precision_recall_curve(y_va, pv["CatBoost_MVS"])
f1m = 2 * prec * rec / (prec + rec + 1e-12)
out["mvs_own_val_threshold"] = float(th[int(np.argmax(f1m[:-1]))])


def fpr_of(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return fp / (fp + tn)


def thr_at_fpr(y, p, target):
    best = 1.0
    for t in np.quantile(np.unique(p), np.linspace(0, 1, 400)):
        if fpr_of(y, (p >= t).astype(int)) <= target:
            best = min(best, t)
    return float(best)


met = {}
for k in models:
    yv = (pv[k] >= thr[k]).astype(int)
    yt = (pt[k] >= thr[k]).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, yt).ravel()
    r = {"thr": thr[k], "val_f1": f1_score(y_va, yv), "f1": f1_score(y_te, yt),
         "precision": precision_score(y_te, yt), "recall": recall_score(y_te, yt),
         "pr_auc": average_precision_score(y_te, pt[k]), "roc_auc": roc_auc_score(y_te, pt[k]),
         "fpr": fp / (fp + tn), "mcc": matthews_corrcoef(y_te, yt),
         "bal_acc": balanced_accuracy_score(y_te, yt), "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)}
    for tgt, lab in ((0.001, "0.1%"), (0.01, "1%")):
        t = thr_at_fpr(y_va, pv[k], tgt)
        p = (pt[k] >= t).astype(int)
        r[f"recall@{lab}"] = recall_score(y_te, p)
        r[f"realized_fpr@{lab}"] = fpr_of(y_te, p)
        r[f"thr@{lab}"] = t
    met[k] = r
out["metrics"] = met
print("metrics done", time.time() - t0, flush=True)

# ---------------- paired count-based bootstrap, B=100k ----------------
B, CH, SEED = 100_000, 5000, 42
order = ["LightGBM", "XGBoost", "CatBoost_Bernoulli", "RandomForest"]
cat = [((pt[k] >= thr[k]).astype(np.int64) + 2 * y_te.astype(np.int64)) for k in order]
key = sum(c * (4 ** i) for i, c in enumerate(cat))
hu, cnt = np.unique(key, return_counts=True)
pc = cnt / len(y_te)
IND = []
for i in range(len(order)):
    cm = (hu // (4 ** i)) % 4
    Mx = np.zeros((len(hu), 4)); Mx[np.arange(len(hu)), cm] = 1.0
    IND.append(Mx)


def from_counts(c):
    tn, fp, fn, tp = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
    pr = tp / np.maximum(tp + fp, 1); rc = tp / np.maximum(tp + fn, 1)
    return 2 * pr * rc / np.maximum(pr + rc, 1e-12), pr, rc, fp / np.maximum(fp + tn, 1)


rng = np.random.default_rng(SEED)
F = {k: np.empty(B) for k in order}
P = {k: np.empty(B) for k in order}
R = {k: np.empty(B) for k in order}
FP_ = {k: np.empty(B) for k in order}
done = 0
while done < B:
    k_ = min(CH, B - done)
    cc = rng.multinomial(len(y_te), pc, size=k_).astype(np.float64)
    for i, k in enumerate(order):
        f, pr, rc, fr = from_counts(cc @ IND[i])
        F[k][done:done + k_] = f; P[k][done:done + k_] = pr; R[k][done:done + k_] = rc; FP_[k][done:done + k_] = fr
    done += k_
q = lambda a, lo=2.5, hi=97.5: [float(np.percentile(a, lo)), float(np.percentile(a, hi))]
out["boot_B"] = B
out["f1_ci"] = {k: q(F[k]) for k in order}
out["prec_ci"] = {k: q(P[k]) for k in order}
out["rec_ci"] = {k: q(R[k]) for k in order}
out["fpr_ci"] = {k: q(FP_[k]) for k in order}
out["diff_vs_lgbm"] = {}
for k in order[1:]:
    d = F["LightGBM"] - F[k]
    out["diff_vs_lgbm"][k] = {"mean": float(d.mean()), "ci95": q(d), "ci_bonf3": q(d, 100 * 0.05 / 6, 100 - 100 * 0.05 / 6),
                              "half_width": float((np.percentile(d, 97.5) - np.percentile(d, 2.5)) / 2)}
print("bootstrap done", time.time() - t0, flush=True)
json.dump(out, open(out_path, "w"), indent=2)
np.save(out_path.with_suffix(".bern_test_proba.npy"), pt["CatBoost_Bernoulli"])
np.save(out_path.with_suffix(".y_test.npy"), y_te)
for k in ("LightGBM", "XGBoost", "RandomForest"):
    np.save(out_path.with_suffix(f".{k}_test_proba.npy"), pt[k])
print(json.dumps(out, indent=1))
