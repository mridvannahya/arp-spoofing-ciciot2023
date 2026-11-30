"""PR-AUC / ROC-AUC 95% CI for the CatBoost (Bernoulli) model, B=100,000.
Same resampling stream as the authors' v2_25 script (seed 42, chunks of 200,
row multiplicities from rng.integers), so the index draws match those used
for the other three models. Usage: python src/v2_41_catboost_bernoulli_prauc.py <bern_test_proba.npy> <y_test.npy> <out.json>
(the two .npy files are written by v2_40_revision_checks.py next to its JSON output)
"""
import json
import sys
import time

import numpy as np

p = np.load(sys.argv[1]).astype(np.float64)
y = np.load(sys.argv[2])
B, CH, SEED = 100_000, 200, 42
n = len(y)
o = np.argsort(-p, kind="mergesort")
ps = p[o]
last = np.append(np.flatnonzero(np.diff(ps)), n - 1)
ys = y[o].astype(np.float32)
aps, rocs = np.empty(B), np.empty(B)
rng = np.random.default_rng(SEED)
t0 = time.time()
done = 0
while done < B:
    k = min(CH, B - done)
    idx = rng.integers(0, n, size=(k, n))
    W = np.empty((k, n), dtype=np.float32)
    for j in range(k):
        W[j] = np.bincount(idx[j], minlength=n)
    del idx
    Wm = W[:, o]
    tp = np.cumsum(Wm * ys, axis=1)[:, last]
    fp = np.cumsum(Wm, axis=1)[:, last] - tp
    P, N = tp[:, -1:], fp[:, -1:]
    rec = tp / np.maximum(P, 1e-12)
    prec = tp / np.maximum(tp + fp, 1e-12)
    aps[done:done + k] = (np.diff(rec, axis=1, prepend=0.0) * prec).sum(axis=1)
    tpr = np.concatenate([np.zeros((k, 1), np.float32), rec], axis=1)
    fpr = np.concatenate([np.zeros((k, 1), np.float32), fp / np.maximum(N, 1e-12)], axis=1)
    rocs[done:done + k] = np.trapezoid(tpr, fpr, axis=1)
    done += k
    if done % 10000 == 0:
        print(done, round(time.time() - t0), flush=True)
q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
json.dump({"B": B, "pr_auc_mean": float(aps.mean()), "pr_auc_ci": q(aps),
           "roc_auc_mean": float(rocs.mean()), "roc_auc_ci": q(rocs)}, open(sys.argv[3], "w"), indent=2)
print("done", q(aps), q(rocs))
