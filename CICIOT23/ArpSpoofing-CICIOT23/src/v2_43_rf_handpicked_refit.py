"""Revision analysis (Dec 2026) for the SAUCIS submission. See README.md.
Refit of the hand-picked Random Forest (300 trees, max_depth 25) selected by the symmetric validation rule.
"""
import time, json, numpy as np, joblib, os
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve, f1_score
from v2_42_revision_common import *
t0=time.time(); X,y,fc = load(); print("loaded",time.time()-t0,flush=True)
rf = RandomForestClassifier(random_state=42, n_jobs=-1, n_estimators=300, max_depth=25)
t=time.time(); rf.fit(X[0], y[0]); fit=time.time()-t; print("fit",fit,flush=True)
joblib.dump(rf, OUT+"/RandomForest_HAND.joblib"); sz=os.path.getsize(OUT+"/RandomForest_HAND.joblib")/2**20
pv = rf.predict_proba(X[1])[:,1]; pt = rf.predict_proba(X[2])[:,1]; ptr = rf.predict_proba(X[0])[:,1]
np.save(OUT+"/rfh_val.npy",pv); np.save(OUT+"/rfh_test.npy",pt); np.save(OUT+"/rfh_train.npy",ptr)
f05 = f1_score(y[1], (pv>=0.5).astype(int))
p,r,th = precision_recall_curve(y[1],pv); f=2*p*r/(p+r+1e-12); i=int(np.argmax(f[:-1]))
json.dump({"fit_s":fit,"size_mb":sz,"val_f1_at05":f05,"thr":float(th[i]),"val_f1_opt":float(f1_score(y[1],(pv>=th[i]).astype(int))),
  "nodes":[int(e.tree_.node_count) for e in rf.estimators_[:5]], "mean_nodes": float(np.mean([e.tree_.node_count for e in rf.estimators_]))}, open(OUT+"/s1_rf.json","w"), indent=1)
print(open(OUT+"/s1_rf.json").read(), time.time()-t0, flush=True)
