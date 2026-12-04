"""Revision analysis (Dec 2026) for the SAUCIS submission. See README.md.
TreeSHAP for the final (hand-picked) Random Forest on the n=1,000 validation sample. Usage: python v2_46_rf_shap.py <part> <nparts>
"""
import sys, json, time, numpy as np, pandas as pd, joblib, shap
from sklearn.model_selection import train_test_split
from v2_42_revision_common import *
part, nparts = int(sys.argv[1]), int(sys.argv[2]); lim = int(sys.argv[3]) if len(sys.argv)>3 else None
X,y,fc=load()
idx,_=train_test_split(np.arange(len(X[1])),train_size=1000,stratify=y[1],random_state=42)
idx=np.array_split(idx,nparts)[part]
if lim: idx=idx[:lim]
Xs=X[1].values[idx]; del X; import gc; gc.collect()
rf=joblib.load(OUT+"/RandomForest_HAND.joblib"); ex=shap.TreeExplainer(rf)
print("fp",ex.feature_perturbation, getattr(ex,"model_output",None), flush=True)
t=time.time(); sv=ex.shap_values(Xs,check_additivity=False)
sv=np.asarray(sv); 
if sv.ndim==3: sv=sv[:,:,1]
print("time",time.time()-t, sv.shape, flush=True)
np.save(OUT+f"/rf_shap_part{part}_{nparts}{'_lim' if lim else ''}.npy",sv)
