"""Revision analysis (Dec 2026) for the SAUCIS submission. See README.md.
LIME surrogate fidelity (weighted R^2, explanation.score) for the final LightGBM model.
"""
import json, time, numpy as np, joblib
from lime.lime_tabular import LimeTabularExplainer
from sklearn.model_selection import train_test_split
from v2_42_revision_common import *
X,y,fc=load(); t0=time.time()
idx,_=train_test_split(np.arange(len(X[1])),train_size=1000,stratify=y[1],random_state=42)
m=joblib.load(M+"/LightGBM_FINAL.joblib")
EX=LimeTabularExplainer(training_data=X[0].values,feature_names=fc,class_names=["Benign","ARP"],mode="classification",random_state=42,discretize_continuous=True)
print("setup",time.time()-t0,flush=True)
sc=[]
for i in idx:
    e=EX.explain_instance(X[1].values[i],m.predict_proba,num_features=39,num_samples=500); sc.append(e.score)
sc=np.array(sc)
out={"n":len(sc),"mean":float(sc.mean()),"median":float(np.median(sc)),"q25":float(np.percentile(sc,25)),"q75":float(np.percentile(sc,75)),"min":float(sc.min()),"max":float(sc.max())}
json.dump(out,open(OUT+"/s5_lime_fid.json","w"),indent=1); np.save(OUT+"/lime_scores.npy",sc); print(out,time.time()-t0)
