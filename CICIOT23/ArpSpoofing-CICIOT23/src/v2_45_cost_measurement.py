"""Revision analysis (Dec 2026) for the SAUCIS submission. See README.md.
Training time, model size and batch-1000 scoring time of the four final models in one session (CatBoost: Bernoulli configuration).
"""
import json, time, os, numpy as np, pandas as pd, joblib
from lightgbm import LGBMClassifier; from xgboost import XGBClassifier; from catboost import CatBoostClassifier
from v2_42_revision_common import *
X,y,fc=load(); sr=pd.read_csv(T+"/v2_fair_hp_search_results.csv").set_index("model")
pr=lambda m: json.loads(sr.loc[m,"best_params"])
builders={"LightGBM":lambda: LGBMClassifier(random_state=42,n_jobs=-1,verbosity=-1,**pr("LightGBM")),
 "XGBoost":lambda: XGBClassifier(tree_method="hist",random_state=42,n_jobs=-1,eval_metric="logloss",**pr("XGBoost")),
 "CatBoost":lambda: CatBoostClassifier(random_state=42,verbose=0,bootstrap_type="Bernoulli",**pr("CatBoost"))}
out={}
for m,b in builders.items():
    mdl=b(); t=time.perf_counter(); mdl.fit(X[0],y[0]); out[m]={"fit_s":time.perf_counter()-t}
    if m=="CatBoost": out[m]["bootstrap_type"]=mdl.get_all_params().get("bootstrap_type")
    print(m,out[m],flush=True)
s1=json.load(open(OUT+"/s1_rf.json")); out["RandomForest"]={"fit_s":s1["fit_s"]}
files={"LightGBM":M+"/LightGBM_FINAL.joblib","XGBoost":M+"/XGBoost_FINAL.joblib","CatBoost":M+"/CatBoost_fair_hp.joblib","RandomForest":OUT+"/RandomForest_HAND.joblib"}
batch=X[2].iloc[:1000]
for m,f in files.items():
    out[m]["size_mb"]=os.path.getsize(f)/2**20
    mdl=joblib.load(f)
    for _ in range(3): mdl.predict_proba(batch)
    lat=[]
    for _ in range(20):
        t=time.perf_counter(); mdl.predict_proba(batch); lat.append((time.perf_counter()-t)*1000)
    out[m]["lat_ms_median"]=float(np.median(lat)); out[m]["throughput"]=1000/(np.median(lat)/1000)
    out[m]["lat_all"]=lat
    if m=="CatBoost": out[m]["saved_bootstrap_type"]=mdl.get_all_params().get("bootstrap_type")
    print(m,{k:v for k,v in out[m].items() if k!="lat_all"},flush=True); del mdl
import platform, sklearn, lightgbm, xgboost, catboost
out["env"]={"cpu_count":os.cpu_count(),"platform":platform.platform(),"python":platform.python_version(),
 "sklearn":sklearn.__version__,"lightgbm":lightgbm.__version__,"xgboost":xgboost.__version__,"catboost":catboost.__version__,
 "processor":platform.processor(),"machine":platform.machine(),"cpu":open("/proc/cpuinfo").read().split("model name")[1].split("\n")[0].strip(": ") if os.path.exists("/proc/cpuinfo") else ""}
json.dump(out,open(OUT+"/s3_cost.json","w"),indent=1); print(out["env"])
