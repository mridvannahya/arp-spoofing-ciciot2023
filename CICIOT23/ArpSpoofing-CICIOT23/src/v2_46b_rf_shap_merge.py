"""Revision analysis (Dec 2026) for the SAUCIS submission. See README.md.
Merge of the Random Forest SHAP parts and cross-model ranking agreement.
"""
import json, numpy as np, pandas as pd
from scipy.stats import kendalltau, weightedtau
from v2_42_revision_common import *
fc=[c for c in pd.read_csv(D+"/validation.csv",nrows=1).columns if c not in ("multiclass_label","binary_label")]
import glob, re
parts=sorted(glob.glob(OUT+"/rf_shap_part*_*.npy"),key=lambda p:int(re.search(r"part(\d+)_",p).group(1)))
parts=[p for p in parts if not p.endswith("_lim.npy")]
sv=np.concatenate([np.load(p) for p in parts])
assert sv.shape==(1000,39)
imp=np.abs(sv).mean(0); rf_rank=pd.Series(imp,index=fc).rank(ascending=False)
pd.DataFrame({"feature":fc,"mean_abs_shap":imp,"rank":rf_rank.values}).sort_values("rank").to_csv(OUT+"/shap_importance_RandomForest_hand.csv",index=False)
def jac(a,b,k): A,B=set(a[:k]),set(b[:k]); return len(A&B)/len(A|B)
out={"rf_top15":list(rf_rank.sort_values().index[:15])}
for other,fn in (("LightGBM","v2_shap_importance_LightGBM.csv"),("XGBoost","v2_shap_importance_XGBoost.csv")):
    o=pd.read_csv(T+"/"+fn); r2=o.set_index("oznitelik")["shap_sira"].astype(float).reindex(fc)
    kt=kendalltau(rf_rank.values,r2.values); wt=float(weightedtau(-rf_rank.values,-r2.values).statistic)
    out[f"rf_vs_{other}"]={"tau":float(kt.statistic),"p":float(kt.pvalue),"agirlikli_tau":wt,
      "top10_jaccard":jac(list(rf_rank.sort_values().index),list(r2.sort_values().index),10),
      "shared_top10":sorted(set(rf_rank.sort_values().index[:10])&set(r2.sort_values().index[:10]))}
    out[f"{other}_top15"]=list(r2.sort_values().index[:15])
json.dump(out,open(OUT+"/s4_rf_cross.json","w"),indent=1); print(json.dumps(out,indent=1))
lime=json.load(open(T+"/v2_lime_recompute_all.json"))["lime_ilk15_nihai"]
e=lambda s:s.replace("_","\\_")
rows=[f"{i+1} & {e(out['LightGBM_top15'][i])} & {e(lime[i])} & {e(out['XGBoost_top15'][i])} & {e(out['rf_top15'][i])} \\\\" for i in range(15)]
open(OUT+"/rankrows.tex","w").write("\n".join(rows))
