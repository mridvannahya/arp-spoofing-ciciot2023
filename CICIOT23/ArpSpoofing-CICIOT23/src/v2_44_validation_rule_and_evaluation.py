"""Revision analysis (Dec 2026) for the SAUCIS submission. See README.md.
Symmetric validation rule for all four families, validation-based model selection, train/val/test metrics (incl. accuracy and macro-F1), fixed-FPR operating points and the joint paired bootstrap (B=100,000).
"""
import json, time, numpy as np, pandas as pd, joblib
from sklearn.metrics import (average_precision_score, roc_auc_score, confusion_matrix, f1_score,
    precision_score, recall_score, accuracy_score, matthews_corrcoef, balanced_accuracy_score,
    precision_recall_curve)
from v2_42_revision_common import *
t0=time.time(); X,y,fc = load(); print("loaded",flush=True)
sr = pd.read_csv(T+"/v2_fair_hp_search_results.csv").set_index("model")
hp = pd.read_csv(T+"/v2_model_comparison.csv").set_index("model")
FAM = ["LightGBM","XGBoost","CatBoost","RandomForest"]
search_file = {"LightGBM":M+"/LightGBM_FINAL.joblib","XGBoost":M+"/XGBoost_FINAL.joblib",
               "CatBoost":M+"/CatBoost_fair_hp.joblib","RandomForest":M+"/RandomForest_FINAL.joblib"}
hand_file = {"LightGBM":M+"/LightGBM.joblib","XGBoost":M+"/XGBoost.joblib","CatBoost":M+"/CatBoost.joblib",
             "RandomForest":OUT+"/RandomForest_HAND.joblib"}
def thr_opt(yv, p):
    pr,rc,th = precision_recall_curve(yv,p); f=2*pr*rc/(pr+rc+1e-12); return float(th[int(np.argmax(f[:-1]))])
P = {}  # (fam, kind) -> dict split->proba
for fam in FAM:
    for kind, fdict in (("search",search_file),("hand",hand_file)):
        if fam=="RandomForest" and kind=="hand":
            P[(fam,kind)] = {"val":np.load(OUT+"/rfh_val.npy"),"test":np.load(OUT+"/rfh_test.npy"),"train":np.load(OUT+"/rfh_train.npy")}
            continue
        m = joblib.load(fdict[fam])
        d={"val":m.predict_proba(X[1])[:,1]}
        if kind=="search": d["test"]=m.predict_proba(X[2])[:,1]; d["train"]=m.predict_proba(X[0])[:,1]
        P[(fam,kind)]=d; print("pred",fam,kind,round(time.time()-t0),flush=True)
# thresholds: stored values (selected on validation) + recheck
thr = {}
for fam in FAM:
    thr[(fam,"search")] = float(sr.loc[fam,"esik"]); thr[(fam,"hand")] = float(hp.loc[fam,"esik"])
out={"thr_stored":{f"{a}|{b}":v for (a,b),v in thr.items()},
     "thr_recheck":{f"{a}|{b}":thr_opt(y[1],P[(a,b)]["val"]) for (a,b) in thr}}
# catboost search: bernoulli exact thr
thr[("CatBoost","search")] = 0.4391
# --- validation decision rule, all families: count-based paired bootstrap B=100k seed 42
def boot_pair(yv, pa, pb, B=100_000, seed=42):
    key = pa + 2*pb + 4*yv.astype(np.int64)
    hu,cnt = np.unique(key, return_counts=True); pc=cnt/len(yv)
    def f1c(c, which):
        a = (hu//(1 if which==0 else 2))%2; yy=hu//4
        tp=(c*((a==1)&(yy==1))).sum(1); fp=(c*((a==1)&(yy==0))).sum(1); fn=(c*((a==0)&(yy==1))).sum(1)
        return 2*tp/np.maximum(2*tp+fp+fn,1)
    rng=np.random.default_rng(seed); D=[]
    done=0
    while done<B:
        k=min(5000,B-done); cc=rng.multinomial(len(yv),pc,size=k).astype(float)
        D.append(f1c(cc,1)-f1c(cc,0)); done+=k
    D=np.concatenate(D); return float(D.mean()), [float(np.percentile(D,2.5)),float(np.percentile(D,97.5))]
dec={}
for fam in FAM:
    pa=(P[(fam,"hand")]["val"]>=thr[(fam,"hand")]).astype(np.int64); pb=(P[(fam,"search")]["val"]>=thr[(fam,"search")]).astype(np.int64)
    mean,ci = boot_pair(y[1],pa,pb)
    adopt = "search" if ci[0]>0 else "hand"
    dec[fam]={"val_f1_hand":f1_score(y[1],pa),"val_f1_search":f1_score(y[1],pb),"diff_search_minus_hand":mean,"ci95":ci,"adopted":adopt}
    print(fam,dec[fam],flush=True)
out["decision"]=dec
final = {fam:(fam,dec[fam]["adopted"]) for fam in FAM}
# --- metrics
def mets(yt,p,t):
    yp=(p>=t).astype(int); tn,fp,fn,tp=confusion_matrix(yt,yp,labels=[0,1]).ravel()
    return {"accuracy":accuracy_score(yt,yp),"precision":precision_score(yt,yp),"recall":recall_score(yt,yp),
            "f1":f1_score(yt,yp),"macro_f1":f1_score(yt,yp,average="macro"),"roc_auc":roc_auc_score(yt,p),
            "pr_auc":average_precision_score(yt,p),"fpr":fp/(fp+tn),"mcc":matthews_corrcoef(yt,yp),
            "bal_acc":balanced_accuracy_score(yt,yp),"TP":int(tp),"FP":int(fp),"FN":int(fn),"TN":int(tn)}
def fpr_of(yv,p):
    tn,fp,fn,tp=confusion_matrix(yv,p,labels=[0,1]).ravel(); return fp/(fp+tn)
def thr_at_fpr(yv,p,target):
    best=1.0
    for t in np.quantile(np.unique(p),np.linspace(0,1,400)):
        if fpr_of(yv,(p>=t).astype(int))<=target: best=min(best,t)
    return float(best)
res={}
for fam in FAM:
    k=final[fam]; t=thr[k]; pp=P[k]
    if "test" not in pp:  # hand-picked non-RF would need test preds; not expected
        raise SystemExit("missing test preds for "+str(k))
    r={"config":k[1],"thr":t}
    for sp,yi in (("train",0),("val",1),("test",2)): r[sp]=mets(y[yi],pp[sp],t)
    for tgt,lab in ((0.001,"0.1%"),(0.01,"1%")):
        tt=thr_at_fpr(y[1],pp["val"],tgt); q=(pp["test"]>=tt).astype(int)
        r[f"recall@{lab}"]=recall_score(y[2],q); r[f"realized_fpr@{lab}"]=fpr_of(y[2],q); r[f"thr@{lab}"]=tt
    res[fam]=r; np.save(OUT+f"/final_test_{fam}.npy",pp["test"]); np.save(OUT+f"/final_val_{fam}.npy",pp["val"])
    print(fam, {s:round(r[s]["f1"],4) for s in ("train","val","test")}, flush=True)
out["final"]=res
out["selection_by_val_f1"]=sorted(FAM,key=lambda f:-res[f]["val"]["f1"])
np.save(OUT+"/y_test.npy",y[2]); np.save(OUT+"/y_val.npy",y[1])
# --- joint count bootstrap on test, B=100k (as v2_40)
B,CH=100_000,5000; order=FAM
cat=[((P[final[f]]["test"]>=thr[final[f]]).astype(np.int64)+2*y[2].astype(np.int64)) for f in order]
key=sum(c*(4**i) for i,c in enumerate(cat)); hu,cnt=np.unique(key,return_counts=True); pc=cnt/len(y[2])
IND=[]
for i in range(len(order)):
    cm=(hu//(4**i))%4; Mx=np.zeros((len(hu),4)); Mx[np.arange(len(hu)),cm]=1.0; IND.append(Mx)
def fc_(c):
    tn,fp,fn,tp=c[...,0],c[...,1],c[...,2],c[...,3]
    pr=tp/np.maximum(tp+fp,1); rc=tp/np.maximum(tp+fn,1)
    f1=2*pr*rc/np.maximum(pr+rc,1e-12)
    f0=2*tn/np.maximum(2*tn+fp+fn,1)
    return f1,pr,rc,fp/np.maximum(fp+tn,1),(tp+tn)/c.sum(-1),(f1+f0)/2
rng=np.random.default_rng(42); S={f:{m:[] for m in ("f1","prec","rec","fpr","acc","macro_f1")} for f in order}; done=0
while done<B:
    k_=min(CH,B-done); cc=rng.multinomial(len(y[2]),pc,size=k_).astype(np.float64)
    for i,f in enumerate(order):
        vals=fc_(cc@IND[i])
        for m,v in zip(("f1","prec","rec","fpr","acc","macro_f1"),vals): S[f][m].append(v)
    done+=k_
q=lambda a,lo=2.5,hi=97.5:[float(np.percentile(a,lo)),float(np.percentile(a,hi))]
for f in order:
    for m in S[f]: S[f][m]=np.concatenate(S[f][m])
out["ci"]={f:{m:q(S[f][m]) for m in S[f]} for f in order}
out["diff_vs_lgbm"]={}
for f in order[1:]:
    d=S["LightGBM"]["f1"]-S[f]["f1"]
    out["diff_vs_lgbm"][f]={"mean":float(d.mean()),"ci95":q(d),"ci_bonf3":q(d,100*0.05/6,100-100*0.05/6),"half_width":float((np.percentile(d,97.5)-np.percentile(d,2.5))/2)}
json.dump(out,open(OUT+"/s2_eval.json","w"),indent=1,default=float)
print("done",time.time()-t0,flush=True)
