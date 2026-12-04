"""Revision analysis (Dec 2026) for the SAUCIS submission. See README.md.
Figure: v2_49d_fig_iat_error_pattern.py
"""
import v2_49_revision_figstyle as figstyle, numpy as np, pandas as pd, matplotlib.pyplot as plt
from v2_42_revision_common import D, OUT
va=pd.read_csv(D+"/validation.csv",usecols=["IAT","binary_label"]); p=np.load(OUT+"/final_val_LightGBM.npy"); y=va.binary_label.values
yp=(p>=0.4307).astype(int); g={"TP":(y==1)&(yp==1),"FN":(y==1)&(yp==0),"TN":(y==0)&(yp==0),"FP":(y==0)&(yp==1)}
print({k:int(v.sum()) for k,v in g.items()})
fig,ax=plt.subplots(figsize=(4.6,2.9))
sty={"TP":("#D55E00","-"),"FN":("#D55E00",":"),"TN":("#0072B2","-"),"FP":("#0072B2",":")}
lab={"TP":"Detected attacks (TP)","FN":"Missed attacks (FN)","TN":"Correct benign (TN)","FP":"False alarms (FP)"}
for k in ("TP","FN","TN","FP"):
    x=np.sort(va.IAT.values[g[k]]); x=np.clip(x,1e-7,None)
    ax.plot(x,np.arange(1,len(x)+1)/len(x),ls=sty[k][1],color=sty[k][0],label=f"{lab[k]}, n = {g[k].sum():,}",lw=1.2)
ax.set_xscale("log"); ax.set_xlabel("IAT (original units, log scale)"); ax.set_ylabel("Empirical CDF"); ax.legend(frameon=False,fontsize=6.8,loc="lower right")
ax.grid(True,color="#e5e5e5",lw=0.4); ax.set_xlim(1e-6,1)
fig.savefig(OUT+"/figS07_iat_error_pattern.pdf"); fig.savefig(OUT+"/figS07_iat_error_pattern.png",dpi=200)
