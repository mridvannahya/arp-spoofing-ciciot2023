"""Revision analysis (Dec 2026) for the SAUCIS submission. See README.md.
Figure: v2_49c_fig_confusion_pr_roc.py
"""
from v2_42_revision_common import OUT
import v2_49_revision_figstyle as figstyle, json, numpy as np, matplotlib.pyplot as plt
from v2_49_revision_figstyle import MC,MS,NAME
from sklearn.metrics import precision_recall_curve, roc_curve, average_precision_score, roc_auc_score
d=json.load(open(OUT+"/s2_eval.json")); y=np.load(OUT+"/y_test.npy")
FAM=["LightGBM","XGBoost","CatBoost","RandomForest"]
# confusion 2x2
fig,axs=plt.subplots(2,2,figsize=(6.2,5.0))
for ax,f in zip(axs.ravel(),FAM):
    r=d["final"][f]["test"]; cm=np.array([[r["TN"],r["FP"]],[r["FN"],r["TP"]]]); rn=cm/cm.sum(1,keepdims=True)
    ax.imshow(rn,cmap="Blues",vmin=0,vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j,i,f"{cm[i,j]:,}\n({100*rn[i,j]:.2f}%)",ha='center',va='center',fontsize=8,color="white" if rn[i,j]>0.5 else "#111111")
    ax.set_xticks([0,1],["Benign","Attack"]); ax.set_yticks([0,1],["Benign","Attack"])
    ax.set_xlabel("Predicted class"); ax.set_ylabel("Actual class")
    ax.set_title(f"{NAME[f]} (threshold {d['final'][f]['thr']:.4f})",fontsize=8.5)
    for s in ax.spines.values(): s.set_visible(False)
    ax.grid(False)
plt.subplots_adjust(hspace=0.45,wspace=0.45)
fig.savefig(OUT+"/fig04_confusion.pdf"); fig.savefig(OUT+"/fig04_confusion.png",dpi=200)
# PR and ROC on common axes
fig,axs=plt.subplots(1,2,figsize=(7.0,3.0))
for f in FAM:
    p=np.load(OUT+f"/final_test_{f}.npy")
    pr,rc,_=precision_recall_curve(y,p); fp,tp,_=roc_curve(y,p)
    axs[0].plot(rc,pr,MS[f],color=MC[f],label=f"{NAME[f]} (AP = {average_precision_score(y,p):.4f})")
    axs[1].plot(fp,tp,MS[f],color=MC[f],label=f"{NAME[f]} (AUC = {roc_auc_score(y,p):.4f})")
axs[0].set_xlabel("Recall"); axs[0].set_ylabel("Precision"); axs[0].set_xlim(0,1); axs[0].set_ylim(0.2,1.01)
axs[0].axhline(y.mean(),color="#888888",lw=0.6,ls=(0,(2,2))); axs[0].text(0.60,y.mean()+0.015,f"prevalence = {y.mean():.4f}",fontsize=6.5,color="#555555")
axs[1].set_xlabel("False-positive rate"); axs[1].set_ylabel("True-positive rate (recall)"); axs[1].set_xscale("log"); axs[1].set_xlim(1e-4,1); axs[1].set_ylim(0,1.01)
for ax,t in zip(axs,("(a) Precision–recall","(b) ROC (log-scaled FPR axis)")):
    ax.legend(loc=(0.02,0.12) if ax is axs[0] else "lower right",frameon=False,fontsize=6.8); ax.set_title(t,fontsize=8.5); ax.grid(True,color="#e5e5e5",lw=0.4)
plt.subplots_adjust(wspace=0.28)
fig.savefig(OUT+"/fig05_pr_roc.pdf"); fig.savefig(OUT+"/fig05_pr_roc.png",dpi=200)
