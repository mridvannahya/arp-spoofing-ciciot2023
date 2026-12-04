"""Revision analysis (Dec 2026) for the SAUCIS submission. See README.md.
Figure: v2_49a_fig_flowchart.py
"""
from v2_42_revision_common import OUT
import v2_49_revision_figstyle as figstyle, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig,ax=plt.subplots(figsize=(7.16,2.3)); ax.set_xlim(0,100); ax.set_ylim(0,32.5); ax.axis('off')
def box(x,y,w,h,title,body,fc="#eef3f8",ec="#2f5d8a",lw=0.8):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.25,rounding_size=0.8",fc=fc,ec=ec,lw=lw))
    ax.text(x+w/2,y+h-1.6,title,ha='center',va='top',fontsize=8,fontweight='bold')
    ax.text(x+w/2,y+h-4.6,body,ha='center',va='top',fontsize=7,linespacing=1.25)
def arr(x1,y1,x2,y2,ls='-',c="#333333"):
    ax.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle="-|>",lw=0.8,color=c,ls=ls,shrinkA=0,shrinkB=0,mutation_scale=8))
# top row
box(0.5,19.5,24,12.5,"1. Dataset","CICIoT2023 working file\n45,019,243 records\n(packet-window feature\nvectors, 39 features)")
box(28,19.5,29.5,12.5,"2. Preprocessing","Binary subset: Benign vs.\nMITM-ArpSpoofing (1,345,842)\nMissing-value removal (78 rows)\nExact-duplicate removal before split",fc="#eef3f8")
box(61.5,19.5,38,12.5,"3. Stratified split (70/15/15, seed 42)","1,316,352 records\nTraining 921,446 | Validation 197,453 | Test 197,453\nExact-overlap check between partitions",fc="#eef3f8")
arr(25.2,25.7,27.6,25.7); arr(58.0,25.7,61.1,25.7)
# bottom row
box(0.5,0.5,31,15.5,"4. Training partition","Robust scaler fitted here only\nOptuna TPE search: 40 trials\nper family, shared 3-fold CV,\nobjective = F1 (seeds 42 and 43)\nRF, XGBoost, LightGBM, CatBoost",fc="#f3f8ee",ec="#3c7a3c")
box(35,0.5,31,15.5,"5. Validation partition","Hand-picked vs. search-found\nconfiguration (same rule for all)\nF1-optimal decision threshold\nFinal model selection\nXAI: SHAP and LIME (n = 1,000)",fc="#fdf3e3",ec="#b5730b")
box(69.5,0.5,30,15.5,"6. Test partition","Frozen configurations and\nthresholds evaluated\nClassification and cost metrics\nPaired bootstrap 95% CI\n20-seed retraining (secondary)",fc="#f6eef6",ec="#7a3c7a")
arr(70,19.1,16,16.5); arr(80.5,19.1,50.5,16.5); arr(91,19.1,84.5,16.5)
arr(31.9,8,34.6,8); arr(66.4,8,69.1,8)
ax.text(33.25,9.3,"configs",ha='center',fontsize=6.3,rotation=0)
ax.text(67.75,9.3,"frozen",ha='center',fontsize=6.3)
fig.savefig(OUT+"/fig01_flowchart.pdf"); fig.savefig(OUT+"/fig01_flowchart.png",dpi=200)
