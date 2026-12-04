"""Revision analysis (Dec 2026) for the SAUCIS submission. See README.md.
Figure: v2_49b_fig_dataset_composition.py
"""
from v2_42_revision_common import OUT
import v2_49_revision_figstyle as figstyle, matplotlib.pyplot as plt
B="#3b6a8f"; A="#d9963a"; G="#4b8b72"; R="#a9a9a9"
fig,axs=plt.subplots(2,2,figsize=(6.4,4.5))
def pie(ax,vals,labs,cols,title):
    tot=sum(vals)
    w,_=ax.pie(vals,colors=cols,startangle=90,counterclock=False,wedgeprops=dict(edgecolor='white',lw=1.0))
    ax.set_title(title,fontsize=9,fontweight='bold',pad=4)
    ax.legend(w,[f"{l}: {v:,} ({100*v/tot:.2f}%)" for l,v in zip(labs,vals)],loc='upper center',bbox_to_anchor=(0.5,0.02),frameon=False,fontsize=7.5,ncol=1)
    ax.text(0,-1.22,"",ha='center')
    ax.set_aspect('equal')
pie(axs[0,0],[1051373,294469],["Benign","MITM-ArpSpoofing"],[B,A],f"(a) Raw binary subset (N = 1,345,842)")
pie(axs[0,1],[1047308,269044],["Benign","MITM-ArpSpoofing"],[B,A],f"(b) After preprocessing (N = 1,316,352)")
pie(axs[1,0],[1316352,78,29412],["Retained","Removed: missing values","Removed: exact duplicates"],[G,"#6d6d6d",R],"(c) Data retention (N = 1,345,842)")
pie(axs[1,1],[921446,197453,197453],["Training","Validation","Test"],[B,G,A],"(d) Dataset partitioning (N = 1,316,352)")
plt.subplots_adjust(hspace=0.62,wspace=0.15)
fig.savefig(OUT+"/fig02_dataset_composition.pdf"); fig.savefig(OUT+"/fig02_dataset_composition.png",dpi=200)
