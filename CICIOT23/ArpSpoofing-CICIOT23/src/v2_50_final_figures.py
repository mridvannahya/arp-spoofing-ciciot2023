"""v2_50: final layout pass for the SAUCIS submission (December 2026).

Figure 1 (methodology flowchart) is not drawn here: its source is the TikZ file
src/fig01_flowchart.tex (compile with pdflatex). The flowchart() function below
is an earlier matplotlib draft kept for reference.

Redraws figures from the SAME saved outputs as before; only layout, labels,
font sizes and the vector format change. No model is trained, no metric is
recomputed. Every figure is drawn at its printed width so that the font sizes
below are the printed sizes (8 pt text, 7-7.5 pt ticks and legends).
"""
import os, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import FancyBboxPatch

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project root (ArpSpoofing-CICIOT23)
D, T, V = R + "/data/processed_v2", R + "/results/tables_v2", R + "/results/revision_v2"
OUT = R + "/results/figures_final"; os.makedirs(OUT, exist_ok=True)
MAIN_W, SUPP_W = 510.24 / 72, 470.55 / 72          # text widths in inches

mpl.rcParams.update({
    "font.family": ["Liberation Serif", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": 0.6, "lines.linewidth": 1.1,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.06, "savefig.dpi": 600, "axes.grid": False})
MC = {"LightGBM": "#D55E00", "XGBoost": "#009E73", "CatBoost": "#CC79A7", "RandomForest": "#0072B2"}
MK = {"LightGBM": "o", "XGBoost": "D", "CatBoost": "v", "RandomForest": "^"}
LS = {"LightGBM": "-", "XGBoost": "--", "CatBoost": "-.", "RandomForest": ":"}
NAME = {"LightGBM": "LightGBM", "XGBoost": "XGBoost", "CatBoost": "CatBoost", "RandomForest": "Random Forest"}
FAM = ["LightGBM", "XGBoost", "CatBoost", "RandomForest"]
B_C, A_C = "#0072B2", "#D55E00"
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
_SUP = str.maketrans("-0123456789", "\u207b\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079")
def logticks(ax):
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=12))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "1" if abs(v - 1) < 1e-12 else "10" + str(int(round(np.log10(v)))).translate(_SUP)))
    ax.xaxis.set_minor_formatter(NullFormatter())


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf")
    plt.close(fig)
    print("saved", name, flush=True)


# ---------------------------------------------------------------- Figure 1
def flowchart():
    """Figure 1: six-step protocol, partitions in the colours of Figure 2(d); XAI on the validation arm."""
    from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
    W, H = MAIN_W, 3.12
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    INK, EDGE = "#1f2933", "#9aa5b1"
    C_DATA, C_TR, C_VA, C_TE = "#2f3e4e", "#3b6a8f", "#4b8b72", "#c47f22"
    HDR = 0.25
    def box(x, y, w, h, num, title, lines, col, bold_first=False):
        body = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc="white", ec=col, lw=0.9, zorder=2)
        ax.add_patch(body)
        hdr = Rectangle((x, y + h - HDR), w, HDR, fc=col, ec="none", zorder=3); hdr.set_clip_path(body); ax.add_patch(hdr)
        ax.text(x + 0.09, y + h - HDR / 2, f"{num}", ha="left", va="center", fontsize=8.5, fontweight="bold", color="white", zorder=4)
        ax.text(x + w / 2, y + h - HDR / 2, title, ha="center", va="center", fontsize=8.5, fontweight="bold", color="white", zorder=4)
        yy = y + h - HDR - 0.11
        for i, ln in enumerate(lines):
            ax.text(x + w / 2, yy, ln, ha="center", va="top", fontsize=8, color=INK, zorder=4,
                    fontweight="bold" if (bold_first and i == 0) else "normal")
            yy -= 0.155
        return body
    def arrow(p, q, label=None, lx=0, ly=0.07, style="-|>", ls="-"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=9, lw=0.9, color="#4a5560", ls=ls,
                                     shrinkA=0, shrinkB=0, zorder=1))
        if label:
            ax.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, label, ha="center", va="bottom", fontsize=7.5,
                    color="#4a5560", style="italic", linespacing=1.1)
    gap = 0.62; bw = (W - 2 * 0.02 - 2 * gap) / 3; x1 = 0.02; x2 = x1 + bw + gap; x3 = x2 + bw + gap
    # row 1: data stages
    top_y, top_h = 1.88, 1.20
    box(x1, top_y, bw, top_h, "1", "Dataset", ["CICIoT2023 working file", "45,019,243 records", "Packet-window feature vectors", "39 features"], C_DATA)
    box(x2, top_y, bw, top_h, "2", "Preprocessing", ["Benign vs. MITM-ArpSpoofing", "(1,345,842 records)",
        "Missing values: 78 records", "Exact duplicates removed", "before the split"], C_DATA)
    box(x3, top_y, bw, top_h, "3", "Stratified split", ["1,316,352 records", "70/15/15, seed 42",
        "Exact-overlap check", "between the partitions"], C_DATA)
    ym = top_y + top_h - HDR - 0.30
    arrow((x1 + bw, ym), (x2, ym)); arrow((x2 + bw, ym), (x3, ym))
    # distribution bar from split to the three partitions
    bot_y, bot_h = 0.06, 1.42
    bar_y = (top_y + bot_y + bot_h) / 2
    cx = [x1 + bw / 2, x2 + bw / 2, x3 + bw / 2]
    ax.plot([x3 + bw / 2, x3 + bw / 2], [top_y, bar_y], color="#4a5560", lw=0.9, zorder=1)
    ax.plot([cx[0], cx[2]], [bar_y, bar_y], color="#4a5560", lw=0.9, zorder=1)
    for c, lab in zip(cx, ("Training: 921,446 (70%)", "Validation: 197,453 (15%)", "Test: 197,453 (15%)")):
        arrow((c, bar_y), (c, bot_y + bot_h))
        ax.text(c + 0.06, bar_y - 0.05, lab, ha="left", va="top", fontsize=7.5, color="#4a5560")
    # row 2: partitions
    box(x1, bot_y, bw, bot_h, "4", "Training partition", ["Robust scaler fitted here only", "Optuna TPE: 40 trials per family",
        "Shared 3-fold CV, objective F1", "Search seeds 42 and 43", "RF, XGBoost, LightGBM, CatBoost"], C_TR)
    vb = box(x2, bot_y, bw, bot_h, "5", "Validation partition", ["Hand-picked vs. search-found", "configuration (same rule for all)",
        "F1-optimal decision threshold", "Final model selection"], C_VA)
    # XAI on the validation arm
    xh = 0.36; xy = bot_y + 0.08
    xai = FancyBboxPatch((x2 + 0.12, xy), bw - 0.24, xh, boxstyle="round,pad=0,rounding_size=0.04", fc="#eef6f2", ec=C_VA, lw=0.7, ls=(0, (3, 2)), zorder=3)
    ax.add_patch(xai)
    ax.text(x2 + bw / 2, xy + xh / 2 + 0.06, "Explainability (XAI)", ha="center", va="center", fontsize=8, fontweight="bold", color=INK, zorder=4)
    ax.text(x2 + bw / 2, xy + xh / 2 - 0.08, "SHAP and LIME, n = 1,000", ha="center", va="center", fontsize=8, color=INK, zorder=4)
    box(x3, bot_y, bw, bot_h, "6", "Test partition", ["Frozen configurations and", "thresholds, no re-tuning",
        "Classification and cost metrics"], C_TE)
    yr = bot_y + bot_h - HDR - 0.42
    arrow((x1 + bw, yr), (x2, yr), "candidate\nconfigs", ly=0.05)
    arrow((x2 + bw, yr), (x3, yr), "frozen", ly=0.05)
    fig.savefig(f"{OUT}/fig01_flowchart.pdf", bbox_inches=None, pad_inches=0)
    plt.close(fig); print("saved fig01_flowchart", flush=True)


# ---------------------------------------------------------------- Figure 3
def figure3(train, feats):
    y = train["binary_label"]
    corrs = {f: abs(train[f].corr(y, method="spearman")) for f in feats}
    corrs = {k: v for k, v in corrs.items() if pd.notna(v)}
    order = sorted(corrs, key=corrs.get, reverse=True)
    top8, top15 = order[:8], order[:15]
    print("top8", top8, "\ntop15", top15, flush=True)
    fig, axes = plt.subplots(2, 4, figsize=(MAIN_W, 3.55))
    for ax, feat in zip(axes.flat, top8):
        lo, hi = train[feat].quantile([0.01, 0.99])
        for cls, col in ((0, B_C), (1, A_C)):
            ax.hist(train.loc[y == cls, feat].clip(lo, hi), bins=25, alpha=0.55, color=col, density=True)
        ax.set_title(feat, fontsize=8, pad=3)
        ax.xaxis.set_major_locator(MaxNLocator(4)); ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.ticklabel_format(axis="both", style="plain", useOffset=False)
        ax.grid(True, color="#e5e5e5", lw=0.4); ax.set_axisbelow(True)
    h = [plt.Rectangle((0, 0), 1, 1, fc=B_C, alpha=0.55), plt.Rectangle((0, 0), 1, 1, fc=A_C, alpha=0.55)]
    fig.legend(h, ["Benign", "MITM-ArpSpoofing"], loc="upper center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.02))
    fig.supylabel("Density", fontsize=8, x=0.005)
    fig.text(0.0, 1.0, "(a)", fontsize=9, fontweight="bold", ha="left", va="top")
    fig.tight_layout(rect=[0.015, 0, 1, 0.95], h_pad=1.0, w_pad=0.8)
    save(fig, "figS01_feature_distributions")

    cm = train[top15].corr(method="spearman")
    W = 0.6 * MAIN_W
    fig, ax = plt.subplots(figsize=(W, W * 0.86))
    im = ax.pcolormesh(cm.values[::-1], cmap="RdBu_r", vmin=-1, vmax=1, edgecolors="none", rasterized=False)
    ax.set_xticks(np.arange(15) + 0.5); ax.set_xticklabels(top15, rotation=90, fontsize=7)
    ax.set_yticks(np.arange(15) + 0.5); ax.set_yticklabels(top15[::-1], fontsize=7)
    ax.set_aspect("equal"); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=2)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=7)
    cb.set_label("Spearman $\\rho$", fontsize=8); cb.outline.set_linewidth(0.5)
    fig.text(0.0, 1.0, "(b)", fontsize=9, fontweight="bold", ha="left", va="top")
    fig.tight_layout()
    save(fig, "figS02_correlation_heatmap")


# ---------------------------------------------------------------- PR / ROC
def pr_roc(yt):
    from sklearn.metrics import precision_recall_curve, roc_curve, average_precision_score, roc_auc_score
    fig, axs = plt.subplots(1, 2, figsize=(0.95 * MAIN_W, 3.0))
    for f in FAM:
        p = np.load(f"{V}/final_test_{f}.npy")
        pr, rc, _ = precision_recall_curve(yt, p); fp, tp, _ = roc_curve(yt, p)
        axs[0].plot(rc, pr, LS[f], color=MC[f], label=f"{NAME[f]} (AP = {average_precision_score(yt, p):.4f})")
        axs[1].plot(fp, tp, LS[f], color=MC[f], label=f"{NAME[f]} (AUC = {roc_auc_score(yt, p):.4f})")
    axs[0].set_xlabel("Recall"); axs[0].set_ylabel("Precision"); axs[0].set_xlim(0, 1); axs[0].set_ylim(0.2, 1.01)
    axs[0].axhline(yt.mean(), color="#888888", lw=0.6, ls=(0, (2, 2)))
    axs[0].text(0.55, yt.mean() + 0.015, f"prevalence = {yt.mean():.4f}", fontsize=7, color="#555555")
    axs[1].set_xlabel("False-positive rate"); axs[1].set_ylabel("True-positive rate (recall)")
    axs[1].set_xscale("log"); axs[1].set_xlim(1e-4, 1); axs[1].set_ylim(0, 1.01); logticks(axs[1])
    for ax, t in zip(axs, ("(a) Precision–recall", "(b) ROC (log-scaled FPR axis)")):
        ax.legend(loc=(0.02, 0.12) if ax is axs[0] else "lower right", frameon=False, fontsize=7)
        ax.set_title(t, fontsize=8); ax.grid(True, color="#e5e5e5", lw=0.4)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig05_pr_roc")


# ---------------------------------------------------------------- Figure 7 (seed pairs)
def seed_pairs():
    m = pd.read_csv(f"{T}/v2_seed_paired_difference.csv")
    wm, rm = m.f1_test_win.mean(), m.f1_test_run.mean()
    fig, ax = plt.subplots(figsize=(0.6 * MAIN_W, 2.7))
    for _, r in m.iterrows():
        ax.plot([r.seed, r.seed], [r.f1_test_run, r.f1_test_win], color="0.75", lw=0.6, zorder=1)
    ax.scatter(m.seed, m.f1_test_win, color=MC["LightGBM"], s=14, zorder=3, label="LightGBM (20 seeds)")
    ax.scatter(m.seed, m.f1_test_run, color=MC["XGBoost"], s=14, marker="s", zorder=3, label="XGBoost (same 20 seeds)")
    ax.axhline(wm, color=MC["LightGBM"], ls="-", lw=1.0, zorder=2, label=f"LightGBM seed mean ({wm:.4f})")
    ax.axhline(rm, color=MC["XGBoost"], ls="--", lw=1.0, zorder=2, label=f"XGBoost seed mean ({rm:.4f})")
    ys = list(m.f1_test_win) + list(m.f1_test_run); lo, hi = min(ys), max(ys); sp = hi - lo
    ax.set_ylim(lo - sp * 0.62, hi + sp * 0.10)
    ax.set_xlabel("Random seed (training only)"); ax.set_ylabel("Test F1")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    ax.grid(True, color="#e5e5e5", lw=0.4); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7, loc="lower center", ncol=2, handletextpad=0.4, columnspacing=1.0)
    fig.tight_layout()
    save(fig, "fig03_seed_pairs")
    print(f"  seed means {wm:.6f} {rm:.6f}", flush=True)


# ---------------------------------------------------------------- SHAP figures
def shap_figs(Xs, feats):
    import shap
    sv = np.load(f"{T}/v2_shap_values_winner.npy")
    W = 0.85 * MAIN_W
    shap.summary_plot(sv, Xs, feature_names=feats, show=False, max_display=15, plot_size=(W, 3.5), color_bar=True)
    fig = plt.gcf()
    for ax in fig.axes:
        ax.tick_params(labelsize=7.5)
        ax.xaxis.label.set_size(8); ax.yaxis.label.set_size(8)
    cax = fig.axes[-1]; cax.set_ylabel("Feature value", fontsize=8); cax.tick_params(labelsize=7.5)
    fig.axes[0].set_xlabel("SHAP value (impact on model output)", fontsize=8)
    save(fig, "figS09_shap_summary")

    imp = pd.read_csv(f"{T}/v2_shap_importance_LightGBM.csv")
    top2 = imp.sort_values("shap_sira")["oznitelik"].head(2).tolist()
    fig, axes = plt.subplots(1, 2, figsize=(0.9 * SUPP_W, 2.5))
    for ax, f in zip(axes, top2):
        shap.dependence_plot(f, sv, Xs, feature_names=feats, ax=ax, show=False, dot_size=6)
        ax.tick_params(labelsize=7.5); ax.set_ylabel(f"SHAP value for {f}", fontsize=8)
        ax.set_xlabel(f, fontsize=8)
    for cax in fig.axes[2:]:
        cax.tick_params(labelsize=7.5); cax.yaxis.label.set_size(8)
    fig.tight_layout(w_pad=2.0)
    save(fig, "figS10_shap_dependence")


# ---------------------------------------------------------------- bump charts
def bump(ax, df, ca, cb, na, nb, ta, tb):
    mx = int(max(df[ca].max(), df[cb].max())) + 1
    rows = sorted(df.itertuples(index=False), key=lambda r: (r.oznitelik in ta and r.oznitelik in tb))
    for r in rows:                                   # shared features drawn last (on top)
        f, a, b = r.oznitelik, getattr(r, ca), getattr(r, cb)
        both = f in ta and f in tb
        col, z = ("#D55E00", 3) if both else ("#999999", 1)
        ax.plot([0, 1], [a, b], color=col, ls="-" if both else "--", lw=1.5 if both else 0.8, zorder=z)
        ax.plot([0, 1], [a, b], ls="none", marker="o", ms=3, color=col, zorder=z + 1)
        ax.text(-0.04, a, f"{f} ({int(a)})", ha="right", va="center", fontsize=7.5)
        ax.text(1.04, b, f"{f} ({int(b)})", ha="left", va="center", fontsize=7.5)
    ax.set_xlim(-0.9, 1.9); ax.set_ylim(mx, 0)
    ax.set_xticks([0, 1]); ax.set_xticklabels([na, nb], fontsize=8); ax.set_yticks([])
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)


def bump_figs():
    m = pd.read_csv(f"{T}/v2_shap_lime_rank_comparison.csv")
    ts = set(m.sort_values("shap_sira").head(10).oznitelik); tl = set(m.sort_values("lime_sira").head(10).oznitelik)
    print("  SHAP-LIME shared top10:", sorted(ts & tl), flush=True)
    fig, ax = plt.subplots(figsize=(0.85 * MAIN_W, 4.3))
    bump(ax, m[m.oznitelik.isin(ts | tl)], "shap_sira", "lime_sira", "SHAP rank", "LIME rank", ts, tl)
    fig.tight_layout(); save(fig, "figS11_shap_lime_bump")

    a = pd.read_csv(f"{T}/v2_shap_importance_LightGBM.csv")[["oznitelik", "shap_sira"]]
    b = pd.read_csv(f"{T}/v2_shap_importance_XGBoost.csv")[["oznitelik", "shap_sira"]]
    mm = a.merge(b, on="oznitelik", suffixes=("_L", "_X"))
    ta = set(mm.sort_values("shap_sira_L").head(10).oznitelik); tb = set(mm.sort_values("shap_sira_X").head(10).oznitelik)
    print("  LGBM-XGB shared top10:", sorted(ta & tb), flush=True)
    fig, ax = plt.subplots(figsize=(0.62 * SUPP_W, 4.4))
    bump(ax, mm[mm.oznitelik.isin(ta | tb)], "shap_sira_L", "shap_sira_X", "LightGBM\nSHAP rank", "XGBoost\nSHAP rank", ta, tb)
    fig.tight_layout(); save(fig, "figS13_cross_model_shap")


# ---------------------------------------------------------------- LIME stability (Figure S5)
def lime_stab():
    s = pd.read_csv(f"{T}/v2_lime_stability.csv")["jaccard_kararliligi"].values
    mean_j = float(pd.read_csv(f"{T}/v2_lime_stability_summary.csv", index_col=0).loc["ortalama_jaccard_kararliligi", "deger"])
    print(f"  LIME stability n={len(s)} min={s.min():.4f} max={s.max():.4f} mean={s.mean():.4f} (summary {mean_j:.4f})", flush=True)
    fig, ax = plt.subplots(figsize=(0.55 * SUPP_W, 2.3))
    bins = np.arange(0.20, 0.62 + 1e-9, 0.02)
    ax.hist(s, bins=bins, color="#999999", edgecolor="black", linewidth=0.5)
    ax.axvline(mean_j, color="#D55E00", lw=1.3, label=f"mean = {mean_j:.4f}")
    ax.set_xlim(0.20, 0.62)
    ax.set_xlabel("Top-5 Jaccard overlap across 20 LIME seeds"); ax.set_ylabel("Number of instances")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True)); ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); save(fig, "figS12_lime_stability")


# ---------------------------------------------------------------- search convergence / seed robustness
def search_figs():
    fig, ax = plt.subplots(figsize=(0.85 * SUPP_W, 2.6))
    for f in FAM:
        d = pd.read_csv(f"{T}/v2_{f}_all_trials.csv").sort_values("trial")
        rb = np.maximum.accumulate(d.cv_f1_mean.values)
        ax.plot(d.trial.values, rb, color=MC[f], marker=MK[f], ms=3, markevery=4, lw=1.2, label=NAME[f])
    ax.set_xlabel("Trial"); ax.set_ylabel("Running-best CV F1"); ax.legend(frameon=False, loc="lower right")
    ax.grid(True, color="#e5e5e5", lw=0.4); ax.set_axisbelow(True)
    fig.tight_layout(); save(fig, "figS04_convergence")

    f42 = pd.read_csv(f"{T}/v2_fair_hp_search_results.csv"); f43 = pd.read_csv(f"{T}/v2_fair_hp_search_results_seed43.csv")
    fig, ax = plt.subplots(figsize=(0.5 * SUPP_W, 2.7))
    ys = []
    for f in FAM:
        a = f42.loc[f42.model == f, "cv_f1_arama"].values[0]; b = f43.loc[f43.model == f, "cv_f1_arama"].values[0]
        ax.plot([0, 1], [a, b], color=MC[f], marker=MK[f], ms=5, lw=1.2, label=NAME[f]); ys += [a, b]
    ax.set_xticks([0, 1]); ax.set_xticklabels(["seed 42", "seed 43"]); ax.set_xlim(-0.3, 1.3)
    lo, hi = min(ys), max(ys); pad = (hi - lo) * 0.08
    ax.set_ylim(lo - pad, hi + pad); ax.set_ylabel("Best CV F1 (40 trials)")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    ax.grid(True, axis="y", color="#e5e5e5", lw=0.4)
    fig.tight_layout(); save(fig, "figS05_search_seed")


# ---------------------------------------------------------------- Figure S7 (IAT)
def iat(va):
    p = np.load(f"{V}/final_val_LightGBM.npy"); y = va.binary_label.values
    yp = (p >= 0.4307).astype(int)
    g = {"TP": (y == 1) & (yp == 1), "FN": (y == 1) & (yp == 0), "TN": (y == 0) & (yp == 0), "FP": (y == 0) & (yp == 1)}
    print("  IAT groups", {k: int(v.sum()) for k, v in g.items()}, flush=True)
    sty = {"TP": (A_C, "-"), "FN": (A_C, ":"), "TN": (B_C, "-"), "FP": (B_C, ":")}
    lab = {"TP": "Detected attacks (TP)", "FN": "Missed attacks (FN)", "TN": "Correct benign (TN)", "FP": "False alarms (FP)"}
    fig, ax = plt.subplots(figsize=(0.6 * SUPP_W, 2.5))
    for k in ("TP", "FN", "TN", "FP"):
        x = np.clip(np.sort(va.IAT.values[g[k]]), 1e-7, None)
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), ls=sty[k][1], color=sty[k][0], label=f"{lab[k]}, n = {g[k].sum():,}", lw=1.2)
    ax.set_xscale("log"); ax.set_xlim(1e-6, 1); logticks(ax)
    ax.set_xlabel("IAT (original units, log scale)"); ax.set_ylabel("Empirical CDF")
    ax.legend(frameon=False, fontsize=7, loc="upper left"); ax.grid(True, color="#e5e5e5", lw=0.4)
    fig.tight_layout(); save(fig, "figS07_iat_error_pattern")


# ---------------------------------------------------------------- Figure S3 (threshold curve) and Figure 4 (confusion)
def threshold_curve(va):
    from sklearn.metrics import precision_recall_curve
    p = np.load(f"{V}/final_val_LightGBM.npy"); y = va.binary_label.values
    pr, rc, th = precision_recall_curve(y, p); f1 = 2 * pr * rc / (pr + rc + 1e-12)
    print(f"  threshold curve: max F1 {f1[:-1].max():.4f} at {th[f1[:-1].argmax()]:.4f}", flush=True)
    fig, ax = plt.subplots(figsize=(0.5 * SUPP_W, 2.4))
    ax.plot(th, f1[:-1], color=B_C, lw=1.2)
    ax.axvline(0.4307, color=A_C, ls="--", lw=1.0)
    ax.text(0.455, 0.30, "selected threshold\n(0.4307)", color=A_C, fontsize=7.5, ha="left", va="center")
    ax.set_xlabel("Decision threshold"); ax.set_ylabel("F1 (validation)")
    ax.grid(True, color="#e5e5e5", lw=0.4); ax.set_axisbelow(True)
    fig.tight_layout(); save(fig, "figS06_threshold_curve")

def confusion():
    yt = np.load(f"{V}/y_test.npy"); thr = {"LightGBM": 0.4307, "XGBoost": 0.4571, "CatBoost": 0.4391, "RandomForest": 0.3901}
    fig, axs = plt.subplots(2, 2, figsize=(0.78 * MAIN_W, 4.6))
    for ax, f in zip(axs.ravel(), FAM):
        p = np.load(f"{V}/final_test_{f}.npy"); yp = (p >= thr[f]).astype(int)
        cm = np.array([[((yt == 0) & (yp == 0)).sum(), ((yt == 0) & (yp == 1)).sum()], [((yt == 1) & (yp == 0)).sum(), ((yt == 1) & (yp == 1)).sum()]])
        rn = cm / cm.sum(1, keepdims=True)
        print(f"  {f}: TN {cm[0,0]} FP {cm[0,1]} FN {cm[1,0]} TP {cm[1,1]}", flush=True)
        ax.pcolormesh(np.arange(3), np.arange(3), rn[::-1], cmap="Blues", vmin=0, vmax=1, edgecolors="none")
        for i in range(2):
            for j in range(2):
                ax.text(j + 0.5, 1.5 - i, f"{cm[i, j]:,}\n({100 * rn[i, j]:.2f}%)", ha="center", va="center", fontsize=8,
                        color="white" if rn[i, j] > 0.5 else "#111111")
        ax.set_xticks([0.5, 1.5]); ax.set_xticklabels(["Benign", "Attack"]); ax.set_yticks([1.5, 0.5]); ax.set_yticklabels(["Benign", "Attack"])
        ax.set_xlabel("Predicted class"); ax.set_ylabel("Actual class"); ax.set_aspect("equal")
        ax.set_title(f"{NAME[f]} (threshold {thr[f]:.4f})", fontsize=8)
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.tick_params(length=0)
    fig.tight_layout(h_pad=1.5, w_pad=2.0); save(fig, "fig04_confusion")


if __name__ == "__main__":
    from sklearn.preprocessing import RobustScaler
    from sklearn.model_selection import train_test_split
    import sys
    only = sys.argv[1:]
    if not only:
        bump_figs();   # Figure 1 is drawn from src/fig01_flowchart.tex (TikZ)
        lime_stab(); search_figs(); seed_pairs()
        pr_roc(np.load(f"{V}/y_test.npy")); confusion()
    va = pd.read_csv(f"{D}/validation.csv")
    if not only: iat(va); threshold_curve(va)
    tr = pd.read_csv(f"{D}/train.csv")
    feats = [c for c in tr.columns if c not in ("multiclass_label", "binary_label")]
    figure3(tr, feats)
    if only: raise SystemExit
    sc = RobustScaler().fit(tr[feats])
    vs = pd.DataFrame(sc.transform(va[feats]), columns=feats)
    idx, _ = train_test_split(np.arange(len(vs)), train_size=1000, stratify=va.binary_label.values, random_state=42)
    shap_figs(vs.iloc[idx], feats)
