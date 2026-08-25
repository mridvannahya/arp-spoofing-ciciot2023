# -*- coding: utf-8 -*-
r"""Standalone supplementary-material document: the Decision Record table
(formerly Appendix A of main.tex), extracted per AJAN_PROMPT_v2_TAM.md
Gorev B. This is a SEPARATE compiled PDF, not part of main.pdf. Because
it is standalone, cross-references to sections in the main paper are
written as plain text (e.g. "Section IV-G"), not \ref{}, since this
document has no access to main.tex's \label targets.

Run: python build_ek_materyal.py  (writes ek_materyal.tex)
"""
import os
OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ek_materyal.tex")

W = []
def p(s=""):
    W.append(s)

p(r"""\documentclass[10pt,conference]{IEEEtran}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{graphicx}
\usepackage{textcomp}
\usepackage{array}
\usepackage{booktabs}
\usepackage{xcolor}
\usepackage{url}
\usepackage[hyphens]{xurl}
\usepackage{hyperref}
\hypersetup{colorlinks=true, linkcolor=black, citecolor=black, urlcolor=black}

\begin{document}

\title{Supplementary Material --- Decision Record\\
\large A Reproducible Model-Selection Protocol for ARP Spoofing Detection on CICIoT2023}

\author{
\IEEEauthorblockN{Muhammed R\i dvan Nahya, Umut Ayberk Zeybek}
\IEEEauthorblockA{Department of Computer Engineering\\
Bal\i kesir University\\
Bal\i kesir, Turkey\\
\{ridvannahya, umutayberkzeybek1\}@gmail.com}
}

\maketitle

\begin{abstract}
This document is supplementary material accompanying the paper
``A Reproducible Model-Selection Protocol for ARP Spoofing Detection on
CICIoT2023: Hyperparameter Fairness, Bootstrap Confidence Intervals, and
Explainer Disagreement.'' It reproduces, in full, the paper's decision
record: every preprocessing, modeling, and evaluation decision, its
justification, the alternative considered, and a pointer to the
supporting evidence file.
\end{abstract}

The full, itemized decision record --- every preprocessing, modeling, and
evaluation decision made in this study, each with its justification,
rejected alternative, and supporting evidence file --- is maintained in the
accompanying repository. Table~\ref{tab:appendixa} condenses its most consequential
entries, translated and ordered by pipeline stage; each is traceable to a
specific evidence file in the repository.
""")

appendix_rows = [
("Data preparation",
 "Exact-duplicate rows (39 features + label) removed \\textit{before} the train\\slash{}validation\\slash{}test split, not after",
 "Split first, measure overlap after",
 "A post-split overlap measurement can only disclose leakage, not prevent it; pre-split deduplication makes cross-partition overlap structurally impossible, verified at 0\\%",
 "split-verification table"),
("Data preparation",
 "Binary subset split 70/15/15, stratified, \\texttt{random\\_state=42}, on the deduplicated population",
 "80/10/10; 60/20/20",
 "Test partition is used exactly once; 15\\% ($\\sim$197K rows) is large enough for a reliable final estimate; a large train share (70\\%) strengthens the five-fold CV",
 "split summary table"),
("Data preparation",
 "Row-removal screen widened to any column with a missing value (679 rows), not only the label column",
 "Screen the label column only",
 "An earlier, narrower screen missed rows with missing feature values elsewhere, which would otherwise enter training as silent NaNs",
 "data-preparation log"),
("Data preparation",
 "The \\texttt{Number} feature's mutual-information rank was distrusted despite a moderate MI score",
 "Accept the MI ranking at face value",
 "99.95\\% constant; Cliff's delta = 0.000 and single-feature AUC = 0.500 both show zero discriminative signal --- MI's $k$-NN estimator is known to be unstable for near-constant, low-cardinality variables",
 "class-separation table"),
("Feature engineering",
 "Two candidate engineered features passed a pre-registered univariate screen but produced no measurable ablation gain ($\\Delta$F1 = +0.0006) and were not added to the final feature set",
 "Add them anyway, since they passed the univariate screen",
 "No measurable multivariate benefit distinguishable from noise; a tree ensemble already extracts comparable information from correlated existing features (Section IV-G of the main paper)",
 "ablation-results table"),
("Pre\\-pro\\-cess\\-ing",
 "Ro\\-bust\\-Scal\\-er retained for every model",
 "Stan\\-dard\\-Scal\\-er; no scaling",
 "Theoretically preferable for this dataset's heavy-tailed columns (e.g., rate, variance); empirically near-identical to standard scaling and does not harm any model, including scale-invariant tree ensembles",
 "scaling-comparison table"),
("Pre\\-pro\\-cess\\-ing",
 "No class-imbalance strategy applied (neither SMOTE nor class weighting)",
 "SMOTE oversampling; class weighting",
 "Under a fixed LightGBM configuration, ``no intervention'' gave the best F1 (0.9136); class weighting raised recall but more than tripled the false-positive rate (0.0080 $\\rightarrow$ 0.0258)",
 "imbalance-comparison table"),
("Model comparison",
 "Random Forest was included in the equal-budget hyperparameter search on the same 40-trial budget as the three boosting families, rather than excluded on computational-cost grounds",
 "Exclude Random Forest from the search and keep only its hand-picked configuration",
 "A model should not be selected against based on an under-tuned configuration; any eventual disadvantage must rest on a fairly-searched one (Section III-F of the main paper)",
 "search-space and search-results tables"),
("Hy\\-per\\-pa\\-ram\\-e\\-ter search",
 "The 40-trial, 3-fold equal-budget search was run twice, with independent TPE sampler seeds (42 primary, 43 robustness check), on the same training partition and pre-computed fold assignment",
 "Run the search once (seed=42 only) and report a single result per model",
 "A stochastic sampler's own seed can change which region of a finite search budget is explored first; a single-seed result cannot by itself distinguish a genuine configuration advantage from a favorable draw (Section III-F of the main paper)",
 "equal-budget search-results tables (seed=42 and seed=43)"),
("Error analysis",
 "Error-pattern analysis used Cliff's delta and Wasserstein-1 distance across all four true/false-positive/negative groups, not group medians alone",
 "Report group medians only",
 "A feature (\\texttt{Min}) with identical medians across all four groups still showed a measurable Cliff's delta, driven by tail behavior a median comparison would miss",
 "error-analysis table"),
("Ex\\-plain\\-a\\-bil\\-i\\-ty",
 "SHAP and LIME were compared on the exact same, single, stratified instance sample, and LIME's own 20-seed re-run stability was measured independently, rather than treating a single LIME run as ground truth; SHAP was additionally computed for the runner-up model",
 "Report LIME's feature ranking directly, without a stability check; report SHAP for the winning model only",
 "Distinguishes ``this explainer disagrees with the model'' from ``this explainer disagrees with its own previous run''; cross-model SHAP distinguishes ``this finding is model-specific'' from ``this finding reflects the data''",
 "rank-overlap, LIME-stability, and cross-model-SHAP tables"),
("Nu\\-mer\\-i\\-cal con\\-sis\\-ten\\-cy",
 "Cross-partition row overlap is 0\\%, structurally guaranteed and verified after the split",
 "Measure and disclose overlap after the split",
 "Removing duplicates before the split is a strictly stronger guarantee than measuring overlap after",
 "overlap-verification table"),
]

p(r"""\begin{table*}[!t]
\centering
\caption{Decision Record}
\label{tab:appendixa}
\footnotesize
\sloppy
\renewcommand{\arraystretch}{0.95}
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{@{}p{1.7cm}p{4.75cm}p{3.0cm}p{5.75cm}p{1.5cm}@{}}
\toprule
Stage & Decision & Alternative considered & Justification & Evidence \\
\midrule""")
for stage, decision, alt, just, ev in appendix_rows:
    p(stage + " & " + decision + " & " + alt + " & " + just + " & " + ev + r" \\")
    p(r"\addlinespace")
p(r"""\bottomrule
\end{tabular}
\end{table*}
""")

p(r"\end{document}")

with open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(W) + "\n")
print("wrote", OUT_PATH, "(%d lines)" % len(W))
