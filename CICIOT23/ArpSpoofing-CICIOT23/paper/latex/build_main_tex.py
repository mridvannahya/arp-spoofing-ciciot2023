# -*- coding: utf-8 -*-
"""Assemble main.tex from the paper's prose (converted) + hand-written
LaTeX structure (tables, figures, math already in LaTeX form in the
source). Run: python build_main_tex.py  (writes main.tex directly)
"""
import sys, io, re, os
from md2tex import convert_prose as cp
OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "main.tex")

W = []
def p(s=""):
    W.append(s)

# ---------------------------------------------------------------- PREAMBLE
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
\usepackage{threeparttable}
\usepackage{float}
\usepackage{stfloats}
\usepackage{placeins}
\usepackage[export]{adjustbox}
\usepackage{balance}
\usepackage{tikz}
\usetikzlibrary{shapes.geometric, shapes.symbols, arrows, arrows.meta, positioning, calc, fit, backgrounds}
\definecolor{CBblue}{HTML}{0072B2}
\definecolor{cData}{RGB}{226,236,248}
\definecolor{cDec}{RGB}{253,244,228}
\definecolor{cDecL}{RGB}{203,163, 92}
\definecolor{cTest}{RGB}{232,244,235}
\definecolor{cLine}{RGB}{ 30, 85,150}
\usepackage{multirow}
\usepackage{makecell}
\usepackage{url}
\usepackage[hyphens]{xurl}
\usepackage{hyperref}
\hypersetup{colorlinks=true, linkcolor=black, citecolor=black, urlcolor=black}

\graphicspath{{figures/}}

% Loosen float placement so figures/tables pack alongside text instead of
% queuing onto their own near-empty float-only pages.
\renewcommand{\topfraction}{0.92}
\renewcommand{\bottomfraction}{0.85}
\renewcommand{\textfraction}{0.07}
\renewcommand{\floatpagefraction}{0.85}
\renewcommand{\dbltopfraction}{0.92}
\renewcommand{\dblfloatpagefraction}{0.85}
\setcounter{topnumber}{4}
\setcounter{bottomnumber}{2}
\setcounter{totalnumber}{6}
\setcounter{dbltopnumber}{4}
\setlength{\floatsep}{6pt plus 2pt minus 2pt}
\setlength{\textfloatsep}{8pt plus 2pt minus 2pt}
\setlength{\dblfloatsep}{6pt plus 2pt minus 2pt}
\setlength{\dbltextfloatsep}{8pt plus 2pt minus 2pt}

\begin{document}

\title{A Reproducible Model-Selection Protocol for ARP Spoofing Detection on CICIoT2023: Hyperparameter Fairness, Bootstrap Confidence Intervals, and Explainer Disagreement}

% TODO(ask): P2-6 -- ORCID for both authors is required by the IEEE/AISC
% template but no ORCID iD was found anywhere in this repository for
% either author; not fabricated here. If available, add as
% "ORCID: 0000-0000-0000-0000" per author below. Also: both authors
% currently list a @gmail.com address; an institutional
% (@balikesir.edu.tr) address is preferred if one exists -- left as-is
% pending confirmation, reported to the user rather than guessed.
\author{
\IEEEauthorblockN{Muhammed R\i dvan Nahya\IEEEauthorrefmark{1}, Umut Ayberk Zeybek}
\IEEEauthorblockA{Department of Computer Engineering\\
Bal\i kesir University\\
Bal\i kesir, Turkey\\
\{ridvannahya, umutayberkzeybek1\}@gmail.com\\
\IEEEauthorrefmark{1}Corresponding author: ridvannahya@gmail.com}
}

\maketitle
""")

# Figure helpers -- defined here (not near the old end-of-document dump) so
# each figure's environment can be inserted in-line, immediately after the
# paragraph that first mentions it, per the structural-fixes pass.
def fig_wide(label, fname, caption):
    p(r"\begin{figure*}[!tbp]")
    p(r"\centering")
    p(r"\includegraphics[width=0.85\textwidth]{" + fname + "}")
    p(r"\caption{" + caption + "}")
    p(r"\label{" + label + "}")
    p(r"\end{figure*}")
    p()

def fig_narrow(label, fname, caption):
    p(r"\begin{figure}[htbp]")
    p(r"\centering")
    p(r"\includegraphics[width=0.92\columnwidth]{" + fname + "}")
    p(r"\caption{" + caption + "}")
    p(r"\label{" + label + "}")
    p(r"\end{figure}")
    p()

# ---------------------------------------------------------------- ABSTRACT
abstract = r"""Reported performance for machine-learning-based ARP spoofing detectors
varies widely, often without enough methodological detail to tell
whether a higher score reflects a better model or weaker auditing.
This study executes a fully audited protocol on CICIoT2023:
exact-duplicate rows are removed \textit{before}, not
after, the train/validation/test split, eliminating exact-duplicate
cross-partition leakage by construction; six model families are
compared under identical preprocessing, with the four tree ensembles
sharing an equal, published hyperparameter-search budget repeated
under a second sampler seed; the winning configuration is validated by
a paired-bootstrap confidence interval on a test partition opened once
for model selection, with training-seed variance measured via 20
further retrainings under that frozen configuration; and the winner is
explained by two independent methods, SHAP and LIME, cross-checked via
LIME's own stability and a competitor model's SHAP ranking. LightGBM
attained the highest test F1 (0.9190, 95\% CI [0.9170, 0.9209]), a
margin over XGBoost that is small (+0.0008), not statistically
distinguishable from zero, and 2.81 times LightGBM's own 20-seed
training noise --- ruling out training stochasticity without
establishing that the margin generalizes beyond this partition. SHAP's
feature ranking agrees strongly with XGBoost's own SHAP ranking
(Kendall's $\tau$ = 0.8920), evidence the reported feature-importance
findings reflect the data rather than one fitted model. SHAP and LIME
diverge sharply for the winning model ($\tau \approx -0.01$); LIME's own
measured re-run instability (top-5 seed stability 0.3743) is sufficient
to account for this divergence, so it is not read as either explainer
disagreeing with the model."""

p(r"\begin{abstract}")
p(cp(abstract))
p(r"\end{abstract}")
p()
p(r"\begin{IEEEkeywords}")
p("ARP spoofing, CICIoT2023, intrusion detection, model selection, explainable AI, SHAP, LIME, gradient boosting.")
p(r"\end{IEEEkeywords}")
p()

# ------------------------------------------------------------- SECTION I
p(r"\section{Introduction}")

intro1 = r"""Address Resolution Protocol (ARP) spoofing is a link-layer attack in which
a host forges ARP replies to associate its own MAC address with the IP
address of another host --- typically the default gateway --- redirecting
traffic through the attacker and enabling a Man-in-the-Middle (MITM)
position from which traffic can be intercepted, modified, or dropped. The
attack requires no vulnerability beyond ARP's lack of authentication, runs
at line rate, and is a standard first step in a much larger class of MITM
attacks; detecting it reliably from network-flow features is consequently
a well-studied but still unsettled machine-learning problem."""

intro2 = r"""Reported results for this problem are difficult to compare across studies.
Section~\ref{sec:related} surveys the closest prior work on ARP spoofing detection and
on CICIoT2023 specifically, and finds that, among the studies whose
methodology could be verified from openly accessible text, none reports
both an equal-budget hyperparameter search across every compared model
and a bootstrap-based uncertainty interval on the test partition, and
none compares more than one independent explainability method. (Section~\ref{sec:related}E
separately reviews studies that apply more than one explainability
method to intrusion detection generally, outside the
\mbox{ARP-spoofing-on-CICIoT2023} setting this claim is scoped to.) Higher reported scores in
this literature may therefore reflect a
harder-to-audit evaluation rather than a better classifier, and a claim
of ``the best model'' is not falsifiable without knowing what was and was
not controlled for in reaching it."""

intro3 = r"""This study's contribution is not a new model or a new feature. It is a
protocol: every preprocessing decision is justified against a stated
alternative and pre-registered acceptance criterion; the four
tree-ensemble model families are searched under an identical, published
hyperparameter budget rather than a single hand-picked configuration per
model; model selection is validated with a paired bootstrap confidence
interval --- distinguished explicitly, with the underlying reasoning given,
from cross-validation variance, which measures a different source of
uncertainty; and the selected model's explanation is cross-checked between
two mathematically independent methods, with the reliability of the
weaker method measured rather than assumed. The single-sentence thesis
this protocol supports is: on CICIoT2023, ARP-spoofing detection is best
approached not by asserting which model is best, but by justifying,
measuring, and disclosing every decision that leads to a defensible
answer --- including, where the evidence warrants it, an admission that a
statistically distinguishable difference is operationally small."""

intro4 = r"""The remainder of this paper is organized as follows. Section~\ref{sec:related} positions
this work against the closest prior studies on ARP spoofing detection, on
CICIoT2023 specifically, on fair model-comparison methodology, and on
explainable AI in network security, and quantifies the resulting gap.
Section~\ref{sec:method} describes the full protocol --- data preparation through
explainability --- stating what was done and why, with the mathematics of
each method placed inline. Section~\ref{sec:results} reports what was found, following
the same order. Section~\ref{sec:discussion} discusses why the winning architecture wins,
positions the findings against the literature reviewed in Section~\ref{sec:related}, and
states this study's limitations. Section~\ref{sec:conclusion} concludes."""

for para in (intro1, intro2, intro3):
    p(cp(para))
    p()

p(cp(r"""Concretely, this study's contributions are:"""))
p(r"\begin{itemize}")
p(r"\item pre-split deduplication that makes exact-duplicate train-test leakage structurally impossible by construction, with zero residual cross-partition overlap directly verified rather than assumed (Section~\ref{sec:method}A--B, Section~\ref{sec:results}A);")
p(r"\item an equal, published hyperparameter-search budget applied identically across all four compared tree-ensemble families, repeated under a second independent sampler seed for robustness (Section~\ref{sec:method}F, Section~\ref{sec:results}D--E);")
p(r"\item a test partition opened once for model selection, with the winning configuration validated by a paired-bootstrap confidence interval and its training-seed variance separately measured via 20 further retrainings under that frozen configuration (Section~\ref{sec:method}A, G, Section~\ref{sec:results}E);")
p(r"\item the winning model's explanation cross-checked between two mathematically independent methods (SHAP and LIME), with LIME's own seed-to-seed stability measured rather than assumed and a further cross-model SHAP check against the runner-up (Section~\ref{sec:method}H, Section~\ref{sec:results}G);")
p(r"\item model size, training time, and inference latency reported alongside every accuracy metric for all six compared models, a combination Section~\ref{sec:related}B notes as reported by none of the closely-compared prior studies surveyed in Table~\ref{tab:related} (Table~\ref{tab:finaltest}, Section~\ref{sec:results}E).")
p(r"\end{itemize}")
p()

p(cp(intro4))
p()

# ------------------------------------------------------------ SECTION II
p(r"\section{Related Work}\label{sec:related}")
p(r"""\textit{This section is organized around themes rather than around individual
studies (dominant model families, dataset/validation practice, imbalance
handling, explainability, efficiency/deployment reporting, and
reproducibility), each closing with what is and is not established by
the cited evidence, rather than a chronological list of ``X did this, Y
did that.''}""")
p()
p(r"\subsection{Problem and Technical Context}")

iia1 = r"""Address Resolution Protocol (ARP) spoofing is a low-cost, link-layer
precondition for a much larger class of Man-in-the-Middle attacks on
local and IoT networks; because it requires no vulnerability beyond
ARP's lack of authentication, it remains an active target for both
non-learning defenses~\cite{ref4} and machine-learning detectors. Two
overlapping bodies of work address it. The first evaluates classifiers on
purpose-collected, host-level captures rather than a shared public
benchmark~\cite{ref1,ref2,ref3,ref4,ref5,ref6}, which makes their reported scores informative
about feasibility but not directly comparable to one another or to
studies built on a common dataset. The second, more recent body of work
uses CICIoT2023~\cite{ref7}, a large, publicly released, 33-attack, 105-device
IoT benchmark that has quickly become a de-facto reference point for
ARP-spoofing and general IoT intrusion detection alike~\cite{ref7,ref8,ref9,ref10,ref11,ref12};
this study belongs to the second body."""

p(cp(iia1))
p()

p(r"\subsection{Dominant Model Families and the Efficiency/Deployment Gap}")

iib1 = r"""Across both bodies of work, tree-based ensembles and gradient-boosting
methods are the dominant modeling choice~\cite{ref1,ref3,ref8,ref9,ref10,ref12},
with deep architectures (MLP, CNN, LSTM) appearing as a secondary,
usually weaker-performing comparison point~\cite{ref1,ref3,ref6} --- a pattern
this study's own six-family comparison reproduces (Section~\ref{sec:results}D) rather
than merely cites. However, reported performance in this literature is
consistently expressed as an aggregate accuracy or F1 score; \textbf{not one
of the studies surveyed in Table~\ref{tab:related} reports model size, training time, or
inference latency/throughput}, and none reports the hardware the
numbers were measured on. A model's practical deployability --- whether it
fits an edge device's memory budget or a network's line-rate latency
requirement --- is therefore left unaddressed across this literature, even
though several of the surveyed studies explicitly target IoT and
edge-adjacent settings~\cite{ref2,ref7,ref10,ref11}."""

p(cp(iib1))
p()

p(r"\subsection{Datasets, Validation Protocol, and the Leakage Gap}")

iic1 = r"""Table~\ref{tab:related}'s Split/CV and Leakage Control columns make a second pattern
visible: cross-validation is reported by only two of the ten
closely-compared studies (\cite{ref8}, \cite{ref12}), and only one (\cite{ref10}) explicitly
quantifies row-level duplication in CICIoT2023 --- finding that 53.34\% of
the full, 45-million-row file consists of duplicate rows, a figure this
study traces to its source and reconciles with its own, differently-scoped
measurement in Section~\ref{sec:discussion}B rather than treating as directly comparable
without qualification. Kapoor and Narayanan~\cite{ref14} independently catalogue
``duplicates in datasets'' as one of eight recurring, field-general leakage
patterns in machine-learning-based science, of which train/test overlap
from unremoved duplicate rows is a direct instance; none of the ten
compared studies reports removing duplicates \textit{before} splitting into
train/validation/test, which is the specific point at which duplication
becomes leakage rather than a merely cosmetic data-quality note."""

p(cp(iic1))
p()

p(r"\subsection{Imbalance Handling and Evaluation Practice}")

iid1 = r"""Where class-imbalance strategy is reported at all, it is applied without
a controlled comparison against the alternative of no intervention;
Asry et al.~\cite{ref12} is a partial exception, independently reporting that
``no data augmentation is required'' for their setting --- a conclusion this
study reaches independently, and for a different dataset population,
under a controlled three-way comparison (no intervention vs.\ class
weighting vs.\ SMOTE~\cite{ref15}; Section~\ref{sec:results}C). On the evaluation side, Dem\v{s}ar
\cite{ref13} establishes Wilcoxon/Friedman rank tests as the standard tool for
comparing classifiers across \textit{multiple} benchmark datasets --- a different
experimental setting from the single-large-test-partition design used
throughout the CICIoT2023 literature and this study, where a paired
bootstrap confidence interval~\cite{ref16} matched to that setting is the
appropriate tool instead (Section~\ref{sec:method}G). Davis and Goadrich~\cite{ref17} and
Saito and Rehmsmeier~\cite{ref18} independently establish why precision-recall
curves are more informative than ROC curves under class imbalance ---
adopted here as the basis for reporting PR-AUC as the preferred
supporting metric (Section~\ref{sec:method}G) --- while \cite{ref18} additionally documents
that a majority of studies on imbalanced data nonetheless default to the
less informative ROC metric regardless, a pattern also visible in how
inconsistently PR-AUC or per-class recall is reported across Table~\ref{tab:related}."""

p(cp(iid1))
p()

p(r"\subsection{Explainability: Single-Method Reporting and the Stability Gap}")

iie1 = r"""SHAP~\cite{ref21} and LIME~\cite{ref22} are the two explainability methods compared in
this study (mathematical foundations in Section~\ref{sec:method}H). Of the ten
closely-compared studies, four report some form of explanation
(\cite{ref2} a single XAI method on its own detector, \cite{ref8} and
\cite{ref12} SHAP alone, \cite{ref10} rule induction), and none reports
two independent post-hoc explainability methods compared against each
other. Gaspar et al.~\cite{ref24} and Hermosilla et al.~\cite{ref25} --- outside the
ARP-spoofing-on-CICIoT2023 scope but directly relevant to the general
question --- apply SHAP and LIME jointly to intrusion detection (on an IoT
multilayer perceptron and on XGBoost/TabNet over UNSW-NB15,
respectively) and present the two methods as complementary; neither,
however, reports a quantitative run-to-run stability check of the kind
introduced by Visani et al.~\cite{ref23} for LIME specifically, so it cannot be
determined from their published text whether their own SHAP--LIME
agreement or disagreement is confounded by LIME's own instability rather
than a genuine model-explanation signal --- a distinction this study's
design (Section~\ref{sec:method}H, \ref{sec:results}G) is built to resolve, and that Mohale and
Obagbuwa's systematic review~\cite{ref26} independently corroborates at a
qualitative level: it identifies LIME's tendency toward ``inconsistencies
when applied across multiple datasets or larger systems'' as a documented
limitation, without citing a study that quantifies it or compares the
resulting disagreement against an independent explainer under a
controlled sample."""

p(cp(iie1))
p()

p(r"\subsection{Reproducibility and the Positioning of This Study}")

iif1 = r"""None of the ten closely-compared studies publishes a seed manifest, a
split specification, or an equal-budget hyperparameter search across
every compared model, and none tests whether its own hyperparameter
search's conclusion is stable across independent search seeds. Cawley
and Talbot's peer-reviewed result~\cite{ref20} --- that high \textit{variance} in a
model-selection criterion is, by itself, sufficient to induce
over-fitting in selection --- anchors an unplanned finding in this study's
own equal-budget search (Section~\ref{sec:results}D, \ref{sec:discussion}A): a fairness-audited equal
\textit{budget} controls for one source of bias but does not, by itself,
eliminate this risk, which is exactly why this study's protocol adds a
second, independent-seed re-run of the same search (Section~\ref{sec:method}F) as a
direct check."""

p(cp(iif1))
p()

iif2 = r"""\textbf{Table~\ref{tab:related} positions this study against the ten most closely comparable
works} identified above (a broader, ~30-source review across the full
reference list informed the pattern claims above; Table~\ref{tab:related} itself lists
only the subset directly comparable on task, dataset, or method). Of the
four whose methodology could be verified against openly accessible text
(\cite{ref8}, \cite{ref10}, \cite{ref11}, \cite{ref12}), the pattern is consistent: strong point
estimates, inconsistently reported leakage control, no cross-validation
in most cases, single-configuration hyperparameter tuning where reported
at all, and at most one explainability method. The remaining studies in
the table do not report enough methodological detail to be scored on
several dimensions at all --- itself evidence of limited methodological
transparency in this sub-field, not merely an artifact of this study's
search. \textbf{Gap statement:} recent studies achieve strong detection
performance on CICIoT2023-derived ARP-spoofing tasks, yet the literature
provides limited evidence on whether that performance survives
structural leakage prevention applied \textit{before} the train/validation/test
split, whether an equal-budget hyperparameter search's conclusion is
stable across independent search seeds, and whether a winning model's
explanation is corroborated both by an independent explainer and by an
independent model. We did not identify a CICIoT2023 or ARP-spoofing
study that jointly evaluates pre-split deduplication, seed-repeated
equal-budget search, and cross-model explainability agreement under one
disclosed protocol; this is the combination this study targets."""

p(cp(iif2))
p()

p(r"""\begin{table*}[!tbp]
\centering
\caption{Positioning Against the Closest Related Work}
\label{tab:related}
\scriptsize
\renewcommand{\arraystretch}{1.3}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{1.9cm}>{\raggedright\arraybackslash}p{0.3cm}>{\raggedright\arraybackslash}p{2.3cm}>{\raggedright\arraybackslash}p{2.6cm}>{\raggedright\arraybackslash}p{2.3cm}>{\raggedright\arraybackslash}p{1.3cm}>{\raggedright\arraybackslash}p{2.6cm}>{\raggedright\arraybackslash}p{1.8cm}@{}}
\toprule
Study & Yr. & Journal (Q, verif.) & Dataset \slash{} Task & Split\slash{}CV, Leakage & Imbalance & Model, XAI & Metrics \\
\midrule
Majumder et al.~\cite{ref1} & '25 & \textit{Knowl.\ Inf.\ Syst.}, Q2 (secondary) & Own capture; ARP (bin.) & n/a & n/a & KNN\slash{}DT\slash{}RF\slash{}ANN\slash{}DNN\slash{}CNN; none & F1$\approx$0.99 \\[3pt]
Alani et al.~\cite{ref2} & '23 & \textit{Internet of Things}, Q not verif. & IoT-ID, SDN-IoT; ARP (bin.) & n/a & n/a & MLP; single XAI & Acc=0.9998 \\[3pt]
Neto et al.~\cite{ref7} & '23 & \textit{Sensors}, Q2 (Instr.) & CICIoT2023 (source); 33-atk. & 80\slash{}20 rand.; n/a & n/a & RF, DNN; none & F1=0.965\slash{}0.940 \\[3pt]
Chen et al.~\cite{ref8} & '24 & \textit{Sci.\ Rep.}, Q1 & NSL-KDD + CICIoT2023; multi-class & 3-fold; partial & n/r & LGBM\slash{}XGB\slash{}Cat; SHAP only & F1=0.998 \\[3pt]
Houichi et al.~\cite{ref9} & '25 & \textit{IET Smart Cities}, Q1 & CICIoT2023; attack detect. & n/a & n/a & RF\slash{}DT\slash{}KNN\slash{}AdaBoost; none & F1=0.778$^\dagger$ \\[3pt]
Adewole et al.~\cite{ref10} & '25 & \textit{Sensors}, Q2 (Instr.) & CICIoT2023 (full); rule-ind. & no CV; \textbf{yes (53.34\%)} & partial & RF\slash{}Ada\slash{}XGB\slash{}LGBM\slash{}Cat; rules & F1=0.986 \\[3pt]
Abd Elaziz et al.~\cite{ref11} & '25 & \textit{Front.\ Big Data}, Q not fully verif. & CICIoT2023 + others; federated & n/r; no & partial & Tab Transformer; none & F1=0.997 \\[3pt]
Asry et al.~\cite{ref12} & '25 & \textit{PLOS ONE}, Q2(JCR)\slash{}Q1(Scim.) & UNSW + CICIDS19 + CICIoT2023; minority & 3-fold; no & yes (compar.) & XGB\slash{}LGBM ens.; SHAP only & F1=0.936 \\[3pt]
Mvah et al.~\cite{ref4} & '24 & \textit{Int.\ J.\ Inf.\ Secur.}, Q2 & n/a (non-ML); ARP defense & n/a & n/a & game-theoretic; n/a & n/a \\[3pt]
Soltani et al.~\cite{ref6} & '26 & \textit{Neural Comput.\ Appl.}, Q1 & Unspec.\ mixed; ARP (bin.) & n/r & n/r & CRO-FS + MLP; none & n/r \\[3pt]
\textbf{This study} & '26 & --- & \textbf{CICIoT2023, pre-split-dedup.; ARP (bin.), 6-model audit} & \textbf{5-f.\ CV + 3-f.\ search $\times$ 2 seeds; yes, pre-split, 0\%, verified} & \textbf{3-way, w/ formulas} & \textbf{LGBM\slash{}XGB\slash{}Cat\slash{}RF (searched) + MLP\slash{}LR (ctrl); SHAP (2 models) + LIME + stability} & \textbf{F1=0.9190 [0.9170,0.9209]; 8.03\,MB; 7.1\,ms\slash{}1k} \\
\bottomrule
\end{tabular}
\vspace{2pt}

{\scriptsize n/a: not applicable to the study's design. n/r: not reported in openly
accessible text. $^\dagger$\cite{ref9}'s F1=0.778 is reported for the benign
class specifically, not as an overall or attack-class figure; included
for completeness, not directly comparable to this study's overall
(attack-class) F1. \textbf{Verification note:} journal quartiles above were
cross-checked against Scimago and secondary JCR-mirroring sources
(wos-journal.info), not against a live Web of Science/JCR terminal
session, because this study's authors did not have that access at the
time of writing; entries marked ``not verif.'' or similar should be
treated accordingly and are disclosed here rather than presented with
false certainty. Model size, latency/throughput, hardware, and
reproducibility columns are omitted from this compact table for space;
none of the ten compared studies reports them (Section~\ref{sec:related}B), and this
study's own values are reported in Section~\ref{sec:results}.}
\end{table*}
""")

p(r"\FloatBarrier")

# ----------------------------------------------------------- SECTION III
p(r"\section{Method}\label{sec:method}")

iiiintro = r"""This section documents the complete experimental protocol
summarized in Fig.~\ref{fig:f1}: dataset preparation, deduplication, and
the train/validation/test split (Section~\ref{sec:method}A), data-quality and
leakage verification (Section~\ref{sec:method}B), exploratory analysis
(Section~\ref{sec:method}C), feature engineering (Section~\ref{sec:method}D), and
class-balancing, scaling, and threshold selection (Section~\ref{sec:method}E);
the six compared model families and their equal-budget hyperparameter
search (Section~\ref{sec:method}F); the evaluation protocol and
final-configuration decision rule (Section~\ref{sec:method}G); and
the explainability methods used to interpret the winning model
(Section~\ref{sec:method}H)."""

p(cp(iiiintro))
p()

p(r"""\begin{figure*}[!tbp]
\centering
\begin{tikzpicture}[
  x=1mm, y=1mm,
  font=\scriptsize,
  >=stealth,
  proc/.style   = {rectangle, draw=black!75, fill=white, rounded corners=1.2pt,
                   text width=#1, minimum height=9mm, align=center,
                   inner sep=1.5pt, line width=.4pt},
  proc/.default = 19mm,
  data/.style   = {cylinder, shape border rotate=90, aspect=0.14, draw=black!75,
                   fill=cData, text width=14mm, minimum height=8mm, align=center,
                   inner sep=1.4pt, line width=.4pt},
  panel/.style  = {rectangle, draw=cDecL, fill=cDec, rounded corners=1.5pt,
                   text width=#1, align=left, inner sep=2.6pt, line width=.4pt},
  panel/.default= 30mm,
  test/.style   = {rectangle, draw=cLine!70, fill=cTest, rounded corners=1.2pt,
                   text width=#1, minimum height=9mm, align=center,
                   inner sep=1.5pt, line width=.4pt},
  test/.default = 26mm,
  lbl/.style    = {font=\scriptsize\bfseries, text=black!60, align=right,
                   text width=17mm, anchor=east},
  note/.style   = {font=\tiny\itshape, text=black!55, align=center, inner sep=.8pt},
  ar/.style     = {->, line width=.45pt, draw=black!75},
  arT/.style    = {->, line width=.6pt, draw=cLine, dashed,
                   dash pattern=on 2pt off 1.5pt},
]

%======================= STAGE 1 : DATA PREPARATION =====================
\node[data]        (raw)   at ( 12.5,  0) {Raw\\\mbox{CICIoT2023}\\CSV files};
\node[proc]        (merge) at ( 35.5,  0) {Merge \&\\checksum};
\node[proc]        (filt)  at ( 58.5,  0) {Filter: benign\\$+$ MITM-\\ArpSpoofing};
\node[proc]        (miss)  at ( 81.5,  0) {Missing-value\\removal};
\node[proc]        (dedup) at (104.5,  0) {\textbf{Pre-split}\\\textbf{dedup}\\{\tiny 39 feat.+label}};
\node[proc]        (split) at (127.5,  0) {Stratified\\70/15/15\\{\tiny seed 42}};
\node[proc]        (verif) at (150.5,  0) {Leakage verif.\\\textbf{0\% overlap}\\{\tiny asserted}};

\foreach \a/\b in {raw/merge, merge/filt, filt/miss, miss/dedup, dedup/split, split/verif}
  \draw[ar] (\a) -- (\b);

\node[note] at ( 12.5, -7.6) {45{,}019{,}243 rows};
\node[note] at ( 81.5, -7.6) {679 rows removed};
\node[note] at (104.5, -7.6) {29{,}412 rows (2.19\%)};
\node[note] at (150.5, -7.6) {halts if $\neq 0$};

%======================= STAGE 2 : PARTITIONS ===========================
\node[data] (train) at ( 24, -20) {Train\\921{,}446};
\node[data] (val)   at ( 81.5,-20) {Validation\\197{,}453};
\node[data] (test)  at (140, -20) {Test\\197{,}453};

\draw[line width=.45pt,draw=black!75] (127.5,-4.5) -- (127.5,-13);
\draw[line width=.45pt,draw=black!75] ( 24,  -13) -- (140,-13);
\foreach \n in {train,val,test} \draw[ar] (\n.north) ++(0,3) -- (\n.north);

%======================= STAGE 3 : MODEL SELECTION ======================
\node[proc=26mm] (fams)   at ( 24, -34) {Six model families\\{\tiny LR, RF, XGBoost, LightGBM, CatBoost, MLP}};
\node[proc=26mm] (cv5)    at ( 24, -46) {5-fold CV on train\\{\tiny ranking check}};
\node[proc=26mm] (tpe)    at ( 24, -59) {\textbf{Equal-budget TPE}\\{\tiny 40 trials $\times$ 3-fold,}\\{\tiny identical folds, seed 42}};
\node[proc=26mm] (seed43) at ( 24, -74) {Search-seed re-run\\{\tiny seed 43 -- robustness}};

\node[panel=40mm] (vdec) at ( 81.5,-42)
   {\textbf{Validation-driven decisions}\\[1pt]
    $\bullet$~Scaling: none\,/\,std.\,/\,\textbf{robust}\\
    $\bullet$~Imbalance: \textbf{none}\,/\,weight\,/\,SMOTE\\
    $\bullet$~Feature screen $+$ ablation\\
    $\bullet$~Threshold: F1-optimal (PR)};
\node[panel=40mm] (rule) at ( 81.5,-68)
   {\textbf{Final-configuration rule}\\[1pt]
    validation-only paired bootstrap:\\
    search-found vs.\ hand-picked\\
    $\Rightarrow$ every config \textbf{frozen}};

\draw[ar] (train.south) -- (fams.north);
\draw[ar] (fams)   -- (cv5);
\draw[ar] (cv5)    -- (tpe);
\draw[ar] (tpe)    -- (seed43);
\draw[ar] (val.south)  -- (vdec.north);
\draw[ar] (vdec)   -- (rule);
\draw[ar] (seed43.east) -- (48,-74) -- (48,-68) -- (rule.west);

%======================= STAGE 4 : TEST (opened once) ===================
\node[test] (once) at (140,-68) {\textbf{Single frozen eval.}\\{\tiny test opened once, for selection}};
\node[test] (boot) at (140,-80) {Paired bootstrap\\{\tiny 1{,}000 resamples $\to$ 95\% CI}};
\node[test] (tvar) at (140,-96) {Training-seed variance\\{\tiny 20 re-trainings, config fixed}};

\draw[arT] (test.south) -- (once.north);
\draw[ar]  (once) -- (boot);
\draw[ar]  (boot) -- (tvar);
\draw[ar]  (rule.east) -- node[note,above,midway]{configs frozen} (once.west);

%======================= STAGE 5 : EXPLAINABILITY =======================
\node[proc=22mm] (shap)   at ( 14, -107) {TreeSHAP\\{\tiny winning model}};
\node[proc=22mm] (lime)   at ( 41, -107) {LIME $+$ 20-seed\\{\tiny stability (Jaccard)}};
\node[proc=26mm] (xmod)   at ( 70, -107) {\textbf{Cross-model SHAP}\\{\tiny runner-up; $\tau$, Jaccard}};
\node[proc=26mm] (err)    at (101, -107) {Error-pattern analysis\\{\tiny Cliff's $\delta$, Wasserstein-1}};
\node[proc=22mm,fill=cData] (final) at (130,-107) {\textbf{Final reported}\\\textbf{model}};

\foreach \a/\b in {shap/lime, lime/xmod, xmod/err, err/final} \draw[ar] (\a) -- (\b);

\draw[ar] (rule.south) -- (81.5,-95) -- (14,-95) -- (shap.north);
\draw[ar] (tvar.east) -- (158,-96) -- (158,-114) -- (130,-114) -- (final.south);

%======================= STAGE LABELS ===================================
\node[lbl] at (0,   0) {Data\\preparation};
\node[lbl] at (0, -20) {Partitions};
\node[lbl] at (0, -55) {Model\\selection};
\node[lbl] at (0, -107) {Explain-\\ability};

\end{tikzpicture}
\caption{""" + cp("Methodology flowchart: data acquisition through explainability. Cylinders denote stored data partitions; amber panels denote decisions taken on the validation partition only; the green lane denotes the test partition's use, entered only after every model family's configuration has been frozen, with the dashed blue arrow marking the one point at which the test partition is opened for model selection; the winning model's 20 training-seed retrainings shown lower in the green lane are evaluated on this same, already-opened test partition under that one frozen configuration, not a second selection-relevant opening.") + r"""}
\label{fig:f1}
\end{figure*}
""")

p(r"\FloatBarrier")

p(r"\subsection{Dataset and Preparation}")

iiia1 = r"""This study follows the protocol summarized in Fig.~\ref{fig:f1} and uses CICIoT2023~\cite{ref7}, a large-scale IoT network-traffic
benchmark, assembled here from a subset of the publicly released
CICIoT2023 CSV files, comprising 45,019,243 flow-level records across 33 attack types
and benign traffic, each described by 39 numeric flow features (packet
counts, protocol flags, inter-arrival-time statistics, and payload-size
statistics) plus a multiclass and a binary label; these are every
feature column present in the specific, publicly released CICIoT2023
CSV files merged for this study --- this study's own merge and filtering
code did not drop any feature column, only rows (Section~\ref{sec:method}A--B) --- though
other released variants or distributions of CICIoT2023 elsewhere in the
literature may enumerate a different total feature count. This study restricts
attention to a single attack family, MITM-ArpSpoofing, together with
benign traffic, extracted as a binary subset prior to any modeling step
(Fig.~\ref{fig:f1}). Records with a missing value in any of the 39 feature
columns --- not only the label column --- were then identified and removed
from this subset, before deduplication and before the train/validation/test
split, on the grounds that a coarser screen limited to the label
column would miss rows with missing feature values that would otherwise
enter the pipeline as silently-imputed NaNs. The subset was then
deduplicated (described immediately below) and split into training,
validation, and test partitions as described below. The training partition is sized
to support adequate statistical power for the five-fold cross-validation
described in Section~\ref{sec:method}F; the validation partition supports every
tunable decision in this pipeline (scaler choice, class-balancing choice,
decision threshold, hyperparameter search); the test partition is
reserved for evaluation once the full modeling pipeline --- including the
winning model's hyperparameters, threshold, and feature set --- is frozen
(Section~\ref{sec:method}G), and is opened once for model selection, for a single
final evaluation of every model's frozen configuration; the 20 further
training-seed retrainings used to measure the winning model's own
retraining variance (Section~\ref{sec:method}G) are evaluated on this same,
already-opened test partition under that one frozen configuration, not
a second, independent opening for a new selection decision."""

p(cp(iiia1))
p()

iiia2 = r"""\textbf{Deduplication precedes splitting.} Deduplication is performed
before splitting because any procedure that measures overlap after
assigning rows to partitions can only disclose leakage, not prevent it:
a byte-identical row can still land in two different partitions purely
by the luck of the split. Deduplication is therefore performed on the
full binary subset, \textit{before} any split.
``Duplicate'' is defined precisely as two rows identical on all 39 feature
columns \textit{and} the label --- a repeated observation of what is, for
modeling purposes, the same event --- deliberately distinct from two rows
with identical features but \textit{different} labels, a separate
data-quality phenomenon (label ambiguity, quantified in Section~\ref{sec:results}A)
that reflects the dataset's own irreducible class-separation ceiling
rather than a duplicate-row artifact, and is therefore measured and
reported but not removed. Deduplication is implemented as a vectorized
hash over the 39 feature columns plus the label for every row, keeping
the first occurrence and dropping every subsequent exact match. Only
after this step is the deduplicated population split into training,
validation, and test partitions using a stratified 70/15/15 split with
a fixed random seed (Section~\ref{sec:results}A reports the exact row counts at each
stage)."""

p(cp(iiia2))
p()

p(r"\subsection{Data Quality and Leakage Checks}")

iiib1 = r"""Because deduplication now precedes the split (Section~\ref{sec:method}A), row-level
overlap between any two partitions is not merely measured but
\textbf{structurally impossible by construction}: no two rows sharing all 39
feature values and the label can survive into the deduplicated
population, so no such pair can ever be split across two partitions.
This claim is not taken on faith --- it is verified directly, after the
split, by hashing the 39 feature columns plus the label for every row in
each of the three partitions and computing the pairwise set
intersections between all three (train--validation, train--test,
validation--test); Section~\ref{sec:results}A reports the resulting intersection sizes,
which the pipeline asserts must equal zero before proceeding (a
non-zero result halts execution rather than silently continuing). The
same feature-only hashing procedure (label excluded) was separately
applied (i)~within each class of the deduplicated population, to
distinguish benign-internal from attack-internal duplication that
survived because the two duplicate rows carried different labels; (ii)~across
the two classes, to quantify the label-ambiguity phenomenon
introduced in Section~\ref{sec:method}A; and (iii)~across the full 45.0M-row
corpus, broken down by top-level attack category, to test whether any
duplication-rate discrepancy against prior work on the same dataset~\cite{ref10}
is explained by differences in attack-category composition rather than by
a difference in measurement method."""

iiib2 = r"""This guarantee is scoped precisely to exact-duplicate, row-level
leakage. CICIoT2023's rows are per-flow summaries; consecutive flows
from the same capture session or device can be highly correlated
without being byte-identical, and a stratified 70/15/15 split applied
without a session or device identifier can still assign such
near-duplicate, non-identical flows to different partitions. The
publicly released CSV distribution used here carries no row-level
session or device identifier, so a grouped (session- or device-aware)
split could not be constructed or verified in this study; the
zero-overlap guarantee above therefore rules out one specific, exactly
measurable leakage channel and should not be read as a claim that no
form of cross-partition correlation exists."""

p(cp(iiib1))
p()
p(cp(iiib2))
p()

p(r"\subsection{Exploratory Analysis}")

iiic1 = r"""Every one of the 39 features was profiled for its marginal distribution,
constant-value ratio, and pairwise Spearman correlation with every other
feature. A feature's discriminative signal between the two classes was
explored with three independent, complementary statistics --- Cliff's
delta, single-feature ROC-AUC, and mutual information with the label ---
because a $k$-nearest-neighbor mutual-information estimator is known to be
unstable on low-cardinality or near-constant variables, so agreement
across three differently-biased statistics, rather than any single one, guided
which features warranted closer attention at this exploratory,
pre-registration stage; these three statistics are a discovery and
profiling tool, not the formal acceptance criterion itself, which for
the engineered-feature candidates is the separate, four-threshold
pre-registered screen defined in Section~\ref{sec:method}D. All three
statistics below are computed on the training partition only (never on
validation or test), consistent with every other exploratory or
feature-selection decision in this paper."""

iiic2 = r"""\textbf{Cliff's delta}, a rank-based, distribution-free effect size, is
computed from the Mann--Whitney $U$ statistic between a feature's values
in the two classes ($a$: benign, $b$: attack, sizes $n_a$, $n_b$):
$$\hat{\delta} = \frac{2U}{n_a n_b} - 1 \in [-1, 1], \eqno{(i)}$$
with $|\hat\delta|$ conventionally interpreted as negligible ($<0.147$),
small ($<0.33$), medium ($<0.474$), or large ($\geq 0.474$)~\cite{ref31,ref32}. Unlike a
difference in means or medians, $\hat\delta$ is sensitive to a
distributional shift confined to the tails, which is why it recovers
signal a median-only comparison misses (Section~\ref{sec:results}G).

\textbf{Wasserstein-1 distance} (earth mover's distance) between two
one-dimensional empirical distributions $F_a, F_b$ is
$$W_1(F_a, F_b) = \int_{-\infty}^{\infty} |F_a(x) - F_b(x)|\, dx, \eqno{(ii)}$$
used alongside Cliff's delta in the error-pattern analysis (Section~\ref{sec:results}G)
as a second, differently-scaled effect-size measure of the same
distributional shift.

\textbf{Mutual information} between a feature $X$ and the binary label $Y$,
$$I(X;Y) = \sum_{y \in \{0,1\}} \int p(x,y) \log\frac{p(x,y)}{p(x)p(y)}\, dx, \eqno{(iii)}$$
is estimated with a $k$-nearest-neighbor entropy estimator ($k=3$)~\cite{ref33},
chosen because it does not require discretizing continuous features into
bins, at the cost of the instability on near-constant variables noted
above."""

for para in (iiic1, iiic2):
    p(cp(para))
    p()

p(r"\subsection{Feature Engineering}")

iiid1 = r"""Candidate engineered features were proposed from domain hypotheses about
ARP-spoofing behavior (flow-size coefficient of variation, TTL deviation
from a per-flow baseline, isolation of ARP traffic from concurrent DHCP
activity, among others) --- the complete set of six candidates is listed
by name in Section~\ref{sec:results}B --- and screened against four pre-registered thresholds
before any model was fit: an absolute Cliff's delta against the binary
label of at least 0.15, a mutual information of at least 0.01, a maximum
absolute Spearman correlation with any existing feature below 0.95 (to
exclude near-duplicates of already-present features), and a
constant-value ratio below 0.90. Candidates that passed this pre-test
were then evaluated for their marginal contribution to a
fixed-hyperparameter LightGBM model in a controlled ablation (added
individually and collectively to the base 39-feature set, all other
pipeline choices held fixed), rather than accepted on the strength of the
univariate pre-test alone."""

p(cp(iiid1))
p()

p(r"\subsection{Balancing, Scaling, and Threshold Selection}")

iiie1 = r"""Two scalers --- z-score standardization, $z=(x-\mu)/\sigma$, and robust
scaling, $z=(x-\text{median})/\text{IQR}$ --- were compared on a
scale-sensitive model (logistic regression) and, separately, checked for
their effect on a scale-insensitive model (LightGBM) as a control. Robust
scaling was preferred on the grounds that several features are
heavy-tailed with extreme outliers documented in Section~\ref{sec:method}C, and the
median\slash IQR pair has a breakdown point of up to 25\% versus the
mean\slash standard-deviation pair's 0\%. Three class-imbalance strategies --- no
intervention, inverse-frequency class weighting
($w_c = N/(K \cdot N_c)$, $K$ classes, $N_c$ examples of class $c$), and
SMOTE oversampling (a synthetic minority-class example generated by
linear interpolation, $x_{\text{new}} = x_i + u \cdot (x_{k\text{NN}} -
x_i)$, $u \sim \text{Uniform}(0,1)$, between a minority example $x_i$ and
one of its $k$ nearest minority-class neighbors) --- were compared on a
fixed LightGBM configuration, with the decision applied uniformly across
all subsequently compared model families for a fair cross-model
comparison rather than tuned per model. SMOTE, in every comparison and
every subsequently reported result in this paper, was fitted on the
training partition only and was never applied to, or allowed to
influence, the validation or test partitions. The binary decision threshold
applied to each model's predicted probability was selected, per model, as
the value maximizing F1 on the validation partition's precision-recall
curve --- never on the test partition."""

p(cp(iiie1))
p()

p(r"\subsection{Compared Models and Their Mathematical Foundations}")

iiif1 = r"""Six model families were compared under an identical preprocessing
pipeline: logistic regression, random forest, three gradient-boosting
implementations (XGBoost, LightGBM, CatBoost), and a multilayer
perceptron (three hidden layers of 64, 32, and 16 units). All are additive or averaging ensembles of decision functions
except logistic regression, which is included as a deliberately weak,
linear-boundary control:
$$P(y{=}1\mid x) = \sigma(w^\top x + b), \qquad \sigma(z)=\frac{1}{1+e^{-z}}, \eqno{(1)}$$
fit by minimizing the log-loss $L(y,p) = -[y\log p + (1-y)\log(1-p)]$."""

p(cp(iiif1))
p()

p(r"\subsubsection{Gradient Boosting}")

iiif2 = r"""All three boosting families build an additive
model $F_M(x) = \sum_{m=1}^M \gamma_m h_m(x)$ by fitting each successive
tree $h_m$ to the negative gradient of the loss with respect to the
current ensemble's predictions. In the second-order (Newton) formulation
used by XGBoost~\cite{ref27} and, with modification, by LightGBM~\cite{ref28} and
CatBoost~\cite{ref29}, the loss at step $t$ is approximated by its Taylor
expansion to second order,
$$\mathcal{L}^{(t)} \approx \sum_i \left[g_i f_t(x_i) + \tfrac12 h_i f_t(x_i)^2\right] + \Omega(f_t), \eqno{(2)}$$
where $g_i,h_i$ are the first and second derivatives of the loss at the
current prediction and $\Omega$ is an explicit regularization term on
tree complexity. For a fixed tree structure, the loss-minimizing weight
of leaf $j$ has the closed form
$$w_j^{*} = -\frac{G_j}{H_j+\lambda}, \eqno{(3)}$$
($G_j,H_j$: the summed gradients/Hessians of examples routed to leaf
$j$), and the gain of a candidate split is
$$\text{Gain} = \tfrac12\!\left[\tfrac{G_L^2}{H_L+\lambda} + \tfrac{G_R^2}{H_R+\lambda} - \tfrac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right] - \gamma. \eqno{(4)}$$
XGBoost grows trees depth-wise and evaluates this gain over a
histogram-binned approximation of each feature for tractability at this
dataset's scale. LightGBM instead grows leaf-wise --- at each step
splitting whichever single leaf yields the largest gain irrespective of
depth --- a strategy that reaches lower training loss than depth-wise
growth for an equal leaf budget, combined with gradient-based one-side
sampling (retaining all high-gradient, poorly fit examples while
sub-sampling well-fit ones) and exclusive feature bundling (merging
sparse, rarely-co-occurring features) for training-time efficiency;
because leaf-wise growth is uncontrolled without a leaf-count cap,
\texttt{num\_leaves} is LightGBM's primary capacity parameter, in addition to
\texttt{max\_depth}. CatBoost instead orders training examples by a random
permutation and estimates each example's gradient using only a model fit
on examples preceding it in that permutation (``ordered boosting''), to
remove the target-leakage bias that arises when an example's own label
influences the gradient computed for it; its trees are additionally
constrained to be symmetric (oblivious) --- every node at a given depth
applies the same split rule --- trading representational flexibility for
faster inference."""

iiif3 = r"""\textbf{Random forest}~\cite{ref30} averages $B$ trees, each fit on a bootstrap
resample of the training data with a random feature subset considered at
each split. For $B$ trees of equal variance $\sigma^2$ and pairwise
correlation $\rho$, the variance of the ensemble's average prediction is
$$\text{Var}(\bar f) = \rho\sigma^2 + \frac{1-\rho}{B}\sigma^2 \eqno{(5)}$$
: averaging drives the second term toward zero as $B$ grows, but the first
term, governed entirely by inter-tree correlation, is a floor that
averaging alone cannot remove --- the role of per-split feature
sub-sampling is precisely to reduce $\rho$."""

for para in (iiif2, iiif3):
    p(cp(para))
    p()

p(r"\subsubsection{Hyperparameter Search}")

iiif4 = r"""For the four tree-ensemble families, a fixed
budget of 40 independent hyperparameter configurations was searched with
a tree-structured Parzen estimator (Optuna's \texttt{TPESampler}, seeded with
\texttt{random\_state=42}), under an identical three-fold
cross-validation protocol --- the same three folds, generated once and
reused for every configuration of every model family, so that no model's
search benefits from a more favorable fold assignment than another's.
Random Forest was included in this search on the same budget as the
three boosting families rather than excluded on cost grounds alone, so
that any eventual disadvantage rests on a fairly-searched configuration
rather than an under-tuned default. Logistic regression and the MLP are
not part of this search, for a reason distinct from cost: the search's
purpose is to give every realistic \textit{candidate} for the winning model an
equally fair chance at its best configuration, and Section~\ref{sec:results}D's
single-configuration results already show both sit far enough below the
four tree ensembles (logistic regression by roughly 0.39 F1, 0.5279 vs.\
0.9157, the MLP by a smaller but still-decisive margin) that no plausible
hyperparameter re-tuning would change the ranking; both are retained
throughout this study as fixed-configuration \textit{controls} --- a deliberately
weak linear boundary and a deliberately un-tuned nonlinear alternative ---
against which the tree ensembles' advantage is measured, not as
contenders the search was designed to be fair to. The search space for
each family was
constructed to cover, as closely as the family's architecture allows, the
same conceptual axes --- ensemble size, learning-rate/tree-depth capacity
control, per-tree row and column sub-sampling, and regularization --- with
every held-fixed parameter explicitly justified and the one architectural
asymmetry that could not be balanced (LightGBM's leaf-count parameter has
no direct analogue under the other families' default growth strategies)
stated rather than hidden (Table~\ref{tab:hpsearch}, Section~\ref{sec:results}D; the full
per-parameter ranges and distributions searched are given in
Table~\ref{tab:searchspace}, Appendix~\ref{app:hp}). The 40-trial figure itself is not claimed to be an optimal
or sufficient budget in any absolute sense --- the claim this study makes is
narrower: the budget is identical and independently applied to all four
tree-ensemble families, so no family's ranking benefits from a larger
search than another's. Its magnitude is consistent with, though not
derived from, the default behavior of the sampler used to conduct
it: Optuna's \texttt{TPESampler}~\cite{ref34} draws its first
\texttt{n\_startup\_trials}\,=\,10 trials by uninformed random sampling
before the tree-structured Parzen estimator begins guiding subsequent
trials toward higher-performing regions of the search space, so that,
under this study's 40-trial budget, 30 of the 40 trials per family are
model-guided rather than random."""

p(cp(iiif4))
p()

p(r"\subsubsection{Search-Seed Robustness}")

iiif4b = r"""A Bayesian-style search such as TPE is itself
a stochastic procedure: its sampler's own random seed influences which
region of the search space is explored first and, in a search budget
finite enough to leave part of the space unvisited, this can in
principle change which configuration is found best. To check whether
this study's equal-budget-search conclusions are an artifact of one
particular sampler seed, the entire 40-trial, three-fold search was
re-run a second time with an independent sampler seed (\texttt{seed=43}, versus
the primary \texttt{seed=42}), on the same training partition and the same
pre-computed fold assignment, for all four tree-ensemble families;
Section~\ref{sec:results}E reports each family's best-found cross-validation F1 under
both seeds side by side (Table~\ref{tab:seedrobust})."""

p(cp(iiif4b))
p()

p(r"\subsection{Evaluation Protocol and Metrics}")

iiig0 = r"""MITM-ArpSpoofing is treated as the positive class throughout this
study: every precision, recall, F1, and PR-AUC value reported in this
paper is computed with respect to this class, and the false-positive
rate (FPR) reported alongside is defined over the benign class (the
negative class)."""

p(cp(iiig0))
p()

iiig1 = r"""Precision, recall, and their harmonic mean
$F_1 = 2\cdot\text{Precision}\cdot\text{Recall}/(\text{Precision}+\text{Recall})$
are used as the primary metrics rather than accuracy, because accuracy is
uninformative under the class imbalance present in this dataset --- a
classifier that never predicts the attack class still attains a high
accuracy score by construction, quantified directly against a naive
baseline in Section~\ref{sec:results}A. ROC-AUC and precision-recall AUC (PR-AUC) are
reported alongside as supporting metrics --- not as selection criteria,
which throughout this study are F1 together with the secondary
criteria of training time and model size (Section~\ref{sec:results}E), both
measured on the hardware and pinned software-version environment
described in the Reproducibility and Research Files section at the end
of this paper. PR-AUC is
reported in preference to ROC-AUC as the more informative of the two
supporting metrics because, unlike ROC-AUC, its denominator has no
large-negative-class term that can mask a classifier's precision
failures under imbalance
\cite{ref17,ref18}."""

iiig1b = r"""For each model family, exactly one
configuration becomes the final configuration evaluated on the test
partition. The leading candidate under the hand-picked six-model
comparison (Section~\ref{sec:results}D) has its hand-picked configuration compared
against its own equal-budget search-found configuration (Section~\ref{sec:method}F)
via the paired bootstrap procedure below, applied to the \textit{validation}
partition only --- the test partition is not opened for this comparison.
If the resulting 95\% confidence interval for the (search-found minus
hand-picked) F1 difference excludes zero and favors the search-found
configuration, the search-found configuration is adopted as final for
that family; otherwise the hand-picked configuration is retained. The
three tree-ensemble families that are not the leading candidate adopt
their own equal-budget search-found configuration directly, without a
validation-bootstrap comparison, so that every tree ensemble is evaluated
under its own fairly-searched configuration, not only the leader's.
Logistic regression and the MLP, held outside the equal-budget search
(Section~\ref{sec:method}F), keep their hand-picked configuration throughout, as
fixed-configuration controls. Only once every family's final
configuration is fixed by this procedure does the test partition open ---
once, for model selection --- for the single frozen-configuration evaluation reported
in Section~\ref{sec:results}E (the Training-Seed Variance check described below is
evaluated on this same opening, not a second one)."""

iiig2 = r"""Two complementary uncertainty-quantification procedures are used, each
answering a different question. Five-fold cross-validation (class-stratified,
shuffled, \texttt{random\_state=42}) on the
training partition measures the variance introduced by \textit{training} the
model on different data samples. It does not, by itself, quantify the
uncertainty of a \textit{fixed, already-trained} model's performance estimate on
a \textit{fixed} test partition --- the test partition of size $n$ is itself one
sample from a larger population of possible traffic captures, and a
different equally-valid sample would yield a somewhat different point
estimate. This second question is addressed with a paired bootstrap
procedure~\cite{ref16}: for $b=1,\dots,1000$ iterations, an index array of size
$n$ is drawn with replacement from $\{1,\dots,n\}$ and applied identically
to every compared model's precomputed predictions (identical indices
across models within each iteration, so that shared sampling noise
cancels when models are compared pairwise); each iteration's resampled
metric value across all models yields an empirical distribution whose
2.5th and 97.5th percentiles form a 95\% confidence interval, both per
model and for every pairwise difference. Because this design substitutes
many resamples of a single large, fixed test partition for many
hypothesis tests across multiple independent datasets, it is applied here
in place of the classical multi-dataset statistical-comparison framework
\cite{ref13}, which targets a different experimental design than the
single-large-test-partition setting used in this study --- a distinction a
broader survey of model evaluation and selection practice also draws
explicitly, alongside the closely related risk that reusing a validation
partition across many selection decisions can itself bias the final
performance estimate if not accounted for, precisely the concern this
study's decision rule (Section~\ref{sec:method}G) and single-opening-for-selection test partition
(Section~\ref{sec:method}A) are designed to guard against \cite{ref19}."""

p(cp(iiig1))
p()

p(r"\subsubsection{Final-Configuration Decision Rule}")
p(cp(iiig1b))
p()

p(cp(iiig2))
p()

p(r"\subsubsection{Training-Seed Variance}")

iiig2b = r"""Neither of the two procedures above quantifies
a third source of uncertainty: given a \textit{fixed} dataset and a \textit{fixed}
hyperparameter configuration, a tree ensemble's own internal randomness
(bootstrap resampling of rows, per-split feature subsampling, and, for
gradient boosting, any stochastic row/column sampling enabled in its
final configuration) still varies its exact fitted model --- and therefore
its test-set score --- from one training run to the next. To measure this
directly, the winning model's final configuration is retrained 20
additional times, holding the data split and hyperparameters fixed and
varying only the model's own random seed, and evaluated on the test
partition each time under the same fixed decision threshold; the
resulting mean and standard deviation of test F1 (Section~\ref{sec:results}E) are
compared against the margin separating the winning model from its
closest competitor, to assess whether that margin is large relative to
ordinary training-seed noise. Because this analysis re-evaluates an
\textit{already-frozen} configuration for the sole purpose of measuring its own
variance --- it makes no new selection decision and does not compare
configurations --- it does not reopen the test partition to any
decision-relevant use, and is run after, not instead of, the single
frozen-configuration evaluation described above."""

p(cp(iiig2b))
p()

p(r"\subsection{Explainability Methods}")

iiih1 = r"""The winning model is explained with two methods chosen for being
mathematically independent of one another, so that agreement between
them is evidence against either being a method-specific artifact. SHAP
\cite{ref21} assigns each feature $j$ a Shapley value
$$\phi_j = \sum_{S \subseteq F\setminus\{j\}} \frac{|S|!\,(|F|-|S|-1)!}{|F|!}\left[f_x(S\cup\{j\}) - f_x(S)\right] \eqno{(6)}$$
--- its average marginal contribution across every possible ordering of the
remaining features --- the unique allocation satisfying local accuracy (the
explanation sums exactly to the model's output), missingness (an absent
feature receives zero attribution), and consistency (a feature's
attribution cannot decrease if its marginal contribution to the model
does not decrease). For tree ensembles, TreeSHAP computes these values
exactly, in polynomial rather than exponential time, by exploiting the
tree structure directly. LIME~\cite{ref22} instead fits a local surrogate,
$$\xi(x) = \arg\min_{g \in G} \mathcal{L}(f,g,\pi_x) + \Omega(g), \eqno{(7)}$$
where $g$ is a simple (linear) model fit to random perturbations of $x$,
weighted by a proximity kernel $\pi_x$, and $\Omega$ penalizes surrogate
complexity. Because LIME's perturbation sampling is stochastic, its
per-instance explanation is seed-dependent; this is quantified directly
by re-running the explainer under 20 different seeds on a fixed subset of
30 instances (drawn from the same validation sample described below) and measuring the average pairwise Jaccard overlap
($J(A,B)=|A\cap B|/|A\cup B|$) of each instance's top-5 attributed
features across seed pairs --- a stability index in the tradition of~\cite{ref23}.
Both methods are run on the same, single, stratified sample of $n=1{,}000$
validation instances (stratified proportionally by class, matching the
validation partition's own $\approx$79.6\%/20.4\% benign/attack balance,
rather than on differently-sized samples per method) so that
any divergence between their rankings cannot be attributed to a
difference in the data each method was shown. Because LIME produces only
per-instance (local) explanations, the aggregate LIME feature ranking
reported in this study is an average of per-instance surrogate-model
coefficients across the sampled instances --- an approximation with no
aggregation guarantee analogous to SHAP's consistency axiom, a limitation
stated explicitly rather than implied."""

p(cp(iiih1))
p()

p(r"\subsubsection{Cross-Model Explainability}")

iiih2 = r"""The SHAP-versus-LIME comparison above
holds the model fixed and varies the explainer, so agreement between the
two is evidence against a method-specific artifact but not against a
\textit{model}-specific one: a feature ranking could still be an idiosyncrasy of
the particular winning model rather than a property of the underlying
signal in the data. To address this, SHAP is additionally computed, under
the identical protocol and the identical stratified validation sample,
for the runner-up model (Section~\ref{sec:results}E) --- a second, independently-trained
model from a different family. Agreement between the two models' SHAP
rankings is measured with the same two statistics used throughout this
paper for rank comparison, Kendall's $\tau$ (over the complete
39-feature ranking) and top-10 Jaccard overlap, so that a finding of
``the top features are stable'' can be attributed to the data rather than
to one specific architecture (Section~\ref{sec:results}G)."""

p(cp(iiih2))
p()

# ------------------------------------------------------------ SECTION IV
p(r"\section{Results}\label{sec:results}")
p(r"\subsection{Data Preparation Results}")

iva1 = r"""The raw file (45,019,243 rows, verified against a recorded SHA-256
checksum, \texttt{0306261f...272ec10}, stored in
\texttt{data/raw/CIC2023\_FULL\_MERGED.csv.sha256} in the released
repository)
was filtered to the binary subset (benign and MITM-ArpSpoofing traffic;
Fig.~\ref{fig:f1}), within which 679 rows had a missing value in at least
one of the 39 feature columns; these were removed, giving
a pre-deduplication binary subset of 1,345,764 rows. Deduplication
(Section~\ref{sec:method}A) removed 29,412 exact-duplicate rows (2.19\%; 25,407 of
them attack rows, 4,005 benign --- consistent with the sharp class
asymmetry in duplication documented below), leaving 1,316,352 rows,
which were then split 70/15/15 into 921,446 training, 197,453
validation, and 197,453 test rows (79.56\% benign / 20.44\% attack in
every partition, Fig.~\ref{fig:f2}). \textbf{Cross-partition verification confirms zero
residual overlap}: hashing all 39 features plus the label for every row
in each partition and intersecting the three resulting sets pairwise
gives train--validation = 0 rows, train--test = 0 rows, validation--test =
0 rows. Exact-duplicate-row cross-partition overlap is structurally
impossible here (Section~\ref{sec:method}B), because
the split is performed on an already-deduplicated population. Separately,
and by design not removed, 1,060 rows (0.08\% of the deduplicated
population) have 39 features identical to a row of the opposite class ---
the label-ambiguity ceiling described in Section~\ref{sec:method}A. This
figure counts residual instances in the deduplicated population; exact
duplicates have already been removed."""

iva2 = r"""A category-level breakdown of the full 45.0M-row corpus --- a
property of the raw corpus itself and therefore unaffected by this study's
own split protocol --- attributes 65.18\% duplication to DDoS traffic and
48.71\% to DoS traffic, the two flood-type categories that together
comprise 89\% of the corpus's rows, versus 8.98\% for the
MITM-ArpSpoofing class used in this study and 0.47\% for benign traffic;
this reconciles a substantially higher 53.34\% duplication rate reported
for the same raw dataset elsewhere~\cite{ref10}, whose aggregate figure is driven
almost entirely by flood-type categories this study's binary subset
excludes by construction. ARP spoofing's own raw-file duplication rate
(8.98\%) sits in the same order of magnitude as another non-flood
category, Mirai botnet traffic (8.58\%) --- evidence that duplication rate
in this dataset tracks each attack's underlying network behavior (a
volumetric flood repeats near-identical packets by construction; a
targeted spoof does not) rather than any inconsistency in measurement
method (Section~\ref{sec:discussion}B). This raw-file, feature-only figure (8.98\%) is a
different quantity from this study's own feature-\textit{and}-label,
pre-split deduplication rate on the binary subset (2.19\%, above): the
raw-file figure is computed per-category before any subset is formed and
counts feature-only matches (ignoring label), while the 2.19\% figure
counts exact feature-\textit{and}-label matches on the already-filtered
binary subset --- both are genuine, correctly-computed statistics
answering different questions, not a discrepancy."""

for para in (iva1, iva2):
    p(cp(para))
    p()

fig_narrow("fig:f2", "fig02_class_distribution.pdf",
    cp("Class distribution (benign/attack) across the training, validation, and test partitions."))

p(r"\subsection{Feature Engineering Results}")

ivb0 = r"""\textit{Every score in this subsection is measured on the training or validation
partition of the deduplicated, split protocol (Section~\ref{sec:method}A).}
The univariate screen described in Section~\ref{sec:method}C, applied to all 39
original features, agrees closely by two of its three statistics: the
four strongest single features by direction-free ROC-AUC ---
\texttt{IAT} (0.6987), \texttt{Rate} (0.6941), \texttt{Protocol\_Type} (0.5948), and
\texttt{Time\_To\_Live} (0.5892) --- rank in the same order by absolute Cliff's
delta (0.3974, 0.3882, 0.1895, 0.1784 respectively). Mutual information tells a
partly different story: \texttt{Time\_To\_Live} (0.1161) and \texttt{Protocol\_Type}
(0.1129) edge ahead of \texttt{IAT} (0.0579) and \texttt{Rate} (0.0547), the kind of
disagreement Section~\ref{sec:method}C attributes to the $k$-nearest-neighbor
MI estimator's own instability rather than to a genuine ranking reversal.
No single feature's ROC-AUC exceeds 0.70, consistent with this study's
broader finding (Section~\ref{sec:discussion}B) that no feature resolves this
task in isolation."""

ivb1 = r"""Of six candidate engineered features, two passed
the pre-registered screen (\texttt{ttl\_deviation}: Cliff's delta = 0.1810,
MI = 0.0717, $\max|\rho|$ = 0.641 against \texttt{Time\_To\_Live}, constant-ratio =
0.0818; \texttt{size\_range\_ratio}: delta = 0.1911, MI = 0.1553, $\max|\rho|$ = 0.635
against \texttt{Variance}, constant-ratio = 0.0631). The other four were
rejected: \texttt{arp\_isolation\_score} for a Cliff's delta of 0.000;
\texttt{arp\_without\_dhcp} (delta = 0.0518) and \texttt{size\_cv} (delta = 0.1125) for
falling short of the 0.15 effect-size threshold; and
\texttt{header\_to\_size\_ratio} for exceeding the correlation ceiling against an
existing feature despite passing the effect-size threshold (delta =
0.2456, but $\max|\rho|$ = 0.9518 against \texttt{AVG}).
The two features that passed the univariate screen produced a change in
validation ablation F1 of +0.0006 (0.9136 baseline vs.\ 0.9142 extended)
when added to the 39-feature baseline, under a fixed, provisional
LightGBM configuration; this was judged not clearly distinguishable
from noise without a formal resampling test, so the two features were
not added and all subsequent results use the original 39-feature set.
This +0.0006 is not directly comparable in scale to the +0.0008
test-partition margin later shown to be 2.81 times the winning model's
own training-seed standard deviation (Section~\ref{sec:results}E):
that comparison is measured on the test partition under the winning
model's frozen \textit{final} configuration, whose training-seed
standard deviation (0.00028) was itself directly measured; no
corresponding seed-variance measurement exists for the provisional,
unfrozen configuration used only for this ablation check, so the same
noise floor cannot be invoked here. The ablation decision is also
conservative in direction --- not adding a feature, rather than
reporting a discovery --- so an error here understates rather than
overstates this study's claims, unlike the margin comparison, which is
itself a reported finding.
Fig.~\ref{fig:f3} shows the class-wise distributions and pairwise
correlation structure of the most discriminative \textit{original}
features by univariate Spearman correlation with the label, for context ---
a third, screening-stage ranking, distinct from all of: (i) the
ROC-AUC/Cliff's-delta/mutual-information ranking opening this
subsection, itself computed on the same 39 original features but by
three different statistics than Spearman correlation; (ii) the
Cliff's-delta effect sizes and their pre-registered thresholds used
above for the six engineered-feature candidates; and (iii) the
SHAP-based importance ranking of the winning model reported in
Section~\ref{sec:results}G. All four rankings are legitimate, differently-purposed
views of feature importance and are not expected to agree exactly."""

p(cp(ivb0))
p()

p(cp(ivb1))
p()

p(r"\begin{figure*}[!tbp]")
p(r"\centering")
p(r"\includegraphics[width=0.85\textwidth]{fig03a_feature_distributions.pdf}")
p(r"\vspace{4pt}")
p(r"\includegraphics[width=0.4\textwidth]{fig03b_correlation_heatmap.pdf}")
p(r"\caption{" + cp("(a) Class-wise distribution of the eight most discriminative features by univariate Spearman correlation with the label (1st--99th percentile range); (b) Spearman correlation heat map for the top 15 features by the same ranking. Panels are labeled (a)/(b) at their top-left corner; the Benign\\slash{}ARP Spoofing legend shown above panel (a) applies to all eight of its sub-plots. Two features (\\texttt{Telnet}, \\texttt{SMTP}) are constant in the training partition, so their correlation with the label is undefined; they are excluded from both rankings rather than scored as uncorrelated.") + "}")
p(r"\label{fig:f3}")
p(r"\end{figure*}")
p()

p(r"\subsection{Comparison of Preprocessing Decisions}")

ivc1 = r"""\textit{Every score in this subsection is measured on the validation partition;
the test partition is not consulted for any preprocessing decision.}
Logistic regression's F1 was 0.3279 unscaled, 0.4901 under standard
scaling, and 0.4907 under robust scaling --- all three measured with
scikit-learn's default hyperparameters ($C=1$) and the default 0.5
threshold, since this comparison's purpose is isolating the effect of
scaling alone; these scores are consequently not comparable to logistic
regression's F1 elsewhere in this paper (e.g., Section~\ref{sec:results}D), which uses
the tuned hand-picked configuration and its own F1-optimal threshold.
LightGBM's F1 changed by less than 0.0001 across scalers (0.9136 unscaled vs.\
0.9136 robust-scaled), the expected behavior of a scale-invariant split
rule. Robust scaling was retained for all models. Under a fixed LightGBM
configuration used only for this comparison --- not the tuned
configuration reported from Section~\ref{sec:results}D onward --- the three imbalance
strategies produced F1 = 0.9136 (no intervention), 0.9009 (class
weighting --- a 0.035 recall gain purchased at more than triple the
false-positive rate, 0.0080 $\rightarrow$ 0.0258), and 0.9125 (SMOTE); no
intervention was retained. The F1-optimal decision threshold (0.4638)
was then selected on this same validation partition, under this same
provisional configuration, improving F1 marginally over the default 0.5
(0.9141 vs.\ 0.9136). This threshold and configuration are local to the
scaling/imbalance/threshold-methodology comparison in this subsection;
every later hand-picked-configuration result in this paper (Section~\ref{sec:results}D
onward) instead uses LightGBM's own tuned hand-picked configuration and
its own separately-selected threshold, which is not directly comparable
to the 0.4638 value above without accounting for the different
underlying configuration. A naive majority-class baseline, evaluated on
the same validation partition, attains 79.56\% accuracy while missing
every attack (F1 = 0.0000), confirming that accuracy alone is an
unsuitable primary metric for this task."""

p(cp(ivc1))
p()

p(r"\subsection{Model Comparison}")

ivd1 = r"""\textit{Unless stated otherwise, every score in this subsection is measured on
the validation partition; the test partition is not referenced until
Section~\ref{sec:results}E.} Under a single hand-picked configuration per model,
evaluated on the validation partition, the six families ranked LightGBM
(0.9157) $>$ XGBoost (0.9135) $>$ Random Forest (0.9115) $>$ CatBoost (0.9095)
$>$ MLP (0.9001) $>$ Logistic Regression (0.5279); five-fold cross-validation
(computed on the training partition, used here only
to check the \textit{ranking}, not to re-estimate the validation scores above)
confirmed the same ranking (LightGBM 0.9148 $\pm$ 0.0023, the lowest
fold-to-fold variance among the tree ensembles --- Fig.~\ref{fig:f4})."""

ivd_hpo = r"""An equal-budget hyperparameter search (40 Optuna TPE trials per model,
identical three-fold cross-validation splits, sampler seed 42; Section~\ref{sec:method}F)
confirmed the top two of the hand-picked ranking among the four tree ensembles ---
LightGBM led (CV F1 = 0.9164, validation F1 = 0.9180), followed by XGBoost
(0.9160 / 0.9177) --- but swapped the bottom two: CatBoost (0.9137 / 0.9152) now
outranks Random Forest (0.9058 / 0.9071), reversing their hand-picked order
(Random Forest 0.9115 above CatBoost's 0.9095; Table~\ref{tab:hpsearch}).
The Top-10-range column reports the spread between the best and tenth-best trial's
cross-validation F1 within each model's own 40-trial search, a proxy for how much of
the ranking reflects search noise versus a genuine capacity difference: LightGBM's
range is the tightest (0.0005) and Random Forest's the widest (0.0193, roughly 39x
LightGBM's and 13--24x the other two boosting families'), consistent with LightGBM's
leaf-wise growth strategy and smaller per-tree cost letting it converge on strong
configurations more consistently within a fixed 40-trial budget, while Random
Forest's bagged, depth-limited trees leave more of the space's value unresolved at
this budget. Search time scaled with per-configuration training cost rather than
with any property of the search itself (LightGBM 736.9~s total for 40 trials vs.\
Random Forest's 9,279.2~s, a direct consequence of Random Forest's own per-model
training time being roughly 19x LightGBM's --- Table~\ref{tab:hpsearch}'s Train-time
column). Logistic regression and the MLP were not part of this search, for the
reason given in Section~\ref{sec:method}F (both retained as fixed-configuration
controls, not search contenders); their single hand-picked-configuration scores
from this subsection's opening paragraph (0.5279 and 0.9001 respectively) are
carried forward unchanged."""

p(cp(ivd1))
p()

fig_wide("fig:f4", "fig04_cv_boxplot.pdf",
    cp("Five-fold cross-validation F1 distribution, all six models; each box summarizes 5 fold values per model. Models are ordered left to right by their own five-fold CV median F1 (descending), which places Random Forest ahead of CatBoost; this differs from Table~\\ref{tab:finaltest}'s test-F1 ordering (Section~\\ref{sec:results}E), where CatBoost outranks Random Forest, and every other figure and table in this paper uses that fixed test-F1 order."))

p(cp(ivd_hpo))
p()

p(r"""\begin{table*}[!tbp]
\centering
\caption{Equal-Budget Hyperparameter Search (40 Trials, 3-Fold CV, Identical Folds, Seed=42)}
\label{tab:hpsearch}
\footnotesize
\begin{tabular}{@{}lcccccccc@{}}
\toprule
Model & Params searched / fixed & CV F1 & Validation F1 & Top-10 range & Train time & Model size & Search time \\
\midrule
LightGBM & 9 / 2 & 0.9164 & 0.9180 & 0.0005 & 9.37~s & 8.026~MB & 736.9~s \\
XGBoost & 8 / 3 & 0.9160 & 0.9177 & 0.0008 & 15.16~s & 7.142~MB & 904.6~s \\
CatBoost & 8 / 3 & 0.9137 & 0.9152 & 0.0015 & 44.61~s & 5.239~MB & 2,084.4~s \\
Random Forest & 8 / 2 & 0.9058 & 0.9071 & 0.0193 & 178.84~s & 18.966~MB & 9,279.2~s \\
\bottomrule
\end{tabular}
\vspace{2pt}

{\footnotesize ``Fixed'' counts every constructor argument held constant
across all trials except the search seed itself (Table~\ref{tab:searchspace},
Appendix~\ref{app:hp}, lists each by name). Train time here is a single fit on the smaller
3-fold-CV training subset used during the search itself, not the final
model's full-training-partition time reported in Table~\ref{tab:finaltest}; the two are
not directly comparable and can reorder the relative speed ranking
between models (e.g., LightGBM is faster than XGBoost here but
marginally slower under the full training partition; Section~\ref{sec:results}E).}
\end{table*}
""")

ivd4 = r"""LightGBM's leaf-count parameter (\texttt{num\_leaves}) has no direct equivalent
under the other three families' default growth strategies and is the one
architectural asymmetry in search-space size that could not be balanced
(Section~\ref{sec:method}F); every other held-fixed parameter is a reproducibility or
computational-tractability setting (random seed, tree method, verbosity)
with no effect on model capacity."""

p(cp(ivd4))
p()

fig_wide("fig:fconv", "fig_convergence.pdf",
    cp("Running-best cross-validation F1 (equal-budget search) as a function of trial index, all four tree-ensemble families; each curve is $\\max_{k \\le t}$ of that family's own 40-trial sequence. Trial indexing is 0-based, so $t=0$ denotes the first trial; the text's ``very first trial'' accordingly refers to the leftmost point on this axis."))

ivd5 = r"""Fig.~\ref{fig:fconv} shows that LightGBM's running-best cross-validation F1 is already within 0.001 of its
eventual best (0.9164) at the very first trial (0.9159); XGBoost and
CatBoost need substantially longer --- trial 16 and trial 30, respectively
--- before their own running-best comes within that same 0.001 margin of
their eventual best (0.9160 and 0.9137); Random Forest's running-best
reaches its own eventual best (0.9058) at trial 13 --- earlier than both
XGBoost and CatBoost by this measure, despite Random Forest's markedly
wider Top-10-range already reported in Table~\ref{tab:hpsearch}; the two
statistics describe different properties of the search (how early the
single best configuration was found, versus how tightly the best ten
cluster together) and need not move in the same direction.
No claim of search \textit{saturation} --- that a longer budget could not have
found a still-better configuration for any family --- is made or supported
by Fig.~\ref{fig:fconv}; Table~\ref{tab:hpsearch}'s Top-10-range column was not
designed to answer that question and this study does not extend the search
budget to test it directly."""

p(cp(ivd5))
p()

p(r"\FloatBarrier")

p(r"\subsection{Validation of the Selection}")

ive1 = r"""Under the decision rule of Section~\ref{sec:method}G, LightGBM --- the leading
candidate under the hand-picked six-model comparison (Section~\ref{sec:results}D,
validation F1 = 0.9157) --- was compared against its own equal-budget
search-found configuration (validation F1 = 0.9180) via a validation-only
paired bootstrap (1,000 resamples): the difference (search-found minus
hand-picked) was +0.0024, 95\% CI [+0.0015, +0.0033] --- the mean of the
paired difference across the 1,000 bootstrap resamples, not the
difference between the two point-estimate F1 scores above (0.9180
$-$ 0.9157 = 0.0023); as with Table~\ref{tab:pairdiff}, the two quantities are close
but not numerically identical by construction --- excluding zero and
favoring the search-found configuration, which was therefore adopted as
LightGBM's final configuration (Fig.~\ref{fig:f5} shows the corresponding
threshold-selection curve). XGBoost, CatBoost, and Random Forest ---
the three tree-ensemble families that were not the leading candidate ---
each adopted their own equal-budget search-found configuration directly
(Section~\ref{sec:method}G); logistic regression and the MLP retained their
hand-picked configurations as fixed-configuration controls (Section~\ref{sec:method}F)."""

ive2 = r"""With every family's final configuration fixed by the decision above, the
test partition was opened once, for model selection (Section~\ref{sec:method}A), for this study's
only test-partition evaluation of every family's frozen configuration
(the Training-Seed Variance check below is evaluated on this same
opening, not a second one): each of the six final configurations was
trained on the full training partition and evaluated once, at its own
selected threshold, with a paired bootstrap (1,000 resamples, identical
resampled indices across models) providing 95\% confidence intervals ---
Table~\ref{tab:finaltest} and Fig.~\ref{fig:f6}. LightGBM attained the highest point-estimate test F1
(0.9190, 95\% CI [0.9170, 0.9209]), narrowly ahead of XGBoost (0.9182,
[0.9161, 0.9202]), CatBoost (0.9165, [0.9145, 0.9185]), and Random Forest
(0.9098, [0.9076, 0.9119]), with the MLP (0.9011, [0.8989, 0.9034]) and
logistic regression (0.5320, [0.5276, 0.5362]) trailing by a wide margin
consistent with every earlier comparison in this study. The full parameter
values of every model's final configuration are given in Table~\ref{tab:finalconfigs},
Appendix~\ref{app:hp}."""

ive3 = r"""Paired bootstrap differences against LightGBM (Table~\ref{tab:pairdiff}) show the
margin is statistically significant --- the 95\% CI excludes zero --- against
Random Forest (+0.0092, [+0.0079, +0.0103]), CatBoost (+0.0025, [+0.0015,
+0.0035]), the MLP (+0.0179, [+0.0165, +0.0193]), and logistic regression
(+0.3870, [+0.3826, +0.3917]), but \textbf{not} against XGBoost (+0.0008, 95\%
CI [$-$0.0001, +0.0016]): the interval includes zero, so LightGBM's
point-estimate lead over XGBoost specifically is not distinguishable from
sampling noise on this test partition. Nor do the secondary selection
criteria (Section~\ref{sec:method}G) resolve this tie in LightGBM's favor: under
their respective final configurations, XGBoost trained faster
(22.51\,s vs.\ 22.71\,s, a negligible difference, under 1\%) and produced
a smaller model (7.142\,MB vs.\ 8.026\,MB, a relative difference of
roughly 11\%, markedly larger in proportion than the F1 gap itself)
than LightGBM; both models nonetheless remain in the same
deployment-size class, so this does not amount to a clear
secondary-criterion advantage for XGBoost either. LightGBM is reported as the
winning model on F1 point-estimate grounds, consistent with this study's
primary selection criterion, and its use as such continues throughout
the remainder of this paper (Sections~\ref{sec:results}F, \ref{sec:results}G, \ref{sec:discussion}A) --- but the
statistical tie with XGBoost, on both the primary and secondary criteria,
is revisited under
training-seed variance below and in Section~\ref{sec:discussion}A."""

ive3b = r"""A third practical
criterion, inference latency, is reported in Table~\ref{tab:finaltest} for completeness
but is deliberately not part of the
selection justification: LightGBM (7.1\,ms per 1,000 rows) is not the
fastest model overall, trailing XGBoost (5.4\,ms) and CatBoost (6.9\,ms)
among the tree ensembles and both the MLP (2.4\,ms) and logistic
regression (1.1\,ms) outright."""

p(cp(ive1))
p()

fig_narrow("fig:f5", "fig05_threshold_curve.pdf",
    cp("F1 as a function of decision threshold (validation partition), LightGBM's final (search-found) configuration; the selected threshold (0.4307) is marked."))

p(r"\FloatBarrier")

for para in (ive2, ive3, ive3b):
    p(cp(para))
    p()

p(r"""\begin{table*}[!tbp]
\centering
\begin{threeparttable}
\caption{Final Test Evaluation (95\% Paired-Bootstrap CI, $n=197{,}453$; Every Tree Ensemble Under Its Own Final Configuration)}
\label{tab:finaltest}
\tiny
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lcccccccccc@{}}
\toprule
Model & Thr. & F1 (95\% CI) & Prec. & Rec. & PR-AUC & ROC-AUC & FPR & Train & Size & Lat. \\
\midrule
LightGBM & 0.4307 & 0.9190 [0.9170, 0.9209] & 0.9588 & 0.8825 & 0.9621 & 0.9794 & 0.0098 & 22.71\,s & 8.026\,MB & 7.1\,ms \\
XGBoost & 0.4571 & 0.9182 [0.9161, 0.9202] & 0.9596 & 0.8802 & 0.9614 & 0.9789 & 0.0095 & 22.51\,s & 7.142\,MB & 5.4\,ms \\
CatBoost & 0.4391 & 0.9165 [0.9145, 0.9185] & 0.9593 & 0.8773 & 0.9597 & 0.9777 & 0.0096 & 58.43\,s & 5.239\,MB & 6.9\,ms \\
Random Forest & 0.3914 & 0.9098 [0.9076, 0.9119] & 0.9556 & 0.8682 & 0.9530 & 0.9731 & 0.0104 & 177.50\,s & 18.966\,MB & 59.4\,ms \\
MLP & 0.4598 & 0.9011 [0.8989, 0.9034] & 0.9454 & 0.8608 & 0.9488 & 0.9712 & 0.0128 & 203.48\,s & 0.128\,MB & 2.4\,ms \\
Logistic Regr. & 0.3696 & 0.5320 [0.5276, 0.5362] & 0.6050 & 0.4747 & 0.5951 & 0.7971 & 0.0796 & 139.92\,s & 0.002\,MB & 1.1\,ms \\
\bottomrule
\end{tabular}
\begin{tablenotes}
\footnotesize
\item[$\bullet$] MITM-ArpSpoofing is the positive class: F1, Prec., Rec., and PR-AUC are computed for this class, and FPR is defined over the benign (negative) class (Section~\ref{sec:method}G).
\item[$\bullet$] Each threshold is the F1-optimal value selected on the validation partition under that model's own final configuration (Section~\ref{sec:results}E): LightGBM's threshold comes from its search-found configuration (adopted per the decision above), the other three tree ensembles' thresholds come from their own search-found configuration directly (Table~\ref{tab:hpsearch}), while MLP and logistic regression retain the thresholds selected under their hand-picked configuration (Section~\ref{sec:results}D). None is re-selected on, or tuned against, the test partition; none is directly comparable to the single illustrative threshold (0.4638) reported in Section~\ref{sec:results}C for the provisional configuration used only to compare preprocessing decisions.
\item[$\bullet$] Latency is measured per 1,000 test rows. Train and Lat.\ figures are specific to the hardware and pinned software-version environment described in the Reproducibility and Research Files section at the end of this paper; they are not intended as hardware-independent benchmarks.
\item[$\bullet$] Logistic regression and MLP are fixed-configuration controls rather than search candidates (Section~\ref{sec:method}F): both already trail every tree ensemble by a decisive margin under a single hand-picked configuration, making a dedicated search for either uninformative to the ranking; both are evaluated here under that same hand-picked configuration.
\item[$\bullet$] Every value in this table --- F1, precision, recall, PR-AUC, ROC-AUC, and FPR alike --- is the mean of the same 1,000 paired bootstrap resamples used for the 95\% CI, not a single computation on the full, unresampled test partition; the two are close but not always identical at four decimal places.
\end{tablenotes}
\end{threeparttable}
\end{table*}
""")

p(r"\FloatBarrier")

fig_wide("fig:f6", "fig06_model_comparison_bootstrap.pdf",
    cp("(a) Test F1 and PR-AUC, all six models, with 95\\% bootstrap confidence intervals (1,000 paired resamples, $n=197{,}453$ test rows); (b) F1 only, the four tree-ensemble models, narrow axis."))

p(r"\FloatBarrier")

p(r"\subsubsection{Training-Seed Variance}")

ive6 = r"""LightGBM's final configuration was retrained
20 additional times (Section~\ref{sec:method}G), varying only the model's own
internal random seed with the data split and hyperparameters held fixed,
and evaluated on the test partition each time under its fixed threshold
(0.4307). As Fig.~\ref{fig:f13} shows, test F1 ranged narrowly, from 0.9187 to 0.9198 (mean 0.9190,
std 0.00028 at full precision, 0.0003 rounded) --- a distribution far
tighter than the margin separating LightGBM from its closest competitor,
XGBoost (0.0008): the margin is 2.81 times the training-seed standard
deviation (computed from unrounded values; the two figures as rounded
above --- 0.0008 and 0.0003 --- do not divide exactly to 2.81 for the
same reason). This is a distinct, and
not contradictory, finding relative to the paired-bootstrap result above
(which found the same margin statistically indistinguishable from zero
under test-sampling uncertainty): training-seed variance and
test-sampling variance answer different questions, and this analysis's
contribution is to rule out one specific explanation for the observed
margin --- that it is an artifact of LightGBM's own training-run-to-run
randomness --- without thereby resolving the separate question of whether
it reflects a genuine, generalizable model-family advantage or a
favorable draw of this particular test partition. Both are true
simultaneously: the margin is consistent enough across LightGBM's own
training runs not to be training noise, and still small enough, relative
to this test partition's size, not to clear the paired-bootstrap
significance bar against XGBoost specifically."""

p(cp(ive6))
p()

fig_narrow("fig:f13", "fig13_seed_variance.pdf",
    cp("Test F1 across 20 training-seed reruns of LightGBM's final configuration, vs.\\ its own seed-mean and the runner-up's (XGBoost) seed=42 test F1."))

p(r"\FloatBarrier")

p(r"""\begin{table}[htbp]
\centering
\begin{threeparttable}
\caption{Paired Bootstrap F1 Differences, LightGBM (Final Config.) vs.\ Each Competitor, Test Partition}
\label{tab:pairdiff}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{2.0cm}>{\raggedright\arraybackslash}p{2.3cm}>{\raggedright\arraybackslash}p{0.85cm}>{\raggedright\arraybackslash}p{1.65cm}@{}}
\toprule
Competitor & Config. & Diff. & 95\% CI \\
\midrule
XGBoost & own search-found (Table~\ref{tab:hpsearch}) & +0.0008 & [$-$0.0001, +0.0016] \\
CatBoost & own search-found (Table~\ref{tab:hpsearch}) & +0.0025 & [+0.0015, +0.0035] \\
Random Forest & own search-found (Table~\ref{tab:hpsearch}) & +0.0092 & [+0.0079, +0.0103] \\
MLP & hand-picked control & +0.0179 & [+0.0165, +0.0193] \\
Logistic Regr. & hand-picked control & +0.3870 & [+0.3826, +0.3917] \\
\bottomrule
\end{tabular}
\begin{tablenotes}
\footnotesize
\item[$\bullet$] Mean of the paired difference across the 1,000 bootstrap resamples
described in Section~\ref{sec:method}G, not the difference between the two models' single
point-estimate F1 scores in Table~\ref{tab:finaltest}; the two quantities are close but not numerically
identical by construction. No correction for multiple comparisons (e.g., Bonferroni)
is applied across these five pairwise differences: all five comparisons are pre-specified against a
single, rank-determined reference model (LightGBM) rather than the product of
searching among many candidate pairings, and each comparison's own bootstrap
confidence interval --- not its inclusion in a family of tests --- is what is
reported and interpreted throughout.
\end{tablenotes}
\end{threeparttable}
\end{table}
""")

p(r"\FloatBarrier")

p(r"\subsubsection{Search-Seed Robustness}")

ive7 = r"""The entire equal-budget, 40-trial, 3-fold
search was independently re-run with a second TPE sampler seed
(seed=43) for all four tree-ensemble families, on the same training
partition and pre-computed fold assignment (Section~\ref{sec:method}F). The
best-found cross-validation F1 shifts by at most 0.0005 across the two
seeds for every model (Table~\ref{tab:seedrobust}), and --- critically --- the ranking among
the four families is identical under both seeds (LightGBM $>$ XGBoost $>$
CatBoost $>$ Random Forest)."""

p(cp(ive7))
p()

p(r"""\begin{table}[htbp]
\centering
\caption{Search-Seed Robustness: Seed=42 vs.\ Seed=43}
\label{tab:seedrobust}
\scriptsize
\setlength{\tabcolsep}{2pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
Model & \makecell{CV F1\\(42)} & \makecell{CV F1\\(43)} & $\Delta$ & \makecell{Val F1\\(42)} & \makecell{Val F1\\(43)} & $\Delta$ \\
\midrule
LightGBM & 0.9164 & 0.9162 & $-$0.0002 & 0.9180 & 0.9179 & $-$0.0001 \\
XGBoost & 0.9160 & 0.9155 & $-$0.0005 & 0.9177 & 0.9178 & +0.0001 \\
CatBoost & 0.9137 & 0.9138 & +0.0001 & 0.9152 & 0.9148 & $-$0.0004 \\
Random Forest & 0.9058 & 0.9063 & +0.0005 & 0.9071 & 0.9074 & +0.0003 \\
\bottomrule
\end{tabular}
\end{table}
""")

p(r"\FloatBarrier")

fig_narrow("fig:f14", "fig14_hpo_robustness.pdf",
    cp("Best cross-validation F1 (equal-budget search), all four tree-ensemble families, seed=42 vs.\\ seed=43."))

p(r"\FloatBarrier")

ive8 = r"""This provides direct, measured evidence --- rather than an assumption ---
that this study's equal-budget-search conclusions are not an artifact of
one particular sampler seed (Fig.~\ref{fig:f14}), the check Section~\ref{sec:related}F's Related
Work discussion notes is absent from every one of the ten
closely-compared studies. Random Forest's own best-found CV F1 shows a shift
(+0.0005) tied with XGBoost's ($-$0.0005) for the largest absolute shift of
the four families, consistent with ---
though far smaller in magnitude than --- its already-documented wider
top-10-trial range within a single search (Section~\ref{sec:results}D, \ref{sec:discussion}A); even this
family's largest cross-seed shift remains an order of magnitude smaller
than the gap separating it from the three boosting families under either
seed."""

p(cp(ive8))
p()

p(r"\FloatBarrier")

ive9 = r"""Fig.~\ref{fig:f7} and Fig.~\ref{fig:f8} show these same test-partition
results at the instance level. The confusion matrices for the three
highest-F1 models (LightGBM, XGBoost, CatBoost) share the same
error-profile pattern: missed attacks (false negatives) outnumber
false alarms (false positives) for every one of the three, consistent
with each model's recall trailing its own precision in Table~\ref{tab:finaltest}.
The precision-recall and ROC curves separate the same way as the point
estimates: logistic regression's curves sit visibly below the other
five models', while the remaining five are difficult to distinguish
visually at this scale, matching how closely their point estimates
cluster in Table~\ref{tab:finaltest}."""

p(cp(ive9))
p()

fig_wide("fig:f7", "fig07_confusion_matrices.pdf",
    cp("Test-partition confusion matrices for the three highest-F1 models; each cell shows the raw row count and, in parentheses, the row-normalized percentage (share of that row's actual class). These counts are a single pass over the full, unresampled test partition, whereas Table~\\ref{tab:finaltest}'s precision/recall/FPR values are means of the 1,000 paired bootstrap resamples used for its 95\\% CI; small 4th-decimal differences between the two (e.g., a recall or FPR value derived from this figure's counts vs.\\ its Table~\\ref{tab:finaltest} counterpart) are therefore expected."))

fig_wide("fig:f8", "fig08_pr_roc_curves.pdf",
    cp("(a) Precision-recall and (b) ROC curves, all six models, test partition."))

p(r"\FloatBarrier")

p(r"\subsection{Sensitivity to Hyperparameter Configuration}")

ivf1 = r"""\textit{Every score in this subsection is measured on the validation partition,
consistent with Section~\ref{sec:method}H; the test partition is not used for
explainability or error-pattern analysis anywhere in this paper.} The
decision in Section~\ref{sec:results}E between the hand-picked and search-found
LightGBM configurations produced an unplanned sensitivity check: the
same model family, two materially different, independently-derived
hyperparameter sets, with every downstream explainability and error
analysis re-run under both. SHAP's top-5 feature ranking is largely
stable across the two configurations: the top four features (\texttt{Max},
\texttt{Min}, \texttt{IAT}, \texttt{Time\_To\_Live}) are identical under both, with only the
fifth differing (\texttt{AVG} under the hand-picked configuration, \texttt{HTTPS}
under the search-found one); across the full 39-feature ranking,
Kendall's $\tau$ = 0.7652 and top-10 Jaccard = 0.6667. LIME's ranking is more
stable across the two configurations than SHAP's (Kendall's $\tau$ = 0.8516) ---
not a contradiction of LIME's much lower 20-seed stability reported next,
because the two statistics measure different things: this $\tau$ is computed
over the complete 39-feature ranking, where the roughly two dozen sparse,
near-constant protocol-flag features occupy essentially the same low ranks
regardless of configuration \textit{or} seed and dominate the correlation, while
the seed-stability figure isolates only the volatile top-5 set per instance,
where LIME's known local-perturbation sensitivity has the most room to act.
LIME's own 20-seed stability measurement gives 0.3743 $\pm$ 0.0817 under the
final configuration, against 0.3658 $\pm$ 0.0428 under the hand-picked one ---
close in mean, though the final configuration's own stability has a
notably wider spread (nearly double the standard deviation). The
error-analysis effect sizes (Cliff's delta, by
false/true-positive/negative group pair, for the four SHAP features common
to both configurations' top-5 lists --- \texttt{Max}, \texttt{Min}, \texttt{IAT}, \texttt{Time\_To\_Live};
the fifth top-5 slot is not compared here because it is filled by a
different feature under each configuration, \texttt{AVG} under
hand-picked versus \texttt{HTTPS} under search-found; Section~\ref{sec:results}G) shift by at most
0.1098 across the two configurations (\texttt{IAT}, false-positive-vs-true-negative
group pair); this shift is large
enough to move the qualitative interpretation (negligible\slash small\slash
medium\slash large) in three of the sixteen group-pair comparisons (4 features
$\times$ 4 group pairs) --- \texttt{IAT}'s and
\texttt{Time\_To\_Live}'s false-positive-vs-true-negative pairs shift from medium
to small, and \texttt{IAT}'s false-positive-vs-true-positive pair shifts from
negligible to small --- so the error pattern is not reported as fully
configuration-invariant here. Together, these results support treating this
study's core explainability findings (Section~\ref{sec:results}G) as a property of the
model family and the data rather than of one specific, arbitrarily-chosen
hyperparameter configuration, while noting that error-pattern \textit{effect-size
magnitudes} --- not their overall direction or feature ranking --- show some
sensitivity to the specific configuration."""

p(cp(ivf1))
p()

p(r"\subsection{Explainability Analysis of the Winning Model}")

ivg1a = r"""\textit{Every score in this subsection is measured on the same, single,
stratified sample of $n=1{,}000$ validation instances described in Section~\ref{sec:method}H;
the test partition is not used for explainability analysis anywhere in
this paper. Every Kendall's $\tau$ reported below is computed over the
complete 39-feature ranking produced by each method, not over a
truncated top-$k$ list; the ``top-10'' figures quoted alongside are a
separate, additional overlap statistic (Jaccard on the top-$k$ subset),
not the set over which $\tau$ itself is computed.} SHAP's top features under
the final (search-found) configuration are \texttt{Max}, \texttt{Min}, \texttt{IAT},
\texttt{Time\_To\_Live}, and \texttt{HTTPS} (Fig.~\ref{fig:f9}), overlapping moderately-to-strongly
with the model's native gain-based ranking (Kendall's $\tau$ = 0.7247; Fig.~\ref{fig:f10}
shows dependence plots for the top two of these features)."""

ivg1 = r"""SHAP and LIME
disagree sharply: Kendall's
$\tau$ between their rankings is $-$0.0094 ($p$ = 0.9325), and of the twenty
feature slots across both top-10 lists, only two features are shared ---
\texttt{Min} and \texttt{Max} (Jaccard = 0.11; Fig.~\ref{fig:f11a}). Table~\ref{tab:top15}
lists both methods' complete top-15 rankings side by side. The top-15
Jaccard overlap is 0.11 (3 of 27 unioned feature slots shared: \texttt{Max},
\texttt{Min}, \texttt{SSH}), the same qualitative conclusion of weak rank
agreement as the top-10 statistic; the coincidence of an identical
rounded value to the top-10 figure is an artifact of the specific counts
involved, not a general property of the ranking. LIME's own top-ranked
feature, \texttt{SSH}, ranks markedly lower in SHAP's own ranking under
both configurations (9th hand-picked, 11th search-found) --- consistent
with LIME's known sensitivity to sparse, near-constant features
perturbed in a small local neighborhood (\texttt{SSH} is non-zero in a
small minority of rows). Beyond the three features shared with SHAP,
LIME's remaining top-15 slots (ranks 4--15; Table~\ref{tab:top15}) are
occupied entirely by sparse, near-binary protocol and TCP-flag
indicator features (\texttt{ece\_flag\_number}, \texttt{cwr\_flag\_number},
\texttt{DHCP}, \texttt{rst\_count}, \texttt{IGMP}, \texttt{rst\_flag\_number},
\texttt{ICMP}, \texttt{fin\_count}, \texttt{fin\_flag\_number},
\texttt{syn\_flag\_number}, \texttt{syn\_count}, \texttt{IRC}), consistent
with LIME's known sensitivity to sparse, near-constant variables
discussed above for \texttt{SSH} specifically. LIME's own 20-seed stability
measurement gives 0.3743 $\pm$ 0.0817 (Fig.~\ref{fig:f11b}), far below the near-total
self-agreement a stable explainer would show."""

ivg2 = r"""\textbf{Cross-model SHAP comparison.} SHAP was additionally computed for
the runner-up model, XGBoost, on the identical validation sample and
feature-ranking method (Section~\ref{sec:method}H). Agreement between LightGBM's and
XGBoost's SHAP rankings is strong: Kendall's $\tau$ = 0.8920 ($p < 0.0001$),
top-10 Jaccard = 0.6667 (Fig.~\ref{fig:f12}) --- markedly higher than either model's
agreement with LIME on its own ranking. This is numerically the same
rounded value as the cross-configuration top-10 Jaccard reported in
Section~\ref{sec:results}F for LightGBM's own hand-picked-vs-search-found
comparison; with two 10-feature top-10 sets, 8 shared features out of a
12-feature union is the only integer count that rounds to 0.6667, so
this identical figure is a coincidence of the specific counts involved
in each comparison, not evidence that the two comparisons --- one
across two configurations of the same model family, the other across
two independently-trained, architecturally-different models --- share
any deeper relationship. This distinguishes two different
explanations for this study's explainability findings: because two
independently-trained, architecturally-distinct tree ensembles (different
growth strategy, different regularization, different final
hyperparameters) converge on a highly similar feature-importance
ordering, the SHAP-derived findings reported throughout this paper are
better attributed to a property of the \textit{data} (which features actually
separate ARP spoofing traffic from benign traffic) than to an idiosyncrasy
of one specific fitted LightGBM model."""

ivg3 = r"""Cliff's delta and Wasserstein-1 distance, computed for the top-5 SHAP
features across the four true/false-positive/negative groups, reveal
patterns a comparison of group medians alone would miss. \texttt{Min}'s
median is numerically identical across all four groups (66.0), which
would suggest no discriminative signal at all; Cliff's delta between the
false-positive and true-negative groups is nonetheless 0.1687 (small
effect), because the difference lives in the tails of the distribution
rather than at its center. \texttt{IAT} shows the strongest single effect in
this analysis: a Cliff's delta of 0.5731 (large) between missed attacks
(false negatives) and correctly detected attacks (true positives) --- false
negatives do not resemble the ``typical'' detected attack on this feature.
\texttt{Time\_To\_Live} shows a borderline-flow pattern: false negatives resemble true negatives on TTL
(delta = 0.0027, negligible) far more than they resemble true positives
(delta = 0.2136, small), and false positives resemble true positives
(delta = $-$0.0823, negligible) far more than true negatives (delta =
$-$0.3299, small) --- misclassified flows resemble the \textit{opposite} class on
this feature, a ``borderline-flow'' signature."""

ivg4 = r"""\texttt{Time\_To\_Live}'s standing here --- fourth by SHAP importance and the
feature behind this subsection's clearest borderline-flow signature ---
retrospectively explains the ablation result in Section~\ref{sec:results}B. The
engineered feature \texttt{ttl\_deviation} (a per-row deviation of TTL from its
expected value) passed the univariate screen but produced no measurable
gain when added to the 39-feature baseline. A tree ensemble splits
directly and repeatedly on \texttt{Time\_To\_Live} itself, at whatever thresholds
the data support; a hand-engineered deviation from that same signal
supplies no split boundary the model could not already construct on its
own. The two results are consistent with a single explanation rather
than two unrelated findings: TTL already carries strong signal in this
model, and re-expressing that signal in a different functional form does
not add information a tree ensemble was not already extracting."""

p(cp(ivg1a))
p()

fig_wide("fig:f9", "fig09_shap_summary.pdf",
    cp("SHAP summary plot, winning model (LightGBM, final configuration), top 15 features, validation partition."))

fig_wide("fig:f10", "fig10_shap_dependence.pdf",
    cp("SHAP dependence plots, top two features."))

p(r"\FloatBarrier")

p(cp(ivg1))
p()

lime_top10 = ["SSH", "Min", "Max", r"ece\_flag\_number", r"cwr\_flag\_number",
              "DHCP", r"rst\_count", "IGMP", r"rst\_flag\_number", "ICMP"]
lime_11_15 = [r"fin\_count", r"fin\_flag\_number", r"syn\_flag\_number",
              r"syn\_count", "IRC"]
shap_top15 = ["Max", "Min", "IAT", r"Time\_To\_Live", "HTTPS", "HTTP",
              "Tot sum", "AVG", r"psh\_flag\_number", "Std", "SSH",
              r"Header\_Length", "Rate", "ARP", "Tot size"]
lime_top15 = lime_top10 + lime_11_15
shared = {"Max", "Min", "SSH"}

p(r"""\begin{table}[htbp]
\centering
\caption{SHAP and LIME Top-15 Feature Rankings, Winning Model (LightGBM, Final Configuration), Validation Sample}
\label{tab:top15}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}clll@{}}
\toprule
Rank & SHAP & LIME & Shared \\
\midrule""")
for i in range(15):
    shap_feat = shap_top15[i]
    lime_feat = lime_top15[i]
    mark = r"$\bullet$" if (shap_feat.replace("\\_","_") in shared or lime_feat.replace("\\_","_") in shared) else ""
    p(f"{i+1} & \\texttt{{{shap_feat}}} & \\texttt{{{lime_feat}}} & {mark} \\\\")
p(r"""\bottomrule
\end{tabular}
\vspace{2pt}

{\footnotesize A $\bullet$ marks a row in which the SHAP and/or LIME
entry is one of the 3 features (\texttt{Max}, \texttt{Min}, \texttt{SSH})
that appear in both top-15 lists (3 of 27 unioned slots; Jaccard = 0.11);
because each shared feature occupies a different rank in each column, a
single shared feature can produce a $\bullet$ on two different rows
(once where it appears in the SHAP column, once where it appears in the
LIME column), so the number of marked rows exceeds the count of shared
features. Ranks are ordered independently within each column. SHAP ranks
are TreeSHAP mean $|\phi|$; LIME ranks are
the mean per-instance surrogate coefficient magnitude over the same
stratified validation sample (Section~\ref{sec:method}H).}
\end{table}
""")

p(r"\FloatBarrier")

p(r"\begin{figure*}[!tbp]")
p(r"\centering")
p(r"\includegraphics[width=0.92\textwidth]{fig11a_bump_chart.pdf}")
p(r"\caption{" + cp("SHAP-vs-LIME ranking comparison (bump chart), LightGBM --- top-10 union of both methods' rankings; the corresponding top-15 rankings are listed in Table~\\ref{tab:top15}.") + "}")
p(r"\label{fig:f11a}")
p(r"\end{figure*}")
p()

p(r"\begin{figure}[htbp]")
p(r"\centering")
p(r"\includegraphics[width=0.85\columnwidth]{fig11b_stability.pdf}")
p(r"\caption{" + cp("LIME's own top-5 feature-set stability across 20 independent seeds, per instance, for a fixed subset of 30 instances drawn from the $n=1{,}000$ validation sample (Section~\\ref{sec:method}H); the vertical line marks the mean (0.3743).") + "}")
p(r"\label{fig:f11b}")
p(r"\end{figure}")
p()

p(r"\FloatBarrier")

p(cp(ivg2))
p()

fig_narrow("fig:f12", "fig12_cross_model_shap.pdf",
    cp("Cross-model SHAP ranking comparison (bump chart), LightGBM vs.\\ the runner-up, XGBoost --- top-10 union of both models' rankings."))

p(r"\FloatBarrier")

for para in (ivg3, ivg4):
    p(cp(para))
    p()

p(r"\FloatBarrier")

# ------------------------------------------------------------- SECTION V
p(r"\section{Discussion}\label{sec:discussion}")
p(r"\subsection{Why the Winning Model Wins}")

va1 = r"""LightGBM's margin over its closest competitor, XGBoost, is small in
absolute terms (+0.0008 F1) and not statistically distinguishable from
zero under the paired-bootstrap test-sampling procedure (95\% CI
[$-$0.0001, +0.0016]; Section~\ref{sec:results}E) --- yet the training-seed-variance check
(Section~\ref{sec:results}E) shows this same margin is 2.81 times LightGBM's own
training-run-to-run standard deviation (0.00028 at full precision, 0.0003
rounded), ruling out one specific
alternative explanation (that the margin is an artifact of LightGBM's
training stochasticity) without establishing that it generalizes beyond
this particular test partition. Model selection in this study is not
additionally grounded in a secondary-criterion advantage: XGBoost trains
faster (a negligible difference, under 1\%) and produces a smaller
model (roughly 11\% smaller, though both remain in the same
deployment-size class) than LightGBM under their respective final
configurations (Section~\ref{sec:results}E). LightGBM is reported as
the winning model on F1 point-estimate grounds alone, consistent with
this study's primary, pre-specified selection criterion."""

va2 = r"""The more robust, and more interesting, finding is not which specific
boosting implementation wins but why the tree-ensemble \textit{architecture
family} wins at all. Logistic regression --- included throughout this
study as a deliberately weak, linear-boundary control (Section~\ref{sec:method}F) ---
attains a test F1 of only 0.5320, less than 58\% of the winning model's
0.9190; every one of the four tree ensembles clusters within 0.0092 F1
of each other (0.9098--0.9190), more than an order of magnitude tighter
than the $\geq$0.37 gap separating any of them from logistic regression, and
comfortably ahead of the MLP's 0.9011 as well --- a second, nonlinear
architecture that is not tree-structured, and which trails every tree
ensemble by at least 0.0087 F1. This pattern --- near-total separation
between ``any tree ensemble'' and the deliberately weak linear control,
a smaller but still decisive gap to a non-tree nonlinear model, and
comparatively minor differences among the tree ensembles themselves ---
is the clearest evidence in this study that the winning architecture's
advantage comes from its capacity to model nonlinear, threshold-based
decision boundaries specifically via axis-aligned splits (a natural fit
for network-traffic features such as TTL and inter-arrival time, whose
relationship to the attack label is not well approximated by a single
linear separator), rather than from nonlinearity in general or from any
one boosting algorithm's specific implementation choices."""

va3 = r"""An unplanned finding from the equal-budget search itself illustrates a
risk raised, but not directly observed, in this study's own Related Work
discussion (Section~\ref{sec:related}F): Cawley and Talbot's result that high
\textit{variance} in a model-selection criterion is, by itself, sufficient to
induce over-fitting in selection~\cite{ref20}. Random Forest's top-10-trial
range under the equal-budget search (0.0193; Table~\ref{tab:hpsearch}) is an order of
magnitude wider than the three boosting families' ranges (0.0005--0.0015)
--- evidence that Random Forest's cross-validation F1 is a substantially
noisier signal of true generalization performance within the same fixed
40-trial budget as its competitors. A fairness-audited equal \textit{budget}
controls for one source of selection bias (search effort) but does not,
by itself, control for this one: a criterion with higher variance is
more likely to have its best-observed value driven upward by favorable
noise rather than a genuinely superior configuration, independent of
whether the search itself was conducted fairly. This is offered as a
plausible contributing explanation for Random Forest's last-place
ranking among the tree ensembles under the equal-budget search and on
the final test partition (Section~\ref{sec:results}D--E); under the
single hand-picked configuration and under five-fold cross-validation,
Random Forest instead outranks CatBoost (Section~\ref{sec:results}D), so
this is not a claim that Random Forest is inherently worse suited to
this task across every protocol --- only that it is the most
search-budget-sensitive of the four tree ensembles; a wider or
differently-structured search budget might narrow this gap."""

va4 = r"""Finally, this study's explainability results support treating the
winning model's decision mechanism as a property of the model family and
the underlying data, rather than of one arbitrarily fitted model. SHAP's
top-5 feature ranking is materially stable across LightGBM's hand-picked
and search-found configurations (Kendall's $\tau$ = 0.7652, top-10 Jaccard =
0.6667; Section~\ref{sec:results}F), and SHAP
rankings agree strongly between LightGBM and its closest competitor,
XGBoost (Kendall's $\tau$ = 0.8920, top-10 Jaccard = 0.6667; Section~\ref{sec:results}G),
two independently-trained, architecturally-distinct tree ensembles. SHAP
and LIME disagree sharply with each other (Kendall's $\tau$ = $-$0.0094;
Section~\ref{sec:results}G), but this disagreement is now shown to be a property of
the \textit{explanation method}, not of an unstable or arbitrarily-selected
model: two different explainers applied to the same model disagree,
while the same explainer applied to two different models agrees. This
distinction is this study's strongest
evidence that its reported feature-importance findings reflect genuine
structure in the ARP-spoofing traffic itself."""

for para in (va1, va2, va3, va4):
    p(cp(para))
    p()

p(r"\subsection{Comparison with Literature and Positioning}")

vb1 = r"""Several studies reviewed in Section~\ref{sec:related} report binary F1 on
CICIoT2023-derived tasks in the high 90s or above 99\% --- noticeably higher
than this study's 0.9190. Presented without context, that gap would read
as a weakness. Read against what produced it, the gap is largely a
byproduct of methodological choices this study made and most of the
compared literature did not report making."""

vb2 = r"""No single feature comes close to resolving this task alone: a univariate
screen of all 39 features against the binary label on the training
partition, using each feature's direction-free ROC-AUC in isolation,
finds a maximum of 0.699 (inter-arrival time, \texttt{IAT}) --- far short of the
near-1.0 AUC a dominant single feature would show if the attack were
trivially separable from benign traffic. The reported
duplicate-row rate is measured, not assumed, and its apparent conflict
with \cite{ref10} resolves under inspection: a full re-scan of the 45.0M-row
corpus by attack category, using the identical feature-hashing method used for
this study's own binary subset, attributes 65.18\% and 48.71\% duplication to the
two flood-type categories that together comprise 89\% of the corpus's
rows, against 8.98\% for the attack class studied here --- the aggregate
figure in \cite{ref10} is driven almost entirely by categories this study's
binary subset excludes by construction, and both the aggregate and the
category breakdown are reported so the comparison is auditable (Section~\ref{sec:results}A).
A label-ambiguity signal --- 0.08\% of the deduplicated population
with identical features but opposite labels (Section~\ref{sec:results}A) --- was
measured and reported; no classifier, however
well selected, can be expected to separate these rows correctly.
This study's test partition is opened
once, for model selection (Section~\ref{sec:method}A, \ref{sec:results}E): the leading-candidate-vs-search-found
decision is made entirely on the validation partition, and every
model's final configuration is fixed before the test partition is
touched at all. The hyperparameter search is equal-budget across every
compared tree-ensemble family, including the one (Random Forest) a cost
argument alone would have excluded from the search itself, and
is independently repeated with a second sampler
seed to check whether its own conclusion is an artifact of one
particular seed (Section~\ref{sec:method}F, \ref{sec:results}E). Section~\ref{sec:related}F's review finds that
none of the ten closely-compared studies performs an equal-budget search
across compared models, publishes a seed manifest, or tests search-seed
robustness; most fit a single fixed configuration per model."""

vb3 = r"""None of this is offered as a claim that the compared studies are wrong ---
in most cases their published text does not contain enough methodological
detail to determine one way or the other, which is itself the gap
Section~\ref{sec:related} quantifies. It is offered as the reason this study's F1
should be read as a lower but more defensible number: obtained on a
harder, unamplified problem, under a protocol in which exact-duplicate
leakage is prevented by construction rather than merely checked, the
test partition opened once for model selection, the search conducted
under an equal budget and checked for seed robustness, on data whose
remaining irreducible ambiguity is directly measured and reported."""

for para in (vb1, vb2, vb3):
    p(cp(para))
    p()

p(r"\subsection{Limitations}")

vc1 = r"""This study is restricted to a single attack family (MITM-ArpSpoofing)
against benign traffic; the six compared models and the winning
explanation were neither trained on nor tested against CICIoT2023's other
32 attack types, and no claim is made about generalization beyond this
binary task. The equal-budget hyperparameter search covers four
tree-ensemble families under a fixed 40-trial, 3-fold-cross-validation
budget; a larger budget or a different number of folds could still shift
the specific configurations found. The two-engineered-feature ablation
check (Section~\ref{sec:results}B) was not paired-bootstrapped, so its
+0.0006 gain is reported as ``below a pre-registered decision
threshold under an informal check,'' not as a formally measured,
statistically indistinguishable-from-zero contribution the way the
model-selection margin in Section~\ref{sec:results}E is. Section~\ref{sec:results}F's sensitivity analysis
found the winning model's feature \textit{ranking} and explainability findings
largely stable across its hand-picked and search-found configurations,
but the error-pattern effect sizes are not fully configuration-invariant
--- the largest shift (0.1098) was large enough to move the qualitative
interpretation in three of sixteen group-pair comparisons (4 shared
top-5 SHAP features $\times$ 4 group pairs) --- so this
robustness claim is reported as partial, not complete, rather than
assumed from the ranking-level agreement alone. Section~\ref{sec:method}F's
second-seed re-run (Section~\ref{sec:results}E, Table~\ref{tab:seedrobust}) directly
checks --- rather than merely asserts --- whether the search's own conclusion
is sensitive to the sampler's seed. LIME's aggregate feature ranking
is an average of per-instance local surrogate coefficients with no
aggregation guarantee comparable to SHAP's axioms (Section~\ref{sec:method}H); this
study's stability measurement quantifies LIME's \textit{self}-agreement but does
not by itself establish which explainer is closer to the model's ``true''
mechanism, a question outside the scope of an attribution-only analysis,
and the cross-model SHAP check (Section~\ref{sec:method}H, \ref{sec:results}G) establishes
agreement between two models' explanations, not between either
explanation and a ground-truth causal mechanism, which no purely
attribution-based method can establish. The literature search underlying
Section~\ref{sec:related} used general web search and CrossRef\slash{}publisher-page
verification rather than a live Web of Science Core Collection session
(Section~\ref{sec:related}'s verification note); journal quartile information drawn
from secondary sources may not exactly match a live JCR lookup, and the
review, while broader than the ten-study comparison matrix in Table~\ref{tab:related},
cannot be assumed exhaustive. Exact duplicate rows are removed before splitting
(Section~\ref{sec:method}A) and zero residual cross-partition overlap
is verified (Section~\ref{sec:results}A); this guarantee, as Section~\ref{sec:method}B
notes, covers only exact-duplicate rows and not session- or
device-correlated, non-identical flows, since the released CSV
distribution carries no row-level session or device identifier that
would allow a grouped split to be constructed or verified --- the
reported test-partition F1 should accordingly be read as an upper
bound on what a session- or device-grouped split would show, not as a
result already free of that class of leakage. The separate, smaller phenomenon of label-ambiguous
rows (identical features, different labels; Section~\ref{sec:results}A) is a
data-quality ceiling, not a leakage artifact, and is retained by design.
The uncertainty intervals used for model selection (five-fold
cross-validation and the paired bootstrap) capture data-sampling and
test-sampling variance but not training stochasticity from a fixed
dataset by themselves; a direct, 20-seed training-variance
check of the winning configuration (Section~\ref{sec:method}G, \ref{sec:results}E) is included, though the check is applied only to the winning
model's own final configuration and not to every compared model. The
paired bootstrap procedure itself still assumes row-level independence
when resampling the test partition; because exact-duplicate rows are
removed before the split, this assumption is closely satisfied, but the residual label-ambiguous rows
(Section~\ref{sec:results}A) mean it is not perfectly satisfied, and the reported
confidence intervals may consequently still be marginally narrower than
they would be under fully independent rows."""

p(cp(vc1))
p()

# ------------------------------------------------------------ SECTION VI
p(r"\section{Conclusion and Future Work}\label{sec:conclusion}")

vi1 = r"""This study set out to answer a narrower question than ``which model is
best'': given an audited, disclosed protocol --- pre-split deduplication
that makes exact-duplicate train-test leakage structurally impossible rather than merely
measured, an equal-budget hyperparameter search across every plausible
competitor and checked for seed-robustness, a paired bootstrap confidence
interval matched to the evaluation design rather than reused from
cross-validation, a direct measurement of training-seed variance, and
two independent explainability methods cross-checked both against each
other and across two independent models --- what can honestly be claimed
about a model-selection decision on ARP spoofing detection over
CICIoT2023?"""

vi2 = r"""The calibrated answer is: LightGBM, under its equal-budget search-found
configuration, attains the highest test-partition F1 among six compared
model families (0.9190, 95\% CI [0.9170, 0.9209]), on a population from
which 2.19\% of rows were removed as exact duplicates before splitting,
leaving zero verified cross-partition overlap. LightGBM's margin over its closest competitor,
XGBoost, is small (+0.0008) and not statistically distinguishable from
zero under a paired bootstrap; secondary criteria (training time, model size) do not additionally favor
LightGBM here, so this study's selection rests on the F1 point estimate
alone, disclosed as such. Two independent checks each rule out one specific alternative
explanation without eliminating every source of uncertainty: a
training-seed-variance measurement shows the margin is 2.81 times
LightGBM's own training-run-to-run noise (not an artifact of training
stochasticity), and a second-seed re-run of the entire equal-budget
search reproduces an identical model ranking with best-CV-F1 shifts no
larger than 0.0005 (not an artifact of the search's own randomness) ---
while a fairness-audited equal search \textit{budget} still surfaces a
selection-bias risk this study did not set out to find: Random Forest's
cross-validation criterion is an order of magnitude noisier than the
boosting families' under the same budget, a documented sufficient
condition for over-fitting in model selection independent of whether the
search itself was conducted fairly. The winning model's explanation is
corroborated by two checks:
its SHAP feature ranking is materially stable across two independently
fitted hyperparameter configurations of the same model, and
that same ranking agrees
strongly with an independently-trained competitor model's own SHAP
ranking (Kendall's $\tau$ = 0.8920), evidence that this study's
feature-importance findings reflect the data rather than one specific
fitted model. Future work could extend this audited protocol to
CICIoT2023's other 32 attack types, test whether the cross-model
explainability agreement observed here for two boosting frameworks
extends to architecturally more distant model families, evaluate
whether a larger or differently-structured hyperparameter-search budget
narrows Random Forest's comparatively high selection-variance gap, and
repeat this protocol under a session- or device-grouped split once a
row-level session or device identifier is available, to bound the
exact-duplicate-only leakage guarantee established here
(Section~\ref{sec:method}B, \ref{sec:discussion}C) against
non-identical, session-correlated flow leakage."""

for para in (vi1, vi2):
    p(cp(para))
    p()

# ---------------------------------------------------------- APPENDIX A
p(r"\clearpage")
p(r"\appendices")
p(r"\section{Hyperparameter Search Space and Final Configurations}\label{app:hp}")
p(r"\FloatBarrier")

appa_intro = r"""Table~\ref{tab:searchspace} lists the Optuna TPE search space
searched for each of the four tree-ensemble families (Section~\ref{sec:method}F);
every distribution and bound below is read directly from the search
script and is identical between the seed=42 and seed=43 runs
(Section~\ref{sec:results}E). Table~\ref{tab:finalconfigs} lists the resulting
parameter values for every model reported in this paper: the
search-found configuration adopted as final for each of the four tree
ensembles (Section~\ref{sec:results}D--E), the hand-picked configuration used as a
fixed control for logistic regression and the MLP (Section~\ref{sec:method}F), and,
because Section~\ref{sec:results}E directly compares the two, LightGBM's own
hand-picked configuration alongside its search-found one."""

p(cp(appa_intro))
p()

p(r"""\begin{table*}[!h]
\centering
\caption{Optuna TPE Search Space, Four Tree-Ensemble Families (40 Trials, 3-Fold CV, Seed=42/43)}
\label{tab:searchspace}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lllll@{}}
\toprule
Parameter & LightGBM & XGBoost & CatBoost & Random Forest \\
\midrule
n\_estimators / iterations & int[100,400] & int[100,400] & int[100,400] & int[100,400] \\
learning\_rate & log[0.01,0.2] & log[0.01,0.2] & log[0.01,0.2] & --- \\
max\_depth / depth & int[3,15] & int[3,12] & int[3,10] & int[5,30] \\
num\_leaves & int[15,255] & --- & --- & --- \\
min\_child\_samples & int[5,100] & --- & --- & --- \\
min\_child\_weight & --- & int[1,20] & --- & --- \\
subsample & [0.6,1.0] & [0.6,1.0] & [0.6,1.0] & --- \\
colsample\_bytree & [0.6,1.0] & [0.6,1.0] & --- & --- \\
reg\_alpha & log[1e-8,10] & log[1e-8,10] & --- & --- \\
reg\_lambda & log[1e-8,10] & log[1e-8,10] & --- & --- \\
l2\_leaf\_reg & --- & --- & log[1.0,20.0] & --- \\
random\_strength & --- & --- & log[1e-8,10] & --- \\
border\_count & --- & --- & int[32,255] & --- \\
rsm & --- & --- & [0.6,1.0] & --- \\
min\_samples\_split & --- & --- & --- & int[2,20] \\
min\_samples\_leaf & --- & --- & --- & int[1,20] \\
max\_features & --- & --- & --- & [0.3,1.0] \\
max\_samples & --- & --- & --- & [0.5,1.0] \\
min\_impurity\_decrease & --- & --- & --- & [0.0,0.01] \\
criterion & --- & --- & --- & \{gini,entropy,log\_loss\} \\
\bottomrule
\end{tabular}
\vspace{2pt}

{\footnotesize ``int'' denotes an integer-valued suggestion, ``log'' a
log-uniform continuous suggestion, and an unmarked bracket a
uniform-continuous suggestion; --- marks a parameter not
searched for that family. Held fixed for every family and every
trial, for reproducibility or computational tractability rather than
capacity: \texttt{random\_state} (the trial's own search seed, 42 or
43), \texttt{n\_jobs}\slash\texttt{thread\_count}\,=\,$-1$. Additionally
held fixed: LightGBM \texttt{verbosity}\,=\,$-1$; XGBoost
\texttt{tree\_method}\,=\,\texttt{hist}, \texttt{eval\_metric}\,=\,\texttt{logloss};
CatBoost \texttt{bootstrap\_type}\,=\,\texttt{Bernoulli}, \texttt{verbose}\,=\,0;
Random Forest \texttt{bootstrap}\,=\,\texttt{True}. Table~\ref{tab:hpsearch}'s
``Fixed'' count for each family is exactly this list minus
\texttt{random\_state} (the search seed itself is not counted): 2 for
LightGBM, 3 for XGBoost, 3 for CatBoost, 2 for Random Forest.
LightGBM's
\texttt{num\_leaves} is the one architectural axis with no direct
analogue under the other three families' default growth strategies
(Section~\ref{sec:results}D).}
\end{table*}
""")

p(r"\FloatBarrier")

p(r"""\begin{table*}[!ht]
\centering
\caption{Final Model Configurations (Parameters and Decision Threshold) for Every Model Reported in This Paper}
\label{tab:finalconfigs}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{2.6cm}>{\raggedright\arraybackslash}p{2.1cm}>{\raggedright\arraybackslash}p{11.3cm}c@{}}
\toprule
Model (configuration) & Source & Parameters & Threshold \\
\midrule
LightGBM (final) & search-found & n\_estimators=375, learning\_rate=0.0988, num\_leaves=207, max\_depth=13, min\_child\_samples=68, subsample=0.9998, colsample\_bytree=0.7145, reg\_alpha=0.0308, reg\_lambda=2.69e-06 & 0.4307 \\
LightGBM (hand-picked) & hand-picked & num\_leaves=127, learning\_rate=0.1, n\_estimators=200 & 0.4712 \\
XGBoost (final) & search-found & n\_estimators=336, learning\_rate=0.1033, max\_depth=12, min\_child\_weight=6, subsample=0.8347, colsample\_bytree=0.6854, reg\_alpha=6.15e-07, reg\_lambda=0.5565 & 0.4571 \\
CatBoost (final) & search-found & iterations=332, learning\_rate=0.1684, depth=10, l2\_leaf\_reg=5.1505, subsample=0.8486, random\_strength=2.73e-07, border\_count=177, rsm=0.8672 & 0.4391 \\
Random Forest (final) & search-found & n\_estimators=204, max\_depth=15, min\_samples\_split=13, min\_samples\_leaf=1, max\_features=0.6166, max\_samples=0.9979, min\_impurity\_decrease=1.92e-05, criterion=log\_loss & 0.3914 \\
Logistic Regression (final) & hand-picked control & C=100 & 0.3696 \\
MLP (final) & hand-picked control & hidden\_layer\_sizes=(64,32,16) & 0.4598 \\
\bottomrule
\end{tabular}
\vspace{2pt}

{\footnotesize ``Final'' is the configuration each model carries into
Table~\ref{tab:finaltest} (Section~\ref{sec:results}E). LightGBM's hand-picked row is
the one compared against its final row in Section~\ref{sec:results}E's paired-bootstrap
decision; it is not itself used for any result reported
outside that comparison and the configuration-sensitivity check of
Section~\ref{sec:results}F. All held-fixed parameters listed in
Table~\ref{tab:searchspace}'s note apply identically here. Every
threshold is the F1-optimal value on the validation partition under
that row's own configuration (Section~\ref{sec:results}E, \ref{sec:results}C).}
\end{table*}
""")

p(r"\FloatBarrier")


# ------------------------------------------------ REPRODUCIBILITY ETC.
p(r"""\section*{Reproducibility and Research Files}

The complete source code implementing every step described in this
paper, together with the seed manifest, the split specification, and
the split-verification report, is maintained in a version-controlled
repository. Access is currently restricted and shared with the
supervising author; the repository will be made public, or an
anonymized copy provided, according to the target venue's policy at
submission time.
% TODO(ask): no Zenodo/OSF DOI or separate anonymous-GitHub-link copy
% currently exists in this repository (verified: no such reference found
% anywhere in the repo). If one is to be created before submission, its
% DOI/URL should replace the "according to the target venue's policy"
% sentence above with a concrete link; otherwise this sentence is left
% as the accurate, non-fabricated statement of current status.

\begin{itemize}
  \item \textbf{Code repository:} \url{https://github.com/mridvannahya/arp-spoofing-ciciot2023}
  \item \textbf{Data and supplementary files:} included in the code
        repository above (\texttt{results/}); the raw
        CICIoT2023 dataset itself is obtained directly from its
        original publisher (see Dataset entry below), not re-hosted
        here.
  \item \textbf{Code version:} commit \texttt{d2b4536}, release
        \texttt{v1.1}, dated 2026-08-26
  \item \textbf{Dataset:} CICIoT2023 is publicly released by the
        Canadian Institute for Cybersecurity~\cite{ref7}; this study uses a
        binary subset (benign $+$ MITM-ArpSpoofing) derived from it
        under the dataset's own terms of use. No new data were
        collected.
\end{itemize}

All experiments were run on an 11th Gen Intel Core i7-11800H CPU (8 cores,
16 logical threads, 2.30~GHz base clock) with 16~GB RAM under Windows 11;
no GPU acceleration was used. The Python
scientific stack was pinned to fixed versions: pandas 3.0.3,
NumPy 2.4.4, scikit-learn 1.8.0, SciPy 1.17.1, imbalanced-learn 0.14.1,
LightGBM 4.6.0, XGBoost 3.2.0, CatBoost 1.2.10, matplotlib 3.10.9,
seaborn 0.13.2, SHAP 0.52.0, LIME 0.2.0.1, and Optuna 4.9.0.
Every random seed used anywhere in the pipeline is listed in the
repository's seed manifest.""")
p()

p(r"""\section*{Author Contributions (CRediT)}

\textbf{Conceptualization:} M.\,R.\ Nahya.
\textbf{Methodology:} M.\,R.\ Nahya.
\textbf{Software:} M.\,R.\ Nahya.
\textbf{Validation:} M.\,R.\ Nahya.
\textbf{Formal analysis:} U.\,A.\ Zeybek.
\textbf{Investigation:} M.\,R.\ Nahya.
\textbf{Data curation:} M.\,R.\ Nahya.
\textbf{Writing --- original draft:} U.\,A.\ Zeybek.
\textbf{Writing --- review \& editing:} U.\,A.\ Zeybek.
\textbf{Visualization:} M.\,R.\ Nahya.
\textbf{Supervision:} M.\,R.\ Nahya.
\textbf{Project administration:} U.\,A.\ Zeybek.""")
p()

p(r"""\section*{Acknowledgments}

The authors thank Mustafa Furkan Ceylan for supervision and guidance
during this study.""")
p()

p(r"""\section*{Declarations}

\textbf{Conflict of interest:} The authors declare that they have no
competing financial interests or personal relationships that could
have appeared to influence the work reported in this paper.

\textbf{Funding:} This research received no specific grant from any
funding agency in the public, commercial, or not-for-profit sectors.

\textbf{Ethics approval and data-use permission:} This study uses only
the publicly released CICIoT2023 benchmark, which contains no human
subjects and no personally identifying information; no ethics approval
was required. The dataset is used in accordance with the terms under
which its authors released it.

\textbf{Data availability:} The CICIoT2023 dataset is publicly
available from the Canadian Institute for Cybersecurity. The derived
binary subset, the deduplication and split artifacts, and all
intermediate results are maintained at the repository listed above;
consistent with the Reproducibility and Research Files section, access
to that repository is currently restricted to the supervising author
and will be made public, or an anonymized copy provided, according to
the target venue's policy at submission time.

\textbf{Use of generative AI:} During the preparation of this work, the
authors used Claude (Anthropic) to assist with data-processing and
analysis code and with LaTeX document preparation. The experimental
design, methodology, and interpretation of results are the authors'
own. The authors reviewed and verified all AI-assisted content and
take full responsibility for the final text.""")
p()

# --------------------------------------------------------------- REFS
p(r"\clearpage")
p()
p(r"\begin{thebibliography}{30}")

refs = [
# NOTE (structural-fixes item 4.1): reordered to match true first-citation
# order in the text (was 1,2,3,4,5,6 by first-author surname; the text
# actually cites them 1,3,5,6,4,2 in Section II-A). Reordering the
# \bibitem list is sufficient -- every \cite{refN} elsewhere in this file
# is unchanged and auto-resolves to whatever number its bibitem now
# occupies, so this single reordering fixes every rendered citation
# number throughout the paper without touching any \cite{} call.
("ref4", r"F. Mvah, V. Kengne Tchendji, C. Tayou Djamegni, A. H. Anwar, D. K. Tosh, and C. Kamhoua, ``GaTeBaSep: game theory-based security protocol against ARP spoofing attacks in software-defined networks,'' \textit{International Journal of Information Security}, vol.~23, no.~1, pp.~373--387, 2024, doi: 10.1007/s10207-023-00749-0."),
("ref1", r"S. Majumder, M. K. Deb Barma, and A. Saha, ``ARP spoofing detection using machine learning classifiers: an experimental study,'' \textit{Knowledge and Information Systems}, vol.~67, no.~1, pp.~727--766, 2025, doi: 10.1007/s10115-024-02219-y."),
("ref2", r"M. M. Alani, A. I. Awad, and E. Barka, ``ARP-PROBE: An ARP spoofing detector for Internet of Things networks using explainable deep learning,'' \textit{Internet of Things}, vol.~23, art.~100861, 2023, doi: 10.1016/j.iot.2023.100861."),
("ref3", r"V. Vajrobol, G. J. Saxena, A. Pundir, S. Singh, B. B. Gupta, A. Gaurav, and M. Rahaman, ``Identify spoofing attacks in Internet of Things (IoT) environments using machine learning algorithms,'' \textit{Journal of High Speed Networks}, vol.~31, no.~1, pp.~61--70, 2025, doi: 10.1177/09266801241295886."),
("ref5", r"M. Kumar and C. S. Dash, ``Detecting and Preventing ARP Spoofing Attacks Using Real-Time Data Analysis and Machine Learning,'' \textit{International Journal of Innovative Research in Computer Science and Technology}, vol.~12, no.~5, pp.~47--55, 2024, doi: 10.55524/ijircst.2024.12.5.7."),
("ref6", r"S. Soltani, A. Asghari, H. Azgomi, and A. Forestiero, ``ARP spoofing detection using coral reefs optimization algorithm and MLP network,'' \textit{Neural Computing and Applications}, vol.~38, art.~358, 2026, doi: 10.1007/s00521-026-12040-z."),
("ref7", r"E. C. P. Neto, S. Dadkhah, R. Ferreira, A. Zohourian, R. Lu, and A. A. Ghorbani, ``CICIoT2023: A Real-Time Dataset and Benchmark for Large-Scale Attacks in IoT Environment,'' \textit{Sensors}, vol.~23, no.~13, art.~5941, 2023, doi: 10.3390/s23135941."),
("ref8", r"W. Chen, H. Yang, L. Yin, and X. Luo, ``Large-scale IoT attack detection scheme based on LightGBM and feature selection using an improved salp swarm algorithm,'' \textit{Scientific Reports}, vol.~14, art.~19165, 2024, doi: 10.1038/s41598-024-69968-2."),
("ref9", r"M. Houichi, F. Jaidi, and A. Bouhoula, ``Enhancing Smart City Security: An Intrusion Detection System Using Machine Learning Methods With the UNB CIC IoT 2023 Dataset,'' \textit{IET Smart Cities}, vol.~7, no.~1, art.~e70014, 2025, doi: 10.1049/smc2.70014."),
("ref10", r"K. S. Adewole, A. Jacobsson, and P. Davidsson, ``Intrusion Detection Framework for Internet of Things with Rule Induction for Model Explanation,'' \textit{Sensors}, vol.~25, no.~6, art.~1845, 2025, doi: 10.3390/s25061845."),
("ref11", r"M. Abd Elaziz, I. A. Fares, A. Dahou, and M. Shrahili, ``Federated learning framework for IoT intrusion detection using tab transformer and nature-inspired hyperparameter optimization,'' \textit{Frontiers in Big Data}, vol.~8, art.~1526480, 2025, doi: 10.3389/fdata.2025.1526480."),
("ref12", r"C. E. L. Asry, I. Benchaji, S. Douzi, and B. E. L. Ouahidi, ``Enhancing cybersecurity: A high-performance intrusion detection approach through boosting minority class recognition,'' \textit{PLOS ONE}, vol.~20, no.~3, art.~e0317346, 2025, doi: 10.1371/journal.pone.0317346."),
("ref14", r"S. Kapoor and A. Narayanan, ``Leakage and the reproducibility crisis in machine-learning-based science,'' \textit{Patterns}, vol.~4, no.~9, art.~100804, 2023, doi: 10.1016/j.patter.2023.100804."),
("ref15", r"N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, ``SMOTE: Synthetic Minority Over-sampling Technique,'' \textit{Journal of Artificial Intelligence Research}, vol.~16, pp.~321--357, 2002, doi: 10.1613/jair.953."),
("ref13", r"J. Dem\v{s}ar, ``Statistical Comparisons of Classifiers over Multiple Data Sets,'' \textit{Journal of Machine Learning Research}, vol.~7, no.~1, pp.~1--30, 2006. [Online]. Available: \url{https://www.jmlr.org/papers/v7/demsar06a.html}"),
("ref16", r"B. Efron, ``Bootstrap methods: another look at the jackknife,'' \textit{The Annals of Statistics}, vol.~7, no.~1, pp.~1--26, 1979, doi: 10.1214/aos/1176344552."),
("ref17", r"J. Davis and M. Goadrich, ``The Relationship Between Precision-Recall and ROC Curves,'' in \textit{Proc. 23rd Int. Conf. Machine Learning (ICML)}, 2006, pp.~233--240, doi: 10.1145/1143844.1143874."),
("ref18", r"T. Saito and M. Rehmsmeier, ``The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets,'' \textit{PLOS ONE}, vol.~10, no.~3, art.~e0118432, 2015, doi: 10.1371/journal.pone.0118432."),
("ref21", r"S. M. Lundberg and S.-I. Lee, ``A Unified Approach to Interpreting Model Predictions,'' in \textit{Advances in Neural Information Processing Systems 30 (NeurIPS)}, 2017. [Online]. Available: \url{https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html}"),
("ref22", r"M. T. Ribeiro, S. Singh, and C. Guestrin, ``\,`Why Should I Trust You?': Explaining the Predictions of Any Classifier,'' in \textit{Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining (KDD)}, 2016, pp.~1135--1144, doi: 10.1145/2939672.2939778."),
("ref24", r"D. Gaspar, P. Silva, and C. Silva, ``Explainable AI for Intrusion Detection Systems: LIME and SHAP Applicability on Multi-Layer Perceptron,'' \textit{IEEE Access}, vol.~12, pp.~30164--30175, 2024, doi: 10.1109/access.2024.3368377."),
("ref25", r"P. Hermosilla, S. Berr\'ios, and H. Allende-Cid, ``Explainable AI for Forensic Analysis: A Comparative Study of SHAP and LIME in Intrusion Detection Models,'' \textit{Applied Sciences}, vol.~15, art.~7329, 2025, doi: 10.3390/app15137329."),
("ref23", r"G. Visani, E. Bagli, F. Chesani, A. Poluzzi, and D. Capuzzo, ``Statistical stability indices for LIME: Obtaining reliable explanations for machine learning models,'' \textit{Journal of the Operational Research Society}, vol.~73, no.~1, pp.~91--101, 2022, doi: 10.1080/01605682.2020.1865846."),
("ref26", r"V. Z. Mohale and I. C. Obagbuwa, ``A systematic review on the integration of explainable artificial intelligence in intrusion detection systems to enhancing transparency and interpretability in cybersecurity,'' \textit{Frontiers in Artificial Intelligence}, vol.~8, art.~1526221, 2025, doi: 10.3389/frai.2025.1526221."),
("ref20", r"G. C. Cawley and N. L. C. Talbot, ``On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation,'' \textit{Journal of Machine Learning Research}, vol.~11, pp.~2079--2107, 2010. [Online]. Available: \url{https://www.jmlr.org/papers/v11/cawley10a.html}"),
("ref31", r"N. Cliff, ``Dominance statistics: Ordinal analyses to answer ordinal questions,'' \textit{Psychological Bulletin}, vol.~114, no.~3, pp.~494--509, 1993, doi: 10.1037/0033-2909.114.3.494."),
("ref32", r"J. Romano, J. D. Kromrey, J. Coraggio, and J. Skowronek, ``Appropriate statistics for ordinal level data: Should we really be using t-test and Cohen's d for evaluating group differences on the NSSE and other surveys?'' in \textit{Proc. Annual Meeting of the Florida Association of Institutional Research}, 2006, pp.~1--33."),
("ref33", r"A. Kraskov, H. St\"{o}gbauer, and P. Grassberger, ``Estimating mutual information,'' \textit{Physical Review E}, vol.~69, art.~066138, 2004, doi: 10.1103/PhysRevE.69.066138."),
("ref27", r"T. Chen and C. Guestrin, ``XGBoost: A Scalable Tree Boosting System,'' in \textit{Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining (KDD)}, 2016, pp.~785--794, doi: 10.1145/2939672.2939785."),
("ref28", r"G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye, and T.-Y. Liu, ``LightGBM: A Highly Efficient Gradient Boosting Decision Tree,'' in \textit{Advances in Neural Information Processing Systems 30 (NeurIPS)}, 2017, pp.~3149--3157. [Online]. Available: \url{https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html}"),
("ref29", r"L. Prokhorenkova, G. Gusev, A. Vorobev, A. V. Dorogush, and A. Gulin, ``CatBoost: unbiased boosting with categorical features,'' in \textit{Advances in Neural Information Processing Systems 31 (NeurIPS)}, 2018, pp.~6639--6649. [Online]. Available: \url{https://proceedings.neurips.cc/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html}"),
("ref30", r"L. Breiman, ``Random Forests,'' \textit{Machine Learning}, vol.~45, no.~1, pp.~5--32, 2001, doi: 10.1023/A:1010933404324."),
("ref34", r"T. Akiba, S. Sano, T. Yanase, T. Ohta, and M. Koyama, ``Optuna: A Next-Generation Hyperparameter Optimization Framework,'' in \textit{Proc. 25th ACM SIGKDD Int. Conf. Knowledge Discovery \& Data Mining (KDD)}, 2019, pp.~2623--2631, doi: 10.1145/3292500.3330701."),
("ref19", r"S. Raschka, ``Model Evaluation, Model Selection, and Algorithm Selection in Machine Learning,'' \textit{arXiv:1811.12808}, 2018, doi: 10.48550/arXiv.1811.12808."),
]

# \balance (B-3): balances the two columns of the bibliography's final
# page only. Placed at the entry that currently starts that last page
# (ref27, rendered [29]) rather than before \begin{thebibliography} --
# placing it that early risks it also trying to rebalance the prior,
# already-full page. If the reference list changes and the last page's
# first entry shifts, this placement should move with it.
BALANCE_BEFORE_KEY = "ref27"
for key, text in refs:
    if key == BALANCE_BEFORE_KEY:
        p(r"\balance")
    p(r"\bibitem{" + key + "}")
    p(text)

p(r"\end{thebibliography}")
p()

p(r"\end{document}")

final_text = "\n".join(W) + "\n"

# Convert "$$ ... \eqno{(N)} $$" (plain-TeX display+eqno) into a real
# auto-numbered "\begin{equation}\label{eq:eqK}...\end{equation}" so every
# equation in the paper (previously a mix of manually-tagged roman (i)-(iii)
# and arabic (1)-(7)) numbers consecutively as (1)-(10) in true physical
# order of appearance, with no hand-maintained number that can drift out of
# sync; K is this match's 1-based position among all equations in the
# document (P2-1). The original \eqno{(...)} value is discarded -- it is no
# longer used for numbering.
_eq_counter = [0]
def _eq_repl(m):
    _eq_counter[0] += 1
    body = m.group(1).strip()
    label = f"eq:eq{_eq_counter[0]}"
    return r"\begin{equation}" + "\n" + body + "\n" + r"\label{" + label + "}" + "\n" + r"\end{equation}"

final_text = re.sub(
    r"\$\$(.*?)\\eqno\{(\((?:\d+|[ivx]+)\))\}\$\$",
    _eq_repl,
    final_text,
    flags=re.S,
)

# Insert a hyphen between a section \ref and a trailing subsection letter,
# e.g. "Section~\ref{sec:method}G" -> "Section~\ref{sec:method}-G", so
# cross-references read "Section III-G" rather than "Section IIIG".
final_text = re.sub(
    r"(\\ref\{sec:[a-zA-Z]+\})([A-H])\b",
    r"\1-\2",
    final_text,
)
# Same for two-letter subsection spans like "...D--E" (already hyphenated,
# skip) and "Sections~\ref{...}A and ~\ref{...}B" style (handled by the
# rule above since each \ref is immediately followed by its own letter).

with open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write(final_text)
print("wrote", OUT_PATH, "(%d lines)" % len(W))
