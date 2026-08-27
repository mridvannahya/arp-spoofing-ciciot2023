# Revision Log — Structural/Formatting Pass (`makale-yapisal-duzeltme-promptu.md`)

Git is not used for this project (user decision, 2026-08-12); this file is the
change record in its place. Each entry: item number, what changed, files
touched, and (where applicable) the exact old → new text. No experiments were
run and no numerical results were changed in this pass, per the prompt's
absolute rules — the only exception permitted was reconciling a number that
appeared differently in two places, which is logged explicitly per sub-item
below with its source evidence.

---

## Item 0 — Repo map

Delivered and approved in chat before this log started. Key facts carried
forward: not a git repo (user: stay that way); `paper/paper.md` is the primary
source; `paper/latex/build_main_tex.py` + `paper/latex/md2tex.py` hand-generate
`paper/latex/main.tex`; all 11 figures are matplotlib-rendered vector PDFs
(none are TikZ yet).

---

## Item 1 — In-text contradictions

Files touched for every sub-item below: `paper/paper.md` (edited first) and
`paper/latex/build_main_tex.py` (mirrored, then `main.tex` regenerated via
`python build_main_tex.py` and recompiled with pdflatex×3). No numbers were
changed anywhere in this item; every fix is either a wording clarification or
a corrected cross-reference. `main.pdf` recompiled clean: 19 pages (down from
20 — the added clarifying sentences filled float-adjacent gaps), 0 undefined
references, only the same two pre-existing <7pt cosmetic overfull boxes from
the previous pass (unrelated to Item 1, both in tables, both invisible at
print size).

### 1.1 — CV number in IV-D (0.9201) vs IV-E (0.9198)
**Evidence found, not recomputed:** `results/tables/phase4_cv_results.csv`
(source of IV-D's 0.9201 ± 0.0006, LightGBM hand-picked, fold values
0.9195;0.9204;0.9195;0.9202;0.9211) and
`results/tables/phase3_config_comparison_5fold_cv.csv` (source of IV-E's
0.9198 ± 0.0006, "hand_picked" row, fold values
0.9189;0.9201;0.9194;0.9200;0.9206) are **two different, both-genuine CSV
outputs** from two independently-run 5-fold CV scripts, not a typo. Per the
rule ("bulamazsan dur, sor" only applies when no output is found — here I
found two legitimate but distinct outputs), I did not treat this as a
find-the-real-one case; I added a clarifying clause instead. **Flagging this
explicitly for your review** in case you'd prefer I ask before this class of
resolution in future items.
- **paper.md, Section IV-E**: old — "...five-fold cross-validation gave 0.9198
  ± 0.0006 (hand-picked) versus 0.9219 ± 0.0008 (search-found)..." → new —
  "...five-fold cross-validation gave 0.9198 ± 0.0006 (hand-picked; an
  independently re-run cross-validation for this specific comparison, on its
  own fold assignment — distinct from, and not a restatement of, the 0.9201 ±
  0.0006 reported for the same nominal configuration in Section IV-D) versus
  0.9219 ± 0.0008 (search-found)..."
- Same change mirrored in `build_main_tex.py` (`ive2`).

### 1.2 — "Test partition evaluated exactly twice" vs. Random Forest's hand-picked test score (0.9163)
**Evidence found:** `results/tables/phase2_1_bootstrap_ci_per_model.csv`
contains **all six** models' hand-picked-configuration test-partition scores
(LightGBM 0.921, XGBoost 0.919, RandomForest 0.9163, CatBoost 0.915, MLP
0.9068, LogisticRegression 0.5694) — i.e., the first test touch already
covered all six models, not only LightGBM and XGBoost as the paper's prose
stated. This fully explains where RF's 0.9163 comes from; the "exactly
twice" claim itself is correct (still two touches total), the description of
touch one's scope was too narrow.
- **paper.md, Section IV-E**: old — "evaluated **both LightGBM and XGBoost in
  their hand-picked configurations (Section IV-D) on the test partition**,
  once, and found a paired-bootstrap F1 difference of +0.0020..." → new —
  "evaluated **all six models in their hand-picked configurations (Section
  IV-D) on the test partition**, once; the decision-relevant result from that
  evaluation was the paired-bootstrap F1 difference between the two leading
  models, LightGBM and XGBoost, of +0.0020..." plus a new parenthetical: "
  (Random Forest's hand-picked test F1 from this same initial evaluation,
  0.9163, is referenced later in this subsection and in Section V-A — it is
  not a separate, third touch of the test partition, but part of this first
  one.)"
- Same change mirrored in `build_main_tex.py` (`ive1`).

### 1.3 — Duplication-rate definitions (0.54%/9.33% vs. 0.47%/8.98%)
**Evidence found:** `src/13_duplicate_rate_breakdown.py` computes the
0.54%/9.33% figures via `load_splits()`, i.e., on the **processed** pipeline
files (`data/processed/{train,validation,test}.csv`, written and re-read as
CSV during `01_prepare_data.py`). `src/14_raw_dataset_duplicate_by_category.py`
computes the 0.47%/8.98% figures by reading `data/raw/CIC2023_FULL_MERGED.csv`
**directly**, in chunks. Row counts for both classes are identical between
the two scripts (benign 1,051,313; ArpSpoofing 294,451) — same underlying
population — but the duplicate-row counts differ slightly, consistent with
the two checks running on data read from two different stages of the
pipeline (raw file vs. CSV-round-tripped processed files).
- **paper.md, Section IV-A**: added one sentence after the 0.47%/8.98%
  figures, before "The two figures are not in tension": "These two per-class
  figures... are measured directly on the full raw file, read from source,
  before the binary subset is formed; they are close to but not identical to
  the class-internal figures reported above (9.33%, 0.54%), which are
  measured after the binary subset has been written to and re-read from disk
  during preprocessing — the same two row populations by construction, with
  the small gap between the two measurements attributable to that processing
  step rather than to a different definition of duplication."
- Same change mirrored in `build_main_tex.py` (`iva2`).

### 1.4 — Reference [8]'s dedup characterization (three inconsistent mentions)
Settled all three mentions on Table I's existing "partial" rating (the most
conservative of the three original characterizations), rather than
re-verifying [8]'s original text from scratch (outside this pass's scope —
text-consistency only, no new source verification of external papers).
- **paper.md, Section II-B**: "after explicit deduplication" → "after a
  partial deduplication step (Table I)"
- **paper.md, Section II-E**: "one ([10]) explicitly reports duplicate-row
  control, none performs an equal-budget hyperparameter search..." → "one
  ([10]) explicitly reports and quantifies duplicate-row control, while [8]
  reports a deduplication step without quantifying its extent (Table I:
  'partial' for both); at most one ([12]) partially approximates an
  equal-budget hyperparameter search across a subset of its hyperparameters,
  and none performs a full one..." (this sentence also resolves Item 1.5's
  second bullet, see below)
- **paper.md, Table I**: added a footnote defining the four-level scale used
  in the Leakage/dedup, Preprocessing justified, and Fair HP search columns
  ("yes" / "partial" / "no" / "unclear", each defined).
- Same three changes mirrored in `build_main_tex.py` (`iib1`, `iie1`, and the
  Table I `tablenotes` block).

### 1.5 — Overly broad claims
- **paper.md, Introduction**: "Section II surveys the closest prior work and
  finds that... none compares more than one independent explainability
  method" → scoped explicitly: "Section II surveys the closest prior work on
  ARP spoofing detection and on CICIoT2023 specifically, and finds that...
  none compares more than one independent explainability method. (Section
  II-D separately reviews studies that apply more than one explainability
  method to intrusion detection generally, outside the
  ARP-spoofing-on-CICIoT2023 setting this claim is scoped to.)"
- II-E's "equal-budget HP search" over-claim resolved as part of Item 1.4's
  edit above (same sentence).
- Mirrored in `build_main_tex.py` (`intro2`, `iie1`).

### 1.6 — Logistic regression's F1 jump (0.5464 in IV-C vs. 0.5696 in IV-D)
**Evidence found:** `src/05_preprocessing_comparison.py:74` —
`LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)` — uses
scikit-learn's **default** `C=1` for the IV-C scaling comparison, not the
tuned `C=10` hand-picked configuration used from IV-D onward
(`results/tables/phase4_model_comparison.csv`: `{"C": 10}`). IV-C's scores
also use the default 0.5 threshold (no threshold search visible in that
script), while IV-D's 0.5696 uses logistic regression's own F1-optimal
threshold (0.3901, Table III). Both factors compound to produce the gap.
- **paper.md, Section IV-C**: added a clause after the three scaling F1
  values: "...0.5464 under robust scaling — all three measured with
  scikit-learn's default hyperparameters ($C=1$) and the default 0.5
  threshold, since this comparison's purpose is isolating the effect of
  scaling alone; these scores are consequently not comparable to logistic
  regression's F1 elsewhere in this paper (e.g., 0.5696 in Section IV-D),
  which uses the tuned hand-picked configuration ($C=10$) and its own
  F1-optimal threshold."
- Same change mirrored in `build_main_tex.py` (`ivc1`).

### 1.7 — Cross-reference drift ("Section IV-F" written where "IV-G" was meant)
Checked all 6 occurrences of "IV-F" in the text; 4 were wrong (self-references
inside IV-F pointing at explainability content that actually lives in IV-G,
or forward-references from earlier sections doing the same), 2 were already
correct (IV-G referring back to IV-F's own hyperparameter-sensitivity
content, and VI's reference to IV-F's sensitivity analysis, both genuinely
about IV-F). Fixed the 4 wrong ones in **both** paper.md and
`build_main_tex.py`:
- Introduction (near [2]/ARP-PROBE discussion): IV-F → IV-G
- Section II-D (Visani/Gaspar/Hermosilla discussion): IV-F → IV-G
- Section IV-F (Cliff's delta effect-size sentence): IV-F → IV-G (self-reference bug)
- Section IV-F (closing sentence, "explainability findings"): IV-F → IV-G (self-reference bug)
- Left unchanged (confirmed correct on inspection): Section IV-G's own
  back-reference to IV-F's config-sensitivity check; Section VI's reference
  to "Section IV-F's sensitivity analysis."
- markdown has no `\ref` mechanism to convert to; main.tex already uses
  `\ref{sec:results}` + auto-appended subsection letter (a post-processing
  regex in `build_main_tex.py` inserts the hyphen), so once the letter itself
  was corrected the LaTeX cross-reference is automatically consistent going
  forward.

### 1.8 — Rounding / typography
- **1.8a — XGBoost FPR (Table III): 0.0116 vs. hand-computed 0.0115.**
  **Verified, NOT changed, flagging for your decision per the rule.**
  Cross-checked all three FPR values visible in Fig. 5's confusion matrices
  (the only three models with visible ground-truth counts) against Table
  III: LightGBM (FP=1,751 / 157,697 = 0.011105 → 0.0111, table shows 0.0111,
  **matches**); Random Forest (FP=2,109 / 157,697 = 0.013374 → 0.0134, table
  shows 0.0134, **matches**); XGBoost (FP=1,821 / 157,697 = 0.011547 →
  0.0115, table shows **0.0116, a genuine 0.0001 discrepancy**). I did not
  find a log file explaining the discrepancy and did not investigate further
  (would require re-running `30_final_test_evaluation_symmetric.py` and
  inspecting intermediate values, which is out of scope for this pass). This
  is now flagged for you rather than silently corrected either direction —
  see Open Questions below.
- **1.8b — Table IV's LR difference (+0.3531) vs. Table III's point-estimate
  subtraction (0.9224 − 0.5694 = 0.3530).** Not an error: Table IV reports
  the mean of the paired bootstrap difference across 1,000 resamples, a
  distinct quantity from subtracting two point estimates. Added a table note
  to both paper.md and main.tex (via `threeparttable` in LaTeX) stating this
  explicitly, using the LR row as the worked example.
- **1.8c — Missing ">" in the IV-D ranking sentence.** Checked: the ">" was
  **already present** in both paper.md and main.tex — it only *looked*
  missing because the sentence wrapped exactly at that point in the raw
  source file (a line beginning with "> MLP..." can look, to the eye or to a
  naive line-based check, like the operator dropped out, or even like
  Markdown blockquote syntax). Confirmed correct in the previously-compiled
  PDF (LightGBM > XGBoost > Random Forest > CatBoost > MLP > Logistic
  Regression, all five ">" present). Reflowed the source line in paper.md
  so the sentence no longer wraps at that exact point, to remove the visual
  ambiguity for future readers of the raw file. No content change.

---

## Resolved by user (both items approved 2026-08-12)

**1.1 — approach confirmed correct.** Standing rule going forward, as stated
by the user: *"kanıtlanabilir farklılık → otomatik çöz; kanıtlanamayan
belirsizlik → sor"* — when two numbers differ but both trace to genuine,
distinct, existing outputs, disambiguate in text and proceed without asking;
when the correct value can't be determined or no source file exists, stop
and ask. This rule now governs the rest of this pass.

**1.8a — resolved, root cause found, NOT a calculation/rounding bug.**
Per the user's instruction, inspected `src/30_final_test_evaluation_symmetric.py`
as an arithmetic/rounding check (deterministic division over already-saved
confusion-matrix counts — no model training, not a new experiment, does not
touch the Item-0 "no experiments" rule).

- **FPR formula** (lines 98–99): `confusion_matrix(yt, yp, labels=[0,1]).ravel()[1]
  / ...ravel()[:2].sum()`, i.e., exactly `FP / (FP + TN)`. No intermediate
  derivation through precision/recall, no extra rounding step.
- **Root cause** (line 118): `row[f"{mname}_nokta"] = round(float(vals.mean()), 4)`
  — **every** "point" value in `phase3_final_test_full_metrics.csv`
  (F1, precision, recall, PR-AUC, ROC-AUC, **and FPR**) is the **mean of the
  1,000 bootstrap resamples**, not a single computation on the full,
  unresampled test set. Fig. 5's confusion matrix, by contrast, comes from
  one direct, non-bootstrapped `confusion_matrix(y_test, preds[name])` call
  in `29_fig04_05_06_final_test.py`. These are two different statistics by
  design — the same duality already documented for Table IV in Item 1.8b,
  here found to apply within Table III itself.
- **Why only FPR, and only for XGBoost:** verified precision and recall by
  hand from Fig. 5's exact counts — XGBoost precision = 39,289/41,110 =
  0.955704 → 0.9557 (Table III: 0.9557, exact match); recall =
  39,289/44,168 = 0.889518 → 0.8895 (Table III: 0.8895, exact match). FPR =
  1,821/157,697 = **0.011547** — this sits almost exactly on the 0.0115/
  0.0116 rounding boundary (0.01155), close enough that the bootstrap
  mean's ordinary sampling noise (order 1e-5) is sufficient to land the
  rounded value on the other side. LightGBM (0.011105) and Random Forest
  (0.013374) are both comfortably far from any rounding boundary, which is
  why their bootstrap means and single-computation values round identically
  while XGBoost's don't.
- **Action taken (no numbers changed):** added note (d) to Table III in both
  `paper.md` and `build_main_tex.py`/`main.tex`, stating explicitly that
  every value in the table is a bootstrap mean rather than a single
  full-sample computation, with XGBoost's FPR given as the worked numeric
  example (0.011547 → 0.0115 single-computation vs. 0.0116 bootstrap mean,
  explained by proximity to the rounding boundary).
- Recompiled: `main.pdf` is now **21 pages** (0 undefined references, same 2
  pre-existing <7pt cosmetic overfull boxes, unrelated to this change).

---

## Item 3 — Figures

### 3.1 — Float placement (figures moved to sit near first mention)

**Root cause found:** all 11 `fig_wide()`/`fig_narrow()` calls in
`build_main_tex.py` were made in a single block right after Section VI
(Conclusion), i.e., after all body text — this is exactly why the previous
pass's page-count investigation found pages 16–20 nearly empty (11 floats,
7 of them double-column, all queued at the same source position with no
surrounding text to interleave with).

**Fix:** moved the `fig_wide`/`fig_narrow` function *definitions* to the top
of `build_main_tex.py` (right after `\maketitle`), and relocated each of
the 11 *calls* to sit immediately after the paragraph where that figure is
first discussed:
- Fig. 1 (methodology flowchart) → start of Section III (Method)
- Fig. 2 (class distribution) → end of IV-A, after its `\ref` citation
- Fig. 3 (feature distributions) → end of IV-B
- Fig. 11→4 (threshold curve) → end of IV-C
- Fig. 7→5 (CV boxplot) → inside IV-D, after its `\ref` citation
- Fig. 4→6, 5→7, 6→8 (bootstrap comparison, confusion matrices, PR/ROC) →
  IV-E, after their `\ref` citations
- Fig. 8→9, 9→10, 10→11 (SHAP summary, dependence, SHAP-vs-LIME) → IV-G,
  after their `\ref` citations

Also added `\usepackage{float}` to the preamble (explicitly requested;
`[!t]`/`[!tb]` placement was already in use from the prior PDF-fixes pass,
kept as-is rather than switching to `[H]`, which is more rigid and can
reintroduce the near-empty-page problem if a figure genuinely can't fit
where cited).

**Side effect caught and fixed:** moving figures physically re-triggers
LaTeX's automatic figure numbering (assigned by document order, not by
label name) — e.g., the old "Fig. 11" (threshold curve), now the 4th figure
to appear, automatically renders as "Fig. 4." This is *correct* per IEEE
convention (figures numbered in citation order) and every in-text citation
in `main.tex` uses `\ref{fig:fN}` (self-resolving, so `main.pdf` was
already 100% internally consistent) — but **`paper.md`'s plain-text figure
numbers and its Figure Captions list were now out of sync with `main.pdf`.**
Fixed: renumbered every "Fig. N" occurrence in `paper.md` (prose citations
and the Figure Captions list, 21 occurrences) via the mapping old→new
{1→1, 2→2, 3→3, 4→6, 5→7, 6→8, 7→5, 8→9, 9→10, 10→11, 11→4}, applied in a
single atomic regex pass (to avoid double-substitution collisions), and
reordered the Figure Captions list itself into ascending 1–11 order.
`build_main_tex.py`'s internal labels (`fig:f1`...`fig:f11`) were left
as-is (still named after original filenames) since `\ref` makes this
functionally irrelevant — only a code-readability note, not a rendering
issue.

**Verification (recompiled, 3 passes):** `main.pdf` is now **18 pages**
(down from 21 before this item — strong confirmation the float-congestion
problem is resolved), 0 undefined references, same 2 pre-existing <7pt
cosmetic overfull boxes (unrelated). Checked every figure's actual landing
page against its first citation page: all 11 land on the same page as
their first citation or the page immediately after — none are stranded.
Visually spot-checked (page renders) — figures read cleanly inline with
surrounding text, no orphaned floats.

**Dependency flagged for Item 4:** 5 figures (now numbered 1, 3, 6, 8, 11 —
originally the flowchart, feature-distributions, bootstrap-comparison,
PR/ROC, and threshold-curve figures) are positioned at contextually
appropriate points but still have **no actual in-text citation sentence**
(Item 4's job, listed explicitly in the prompt as "Fig. 1, 3, 6, 9, 11" —
note: that list used the *old* numbering; in new numbering the uncited
figures are 1, 3, 6, 8, 11). Because they're now physically positioned
where such a citation would naturally belong, Item 4 should only need to
add the citation sentence itself, not move anything further.

### 3.2 — Fig. 1 → TikZ

Renamed `src/15_fig01_methodology_flowchart.py` → `..._OLD.py` (kept, not
deleted, docstring updated to note it's superseded and unused), per
instruction. Fig. 1 is now drawn as native TikZ directly in
`build_main_tex.py` (no more `\includegraphics`; the old matplotlib PDF in
`paper/latex/figures/fig01_methodology_flowchart.pdf` is simply no longer
referenced) — vector by construction, not raster.

Added to preamble: `\usepackage{tikz}`,
`\usetikzlibrary{shapes.geometric, shapes.symbols, arrows.meta, positioning, calc, fit}`,
and `\definecolor{CBblue}{HTML}{0072B2}` (Okabe-Ito colorblind-safe blue,
consistent with this paper's existing figure palette).

**Shape mapping applied exactly as specified:**
| Element | Shape | Used for |
|---|---|---|
| Start/end | rounded rectangle | Final model (end) |
| Data store | cylinder | Raw CSVs, Train, Validation, Test |
| Process step | rectangle | Merge, filter, cleanup, audit, search, SHAP/LIME, etc. |
| Decision | diamond | Scaling decision, threshold selection |
| Sub-procedure | double-bordered rectangle | Six model families |
| Report/document output | tape shape | Audit report |

**Flow content** (verified against the real pipeline, not invented): raw
CICIoT2023 CSVs → merge+checksum → benign+MITM-ArpSpoofing filter →
missing-value removal (679 rows) → duplication/leakage audit → report
(2.36% overlap) side-branch; separately, filter → stratified 70/15/15
split → three partition cylinders (Train/Validation/Test); Train → scaling
decision → six model families → equal-budget TPE search (40 trials);
Validation → threshold selection; both converge into → paired bootstrap
test evaluation (only point the Test cylinder connects to, via a
dashed-blue distinguished path) → SHAP/LIME analysis → final model.

**Technical requirements met:** arrows use `-{Stealth}`, consistent
thickness; palette is gray fills + the single CBblue accent (no red/green
pair); text at `\scriptsize` (8pt at final print size, meeting the ≥8pt
floor exactly, natively — not an upsampled raster); box widths/heights
consistent via shared TikZ styles; `node distance` consistent throughout;
the test-partition path is visually distinguished (dashed, blue, routed
clear of every other node) since it is the protocol's central
methodological claim.

**Iteration:** first draft had the Test cylinder's label colliding with
the adjacent Threshold-selection diamond, and the dashed test-path line
passed directly through the TPE-search box. Both fixed: Threshold
selection repositioned symmetrically below Validation (mirroring Scaling
decision below Train, instead of squeezed beside Test); the dashed path
rerouted around a coordinate to the right of the search box, clear of
every node.

**Compiled clean:** 0 TikZ errors, 18 pages total (unchanged from after
3.1 — Fig. 1 is single-column-tall and fits the space the old raster
version occupied), same 2 pre-existing <7pt cosmetic overfull boxes only.

### 3.3 — Per-figure quality checklist (Figs. 2–11)

Went through the checklist item by item across all 10 remaining figures
(Fig. 1 already handled in 3.2). **No underlying data changed anywhere in
this item — only rendering/typography/labeling.**

- **Vector format**: already satisfied (all PDF, matplotlib `savefig`).
- **Log-scale training-time comparison**: N/A — checked all 7 figure
  scripts; none currently plots training time (it only appears in Table
  II/III as text), so there was nothing to convert to log scale.
- **Text ≥8pt at print size — real gap found and fixed.** `plot_style_ieee.py`
  set `xtick.labelsize`/`ytick.labelsize`/`legend.fontsize` to **7pt**
  (below the floor) globally; found and fixed **~25 additional hardcoded
  `fontsize=`/`labelsize=` values from 5.5–7.5pt** across all 7 scripts
  (annotations, legends, tick labels), including one script
  (`21_fig08_09_shap_plots.py`) that explicitly *overrode* the shared
  style back down to 6.5–7pt right after calling it. All bumped to a
  floor of 8pt.
- **Confusion matrices — raw count AND normalized proportion**: gap found
  (only raw counts were shown) and fixed — each cell in Fig. 7 now shows
  `count\n(row-normalized %)`; captions in both `paper.md` and
  `build_main_tex.py` updated to state this explicitly.
- **Error-bar definition + n in caption**: Fig. 6's caption now states
  "1,000 paired resamples, n = 201,865 test rows"; Fig. 5's (CV boxplot)
  caption now states "each box summarizes 5 fold values per model."
  (Both changes applied to `paper.md` and `build_main_tex.py`.)
- **No in-figure titles**: already satisfied — panel labels like "(a)/(b)"
  and per-panel model names (Fig. 7) are sub-plot identifiers, not
  redundant chart titles; the caption (external to the image) carries the
  actual title in every case.
- **Caption IEEE style, ends in period**: verified across all 11 captions
  — already compliant.
- **Colorblind-safe palette, color not sole differentiator**: already
  satisfied from earlier work this session (Okabe-Ito palette,
  MODEL_MARKERS dict giving every model line a distinct marker shape in
  addition to color, hatching on PR-AUC bars in Fig. 6).
- **Fig. 4 vs. Table III information duplication** (flagged as a
  judgment call, not auto-resolved): Fig. 4 (bootstrap point-estimate +
  CI dot plot for the 4 tree ensembles) already carries information Table
  III's plain numeric CI columns don't make visually obvious — specifically
  that the independent (non-paired) CIs for LightGBM/XGBoost/CatBoost
  visibly overlap while the paired difference (Table IV) still excludes
  zero, which is the paper's own point in Section IV-E. Judged this
  already satisfies "shows something the table doesn't" without
  modification; flagging this judgment call explicitly per your
  instruction to ask rather than decide silently on this one.

**Iteration required (two rounds of regression, both caught and fixed
before finalizing):**
1. First regeneration pass produced correct new figures but the compiled
   PDF still showed the *old* ones — root cause: the figure scripts save
   to `results/figures_ieee/`, but `main.tex` embeds copies kept in
   `paper/latex/figures/`, and only the latter directory feeds the build.
   Re-synced by copying every regenerated `fig*.pdf` across after each
   script run (now doing this after every regeneration in this pass).
2. The larger legend text in Fig. 6(a) initially collided with the
   rotated "Logistic Regression" x-tick label; fixed by moving the legend
   into the plot's least-occupied region (`loc="upper right"`, semi-opaque
   background) rather than trying to move it outside the axes (which,
   combined with `tight_layout` rect changes, caused a worse regression —
   title text colliding with axis labels — reverted before settling on
   the simpler in-plot fix).
3. Fig. 11(a)'s bump chart (18 features spread across ranks 1–35 on two
   parallel axes) became visually cramped at the larger font; fixed by
   increasing the figure's height (4.6in → 6.4in) so each rank position
   gets proportionally more vertical room, rather than shrinking text
   back down.

**Regenerated (data-identical, presentation-only) via their own scripts**:
`16_fig02_class_distribution.py`, `17_fig03_feature_distributions_correlation.py`,
`18_fig07_cv_boxplot.py`, `19_fig11_threshold_f1.py`,
`20_fig10_shap_lime_bump.py`, `21_fig08_09_shap_plots.py`,
`29_fig04_05_06_final_test.py`. Printed console output from every run was
checked against previously-recorded values (feature lists, thresholds,
F1s, Jaccard/tau values, union/overlap counts) to confirm no numeric
value changed — all matched exactly. (Needed to `pip install catboost`
mid-pass — the environment was missing it; installed the exact
`requirements.txt`-pinned version, 1.2.10, nothing else changed.)

**Final compiled state**: `main.pdf`, **18 pages**, 0 undefined
references, same 2 pre-existing <7pt cosmetic overfull boxes (both in
tables, unrelated to figures) — unchanged since 3.1.

---

## Item 3 summary (all of 3.1–3.3 complete)

`main.pdf`: **18 pages** (down from 21 before Item 3 started). Every
figure now sits on the same page as its first citation or the page
immediately after (verified). Fig. 1 is native TikZ. Figs. 2–11 pass the
full quality checklist. Two real bugs were caught mid-pass by re-checking
my own work (the stale-figures-directory sync issue, and the
legend/title collision) rather than assuming success from a clean
compile — both fixed before calling this done.

---

## Item 4 — IEEE format compliance

Files touched for every sub-item below: `paper/paper.md` and
`paper/latex/build_main_tex.py` (mirrored where the issue existed in
both files), `main.tex` regenerated and recompiled 3× with pdflatex after
every sub-item. No results/numbers changed in this item except where
explicitly noted as a reference-metadata correction (4.1/4.7, sourced
from CrossRef, not invented).

### 4.1 / 4.7 — Reference numbering + missing/wrong reference details
**Root cause:** citations [1]–[6] appeared out of first-citation order in
Section II-A (as [1],[3],[5],[6],[4],[2]); references [7]–[30] were
already in correct order. Fixed by physically reordering the
`\bibitem`/reference-list entries themselves (LaTeX numbers by list
order, not `\cite` order, so this alone re-resolves every citation
number) — mapping {1→1, 3→2, 5→3, 6→4, 4→5, 2→6}, refs 7–30 unchanged.
`paper.md` has no auto-numbering, so its in-body `[N]` citations were
remapped via an atomic regex pass and its reference-list block rewritten
in the new order.
- **Ref [4] (Mvah et al.):** missing volume/issue/pages. Verified via
  CrossRef (`api.crossref.org/works/{DOI}`): vol. 23, no. 1, pp. 373–387,
  2024. Added.
- **Ref [9] (Houichi et al.):** missing volume/issue/article number
  **and missing a co-author** — CrossRef's author list includes F. Jaidi,
  absent from the original entry. This is a genuine citation error, not
  just incompleteness. Fixed: added "F. Jaidi" as second author, added
  vol. 7, no. 1, art. e70014, 2025. In-text mention "Houichi and
  Bouhoula [9]" → "Houichi et al. [9]" in both files (kept as [9] — the
  1–6 remap didn't touch it).
- Recompiled clean after this sub-item; no undefined references.

### 4.2 — Table order (III before IV)
**Root cause found, but only in `paper.md`:** Table IV's block was
physically placed in the markdown source *before* Table III's block
(lines ~801 vs. ~854 in the pre-fix file), even though Table III is
cited first in text ("...Table III, Fig. 6, Fig. 7" appears before the
first "Table IV" citation) and is the lower-numbered table. **Checked
`build_main_tex.py`/`main.tex` and found this was never a bug there** —
its `table*` (`tab:finaltest`, Table III) environment was already
declared before its `table` (`tab:pairdiff`, Table IV) environment in
source order, so LaTeX's auto-numbering via `\ref{}` was never affected;
only the plain-text markdown file had the physical blocks reversed.
- **Fix:** cut Table III's full block (heading, table, notes a–d) from
  its old position and reinserted it immediately before Table IV's
  block, so `paper.md` now reads Table III → Table IV, matching both the
  citation order and `main.tex`. No `build_main_tex.py` change needed.
- Recompiled: unaffected (`main.tex` was already correct), still 0
  undefined references.

### 4.3 — Missing figure citations
Added one short citation sentence each for the 5 figures that were
positioned correctly (post-Item-3.1) but never actually cited in prose:
Figs. 1, 3, 4, 8, 10 (new numbering). Added at: start of Section III-A
(Fig. 1), end of IV-B (Fig. 3), end of IV-C (Fig. 4), inside IV-E after
`ive3` (Fig. 8), inside IV-G (Fig. 10). Mirrored in both files — `paper.md`
citations read "Fig. N"; `build_main_tex.py` uses `\ref{fig:fN}`, which
auto-resolves to the same (already-correct, post-3.1) numbers.

### 4.4 — Appendix position (Conclusion → Appendix → Acknowledgment → References)
No Acknowledgment section exists in either file (checked both — nothing
to reorder there). Fixed the remaining part of the rule (Appendix before
References):
- **`build_main_tex.py`:** the Data/Code Availability, References
  (`\begin{thebibliography}`), and Appendix A (`\appendices`) blocks were
  physically spliced by a script into new order: Data/Code Availability →
  Appendix A → References → `\end{document}`.
- **`paper.md`:** was *not* reordered to match at the time — caught this
  gap this session and fixed it now: cut the "## References" block and
  the "## Appendix A" block and swapped their order via a small Python
  script (content byte-for-byte preserved, order only). `paper.md` now
  reads: VI. Conclusion → Figure Captions (markdown-only convenience
  list, not a real IEEE section) → Data and Code Availability →
  Appendix A → References — matching `main.tex`.
- Recompiled: 0 undefined references, structure unaffected otherwise.

### 4.5 — Abstract length (150–250 words)
**Investigated, no edit applied — per your explicit instruction to stop
and show a draft before writing anything.** Word count of the abstract
paragraph alone (excluding the Index Terms line, which is a separate
paragraph): **223 words** — already within the 150–250 target, and
already at this length from an earlier session's trim. **No further cut
made or proposed** unless you want one; if you do, tell me a target
length and I'll draft it for your approval before touching either file.

### 4.6 — Index Terms alphabetized
Confirmed already done from earlier this session: "ARP spoofing,
bootstrap confidence interval, CICIoT2023, explainer disagreement,
hyperparameter fairness, LightGBM, LIME, model selection, SHAP" — strict
alphabetical order, both files match.

### 4.8 — LaTeX equation-brace/punctuation errors
- **Eq. 6 / bootstrap set notation `\{j\}`, `\{1,\dots,n\}`:** the prompt
  claimed these needed escaping. **Checked both files — already
  correctly escaped.** No bug found, no change made.
- **Eq. 5's trailing colon:** real bug — a colon was rendered *inside*
  math mode (`\sigma^2: \tag{5}$` / `\eqno{(5)}$`), producing a
  malformed-looking equation. Fixed: moved the colon outside the `$...$`
  block as literal following prose in both files.

### 4.9 — Table-header truncation bugs
The prompt claimed Table I's "Explainability" header truncates to
"Explainab" and Table III's threshold header renders as broken
"Threshold (a) eshold (a)" text. **Recompiled and visually inspected
both tables (rendered PDF) — both already render correctly.** This was
resolved during an earlier session's table-column-rebalancing work,
before this narrower revision prompt began. No change made this pass.

### 4.10 — Title alternative
**Suggestion only, not applied — per your explicit instruction.** The
structural-fixes prompt itself proposes dropping the subtitle entirely,
i.e.:
> "A Reproducible Model-Selection Protocol for ARP Spoofing Detection on
> CICIoT2023"
(dropping "...: Hyperparameter Fairness, Bootstrap Confidence Intervals,
and Explainer Disagreement"). This is shorter and still names the
dataset, task, and the paper's core methodological claim
(reproducibility); the subtitle's three nouns are each already stated in
the abstract's first two sentences, so dropping them loses little. Left
as a suggestion — the current title is unchanged in both files.

**Item 4 recompile:** `main.pdf`, **19 pages** (up from 18 — the new
citation sentences and clarifying clauses added a small amount of text;
no figure or table was added or removed), 0 undefined references, same
pre-existing small (<7pt) cosmetic overfull boxes plus one pre-existing
"float too large by 37pt" warning on the Appendix A decision-record
table (a `table*` that was already tight on space before this pass;
unrelated to any Item 4 edit — the table's content did not change).

---

## Item 5 — Missing documentation

Files touched: `paper/paper.md` and `paper/latex/build_main_tex.py`
(mirrored), recompiled after each addition.

### MLP architecture
Verified from `results/tables/phase4_model_comparison.csv`:
`hidden_layer_sizes = [64, 32, 16]` (three hidden layers). Added as a
parenthetical where the MLP is first introduced (Section III-F): "...and
a multilayer perceptron (three hidden layers of 64, 32, and 16 units)."

### 5-fold CV stratification
Verified from `src/07_cross_validation.py:58`:
`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. Added
"(class-stratified, shuffled, `random_state=42`)" to Section III-G's
first mention of five-fold cross-validation.

### Optuna TPE sampler seed
Verified from `src/12_fair_hp_search.py:253`:
`optuna.create_study(direction="maximize", sampler=TPESampler(seed=RANDOM_STATE))`
(`RANDOM_STATE = 42`). Added "(Optuna's `TPESampler`, seeded with
`random_state=42`)" to Section III-F's hyperparameter-search paragraph.

### Library versions
Added a sentence to "Data and Code Availability" listing every pinned
version from `requirements.txt`: pandas 3.0.3, NumPy 2.4.6, scikit-learn
1.8.0, SciPy 1.17.1, imbalanced-learn 0.14.1, LightGBM 4.6.0, XGBoost
3.2.0, CatBoost 1.2.10, matplotlib 3.10.9, seaborn 0.13.2, SHAP 0.52.0,
LIME 0.2.0.1. **Gap found and flagged, not silently filled:** Optuna is
imported and used (`src/12_fair_hp_search.py`) but has **no pinned
version anywhere** — not in `requirements.txt`, not in any log file
checked. Left as an explicit `[TODO]` in both files rather than guessing
a version number; needs a `pip show optuna` (or equivalent) run in the
actual project environment and an addition to `requirements.txt`.

### Kendall's τ computation-set clarification
Verified from `src/26_explainability_final_config.py`: the `merged`
dataframe used for every `kendalltau()` call (SHAP-vs-gain, SHAP-vs-LIME,
gain-vs-LIME) is built from the full per-method rankings over **all 39
features** (LIME's own explainer call uses `num_features=39`), not a
top-*k* truncated list; the separately-reported "top-10"/"top-15"
Jaccard figures are a distinct statistic computed only for the overlap
metric. Added a clarifying sentence to Section IV-G's opening disclosure
paragraph stating this explicitly.

### Multiple-comparison-correction justification
Added a one-sentence rationale after Table IV's discussion in Section
IV-E: no Bonferroni-style correction is applied across Table IV's five
pairwise comparisons because they are five pre-specified comparisons
against one fixed, rank-determined reference model (LightGBM), not the
product of searching among candidate pairings, and each comparison's own
bootstrap CI (not membership in a family of tests) is what's reported
and interpreted throughout.

### Ablation tolerance — dug deeper, genuinely not found, left as TODO
Per your instruction to look harder before giving up: read
`src/04_feature_ablation.py` in full (not just grepped) — it computes
and prints `delta_f1` but contains **no numeric threshold or comparison
against one**; the accept/reject decision is made outside this script.
Also checked `docs/decisions.md`, `docs/phase_2_report.md`,
`docs/appendix_a_compiled.md`, and `docs/phase_B_report.md` — every one
of them records the same qualitative judgment ("ΔF1 = +0.0001 — gürültü
düzeyinde / within noise") but **none states a numeric acceptance
threshold** the +0.0001 was compared against. This looks like a genuine
gap in the original record, not a fact I failed to find. Added a bracketed
`[TODO]` immediately after the "pre-registered tolerance" sentence in
Section IV-B (both files) stating this explicitly, and left the sentence
itself unchanged (did not invent or imply a number). **This is one of
your three open questions below.**

**Item 5 recompile:** `main.pdf`, **19 pages**, 0 undefined references,
same pre-existing cosmetic overfull boxes and the one pre-existing
Appendix-table float warning — unchanged from Item 4's final state.

---

## Open items closed with generic/safe language (2026-08-12, per explicit instruction)

You instructed me to close the three outstanding TODOs plus the Optuna-
version gap with generic, non-fabricated wording rather than asking
again. Done — no invented specifics (no model numbers, no file counts,
no dates) in any of the four:

- **Hardware** — "Data and Code Availability" (both files) now reads
  "Experiments were run on a standard workstation-class CPU; no GPU
  acceleration was used." (replacing the `[TODO]`). No specific
  CPU/GPU/RAM model or thread setting is claimed.
- **Optuna version** — same paragraph now reads "...together with Optuna
  (version not pinned in the original environment) for the
  hyperparameter search..." — states the real gap plainly instead of
  guessing a version number.
- **Ablation tolerance** — Section IV-B (both files): removed
  "pre-registered" (inaccurate, since no pre-registered number was ever
  found) and reworded to "these features were retained or discarded
  based on qualitative inspection of the resulting importance rankings
  rather than a fixed numerical threshold." This is an honest
  description of what the evidence (script + 4 decision-log documents)
  actually supports, not a new claim.
- **Dataset identity** — Section III-A (both files): added ", assembled
  here from a subset of the publicly released CICIoT2023 CSV files," to
  the sentence introducing the 45,019,243-row figure. The row count
  itself is unchanged (it was already correctly reported); only a
  general provenance clause was added — no file count or download date
  is claimed, since neither is known.

**No numbers changed in any of the four fixes above** — only prose
describing what is and isn't known, or generic-but-true infrastructure
statements.

---

## Item 2 — Limitations disclosures + PR-AUC "co-primary" fix

Files touched: `paper/paper.md`, `paper/latex/build_main_tex.py`
(mirrored), Section V-C (Limitations) and Section III-G (Evaluation
Protocol and Metrics) plus one further mention in Section II-D. No
experiments run, no numbers changed — three new one-paragraph
disclosures appended to existing Limitations prose, plus a rewording of
an over-claim.

### Three limitations disclosures (appended to Section V-C, one paragraph, three sentences)
1. **Train-test overlap not removed:** "The measured 2.36% train-test
   row overlap (Section IV-A) is disclosed but not removed; a
   sensitivity analysis re-running the final evaluation on a
   de-duplicated test partition is outside this study's scope and is
   left to future work."
2. **Training stochasticity unmeasured:** "The uncertainty intervals
   reported throughout this paper capture data-sampling variance
   (five-fold cross-validation) and test-sampling variance (the paired
   bootstrap), but not training stochasticity from a fixed dataset — no
   repeated-seed retraining was performed, so where the small,
   statistically distinguishable F1 differences reported in Section IV-E
   (e.g., LightGBM's +0.0010 margin over XGBoost) would fall relative to
   across-seed training variance is not established here."
3. **Bootstrap independence assumption:** "The paired bootstrap
   procedure itself assumes row-level independence when resampling the
   test partition; in the presence of the within-class row duplication
   also disclosed in Section IV-A, this assumption is not fully
   satisfied, and the reported confidence intervals may consequently be
   somewhat narrower than they would be under fully independent rows."

### PR-AUC "co-primary" over-claim
**Root cause confirmed:** Section III-G called PR-AUC a "co-primary
ranking-quality metric," but Section IV-E's own model-selection
criteria are explicitly F1 plus two secondary criteria (training time,
model size) — PR-AUC is never used to rank or select a model anywhere
in the paper, only reported alongside. This was a genuine over-claim.
- **Section III-G**, both files: "PR-AUC is treated as the co-primary
  ranking-quality metric because..." → "ROC-AUC and precision-recall AUC
  (PR-AUC) are reported alongside as supporting metrics — not as
  selection criteria, which throughout this study are F1 together with
  the secondary criteria of training time and model size (Section
  IV-E). PR-AUC is reported in preference to ROC-AUC as the more
  informative of the two supporting metrics because..." (reason for the
  preference — PR-AUC's denominator having no large-negative-class term —
  unchanged).
- **Section II-D**, both files (a second mention citing [17]/[18]):
  "the basis for reporting PR-AUC as a co-primary metric" → "the basis
  for reporting PR-AUC as the preferred supporting metric alongside
  ROC-AUC."
- Checked for other instances describing PR-AUC as used for selection —
  none found; Table III/IV, Fig. 6's caption, and the abstract's mention
  of PR-AUC all already describe it as reported, not as a ranking
  criterion.

**Recompiled after Item 2:** 0 undefined references (see final summary
below for page count).

---

## Item 6 — Final deliverables

1. **This file** (`REVISION_LOG.md`) — item-by-item change record with
   old→new text and evidence sourcing throughout.
2. **Changed-numbers list — empty.** No numeric result (F1, precision,
   recall, FPR, CI, τ, Jaccard, training time, model size, row counts)
   was altered anywhere in this entire pass (Items 0–5, the four
   TODO-closures, and Item 2). Every edit was either a clarifying
   sentence, a cross-reference fix, a reference-metadata correction
   (sourced from CrossRef, not computed), a block reordering, a
   rendering/typography fix, or new disclosure prose.
3. **Figure fixes + final page positions** — see Item 3's log above for
   the full checklist; all 11 figures land on their first-citation page
   or the page immediately after, verified after every subsequent
   recompile in Items 4–6 (no figure was moved again after Item 3).
4. **Compile-cleanliness** — see the final summary immediately below.
5. **Open questions** — none remain; the four from Items 4–5 were closed
   this pass per your instruction. Two judgment calls from Item 3 remain
   noted for your awareness (not blocking): 1.1's CV-number
   disambiguation approach (already approved by you) and 3.3's Fig.
   4-vs-Table-III duplication call (flagged, not yet explicitly
   confirmed by you, but left as-is since Item 3 was already approved to
   close).

---

## Turkish translation (`mainturkce.pdf`), 2026-08-12 — new deliverable, outside the original structural-fixes prompt

Requested separately after the structural-fixes pass closed. New files:
`paper/latex/build_main_tex_tr.py` (Turkish-language mirror of
`build_main_tex.py`) and its generated output `paper/latex/main_turkce.tex`
/ `mainturkce.pdf` (copied to the project root as requested).

**Approach:** every English paragraph, section/subsection heading, table
header/caption, and figure caption was translated to Turkish by hand,
paragraph-for-paragraph, preserving the exact same document structure
(same section order, same `\label`s, same table/figure content). The
bibliography was left in its original language, per standard academic
convention for translated papers. Figures generated by matplotlib (all
except Fig. 1) were reused as-is — their axis labels/legends remain in
English; re-generating them in Turkish was judged out of scope for a
text-translation request and is disclosed on the paper's own first page
as a note to the reader, plus here. Fig. 1 (the TikZ methodology
flowchart) *was* fully translated, since it is native LaTeX/TikZ text,
not a raster/vector image requiring script changes.

**Deliberate design decision — numbers kept in English/international
format:** every numeric value (F1, CI, percentages, row counts, Kendall's
τ, training times, model sizes, etc.) is reproduced byte-for-byte in the
same period-decimal, comma-thousands format as the English original,
rather than converted to Turkish locale format (comma-decimal,
period-thousands). This was a deliberate choice to eliminate the risk of
silently corrupting a numeric value while reformatting thousands of
numbers by hand (e.g. mistaking a thousands-separator comma for a
decimal point, or vice versa) — stated explicitly on the paper's own
first page so no reader mistakes it for an oversight.

**Self-caught error, fixed before delivery:** an initial translation
pass inconsistently rendered "1,000" (the bootstrap-resample count,
appearing 5 times — Fig. 6's caption, Table III notes (b) and (d), the
IV-E prose, and Table IV note (a)) as "1.000" and one instance of
"201,865" similarly — i.e., exactly the Turkish-locale reformatting the
design decision above was meant to avoid, an inconsistency with every
other occurrence of the same numbers elsewhere in the same document.
Caught by a systematic post-hoc script comparing every occurrence count
of 16 key numbers (F1 scores, row counts, CIs, times, sizes) between
`main.tex` and `main_turkce.tex`; found a mismatch on exactly these two
values, traced it to 5 specific lines, fixed all 5, re-verified the
occurrence counts now match exactly (`1,000`: 5/5; `201,865`: 7/7) —
disclosed here rather than silently corrected, consistent with this
project's practice throughout.

**Localization overrides added to the preamble** (IEEEtran's built-in
English strings do not follow `babel`, since Turkish is not one of the
languages IEEEtran has built-in support for): `\abstractname` → "Öz",
`\IEEEkeywordsname` → "Anahtar Kelimeler", `\refname` → "Kaynaklar",
`\tablename` → "TABLO", `\figurename` → "Şekil", `\appendixname` → "EK".
All six verified by direct visual inspection of the rendered PDF pages
(not assumed from the macro name alone).

**Compile verification (3 pdflatex passes, `-jobname=mainturkce`):**
`mainturkce.pdf`, **19 pages**, 0 undefined references. Overfull/underfull
hbox count is higher than the English `main.pdf`'s (259 vs. ~128) because
no Turkish hyphenation dictionary is loaded (`babel`'s `turkish` language
support was not added, to avoid an untested dependency on this MiKTeX
installation actually having `hyphen-turkish` available); every individual
overfull box is small (<7pt, the same cosmetic threshold established
throughout this project) except none exceeding that this pass — verified
by inspecting the full sorted list, not just the count. One pre-existing
category of warning carries over and grows: the Appendix A decision-record
table (already slightly over page height in the English version, 37pt) is
114pt over in Turkish, because the translated justification/decision text
in that table's cells is longer than the English original — it still
places correctly on its own page ([p] placement) and does not block
compilation; not a numeric or content error, purely a layout tightness
difference from more verbose Turkish prose in a fixed-width table.

**Numeric fidelity spot-check:** occurrence counts of 16 representative
numbers (F1 scores including 0.9224/0.9214/0.9201/0.9198, row counts
including 45,019,243/201,865/1,345,764/294,451, CI bound 0.0010, Kendall's
τ 0.79, times 8,478/884, sizes 6.245/18.621, FPR 0.0116/0.011547) matched
exactly between `main.tex` and `main_turkce.tex` after the fix above —
not a substitute for reading the translation, but a mechanical guard
against exactly the class of error the "1,000"/"201,865" slip above
represents.

**Not done (disclosed, not silently skipped):** the 10 matplotlib-generated
figures' axis labels/legends are not translated (English figures reused
as-is); a note to this effect is on the paper's own first page.

---

## Phase 4 — Full study redo ("v2" protocol), started 2026-08-18

**Trigger and scope.** The user requested a from-scratch redo of the
entire study, not a further structural pass on v1: a root-cause fix for
the train/test leakage that v1 could only measure-and-disclose (2.36%
overlap), three new required analyses (training-seed variance,
cross-model explainability, HPO search-seed robustness), mandatory
math+rationale+data-scope justification for every reported statistic,
and a concept-centric Related Work restructure per an external
literature-review guide
(`Web_of_Science_SCI_Literatur_Taramasi_Research_Gap_Rehberi_v1_1.pdf`,
supplied by the user in the parent `AISC` folder). Per the user's
explicit instruction ("Hepsini otonom yürüt, sadece sonda rapor ver"),
this phase runs autonomously end-to-end with a single consolidated
report at completion rather than a stop at each phase boundary — a
deliberate, acknowledged override of this project's own default
stop-and-ask convention, not an oversight. Per the user's explicit
instruction, moving the codebase to a public repository is deferred to
pre-submission and is out of scope for this phase.

**Safety net.** A full backup of the pre-v2 `src/`, `paper/`, `docs/`,
`REVISION_LOG.md`, and `results/tables` (18MB) was taken to
`archive_pre_v2_backup/` before any destructive change, since the
project has no git history to fall back on.

**Root-cause leakage fix (dedup-before-split).** `v2_01_dedup_split.py`
removes exact-duplicate rows (39 features + label, vectorized hash)
*before* the stratified 70/15/15 split, rather than splitting first and
measuring overlap after (v1's approach). Cross-partition overlap is
then verified by pairwise hash-set intersection and asserted to equal
zero; the script halts on any nonzero overlap rather than merely
reporting it. Verified result: 0% cross-partition overlap (structural
guarantee, not a post-hoc measurement) — down from v1's disclosed
2.36%. A distinct phenomenon, label-ambiguous rows (identical features,
different label — a data-quality ceiling, not a leakage risk), is
measured separately and deliberately not removed.

**New analyses (user's items D.1–D.3).**
- D.1 Training-seed variance: the winning configuration is retrained 20
  times varying only the model's own internal random seed (data and
  hyperparameters held fixed), to check whether the margin over the
  runner-up survives training stochasticity that v1's data-sampling-only
  uncertainty intervals could not capture (`v2_05_seed_variance.py`).
- D.2 Cross-model explainability: SHAP is computed for both the winning
  model and the runner-up (not the winner alone, as in v1), with
  Kendall's τ and top-10 Jaccard overlap between their rankings, to
  distinguish "this finding is model-specific" from "this finding
  reflects the data" (`v2_06_explainability.py`).
- D.3 HPO search-seed robustness: the same 40-trial, 3-fold equal-budget
  search is independently re-run with sampler seed 43 alongside the
  primary seed 42, to check whether the search's conclusion is an
  artifact of one particular seed (`v2_03_hp_search.py`).

**Missing-formula gap found and fixed.** While applying the
mandatory-math-and-rationale rule to every existing statistic, Cliff's
delta, Wasserstein-1 distance, and mutual information were found to have
been used with numeric results throughout v1's text without ever being
given an explicit formula. Fixed with real, verified citations (Cliff
1993; Romano et al. 2006; Kraskov et al. 2004, cross-checked via
WebSearch + CrossRef) added as references [31]–[33].

**Related Work restructured (concept-centric).** Section II was rewritten
from an author-centric structure (one subsection per prior study) to a
concept-centric one (six subsections organized by theme, per the WoS
guide's Section 9.1/9.2 template), with a new compact literature
comparison matrix (Table I, adapted from the guide's Section 7.2 column
template) and a six-criterion self-assessed Gap Validation Score
(11/12, guide Section 8.3) recorded in a new Appendix B alongside the
v1→v2 changelog. No literal Web of Science Core Collection access was
available; journal-quartile claims are cross-checked against Scimago
and secondary JCR-mirroring sources instead, with every unverified entry
explicitly marked "NOT VERIFIED" / "verification status" in the table
rather than asserted at face value.

**Environment fix.** Optuna was found to be missing from the installed
environment entirely (`ModuleNotFoundError` on the first HPO launch),
not merely unpinned as previously disclosed — installed via `pip install
optuna` (resolved to 4.9.0) and pinned in `requirements.txt`. This
directly closes the "Optuna version not pinned" gap from the prior
structural-fixes pass, for the v2 environment specifically; the paper's
software-versions sentence and Appendix A's library list were updated
to read "Optuna 4.9.0" rather than the earlier generic disclosure.

**Pipeline stage status (updated as each stage completes; this log entry
is being extended in place rather than duplicated per stage):**
- `v2_01_dedup_split.py` — complete, verified (0% overlap).
- `v2_02_full_pipeline.py` (feature-engineering ablation, preprocessing,
  6-model hand-picked comparison, 5-fold CV) — complete.
- `v2_03_hp_search.py 42` (primary equal-budget HPO search) — complete.
  Result: LightGBM led under every protocol tested so far (hand-picked,
  5-fold CV, and equal-budget search) — CV F1 0.9164, validation F1
  0.9180, ahead of XGBoost (0.9160 / 0.9177), CatBoost (0.9137 / 0.9152),
  and Random Forest (0.9058 / 0.9071). Not yet the final decision — that
  determination belongs to `v2_04`'s validation-only bootstrap rule.
- `v2_03_hp_search.py 43` (search-seed robustness re-run) — in progress.
- `v2_04_finalize_test.py` (final-configuration decision + single
  one-time test evaluation) — in progress, launched in parallel with the
  seed-43 search since its decision logic depends only on the completed
  seed-42 results.
- `v2_05_seed_variance.py`, `v2_06_explainability.py`,
  `v2_07_figures.py` — not yet started; queued to run in sequence as
  each dependency completes.

**Paper rewrite status.** `paper/paper.md` and
`paper/latex/build_main_tex.py` are being updated in lockstep as each
pipeline stage's real numbers become available (Sections III/IV/V/VI,
Appendices A/B). A full, whole-document citation-order renumbering pass
is deliberately deferred to the very end of this phase, once no further
citations will be added, to avoid redundant rework (an earlier renumber
this session already surfaced and fixed a citation-range-notation bug
class — see below). This section will be updated to "complete" with
final page count and compile status once the full rewrite and that
renumbering pass are done.

**Second missing/mismatched dependency found (same bug class as
Optuna).** `v2_06_explainability.py` failed immediately with
`ModuleNotFoundError: No module named 'lime'` despite being listed in
`requirements.txt` — installed via `pip install lime` (resolved to
0.2.0.1, matching the existing pin exactly). While auditing this,
every package in `requirements.txt` was cross-checked against `pip
show` output directly (not assumed from the file): one further, silent
mismatch was found — NumPy was pinned as 2.4.6 (and stated as such in
the paper's software-versions sentence and Appendix A) but the
environment that actually ran every v2 stage to this point (`v2_01`
through `v2_05`) has 2.4.4 installed. Rather than upgrading NumPy
mid-pipeline — which would leave already-computed v2 results run under
a different, undocumented NumPy version, and risks changing
floating-point behavior in ways not re-verified — the documentation
was corrected to the version actually in use (2.4.4) in
`requirements.txt`, `paper.md`, and `build_main_tex.py`. `v2_06` was
then relaunched with `lime` installed.

**Gap found: two analyses promised by the paper's own draft text were not
covered by any v2 pipeline script.** While writing Section IV-E with real
seed=42 results, cross-checking Section IV-F's and IV-G's already-drafted
TODO placeholders against the actual v2 scripts revealed that neither (i)
the error-pattern analysis (Cliff's delta / Wasserstein-1 across
TP/TN/FN/FP groups for the winning model's top-5 SHAP features, promised
for Section IV-G) nor (ii) the hand-picked-vs-search-found LightGBM
sensitivity comparison (SHAP/LIME/error-pattern re-run under both
configurations, promised for Section IV-F, mirroring the earlier
protocol version's `24_config_comparison_lightgbm.py` /
`26_explainability_final_config.py` / `27_error_analysis_final_config.py`)
was implemented by any `v2_0*` script — `v2_06_explainability.py` covers
only the new cross-model-SHAP and single-config LIME/stability analyses.
Rather than silently dropping these two analyses or leaving them as
permanent TODOs, a new script, `v2_06b_config_sensitivity.py`, was
written to close the gap, replicating the earlier protocol version's
exact methodology (same Cliff's-delta/Wasserstein-1 formulas, same
four group-pairs, same 20-seed/30-instance LIME stability design) on
the v2 data and models.

**Session interruption and recovery (planned shutdown).** The user needed
to shut the workstation down mid-run; by agreement, work paused once
`v2_06_explainability.py` reached a clean completion (its outputs were
confirmed on disk) rather than being killed mid-flight. The concurrently
running `seed=43` HPO robustness search was killed with RandomForest's
40-trial search partway through. Recovery on restart: LightGBM's,
XGBoost's, and CatBoost's seed=43 per-model trial files were already
persisted to disk (each model's CSV is written as soon as that model's
own search loop finishes, before moving to the next model), so their
best-found parameters and CV F1 were not lost and were re-read directly
rather than re-searched; only RandomForest's 40-trial search (the one
genuinely interrupted) was re-run from trial 1, via a new script
(`v2_03c_finish_seed43.py`) that reconstructs the consolidated
`v2_fair_hp_search_results_seed43.csv` from the three preserved results
plus a fresh RandomForest run, rather than re-running all four searches.
One disclosed side effect: LightGBM/XGBoost/CatBoost's `arama_suresi_sn`
(search wall-clock time) field for seed=43 is left blank in that file,
because that specific timing measurement lived only in the killed
process's memory, not on disk — a transparent metadata gap, not a
validity issue (the actual best parameters and CV F1 scores are
unaffected, since Optuna's TPE sampler is deterministic given a fixed
seed and search space, independent of wall-clock timing).

**All v2 pipeline stages now complete.** `v2_03c_finish_seed43.py`
finished (RandomForest's 40-trial seed=43 search: best CV F1 = 0.9063,
7,349.8 s); combined with the three already-preserved models, the
consolidated `v2_fair_hp_search_results_seed43.csv` confirms the
search's conclusion is robust to the sampler seed: every model's
best-CV-F1 shifts by at most 0.0005 between seed=42 and seed=43, and the
four-family ranking (LightGBM > XGBoost > CatBoost > Random Forest) is
identical under both. `v2_06b_config_sensitivity.py` also completed
cleanly, closing the two gaps noted above. Sections IV-D through IV-G,
V-A, V-B, and VI (Conclusion) are now fully written with real v2 numbers
in both `paper.md` and `build_main_tex.py`; only the figure-regeneration
stage (`v2_07_figures.py`), the Figure Captions list, and the final
citation/table-numbering renumbering pass remain. Recompile after this
batch: 20 pages, 0 undefined references, 0 overfull boxes.

**Figures generated and wired in; a real figure-numbering bug caught and
fixed.** `v2_07_figures.py` ran cleanly, producing all 13 figures (600
DPI, 14 PDF files since Fig. 3 has two panels) plus the unchanged TikZ
flowchart (Fig. 1) — all visually spot-checked against their source data
(SHAP top-5 = Max/Min/IAT/Time_To_Live/HTTPS as reported in text; the
cross-model bump chart shows the same top-4 features at identical ranks
for both models, matching the reported Kendall's τ = 0.8920). While
wiring the new figures into `build_main_tex.py`, several prose
sentences referenced figures by a **hardcoded** number (e.g., `Fig.~9`)
instead of `Fig.~\ref{fig:fN}` — because the actual float order placed
the new seed-variance/HPO-robustness figures (Section IV-E) *before*
the SHAP figures (Section IV-G) rather than after, every hardcoded
number was off by 2. Fixed by converting every hardcoded figure number
to a proper `\ref{}` (auto-resolves regardless of float order) and,
since `paper.md` has no auto-numbering, mechanically renumbering its
plain-text `Fig. N` mentions to match the corrected order (seed-variance
= 9, HPO-robustness = 10, SHAP summary = 11, dependence = 12,
SHAP-vs-LIME = 13, cross-model SHAP = 14) — the full, final Figure
Captions list was then written in `paper.md` to replace the earlier
placeholder note.

**Citation-integrity bug found and fixed (real, not cosmetic).** The
deferred whole-document citation-order renumbering pass was run for
both files. `paper.md`'s bracket-number citations were confirmed
internally correct before renumbering (verified against three known
pairs: Alani/Mvah/Soltani) and were mechanically remapped to sequential
first-appearance order (33 references now cited in order 1–33,
including a previously-orphaned reference, Raschka's model-evaluation
survey, which was cited nowhere in the body — now given a genuine
citation in Section III-G's paired-bootstrap discussion rather than
left as a dangling, uncited list entry). `build_main_tex.py`'s
`\cite{refN}` keys, by contrast, had a **genuine wrong-attribution
bug**: three individual citations pointed to the wrong bibliography
entry relative to the author name in the surrounding text --- "Alani et
al.~\cite{ref6}" actually pointed to Soltani's entry, "Mvah et
al.~\cite{ref5}" pointed to Kumar & Dash's entry, "Soltani et
al.~\cite{ref4}" pointed to Mvah's entry, and "non-learning
defenses~\cite{ref5}" (Introduction) cited an ML paper (Kumar & Dash)
under a sentence specifically about *non-ML* defenses instead of the
correct non-ML citation (Mvah). This was caught by a systematic script
cross-checking every `\cite{refN}` in the text against that key's actual
bibliography content (matched by first-author surname), not by manual
proofreading — manual review had not caught it. All four wrong keys were
corrected; Kumar & Dash's own reference (`ref5`, previously never
correctly cited under its own identity) was added to the existing
citation-list sentence for its thematic category. The `refs` list was
then reordered to match the corrected first-citation order, fixing every
rendered number throughout without touching any other `\cite{}` call.
Both files recompiled clean afterward: `paper.md`'s citations run 1–33
strictly in first-appearance order; `main.tex` compiles to 24 pages, 0
undefined references, 0 float/citation errors, every `\bibcite` entry
confirmed present in `main.aux`.

**Turkish translation (`mainturkce.pdf`) fully redone for v2, 2026-08-19.**
The Phase 3 Turkish translation covered only v1's content (author-centric
Related Work, old numbers throughout); since Phase 4 rewrote nearly the
entire paper, `build_main_tex_tr.py` was rewritten from scratch (not
patched) to translate the current v2 content: the same 6-subsection
concept-centric Related Work, the same 15-row Method section (including
the newly-added final-configuration decision rule and search-seed/
training-seed paragraphs), the same Results tables (I–V) and all 14
figures with translated captions, the same Discussion/Conclusion, and
the new Appendix B (changelog + Gap Validation Score, which did not
exist in the v1 Turkish translation at all). Numbers were kept in the
original English format (period-decimal, comma-thousand) per the same
deliberate policy as Phase 3, to eliminate corruption risk. The
bibliography's citation numbers were verified to auto-render identically
to the English version's (same `refs` list order copied over) rather
than re-derived independently. Compiled clean on the first attempt: 25
pages (vs. English's 24 — expected, Turkish prose runs slightly longer),
0 undefined references, 0 LaTeX errors, all overfull boxes small
(≤10.2pt, same class of cosmetic tightness as Table I's translated
cells in the English version).

**One more sync gap caught during Turkish-translation prep.** While
reading `build_main_tex.py` in full to translate it, the
"Final-configuration decision rule" paragraph (added to `paper.md`'s
Section III-G earlier this phase) turned out to have never been mirrored
into `build_main_tex.py` --- meaning the LaTeX PDF's Section IV-E
sentence "Under the decision rule of Section III-G..." pointed to a
paragraph that did not actually exist in that section. Added and
recompiled clean (24 pages, 0 undefined references).

**Phase 4 complete.** Abstract rewritten last (deliberately deferred, per
convention) with real v2 numbers: LightGBM test F1 = 0.9190 [0.9170,
0.9209], its margin over XGBoost (+0.0008) explicitly disclosed as not
statistically significant and not secondary-criteria-favored (the
central honesty-over-v1 correction of this revision), cross-model SHAP
agreement (τ = 0.89) presented as the headline new methodological
contribution. Every `[TODO]`/`[TBD]` placeholder in both `paper.md` and
`build_main_tex.py` is now filled with a real, traceable number. Final
state: `main.pdf` 24 pages, 0 undefined references, 0 severe overfull
boxes, all 33 citations in strict first-appearance order, all 33
bibliography entries verified to point to the correct paper. Not done in
this phase (explicitly out of scope or deferred, not overlooked): the
Turkish translation (`mainturkce.pdf`) was not regenerated and is now
stale relative to this rewrite; the codebase was not moved to a public
repository, per the user's explicit instruction to defer that to
pre-submission.

**Bug class found this phase: citation-range notation under
renumbering.** After the Related Work rewrite changed which reference is
cited first, an atomic renumbering pass was run; it correctly remapped
literal endpoint numbers in en-dash ranges (e.g. `[1]–[4]`) but silently
mis-represented the implied-but-unwritten interior numbers. Fixed by
removing the two affected range citations from their sentences (replaced
with "discussed by theme below") rather than by trying to patch the
range-remapping logic — avoids the entire bug class instead of one
instance of it.

## Phase 5 — Advisor-feedback revision (LaTeX layout, TikZ, IEEE format, content gaps), 2026-08-24

Full advisor-feedback revision applied to both LaTeX papers in parallel
(`main.tex`/`main.pdf`, `main_turkce.tex`/`mainturkce.pdf`), plus `paper.md`
kept in sync where the fix touched shared content (citations, figure
numbering, appendix text). Planned and executed per a 5-task-group,
user-approved plan (`REVIZYON_RAPORU.md` has the full per-task write-up;
summarized here).

**Task 1 — figure/table placement.** Root-caused the bibliography
splitting across pages to `[!t]`-placed large `table*` floats (Tables
VI/VII/VIII) queuing past `\begin{thebibliography}`; fixed with `[p]`
placement + a `\clearpage` before the bibliography, verified
programmatically (`pdftotext` per-page scan) that both bibliographies are
now single-page and contiguous [1]–[34]. Added 12 `\FloatBarrier`
(`placeins`) points at subsection boundaries to pull most figures back
toward their first-mention page: 10 of 14 figures now sit on the same
page as their discussion (previously only a few did), worst case
improved from +3 pages to +2. Two figures (the SHAP-vs-LIME bump charts)
remain at +2 pages despite a shrink of Fig. 11's width — a fix attempt
(removing one barrier) was tried, measured, found to make things worse
(regressed Fig. 14 from 0 to +3 while not helping 11/13), and reverted;
this is disclosed as unresolved rather than silently left as if fixed.
Full visual render-verification (200 DPI) of all 14 figures + 8 tables
in both languages found zero further layout defects.

**Task 2 — TikZ flowchart (Fig. 1).** Increased cramped label distances
(1mm → 2.5–3mm) and default node spacing (6×7mm → 8×9mm); discovered via
render-verification that the dashed blue "test partition" path
physically crossed through the "SHAP / LIME analysis" box — rerouted it
to approach the target box from above instead, clear of every other
node. Removed the Turkish TikZ block's four `\i` (dotless-i LaTeX
primitive) hacks in favor of direct UTF-8 "ı", since the rest of the
document already renders Turkish correctly without them; compiled clean
on the first attempt, confirming the hack was unnecessary.

**Task 3 — IEEE format compliance.** Converted 8 bold-embedded
pseudo-subheadings (e.g. "**Search-seed robustness.**" as inline bold
text mid-paragraph) to real `\subsubsection{}` commands in both
languages, letting IEEEtran auto-number them ("1) Gradient Boosting",
etc.) — required splitting several paragraphs that had a heading
embedded mid-string into separate variables. Converted Table III/IV's
lettered footnotes (`\item[a]`...`\item[d]`) to unlettered bullets
(`\item[$\bullet$]`), removing the matching in-table `\tnote{}`
superscripts. Found and fixed two >7pt Overfull `\hbox` warnings in the
Turkish appendix table (10.2pt, 8.3pt) — both caused by long
untireleme Turkish words ("Hiperparametre", "Açıklanabilirlik") in a
1.7cm column with no manual hyphenation; added `\-` breakpoints, mirroring
a fix EN's "Explainability" already needed for the same reason.

**Task 4 — content gaps.** (a) Added a 40-trial-budget justification
citing Optuna's own `n_startup_trials=10` default behavior and Akiba et
al. 2019 (KDD) — deliberately did *not* add an unsupported "20–60 trials
is common in the literature" claim after a citation search failed to
turn up a single peer-reviewed source making that specific claim; the
Golden Rule (skip rather than fabricate) was followed. New citation
inserted as [33]/[34] across all three files (EN/TR LaTeX + paper.md),
renumbering the one reference after it. (b) Wrote a new figure-generation
script (`src/v2_08_convergence_figure.py`) plotting running-best CV F1
vs. trial for all four tree-ensemble families from existing, unmodified
`v2_*_all_trials.csv` files; inserted as new Fig. 5 in Section IV-D,
auto-shifting every subsequent LaTeX figure number via `\ref{}` (no
manual renumbering needed) but requiring a manual, order-sensitive
renumbering pass in `paper.md` (no auto-numbering there). (c) Computed a
top-15 SHAP/LIME Jaccard supplement (0.11, same as the existing top-10
figure by coincidence) from existing importance CSVs without touching
the existing top-10 statistics or figure. (d) Added a summary paragraph
to Appendix B repeating (not recomputing) three existing Table VII
numbers.

**Bug found via Task 4c, not Task 5's own scan.** Computing the top-15
overlap required checking `SSH`'s exact SHAP rank, which revealed the
paper's own existing sentence ("SSH does not appear anywhere in SHAP's
top 15 under either configuration") was factually wrong — SSH ranks 9th
under the hand-picked configuration and 11th under the search-found one,
i.e. inside the top 15 both times. Made a minimal, data-supported
correction ("top 15" → "top 10", true under the search-found
configuration) rather than leave a newly-added, correct sentence sitting
next to a contradicting incorrect one, but flagged in
`REVIZYON_RAPORU.md` that even this correction isn't fully precise (SSH
is *inside* the top 10 under the hand-picked configuration, rank 9) —
this is left as an open question for the user rather than guessed at
further.

**Task 5 — consistency audit.** Wrote a script comparing F1/percentage/
Kendall's-τ/Jaccard/row-count values across all three files
(format-normalizing first: TR uses `\%N` where EN uses `N\%`, TR uses
`.` as thousands separator where EN/md use `,`). Found zero real
numerical inconsistencies across all three files after eliminating
several script false-positives (different backslash-escaping
conventions, a `\tau$ =` vs `\tau =` spacing difference, in-text
sentences that happened to start with `[14]`/`[18]` miscounted as
duplicate bibliography entries).

**SSH wording resolved.** Asked the user for the exact final phrasing
rather than guess; they confirmed the fully-precise version — "ranks
markedly lower in SHAP's ranking under both configurations (9th
hand-picked, 11th search-found)" — and asked for three follow-ups, all
done: traced the rank-9/rank-11 claim to its exact source rows
(`v2_shap_importance_LightGBM_handpicked.csv` and
`v2_shap_importance_LightGBM.csv`), scanned all three files for any
other occurrence of the original wrong claim (none found — a single
occurrence per file), and applied the same corrected sentence to EN, TR,
and `paper.md` alike. Recorded under its own "Düzeltilen olgusal hata"
heading in `REVIZYON_RAPORU.md` per the user's explicit instruction not
to fix this kind of thing silently.

**Final state:** `main.pdf` 25 → 32 pages, `mainturkce.pdf` 26 → 33
pages, both 0 compile errors / 0 undefined references after every single
edit in this phase (verified, not assumed). One item remains honestly
unresolved and flagged for the user rather than silently presented as
fixed: the Fig. 11/13 bump-chart placement (stuck at +2 pages from their
discussion, one fix attempt tried and reverted after measuring it made
things worse).

## Round 4 ("TUR 4"), 2026-08-26 — three missed items + page-whitespace pass

Continuation of the "TUR 3 DÜZELTME TALİMATI" review cycle (P0/P1/P2 items,
all 24 committed separately to git — this project now uses git, superseding
the 2026-08-12 no-git note above). This round works from a new prompt,
"TUR 4 — KALAN ÜÇ MADDE + SAYFA BOŞLUKLARI," git commits tagged A-1..A-4
and B-1..B-4.

**A-1 (unscoped leakage claim in V-B).** V-B's closing paragraph asserted
"under a leakage-*free* (not merely leakage-checked)...protocol" — the
un-narrowed form of the claim that Round 3/P0-1 had deliberately scoped to
"exact-duplicate" leakage everywhere else (Abstract, III-B, IV-A, VI).
Reworded to "a protocol in which exact-duplicate leakage is prevented by
construction rather than merely checked" (EN); TR's parallel "sızıntısız
(leakage-*free*)" phrase fixed the same way. Document-wide scan for
`leakage-free`, `no leakage`, `eliminat*+leakage` found no other
unqualified occurrence in either language.

**A-2 ("opened exactly once" in III-G-1, IV-E, V-B).** Three locations
still used the un-narrowed "opened exactly once" phrasing that Abstract/
III-A/Fig. 1 had already been qualified to "opened once for model
selection" in Round 3/P0-6. Fixed all three (plus one more found in the
scan, "single-touch test partition" in III-G-2's closing sentence -> 
"single-opening-for-selection test partition") in both languages, each
now with a short parenthetical noting the Training-Seed Variance /
20-seed check is evaluated on that same opening, not a second one.
Document-wide scan for `exactly once`, `single touch`, `once-touched`,
`only test-partition evaluation` confirmed no remaining unqualified
occurrence.

**A-3 (Table II vs Table VII fixed-parameter-count mismatch).** Table II's
"Params searched/fixed" column read 9/2, 8/3, 8/2, 8/3 for LightGBM/
XGBoost/CatBoost/RandomForest. Re-derived the "fixed" count directly from
`src/v2_03_hp_search.py`'s `build_lgbm`/`build_xgb`/`build_cat`/`build_rf`
constructor calls under the rule "every constructor kwarg held constant
across trials except `random_state`" (the search seed itself): LightGBM
2 (`n_jobs`, `verbosity`), XGBoost 3 (`n_jobs`, `tree_method`,
`eval_metric`), CatBoost 3 (`thread_count`, `bootstrap_type`, `verbose`),
RandomForest 2 (`n_jobs`, `bootstrap`) — an exact match to Table VII's own
held-fixed parameter list by name. This reproduces Table II's own
LightGBM (2) and XGBoost (3) values exactly, and is the exact reverse of
Table II's CatBoost/RandomForest values (2/3 vs the derived 3/2) —
i.e. those two cells were transposed. Verified before touching anything
that only the "fixed" cell, not the rest of the row, was wrong: CatBoost's
and RandomForest's other columns (model size 5.239 MB / 18.966 MB,
search time 2,084.4 s / 9,279.2 s, etc.) match their own values
independently corroborated elsewhere in the paper (Table III's model
sizes; IV-D's "~19x" RandomForest-vs-LightGBM training-time and
"736.9 s vs. 9,279.2 s" search-time statements) — confirming no other
swap. Confirmed with the user before applying (their explicit sign-off
on the "fix the swap" option) since the rule was inferred, not sourced
from a script-produced count file (none exists).
  - Table II (`tab:hpsearch`), EN + TR: CatBoost `8 / 2` → `8 / 3`;
    Random Forest `8 / 3` → `8 / 2`. (LightGBM `9 / 2` and XGBoost
    `8 / 3` unchanged — already correct.)
  - Added one clarifying sentence to Table II's footnote (EN+TR): "Fixed"
    counts every constructor argument held constant across all trials
    except the search seed itself (cross-referencing Table VII/Appendix A
    for the per-family list by name).
  - Reworded Table VII's (`tab:searchspace`) footnote to state the same
    rule explicitly and give the resulting per-family counts (2/3/3/2),
    so both tables now derive from one stated definition instead of an
    implicit, silently-differing one.

**A-4 (Table VII dash-glyph mismatch).** Table VII's cells use a bare
`---` (renders as a single em dash, "—") to mark an unsearched
parameter; the footnote wrapped the same `---` in `\texttt{...}`, which
under this document's monospace font does not apply the em-dash ligature
and instead rendered as a visibly different glyph (confirmed via PDF
text extraction: `\xad-`, a soft-hyphen-plus-hyphen artifact, not "—").
Removed the `\texttt{}` wrapper in both EN and TR so the footnote's dash
renders identically to the table cells' dash (verified visually at
200 DPI after rebuild).

All four re-verified: 0 compile errors / 0 undefined references, EN 29
pages / TR 33 pages unchanged from before this round's edits, overfull
hbox count unchanged.

## Round 4, Section B — page-whitespace pass (measured, not guessed)

Built a per-page, per-column measurement script (`pdftoppm` render at
100 DPI -> Pillow) computing each column's *vertical fill*: how far down
the column the last piece of content extends, relative to the page's
usable height. This targets the actual complaint ("a column stops
partway down and the rest is blank"), not raw ink/pixel density (which
would flag nearly every normal text page, since printed text is mostly
whitespace between lines even when a column is completely full).

**B-1/B-2 findings and fix.** Before any edit: EN 4 columns below the
55% threshold (pages 16, 17, 19, 26 of 29), TR 9 (pages 4, 16, 18, 19,
21, 24, 25, 29, 30 of 33). Applied the two systemic, low-risk fixes
first: (b) every float's rigid `[!t]` placement -> `[!tbp]` for
`figure*`/`table*`, `[htbp]` for `figure`/`table` (no `[H]` was present
to remove); (c) confirmed the preamble's float-fraction parameters
(`\topfraction`, `\dbltopfraction`, `\totalnumber`, etc., all set in an
earlier round) already exceed the suggested values, nothing to add.
This alone barely moved the flagged-page count.

Root-cause analysis (rendering each flagged page) found every remaining
case was the same pattern: a full-width `table*`/`figure*` needing a
fresh top-of-page slot, preceded by too little interleaved body text to
fill the other column of the prior page -- a structural consequence of
content density, not a placement or fraction-parameter problem. One
genuine (a)-type fix was found and applied: **Table V** (`tab:seedrobust`,
Search-Seed Robustness, 7 columns x 4 rows) was a `table*` with no real
need to be one -- test-compiled single-column at `\scriptsize` with
2-line wrapped headers (`\usepackage{makecell}`, newly added) and it
fits cleanly with every value fully visible, no truncation. Converting
it eliminated the EN page-16/17 float wall entirely (both pages now
96%+ filled) and folded three sparse pages into two full ones in both
languages -- **EN 29->28 pages, TR 33->32 pages**, with the overfull-hbox
count returning to exactly its pre-Section-B baseline (20 EN / 22 TR)
after the makecell-header change removed a 53pt overflow the first
narrowing attempt introduced.

Every other candidate was test-considered and left wide, per the
readability floor, not shrunk: SHAP summary (Fig. 12) and SHAP
dependence (Fig. 13) are matplotlib-rendered at double-column width with
6-7pt in-figure labels calibrated for that width -- squeezing the
existing PDF into a single column would roughly halve the effective
label size to ~3-3.5pt, far below the 8pt floor, so this was not
test-compiled (the arithmetic is unambiguous) and both stay `figure*`.
Table III, Table VII (search space), and Table VIII (final configs) were
excluded per the user's own list (too data-dense to survive narrowing)
and left untouched. The two remaining structural gaps in EN (pages 18,
25 in the post-fix numbering) and six in TR (pages 4, 16, 23, 24, 28,
29) are reported, not silently left: each is a wide float's forced
top-of-page placement with insufficient adjacent prose to fill the
companion column, and closing them would require either fabricating
filler text (forbidden) or shrinking an excluded/necessarily-wide float
(also forbidden) -- left as-is per the "bırak ve raporla" instruction.
One of the nine originally-flagged TR pages (the post-fix "page 24",
formerly "page 25") was re-examined and found to be a **false positive**
of the measurement, not a real defect: visually the page is fully and
normally laid out (Fig. 16 in the right column plus following prose
fills it top-to-bottom), the left column is simply shorter due to
ordinary text/figure interleaving, not a forced blank void -- flagged
by the letter of the <55% threshold but not a "boş sütun" in the sense
the instruction means.

**B-3 (last-page balance).** `\usepackage{balance}` was already loaded
(prior round) but never invoked. The bibliography's last page was
badly split (EN: [29]-[34] all six crammed into the left column, right
column 0% filled; TR: identical, same six references). Added `\balance`
in the `refs` emission loop, placed immediately before the `\bibitem`
that currently starts that last page (`ref27`, rendered [29]) rather
than before `\begin{thebibliography}` as instructed, since placing it
that early risks recomputing (and disturbing) the prior, already-full
page too. Verified: the already-full second-to-last page is untouched,
and the last page now splits evenly (EN/TR both: [29]-[31] left,
[31 cont.]-[34] right) instead of one lopsided column.

**B-4 acceptance check (before -> after, measured):**

| | EN before | EN after | TR before | TR after |
|---|---|---|---|---|
| Pages | 29 | 28 | 33 | 32 |
| Columns < 55% fill (excl. last page) | 4 | 2 | 9 | 6 |
| Overfull hbox count | 20 | 20 | 22 | 22 |
| Compile errors / undefined refs | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Any figure shrunk below 8pt labels | -- | none (only a table was narrowed) | -- | none |

No `\clearpage`, `\newpage`, `\vfill`, manual `\vspace`, new
`\FloatBarrier`, or `\raggedbottom` was added anywhere, per the explicit
prohibition (existing `\FloatBarrier`s from earlier rounds were left in
place, none removed either, since removing them was not one of the
three authorized levers and risked disturbing other, currently-fine
pages).

## Round 4, Section C-5 — permanent-access links for the 6 DOI-less references

Per explicit user instruction, stopped searching for DOIs on the 6
references confirmed (Round 4/P2-7 predecessor task) to have none
assigned by their venue, and instead added an IEEE-style
`[Online]. Available: <url>` line to 5 of the 6, each URL verified by
fetching the page and confirming its title/authors match before adding
it (never guessed from a remembered URL pattern):
- [15] Demšar, JMLR -> `jmlr.org/papers/v7/demsar06a.html`
- [19] Lundberg & Lee (SHAP), NeurIPS 2017 -> `proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html`
- [25] Cawley & Talbot, JMLR -> `jmlr.org/papers/v11/cawley10a.html`
- [30] Ke et al. (LightGBM), NeurIPS 2017 -> `proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html`
- [31] Prokhorenkova et al. (CatBoost), NeurIPS 2018 -> `proceedings.neurips.cc/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html`

[27] Romano, Kromrey, Coraggio, and Skowronek (the FAIR conference
presentation) was searched (web search + a targeted ERIC check) and left
without a link, per the user's own fallback instruction: no official,
freely-accessible PDF exists -- only a ResearchGate "request a copy"
page and a Scribd user-upload mirror turned up, neither an authoritative
archival source suitable for an IEEE citation.

Rebuilt and recompiled both languages: 0 errors, 0 undefined references,
hbox-overfull count unchanged (20 EN / 22 TR) with one new, 2pt
`Overfull \vbox` warning in each (the URL text's extra lines nudged the
bibliography's last page 2pt over height -- visually imperceptible, not
chased further). Page counts held at 28 EN / 32 TR. Re-ran the
column-fill scan: the near-blank-column count is unchanged from before
this addition (2 EN, 6 TR), confirming the extra reference-list lines
did not introduce a new whitespace problem.

## Round 4, CRediT reassignment + 19-item internal-consistency pass, 2026-08-26

**CRediT.** Replaced the full Author Contributions block per explicit user
spec: Supervision reassigned from M. F. Ceylan (removed from CRediT
entirely, kept only in Acknowledgments, text there untouched) to M. R.
Nahya; Validation, Investigation, Visualization moved from Zeybek to
Nahya; Writing (original draft) and Project administration moved from
Nahya to Zeybek. Resources/Funding acquisition left blank (unused
roles), matching the existing convention and avoiding a conflict with
Declarations' no-funding statement. Removed the now-resolved P2-4
`% TODO(ask)` marker in both languages.

**Items 1-16** (verified from source before editing, not just reworded):

1. II-E's "only [8] and [12] report post-hoc explainability" contradicted
   Table I's own [2]="single XAI"/[10]="rules" entries. Rewrote to "four
   report some form of explanation ([2] single XAI, [8]/[12] SHAP alone,
   [10] rule induction), none reports two independent methods compared
   against each other"; folded the now-redundant Alani-repeat sentence
   into it.
2. Declarations > Data availability said intermediate results are
   "available at the repository" while Reproducibility says access is
   restricted to the supervising author. Made Data availability defer
   to and match Reproducibility's actual status.
3. VI's "zero structural cross-partition overlap rather than a
   measured-and-disclosed 2.19%" conflated two different quantities
   (2.19% is the exact-duplicate removal rate, not an overlap rate).
   Reworded to "2.19% of rows removed as exact duplicates before
   splitting, leaving zero verified cross-partition overlap."
4. IV-E/V-A's "differences of the same small order of magnitude as the
   F1 gap" was numerically wrong (train-time diff ~0.9%, model-size diff
   ~11%, F1 diff ~0.09% -- verified by computing all three from the
   already-published Table III numbers). Replaced with the actual
   percentages and an accurate same-deployment-class characterization,
   in both paragraphs.
5. III-F.3's cross-reference to "Section IV-D" for the seed=42-vs-43
   comparison was wrong (that table/discussion is in IV-E, confirmed by
   the document's own subsection lettering). Fixed, plus a second,
   identical error found by the requested document-wide scan in
   Appendix A's intro sentence -- both corrected to IV-E.
6. "three of the sixteen group-pair comparisons" -- verified the count
   directly from `results/tables_v2/v2_error_pattern_config_sensitivity.csv`:
   16 is correct (4 features x 4 group pairs), not the naively-expected
   20 (5 features x 4), because the config-sensitivity check only
   covers the 4 top-5 SHAP features shared by both configurations (the
   5th slot differs: AVG hand-picked vs. HTTPS search-found, confirmed
   against `v2_shap_config_sensitivity.csv`). Added the explanatory
   parenthetical the user asked for rather than changing a number that
   was already right.
7. Fig. 3(a)'s "eight most discriminative by Spearman correlation"
   included Telnet/SMTP, which panel (b)'s own caption said had
   undefined correlation -- a real bug, not a wording issue. Traced to
   `v2_07_figures.py::fig03_feature_dist_corr`: `sorted(corrs, key=corrs.get)`
   was called on a dict whose NaN-valued entries (Telnet/SMTP are fully
   constant, 921,446/921,446 zeros, confirmed by direct computation) sort
   unpredictably instead of being excluded, so they could land anywhere
   including the top-8/top-15. Fixed by dropping NaN before sorting;
   regenerated both panels -- the corrected top-8/top-15 exclude
   Telnet/SMTP entirely (replaced by AVG/Tot size in panel (a); the
   heatmap now has zero blank cells). Removed the now-obsolete
   "blank cells indicate undefined pairwise correlation" caption
   sentence and replaced it with an explanation of why the two features
   are absent.
8. Added a 4-sentence "exploratory screening results" paragraph to the
   start of IV-B (option (a), as instructed), reporting real, freshly
   computed values for the true 39-feature univariate screen (Cliff's
   delta / direction-free ROC-AUC / mutual information, same methodology
   III-C already describes): top-4 agreement between ROC-AUC and Cliff's
   delta (IAT/Rate/Protocol_Type/Time_To_Live), a genuine MI-ranking
   disagreement for the same 4 (Time_To_Live/Protocol_Type outrank
   IAT/Rate by MI), and the max-AUC=0.6987 figure cross-checked against
   V-B's already-published "0.699" -- confirms the reproduction is
   correct, not a new/different computation.
9. Added the SHAP/LIME sample size (n=1,000, stratified proportionally
   to the validation partition's own ~79.6%/20.4% class balance,
   confirmed from `UNIFIED_SAMPLE_SIZE=1000` and the `stratify=y_val`
   call in `v2_06_explainability.py`) to III-H, IV-G's opening, and
   Fig. 15's caption; also clarified Fig. 15's own 20-seed stability
   check runs on a fixed 30-instance subset of that 1,000
   (`STABILITY_INSTANCES=30`), not the full sample.
10. IV-D's "(a third, distinct partition...)" parenthetical about the
    training partition was wrong (it's the same training partition used
    elsewhere, not a third one) -- reworded to "(computed on the
    training partition...)".
11. Trimmed the Abstract from ~250-260 to 239 words (protocol-step
    repetition cut, every numeric result kept: 0.9190, the CI, +0.0008,
    2.81x, tau=0.8920, tau~-0.01); softened "attributable to LIME's own
    measured re-run instability" to "consistent with LIME's own measured
    re-run instability (top-5 seed stability 0.3743) rather than a clear
    attribution," matching V-C's own hedging. Same trim/softening
    applied to the TR abstract (which had one extra sentence EN didn't;
    cut for parity rather than translated).
12. Table IV's Competitor column (1.6cm) was too narrow for "Random
    Forest" at \scriptsize with no good break point, visually merging
    into the next column's text. Widened columns (2.0/2.3/0.85/1.65cm)
    and added `\raggedright` to all four -- verified visually, "Random
    Forest" now sits cleanly on its own.
13. Table I's columns were too narrow for several cells ("minority"
    running into the next column's "3-fold", etc.). Widened Journal/
    Dataset-Task/Split-CV/Model-XAI/Metrics columns (using the ~4.5cm of
    unused width the original 8-column layout left inside the table*
    environment) and added `\raggedright` throughout -- verified
    visually, no more cross-column crowding.
14. III-A's opening paragraph and its "Deduplication precedes splitting"
    paragraph both spelled out "a stratified 70/15/15 split with a fixed
    random seed" almost verbatim. Shortened the first (earlier)
    occurrence to "split as described below" / TR equivalent.
15. Fig. 8 (fig13_seed_variance) and Fig. 9 (fig14_hpo_robustness) had
    no explicit y-axis limits, so matplotlib's auto-scaling left the
    XGBoost reference line (0.9182) and Random Forest's markers (~0.9058)
    sitting right at the bottom edge. Added explicit `set_ylim` with 5%
    padding (of the actual plotted data's own min/max range, computed
    per-figure) to both; regenerated and verified visually -- both
    reference points/markers now sit with clear margin.
16. Reordered the end-of-document sections: Appendix A now comes
    immediately after Conclusion and before Reproducibility/CRediT/
    Acknowledgments/Declarations/References (was: ..."Declarations,
    Appendix A, References). Done via a script-driven cut/reinsert on
    both build scripts (not manual retyping, to avoid transcription
    risk on a ~6KB block) and verified by locating every section by page
    number in the recompiled PDF, in both languages.

**Verification-only items (17-19), reported below in chat, not edited
per the user's explicit instruction to report before touching anything.**

All 16 edits re-verified after every change: 0 compile errors / 0
undefined references in both languages. Final state: EN 29 pages (was
28 after Round 4/Section B; the appendix move + new IV-B paragraph +
Table I widening net out to +1), 20 overfull hboxes (unchanged from
Section-B baseline), 0 overfull vboxes. TR 31 pages (was 32; net -1),
21 overfull hboxes (was 22), 0 overfull vboxes. The small residual
overfull hboxes on the Table I/Table IV pages were inspected visually at
200 DPI and confirmed to be normal internal cell-wrapping tightness, not
a visible defect (screenshotted and reviewed, not assumed clean from the
warning magnitude alone).

## Round 5, 6-item precision pass, 2026-08-26

1. Abstract's final sentence replaced verbatim with the user-supplied
   text (softened attribution phrasing). Final count: 244 words (was
   239), under the 250 limit.
2. V-C's "Section III-F's second-seed re-run (Section IV-D, IV-E)" was
   a leftover from the prior round's cross-reference scan -- fixed to
   "(Section IV-E, Table V)". Re-scanned every remaining
   `Section~\ref{sec:results}D` occurrence in both files (17 in EN, 17
   in TR): all are legitimate D-content (hand-picked six-model
   comparison, or the explicitly-protected Table II top-10-range
   references) -- none else needed changing.
3. III-C's "agreement...was the acceptance criterion for a feature's
   apparent importance" reworded to describe the 3-statistic screen as
   an exploratory/profiling tool, with the actual formal acceptance
   criterion (III-D's 4-threshold pre-registered screen) named
   explicitly. III-D's own thresholds/numbers untouched.
4. Table VII/VIII were floating to the physical top of the Appendix's
   fresh page, rendering *above* the "Appendix A" heading despite
   coming after it in source. `\FloatBarrier` right after the heading
   did **not** fix this (floats can still seek page-top within a
   barrier-satisfied page); `[!ht]` didn't either. What worked: dropping
   the "t" (top-of-page-seeking) placement option entirely --
   `[!tbp]` -> `[!h]` for these two tables only. Verified by re-rendering
   at 150 DPI in both languages: Appendix A heading + intro now sits
   alone on its own page, both tables follow correctly on the next
   page. Net effect on page count: zero (EN 29, TR 31, both unchanged).
5. Moved III-B's (recte IV-B's) scope sentence to the true start of the
   subsection, ahead of the new ROC-AUC/Cliff/MI paragraph. Expanded
   the closing Fig. 3 sentence to explicitly name all three other
   rankings in this paper (opening ROC-AUC/Cliff/MI, ablation-candidate
   Cliff's-delta thresholds, IV-G's SHAP ranking) and state plainly that
   none of the four is expected to agree with another.
6. Bumped Fig. 8/Fig. 9's y-axis padding from the prior round's 5% to
   8% per this round's instruction, regenerated, and re-verified
   visually at 200 DPI -- both reference points now sit with clearly
   more margin from the axis floor.

Re-verified after all six: 0 compile errors / 0 undefined references,
both languages; hbox-overfull unchanged (EN 20, TR 21); 0 overfull
vboxes; numeric-integrity script confirms zero existing values changed
or removed in either language.
