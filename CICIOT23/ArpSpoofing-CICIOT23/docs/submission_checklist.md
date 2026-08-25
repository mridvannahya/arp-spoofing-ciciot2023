# Submission Checklist

Tracks readiness of `paper/paper.md` for camera-ready / submission, following
the reviewer-style final revision pass. Checked items were verified in this
pass; unchecked items require information only the user can supply.

## Content and numerical integrity

- [x] All four "LightGBM vs. XGBoost" bootstrap-difference values reconciled
      and explicitly labeled by configuration pair and partition (Section
      IV-D, IV-E)
- [x] All four Random Forest F1 values (0.9163 / 0.9173 / 0.9139 / 0.9125)
      reconciled and labeled by partition and configuration
- [x] The coincidental +0.0020/+0.0020 collision (two unrelated
      comparisons) resolved structurally — pairwise margins moved out of
      running prose into Table IV, with full comparison names and exact CIs
- [x] Explicit validation/test partition labeling applied to every
      subsection of Section IV (A–G), not only the two originally flagged
- [x] SHAP–LIME top-10 overlap sentence corrected to the exact shared
      feature set (`Min`, `Max`; Jaccard = 0.11), verified against source
      tables
- [x] τ ≈ −0.02 vs. τ ≈ 0.07 phrasing corrected to avoid implying a
      meaningful non-zero correlation
- [x] Full Turkish-character and Turkish-word scan of `paper.md` and of the
      actual figure-generation scripts used by the paper — clean
- [x] Every number checked in this pass cross-verified against its source
      table in `results/tables/` — zero discrepancies found beyond the
      labeling issues already fixed

## Methodological disclosures

- [x] Logistic regression / MLP exclusion from the equal-budget search
      reframed as "controls, not candidates" with a non-circular
      justification (Section III-F, Table III)
- [x] LightGBM's inference-latency standing disclosed honestly (not the
      fastest model; CatBoost, MLP, and logistic regression are faster)
- [x] Table III has an explicit per-model decision-threshold column;
      Section IV-C's provisional threshold (0.4417) is explicitly
      distinguished from the final per-model thresholds used from Section
      IV-D onward
- [x] A paragraph connects the rejected `ttl_deviation` engineered feature
      (Section IV-B) to `Time_To_Live`'s high SHAP importance (Section
      IV-G)
- [x] Abstract trimmed to ~223 words (within the 150–250 target range)

## Format and completeness

- [x] Author names, affiliation, and city filled in (Muhammed Rıdvan
      Nahya, Umut Ayberk Zeybek; Department of Computer Engineering,
      Balıkesir University; Balıkesir, Turkey)
- [x] Appendix A replaced with real, translated, condensed content (12
      decisions, Stage/Decision/Alternative/Justification/Evidence format)
- [ ] **Repository URL** for Data and Code Availability — still a
      placeholder; user deferred this to a later turn
- [x] Figure 3(a)/(b) recaptioned and regenerated using a Cliff's-delta
      feature ranking instead of a SHAP ranking, removing the
      chronological inconsistency (SHAP is not introduced until later in
      the paper)
- [x] Table I footnote added clarifying [9]'s F1 = 0.778 is for the benign
      class specifically
- [x] "Three to eighty times wider" phrasing replaced with an exact,
      unit-labeled comparison in both occurrences (Section IV-E, V-A)

## Title

- [x] **Final title selected**: "A Reproducible Model-Selection Protocol
      for ARP Spoofing Detection on CICIoT2023: Hyperparameter Fairness,
      Bootstrap Confidence Intervals, and Explainer Disagreement"

## LaTeX / compiled PDF

- [x] Converted to IEEEtran LaTeX (`paper/latex/main.tex`) and compiled
      with pdflatex (MiKTeX) to `paper/latex/main.pdf` — 20 pages, double
      column, zero LaTeX errors, two negligible (<6pt) cosmetic overfull
      boxes remaining
- [x] All 4 tables, 11 figures (embedded as PDF), 7 numbered equations,
      and 30 references verified present and correctly cross-referenced
- [x] Table numbering verified consistent with the numbering used
      throughout `paper.md`'s prose (Table III = comprehensive final-test
      metrics, Table IV = pairwise bootstrap differences)
- [ ] Author-name diacritics (Rıdvan, Balıkesir) render correctly under
      pdflatex + T1 fontenc — confirmed visually; recommend a native
      speaker's final visual check before submission

## Outstanding before submission

1. Repository URL (Section C.3) — still "available from the corresponding
   author upon reasonable request"; update once the repository is public
2. A final proofread pass of the compiled PDF (`paper/latex/main.pdf`)
3. Author/institution details on the LaTeX title page should be
   double-checked against the target venue's required format (IEEE
   conference vs. journal class options)
