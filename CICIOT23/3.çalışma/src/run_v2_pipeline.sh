#!/bin/bash
# v2 pipeline orchestrator -- stage 1 (dedup+split) already completed and verified
# (0 cross-partition overlap). This runs stages 2-7 in sequence, stopping on the
# first error (set -e) so a failure is never silently skipped.
set -e
cd "$(dirname "$0")"

echo "=========================================="
echo "STAGE 2: feature-eng + preprocessing + model comparison + 5-fold CV"
echo "=========================================="
python v2_02_full_pipeline.py

echo "=========================================="
echo "STAGE 3a: equal-budget HPO search, seed=42 (primary)"
echo "=========================================="
python v2_03_hp_search.py 42

echo "=========================================="
echo "STAGE 3b: equal-budget HPO search, seed=43 (robustness check)"
echo "=========================================="
python v2_03_hp_search.py 43

echo "=========================================="
echo "STAGE 4: final config decision (validation only) + ONE-TIME test evaluation"
echo "=========================================="
python v2_04_finalize_test.py

echo "=========================================="
echo "STAGE 5: training-seed variance (20 seeds, winning config)"
echo "=========================================="
python v2_05_seed_variance.py

echo "=========================================="
echo "STAGE 6: explainability (cross-model SHAP + LIME + stability)"
echo "=========================================="
python v2_06_explainability.py

echo "=========================================="
echo "STAGE 7: figures (600 DPI, English)"
echo "=========================================="
python v2_07_figures.py

echo "=========================================="
echo "V2 PIPELINE FULLY COMPLETE."
echo "=========================================="
