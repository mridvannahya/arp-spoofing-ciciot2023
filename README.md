# ARP spoofing detection on CICIoT2023

Code and result tables for the article *Machine Learning-Based ARP Spoofing Detection in IoT Networks: Model Evaluation and Explainability Using CICIoT2023*.

## Contents

All project files are under `CICIOT23/ArpSpoofing-CICIOT23/`:

- `src/` – the analysis pipeline (`v2_01` … `v2_49d`). `v2_01_dedup_split.py` deduplicates and splits the data, `v2_02`–`v2_04` run preprocessing, the matched-trial hyperparameter search and the single test evaluation, and the later scripts produce the seed, bootstrap, explainability and robustness analyses reported in the paper. `v2_40_revision_checks.py` and `v2_41_catboost_bernoulli_prauc.py` re-evaluate the saved models for the revised manuscript (no retraining). Scripts `v2_42`–`v2_49d` implement the final revision: `v2_43` refits the hand-picked Random Forest selected by the symmetric validation rule, `v2_44` applies that rule to all four families, selects the model on validation F1 and computes the training, validation and test metrics with the paired bootstrap (B = 100,000), `v2_45` measures training time, model size and batch-1000 scoring time of the four final models in one session, `v2_46`/`v2_46b` compute TreeSHAP for the final Random Forest and the cross-model ranking agreement, `v2_47` computes LIME surrogate fidelity, and `v2_49*` draw the revision figures. `v2_50_final_figures.py` redraws the final figures of the submitted paper and its supplementary material from the same saved outputs (layout only, no recomputation), and `fig01_flowchart.tex` is the TikZ source of Figure 1 (methodology flowchart). `run_revision_local.py` (started by `REVIZYON_ANALIZLERI_CALISTIR.bat`) runs `v2_43`–`v2_48` in order on the local machine; its step log is in `results/revision_v2/v2_run_status_local.json`. The PR-AUC interval of the final Random Forest uses `v2_41_catboost_bernoulli_prauc.py` with its test probabilities.
- `results/tables_v2/` – the result tables and JSON outputs from which the numbers in the paper are taken.
- `results/revision_v2/` – JSON/CSV outputs of the revision scripts `v2_42`–`v2_49d`.
- `docs/` – the literature search protocol, the literature matrix and `related_work_comparison.md`, which lists the source of every entry in the related-work comparison tables of the paper.
- `data/raw/CIC2023_FULL_MERGED.csv.sha256` – SHA-256 checksum of the working CSV file.
- `requirements.txt` – pinned Python package versions.

## Data

The CICIoT2023 dataset is not redistributed here; it is available from the Canadian Institute for Cybersecurity (https://www.unb.ca/cic/datasets/iotdataset-2023.html). The working file was assembled by concatenating a subset of the released per-capture CSV files. The script that performed this step was not kept, so the file is identified by the checksum above. Place it at `data/raw/CIC2023_FULL_MERGED.csv` before running `src/v2_01_dedup_split.py`.
