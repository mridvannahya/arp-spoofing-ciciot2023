# ARP spoofing detection on CICIoT2023

Code and result tables for the article *Machine Learning-Based ARP Spoofing Detection in IoT Networks: Model Evaluation and Explainability Using CICIoT2023*.

## Contents

All project files are under `CICIOT23/ArpSpoofing-CICIOT23/`:

- `src/` – the analysis pipeline (`v2_01` … `v2_41`). `v2_01_dedup_split.py` deduplicates and splits the data, `v2_02`–`v2_04` run preprocessing, the matched-trial hyperparameter search and the single test evaluation, and the later scripts produce the seed, bootstrap, explainability and robustness analyses reported in the paper. `v2_40_revision_checks.py` and `v2_41_catboost_bernoulli_prauc.py` re-evaluate the saved models for the revised manuscript (no retraining).
- `results/tables_v2/` – the result tables and JSON outputs from which the numbers in the paper are taken.
- `docs/` – the literature search protocol and the literature matrix.
- `data/raw/CIC2023_FULL_MERGED.csv.sha256` – SHA-256 checksum of the working CSV file.
- `requirements.txt` – pinned Python package versions.

## Data

The CICIoT2023 dataset is not redistributed here; it is available from the Canadian Institute for Cybersecurity (https://www.unb.ca/cic/datasets/iotdataset-2023.html). The working file was assembled by concatenating a subset of the released per-capture CSV files. The script that performed this step was not kept, so the file is identified by the checksum above. Place it at `data/raw/CIC2023_FULL_MERGED.csv` before running `src/v2_01_dedup_split.py`.
