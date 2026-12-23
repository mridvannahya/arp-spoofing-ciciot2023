# Sources of the related-work comparison (Tables 1 and 11 of the paper)

Checked against the publisher pages in December 2026. "Full text" means that the
methods and results sections were read; "abstract" means that only the abstract
(or the publisher's highlights) was accessible, so the remaining columns are
marked "not reported or not verified" in Table 1.

| Study | Access | Facts used in the paper |
|---|---|---|
| Neto et al. 2023, Sensors 23(13):5941 | Full text | 47 fields in the feature table, timestamp removed before learning (46 features); "Magnitude" in the feature table; Duration defined as TTL; 80/20 split; no tuning, cost or XAI reported; binary results (Table 6): Random Forest accuracy 0.9968, precision 0.9654, recall 0.9652, F1 0.9653 |
| Chen et al. 2024, Scientific Reports 14:19165 | Full text | NSL-KDD and CICIoT2023 (binary and 8 classes); deduplication listed among preprocessing steps (order relative to partitioning not stated); stratified 70/30 split with three-fold CV on the 70 % portion; SHAP analysis; training/detection time reported; CICIoT2023 binary (Table 9), LightGBM: accuracy 0.99696, precision 0.99879, recall 0.99809, F1 0.99844 |
| Adewole et al. 2025, Sensors 25(6):1845 | Full text | CIC-IDS2017 and CICIoT2023 (binary); 24,013,505 duplicates (53.34 %) removed in data preparation before the 70/30 split; no cross-validation; fixed hyperparameters; rule induction for explanations; training and inference time (Table 6); XGBoost: accuracy 98.54 %, precision 98.56 %, recall 98.54 %, F1 98.55 % |
| Abd Elaziz et al. 2025, Frontiers in Big Data 8:1526480 | Full text | N-BaIoT, UNSW-NB15, CICIoT2023 (binary and 34 classes); split ratio not stated; EEFO hyperparameter optimization; training and testing time reported; no SHAP/LIME; CICIoT2023 binary (Table 7): accuracy 99.86 %, precision 99.75 %, recall 99.55 %, F1 99.65 % (the text also reports 95.47 % accuracy) |
| Vajrobol et al. 2025, Journal of High Speed Networks 31(1):61-70 | Full text | CICIoT2023 subset: benign, MITM-ArpSpoofing and DNS spoofing (three classes); SMOTE; 80/20 split; no cross-validation, cost or XAI; Random Forest: accuracy 0.951, precision 0.952, recall 0.951, F1 0.951 |
| Houichi et al. 2025, IET Smart Cities 7(1):e70014 | Full text | 400,000-record sample of CICIoT2023; stratified 80/20 split; GridSearchCV and randomized search; 2, 8 and 34 classes; ten classifier variants; SHAP/LIME only discussed, not applied |
| Asry et al. 2025, PLOS ONE 20(3):e0317346 | Full text | UNSW-NB15, CICIDS2019, CICIoT2023 (normal + seven attack categories); ShapRFECV feature selection with cross-validation; XGBoost; no duplicate removal or timing reported; CICIoT2023 accuracy 99.2 %, F1 93.55 % |
| Alani et al. 2023, Internet of Things 23:100861 | Abstract and publisher highlights | ARP spoofing detection with a deep MLP; 10-fold cross-validation and test on a second dataset; SHAP explanation; accuracy 99.98 %, F1 0.999 |
| Majumder et al. 2025, Knowledge and Information Systems 67(1):727-766 | Abstract | Own host-based laboratory capture (12 features); KNN, DT, RF, ANN, DNN, CNN and hybrid classifiers; F1 99.26 % with CNN in real-time detection |
| Soltani et al. 2026, Neural Computing and Applications 38(10):358 | Abstract | Coral reefs optimization (CRO) feature selection and MLP on simulated SDN traffic; evaluation includes real-time response and computational efficiency |
| Mvah et al. 2024, International Journal of Information Security 23(1):373-387 | Abstract | Game-theoretic (non-learning) protocol against ARP spoofing in SDN; not included in Table 1 |
